from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import joblib
import numpy as np
import re

# load models
sbert = SentenceTransformer("models/sbert")   # local saved copy
stage_clf = joblib.load("models/stage_clf.joblib")
sentiment_pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
zero_shot = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
classifier = pipeline("text-classification", model="distilbert-base-uncased", device=-1)

# HuggingFace pipelines (these will download models on first run)
sentiment_pipe = pipeline("sentiment-analysis")  # simple POS/NEG
zero_shot = pipeline("zero-shot-classification",  model="valhalla/distilbart-mnli-12-1")
classifier = pipeline(
    "text-classification",
    model="distilbert-base-uncased",  # smaller, faster model
    device=-1  # force CPU (avoid GPU issues)
)
pipeline("text-classification", model="distilbert-base-uncased")


# helper: naive keyword extractor from bio/profile
STOPWORDS = {"and","the","a","an","in","on","at","for","to","of","with","like","is","i","im","i'm"}

def extract_keywords(text, top_k=3):
    if not text: 
        return []
    tokens = re.split(r'\W+', text.lower())
    tokens = [t for t in tokens if t and t not in STOPWORDS and len(t)>2]
    # crude frequency
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    items = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [w for w,_ in items[:top_k]]

def predict_stage(chat_text):
    emb = sbert.encode([chat_text], convert_to_numpy=True)
    pred = stage_clf.predict(emb)[0]
    prob = stage_clf.predict_proba(emb).max()
    return pred, float(prob)

def predict_sentiment(chat_text):
    out = sentiment_pipe(chat_text[:512])  # short
    return out[0]   # {'label': 'POSITIVE', 'score':0.99}

def predict_intent_zero_shot(text):
    candidate_labels = ["smalltalk","ask_question","share_personal","flirt","plan_meetup","compliment"]
    out = zero_shot(text, candidate_labels)
    # returns label with highest score
    return out['labels'][0], out['scores'][0]

def profile_similarity_score(user_bio, partner_bio):
    if not user_bio or not partner_bio:
        return 0.0
    emb = sbert.encode([user_bio, partner_bio], convert_to_numpy=True)
    # cosine similarity
    sim = util.cos_sim(emb[0], emb[1]).item()
    return float(sim)

# main recommendation generator: returns 2-4 gentle suggestions
def generate_suggestions(stage, intent_label, sentiment_label, user_bio, partner_bio, top_k=3):
    partner_keywords = extract_keywords(partner_bio)
    # templates by stage — keep them subtle & safe
    templates = {
        "icebreaker": [
            "Ask a light, open question about their interest: 'I noticed you like {kw}. How'd you get into that?'",
            "Share a small anecdote that invites an easy reply: 'Random thing: last week I tried {kw} — total chaos 😂. Ever tried it?'",
            "Ask a low-commitment plan: 'Are you free for a quick walk this weekend? I know a nice spot related to {kw}.'"
        ],
        "friendly": [
            "Compliment their interest (non-personal): 'That’s cool you follow {kw} — shows good taste.'",
            "Build on the topic: 'What's your favorite memory related to {kw}?'",
            "Propose a casual activity around the interest: 'There's an event on {kw} next week — wanna check it out?'"
        ],
        "personal": [
            "Ask a slightly deeper question: 'What's one thing about {kw} that really matters to you?'",
            "Share a related personal story and invite theirs: 'I did X because of {kw}. You?'",
            "Suggest a relaxed hangout tied to interest: 'Would you like to grab coffee and swap travel stories?'"
        ],
        "flirty": [
            "Keep it playful and respectful: 'You have great taste 👀 — tell me one thing you secretly love about {kw}.'",
            "Light tease + invite: 'Bet you can't beat me at {kw}. Wanna prove it over coffee?'",
            "Give a subtle compliment + next step: 'That profile pic gave me a smile — want to continue this over a walk?'"
        ],
        "serious": [
            "Be straightforward and kind: 'I'd like to understand what you want from this connection.'",
            "Set expectations gently: 'Can we talk about where we see this going?'",
            "Offer a calm next-step: 'Would you prefer a call to discuss this properly?'"
        ]
    }

    base = templates.get(stage, templates["friendly"])
    filled = []
    # fill keyword placeholders with available partner keywords, else generic words
    kw = partner_keywords[0] if partner_keywords else "that"
    for t in base:
        filled.append(t.replace("{kw}", kw))
    # adjust by intent or sentiment
    if intent_label == "plan_meetup":
        filled.insert(0, "They seem into planning — suggest a low-pressure meet (coffee/walk).")
    if sentiment_label.upper().startswith("NEG"):
        # suggest empathy first
        filled = ["Notice they might be down — offer support: 'Is everything okay? Want to talk?'" ] + filled
    return filled[:top_k]

# single convenience function to run full flow
def analyze_and_recommend(chat_history, user_bio="", partner_bio=""):
    stage, stage_prob = predict_stage(chat_history)
    sentiment = predict_sentiment(chat_history)
    intent_label, intent_score = predict_intent_zero_shot(chat_history)
    sim_score = profile_similarity_score(user_bio, partner_bio)
    suggestions = generate_suggestions(stage, intent_label, sentiment['label'], user_bio, partner_bio, top_k=3)
    return {
        "stage": stage, "stage_confidence": stage_prob,
        "sentiment": sentiment,
        "intent": {"label": intent_label, "score": intent_score},
        "profile_similarity": sim_score,
        "suggestions": suggestions
    }

# simple CLI test
if __name__ == "__main__":
    chat = "Hey! enjoyed our chat today. What do you usually do on weekends?"
    user_bio = "I love hiking, coffees, and indie music"
    partner_bio = "into hiking, mountaineering, travel photography"
    print(analyze_and_recommend(chat, user_bio, partner_bio))
