# train_stage_classifier.py
from sentence_transformers import SentenceTransformer
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

os.makedirs("models", exist_ok=True)

# --------------- tiny synthetic dataset ----------------
examples = [
    ("Hey! How's your day?", "icebreaker"),
    ("Hi! What are you up to this weekend?", "icebreaker"),
    ("Haha love that, where did you learn it?", "friendly"),
    ("That cooking tip was awesome — what's your favorite dish?", "friendly"),
    ("I really enjoyed that story you told yesterday.", "personal"),
    ("You seem like someone who loves solo travel — tell me about your best trip!", "personal"),
    ("You're cute 😊", "flirty"),
    ("I kept smiling thinking about our last chat 😉", "flirty"),
    ("We should really decide on our expectations.", "serious"),
    ("I'd prefer we be honest about future plans.", "serious"),
    # add more to make classes balanced
    ("What music do you usually listen to?", "icebreaker"),
    ("That match was insane, you're a real fan!", "friendly"),
    ("I felt comfortable opening up to you.", "personal"),
    ("Wanna meet for coffee this Saturday?", "flirty"),
    ("Let's talk about something serious — future plans.", "serious")
]
df = pd.DataFrame(examples, columns=["text", "label"])

# --------------- embeddings ----------------
print("Loading SBERT model...")
sbert = SentenceTransformer('all-MiniLM-L6-v2')  # small and fast
embeddings = sbert.encode(df['text'].tolist(), convert_to_numpy=True, show_progress_bar=True)

# --------------- train classifier ----------------
X_train, X_test, y_train, y_test = train_test_split(
    embeddings, df['label'], test_size=0.25, random_state=42
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print("Validation results:")
print(classification_report(y_test, pred))

# --------------- save models ----------------
joblib.dump(clf, "models/stage_clf.joblib")
sbert.save("models/sbert")   # save SBERT for later loading
print("Saved: models/stage_clf.joblib and models/sbert/")
