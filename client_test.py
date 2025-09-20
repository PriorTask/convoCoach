import requests

# Your FastAPI endpoint
url = "http://127.0.0.1:8000/analyze"

# Example test data
payload = {
    "chat_transcripts": "I feel lost and no one understands me.",
    "user_bio": "Age: 21, Student, Introvert"
}

# Send POST request
response = requests.post(url, json=payload)

# Print response from FastAPI
print("Status Code:", response.status_code)
print("Response JSON:", response.json())
