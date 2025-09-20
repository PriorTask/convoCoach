import streamlit as st
import requests

st.title("ConvoCoach 💬")

chat_input = st.text_area("Enter chat history")
user_bio = st.text_input("User Bio")
partner_bio = st.text_input("Partner Bio")

if st.button("Analyze"):
    response = requests.post(
        "http://127.0.0.1:8000/analyze",
        json={
            "chat_history": chat_input,
            "user_bio": user_bio,
            "partner_bio": partner_bio,
        }
    )
    if response.status_code == 200:
        st.success("Analysis Complete ✅")
        st.json(response.json())
    else:
        st.error("Error: " + str(response.status_code))
