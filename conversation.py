
# voice_only_chatbot.py

import random
import streamlit as st
import speech_recognition as sr
import pyttsx3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load dataset (Q/A pairs)
# -----------------------------
# Replace with any conversational dataset (CSV, JSON, etc.)
data = {
    "question": [
        "Hello",
        "How are you?",
        "What is your name?",
        "Tell me a joke",
        "Goodbye",
    ],
    "answer": [
        "Hi there! How can I help you?",
        "I'm doing great, thanks for asking!",
        "I'm your friendly chatbot assistant.",
        "Why did the computer go to the doctor? Because it caught a virus!",
        "Goodbye! Have a nice day!",
    ]
}
df = pd.DataFrame(data)

# Vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["question"])

# -----------------------------
# Chatbot response function
# -----------------------------
def chatbot_response(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()
    score = similarity[0, index]
    if score < 0.2:
        return "Hmm... I don't know how to respond to that."
    return df["answer"].iloc[index]

# -----------------------------
# Text-to-Speech
# -----------------------------
def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# -----------------------------
# Streamlit App (Voice Only)
# -----------------------------
st.set_page_config(page_title="Voice Chatbot", page_icon="🎤", layout="centered")
st.title("🎤 Voice Chatbot")
st.write("Speak into your microphone and I’ll reply with my voice!")

if "history" not in st.session_state:
    st.session_state.history = []

recognizer = sr.Recognizer()
mic = sr.Microphone()

if st.button("🎙️ Speak Now"):
    with mic as source:
        st.write("🎧 Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        voice_input = recognizer.recognize_google(audio)
        st.write(f"**🧑‍💻 You (voice):** {voice_input}")
        reply = chatbot_response(voice_input)
        st.write(f"**🤖 Bot:** {reply}")
        speak_text(reply)

        st.session_state.history.append(("You", voice_input))
        st.session_state.history.append(("Bot", reply))
    except Exception as e:
        st.error("⚠️ Sorry, I couldn’t recognize your voice. Try again!")

# -----------------------------
# Show Conversation History
# -----------------------------
st.markdown("### Conversation History")
for speaker, text in st.session_state.history:
    if speaker == "You":
        st.markdown(f"**🧑‍💻 You:** {text}")
    else:
        st.markdown(f"**🤖 Bot:** {text}")
