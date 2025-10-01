#Integrating voice and chatbot

# voice_enabled_chatbot.py

import json
import random
import streamlit as st
import speech_recognition as sr
import pyttsx3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load intents
# -----------------------------
with open("intents.json", "r") as f:
    intents = json.load(f)

patterns, tags, responses = [], [], {}
for intent in intents["intents"]:
    tag = intent["tag"]
    responses[tag] = intent["responses"]
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(tag)

# Vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

# -----------------------------
# Chatbot response function
# -----------------------------
def chatbot_response(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()
    score = similarity[0, index]
    if score < 0.2:
        return "I'm sorry, I don't understand. Can you rephrase?"
    return random.choice(responses[tags[index]])

# -----------------------------
# Text-to-Speech
# -----------------------------
def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# -----------------------------
# Streamlit App UI
# -----------------------------
st.set_page_config(page_title="Voice & Text Chatbot", page_icon="🎤", layout="centered")
st.title("🎤💬 Voice + Text Medical Chatbot")
st.write("Ask me about cuts, fever, sprains, bites, burns, etc.")

if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Text Input Mode
# -----------------------------
user_input = st.text_input("You (type here):", "")

if st.button("Send Text") and user_input.strip():
    reply = chatbot_response(user_input)
    st.session_state.history.append(("You", user_input))
    st.session_state.history.append(("Bot", reply))
    speak_text(reply)

# -----------------------------
# Voice Input Mode
# -----------------------------
recognizer = sr.Recognizer()
mic = sr.Microphone()

if st.button("🎙️ Speak"):
    with mic as source:
        st.write("🎧 Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)
    try:
        voice_input = recognizer.recognize_google(audio)
        st.write(f"**🧑‍💻 You (voice):** {voice_input}")
        reply = chatbot_response(voice_input)
        st.session_state.history.append(("You", voice_input))
        st.session_state.history.append(("Bot", reply))
        speak_text(reply)
    except Exception as e:
        st.error("⚠️ Sorry, I couldn't recognize your voice. Try again!")

# -----------------------------
# Display conversation history
# -----------------------------
st.markdown("### Conversation History")
for speaker, text in st.session_state.history:
    if speaker == "You":
        st.markdown(f"**🧑‍💻 You:** {text}")
    else:
        st.markdown(f"**🤖 Bot:** {text}")
