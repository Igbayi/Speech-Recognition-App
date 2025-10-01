import streamlit as st
import speech_recognition as sr
import pyttsx3
import random
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load intents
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

def chatbot_response(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()
    score = similarity[0, index]
    if score < 0.2:
        return "I'm sorry, I don't understand. Can you rephrase?"
    return random.choice(responses[tags[index]])

# Text-to-Speech
def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# Streamlit UI
st.title("🎤 Voice Chatbot")
st.write("Talk to me with your microphone!")

recognizer = sr.Recognizer()
mic = sr.Microphone()

if st.button("🎙️ Speak"):
    with mic as source:
        st.write("Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)
    try:
        user_input = recognizer.recognize_google(audio)
        st.write(f"**🧑‍💻 You:** {user_input}")
        reply = chatbot_response(user_input)
        st.write(f"**🤖 Bot:** {reply}")
        speak_text(reply)
    except Exception as e:
        st.error("Sorry, I couldn't recognize your voice. Try again!")
