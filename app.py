import streamlit as st
import librosa
import numpy as np
import joblib
import sounddevice as sd
from scipy.io.wavfile import write
import os
import re

# ---------------- LOAD MODELS ----------------

# Voice model
voice_model = joblib.load("model.pkl")

# Text model
TEXT_MODEL_FILE = "text_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"

if os.path.exists(TEXT_MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
    text_model = joblib.load(TEXT_MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
else:
    text_model = None
    vectorizer = None

# ---------------- SETTINGS ----------------
SAMPLE_RATE = 22050
DURATION = 3

# ---------------- VOICE FUNCTIONS ----------------
def extract_features(file):
    audio, sr = librosa.load(file, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

def record_audio(filename="input.wav"):
    st.info("🎤 Recording...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    write(filename, SAMPLE_RATE, audio)
    st.success("✅ Recording complete!")

def predict_voice(file):
    features = extract_features(file).reshape(1, -1)
    prediction = voice_model.predict(features)[0]
    return "😣 Stressed" if prediction == 1 else "😌 Not Stressed"

# ---------------- TEXT FUNCTIONS ----------------
def predict_text(text):
    if text_model is None:
        return "⚠️ Run text.py first"

    X = vectorizer.transform([text])
    prediction = text_model.predict(X)[0]

    return "😣 Stressed" if prediction == 1 else "😌 Not Stressed"

# ---------------- GIBBERISH DETECTION ----------------
def gibberish_score(text):
    weird_patterns = len(re.findall(r'(.)\1{3,}', text))  # aaaa
    random_chars = len(re.findall(r'[^\w\s]', text))      # !!!???
    short_words = sum(1 for w in text.split() if len(w) <= 2)

    return weird_patterns + random_chars + short_words

# ---------------- UI ----------------
st.set_page_config(page_title="Stress Detection AI", layout="centered")

st.title("🧠 Stress Detection System")
st.write("Voice + Text + Typing Behavior")

option = st.radio(
    "Choose Input Method",
    ["🎤 Voice (Mic)", "📁 Upload Audio", "💬 Text Input"]
)

# -------- MIC --------
if option == "🎤 Voice (Mic)":
    if st.button("Start Recording"):
        record_audio()
        result = predict_voice("input.wav")
        st.subheader(f"Result: {result}")

# -------- UPLOAD --------
elif option == "📁 Upload Audio":
    uploaded_file = st.file_uploader("Upload WAV file", type=["wav"])

    if uploaded_file is not None:
        with open("temp.wav", "wb") as f:
            f.write(uploaded_file.read())

        st.audio("temp.wav")

        result = predict_voice("temp.wav")
        st.subheader(f"Result: {result}")

# -------- TEXT --------
elif option == "💬 Text Input":
    user_text = st.text_area("Enter your text")

    if st.button("Analyze Text"):
        if user_text.strip() == "":
            st.warning("Please enter some text")
        else:
            result = predict_text(user_text)

            # 🔥 typing behavior logic
            score = gibberish_score(user_text)

            if score > 5:
                result = "😣 Stressed (Gibberish detected)"

            st.subheader(f"Result: {result}")
            st.write(f"Gibberish Score: {score}")