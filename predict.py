import librosa
import numpy as np
import joblib
import sounddevice as sd
from scipy.io.wavfile import write

model = joblib.load("model.pkl")

SAMPLE_RATE = 22050
DURATION = 3  # seconds

def extract_features(file):
    audio, sr = librosa.load(file, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

def record_audio(filename="input.wav"):
    print("🎤 Recording...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    write(filename, SAMPLE_RATE, audio)
    print("✅ Recording complete")

def predict(file):
    features = extract_features(file).reshape(1, -1)
    prediction = model.predict(features)[0]
    
    if prediction == 1:
        print("😣 Stressed")
    else:
        print("😌 Not Stressed")

# ---------------- MENU ----------------
print("1. Use Mic")
print("2. Use Audio File")
choice = input("Choose option: ")

if choice == "1":
    record_audio()
    predict("input.wav")

elif choice == "2":
    file = input("Enter file path: ")
    predict(file)

else:
    print("Invalid choice")