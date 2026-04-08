import os
import numpy as np
import librosa
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "data"

# ✅ Auto-create folders (fixes your error)
os.makedirs("data/stressed", exist_ok=True)
os.makedirs("data/not_stressed", exist_ok=True)

X = []
y = []

labels = {
    "stressed": 1,
    "not_stressed": 0
}

def extract_features(file):
    try:
        audio, sr = librosa.load(file, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        return np.mean(mfcc.T, axis=0)
    except:
        return None

print("🔍 Loading data...")

for label in labels:
    folder = os.path.join(DATA_PATH, label)
    
    if not os.path.exists(folder):
        print(f"⚠️ Missing folder: {folder}")
        continue
    
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)
            features = extract_features(path)
            
            if features is not None:
                X.append(features)
                y.append(labels[label])

print(f"✅ Loaded samples: {len(X)}")

# ❌ No data check
if len(X) == 0:
    print("❌ No audio data found. Add .wav files to data folders.")
    exit()

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"🎯 Accuracy: {accuracy:.2f}")

joblib.dump(model, "model.pkl")
print("💾 Model saved as model.pkl")