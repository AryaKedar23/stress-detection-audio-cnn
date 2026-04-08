import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA_FILE = "typing_dataset.txt"   # ✅ your file name
MODEL_FILE = "text_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"


# -------- LOAD DATA --------
def load_data():
    texts = []
    labels = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if "|" not in line:
                continue

            parts = line.strip().split("|")
            if len(parts) != 2:
                continue

            text = parts[0].strip()
            label = parts[1].strip()

            if text == "" or label == "":
                continue

            try:
                labels.append(int(label))
                texts.append(text)
            except:
                continue

    return texts, labels


# -------- TRAIN --------
def train():
    print("🔍 Loading dataset...")

    texts, labels = load_data()

    print(f"✅ Loaded {len(texts)} samples")

    if len(texts) == 0:
        print("❌ No valid data found. Check dataset format.")
        return

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

    print("💾 Model saved as text_model.pkl")
    print("💾 Vectorizer saved as vectorizer.pkl")


# -------- RUN --------
if __name__ == "__main__":
    train()