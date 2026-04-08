import time
import re

def calculate_typing_speed(text, time_taken):
    words = len(text.split())
    wpm = (words / time_taken) * 60
    return wpm

def gibberish_score(text):
    # Ratio of non-meaningful patterns
    weird_patterns = len(re.findall(r'(.)\1{3,}', text))  # like aaaa
    random_chars = len(re.findall(r'[^\w\s]', text))
    short_words = sum(1 for w in text.split() if len(w) <= 2)

    score = weird_patterns + random_chars + short_words
    return score

def detect_stress(text, time_taken):
    wpm = calculate_typing_speed(text, time_taken)
    gib_score = gibberish_score(text)

    print(f"\nTyping Speed: {wpm:.2f} WPM")
    print(f"Gibberish Score: {gib_score}")

    # 🔥 Simple logic
    if gib_score > 5 or wpm > 80:
        print("😣 Stressed")
    else:
        print("😌 Not Stressed")


# -------- RUN --------
print("Start typing (press Enter when done):")
start = time.time()

user_text = input()

end = time.time()
time_taken = end - start

detect_stress(user_text, time_taken)