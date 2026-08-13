import json
import random
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load chatbot data
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# Prepare training sentences and responses
patterns = []
tags = []
responses = {}

for intent in data["intents"]:
    tag = intent["tag"]
    responses[tag] = intent["responses"]

    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(tag)


# Convert text into numerical features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

pattern_vectors = vectorizer.fit_transform(patterns)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text.strip()


def get_response(user_message):
    user_message = clean_text(user_message)

    if not user_message:
        return "Please type something so I can help you."


    # Convert user message into vector
    user_vector = vectorizer.transform([user_message])

    # Compare user message with known patterns
    similarities = cosine_similarity(
        user_vector,
        pattern_vectors
    )[0]

    best_match_index = similarities.argmax()
    best_score = similarities[best_match_index]


    # Minimum confidence level
    if best_score < 0.25:
        return (
            "I'm sorry, I didn't quite understand that. "
            "Could you please rephrase your question?"
        )


    # Get matching intent
    matched_tag = tags[best_match_index]

    return random.choice(responses[matched_tag])


# Test chatbot in terminal
if __name__ == "__main__":

    print("=" * 50)
    print("AI CUSTOMER SUPPORT CHATBOT")
    print("Type 'exit' to stop the chatbot.")
    print("=" * 50)

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Bot: Thank you for contacting us. Goodbye!")
            break

        response = get_response(user_input)

        print("Bot:", response)