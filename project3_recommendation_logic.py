"""
============================================================================
 DecodeLabs | Artificial Intelligence | Project 3
 AI RECOMMENDATION LOGIC  (Content-Based Filtering)
============================================================================
Goal:           Create a simple recommendation system based on user prefs.
Method:         TF-IDF feature weighting + Cosine Similarity matching.
Pipeline:       Ingest user state (>= 3 inputs) -> build profile ->
                score every item by cosine similarity -> rank -> display.
Run:            python project3_recommendation_logic.py
                python project3_recommendation_logic.py --interactive
Dependencies:   scikit-learn, numpy
============================================================================
"""

import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# A tiny "movie" catalogue. Each item is described by tag-style attributes.
# In a real system this catalogue would come from a database.
# ---------------------------------------------------------------------------
CATALOGUE = [
    {"title": "Interstellar",        "tags": "space sci-fi drama emotional time physics adventure"},
    {"title": "The Martian",         "tags": "space sci-fi survival science humor adventure"},
    {"title": "Inception",           "tags": "sci-fi thriller dreams heist mind-bending action"},
    {"title": "The Notebook",        "tags": "romance drama emotional love classic"},
    {"title": "Mad Max: Fury Road",  "tags": "action adventure desert chase post-apocalyptic intense"},
    {"title": "The Hangover",        "tags": "comedy humor friends party adventure"},
    {"title": "Gravity",             "tags": "space survival thriller science emotional intense"},
    {"title": "La La Land",          "tags": "romance musical drama emotional love dream"},
    {"title": "John Wick",           "tags": "action thriller revenge intense stylish"},
    {"title": "Arrival",             "tags": "sci-fi drama aliens language emotional thoughtful"},
]


def line(char="-", n=70):
    print(char * n)


def build_model(catalogue):
    """STEP 1 (offline): vectorise every item's attributes with TF-IDF."""
    corpus = [item["tags"] for item in catalogue]
    # TF-IDF down-weights tags that appear in almost every item (the
    # "dampening effect") and up-weights distinctive ones.
    vectorizer = TfidfVectorizer()
    item_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, item_matrix


def ingest_user_preferences(preferences):
    """STEP 2 (ingestion): require a minimum of 3 user inputs."""
    if len(preferences) < 3:
        raise ValueError(
            "Project 3 standard: a minimum of THREE preferences is required "
            "for sufficient data density."
        )
    # Combine the user's choices into a single preference 'document'.
    return " ".join(preferences)


def recommend(preferences, catalogue, vectorizer, item_matrix, top_n=5):
    """STEP 3 (scoring): cosine similarity of user profile vs every item."""
    profile_text = ingest_user_preferences(preferences)
    user_vector = vectorizer.transform([profile_text])

    # One vectorised pass scores the user against the whole catalogue.
    scores = cosine_similarity(user_vector, item_matrix)[0]

    ranked = sorted(
        zip(catalogue, scores), key=lambda pair: pair[1], reverse=True
    )
    # Drop zero-similarity items — never recommend something irrelevant.
    ranked = [(item, s) for item, s in ranked if s > 0]
    return ranked[:top_n]


def display(preferences, results):
    """STEP 4: display recommended items with their similarity scores."""
    line("=")
    print(" YOUR PREFERENCES")
    line("=")
    for i, p in enumerate(preferences, 1):
        print(f"  {i}. {p}")
    print()

    line("=")
    print(" RECOMMENDED FOR YOU  (ranked by cosine similarity)")
    line("=")
    if not results:
        print("  No relevant matches found. Try broader interests.")
        return
    for rank, (item, score) in enumerate(results, 1):
        bar = "#" * int(round(score * 30))
        print(f"  {rank}. {item['title']:<22} {score:0.3f}  {bar}")
        print(f"     tags: {item['tags']}")
    print()


def run_demo():
    vectorizer, item_matrix = build_model(CATALOGUE)
    # >= 3 inputs as required by the project standard.
    preferences = ["space", "emotional", "sci-fi"]
    results = recommend(preferences, CATALOGUE, vectorizer, item_matrix)
    display(preferences, results)


def run_interactive():
    vectorizer, item_matrix = build_model(CATALOGUE)
    print("\nEnter at least 3 interests/tags (e.g. space, action, romance).")
    print("Available vibes: space sci-fi action comedy romance thriller "
          "drama emotional survival adventure musical\n")
    prefs = []
    while True:
        entry = input(f"  interest #{len(prefs) + 1} (blank to finish): ").strip()
        if entry == "":
            if len(prefs) < 3:
                print("  -> need at least 3. Keep going.")
                continue
            break
        prefs.append(entry.lower())
    results = recommend(prefs, CATALOGUE, vectorizer, item_matrix)
    display(prefs, results)


def main():
    print("\nDecodeLabs :: Project 3 :: AI Recommendation Logic\n")
    if "--interactive" in sys.argv:
        run_interactive()
    else:
        run_demo()
        print("Tip: run with --interactive to enter your own preferences.\n")
    line("=")
    print(" PROJECT 3 COMPLETE — preferences mapped to recommendations.")
    line("=")


if __name__ == "__main__":
    main()
