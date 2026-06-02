# Project 3 — AI Recommendation Logic

A content-based recommender that uses **TF-IDF feature weighting + cosine
similarity** — exactly the math in the deck. It scores every catalogue item
against a user profile built from their stated interests, ranks the results, and
drops zero-similarity items so nothing irrelevant is ever recommended.

## Overview

- **Catalogue:** 10 movies, each described by tag-style attributes (in a real
  system this would come from a database).
- **Method:** TF-IDF vectorisation of item tags + cosine similarity against the
  user profile.
- **Rule enforced:** a minimum of **three** user preferences is required for
  sufficient data density (fewer raises a `ValueError`).

## Pipeline

1. **Build model (offline)** — vectorise every item's tags with `TfidfVectorizer`.
   TF-IDF down-weights tags that appear in almost every item (the "dampening
   effect") and up-weights distinctive ones.
2. **Ingest preferences** — require ≥ 3 inputs, then combine them into a single
   preference "document".
3. **Score** — one vectorised pass computes the cosine similarity of the user
   profile against the whole catalogue.
4. **Rank & filter** — sort by score descending and drop any item with zero
   similarity, then return the top N.
5. **Display** — print the ranked recommendations with their similarity scores
   and a `#` bar for each.

## Mapping to the deck

This is the deck's recommendation math made concrete: TF-IDF for weighting
distinctive features, cosine similarity for matching a user profile to items.

## Install

```bash
pip install scikit-learn numpy
```

## Run

Demo mode (uses the built-in preferences `space`, `emotional`, `sci-fi`):

```bash
python project3_recommendation_logic.py
```

Interactive mode (enter your own ≥ 3 tags):

```bash
python project3_recommendation_logic.py --interactive
```

Suggested vibes: `space sci-fi action comedy romance thriller drama emotional
survival adventure musical`.

## Sample output

```
 RECOMMENDED FOR YOU  (ranked by cosine similarity)
======================================================================
  1. Interstellar           0.612  ##################
  2. Gravity                0.498  ###############
  3. The Martian            0.421  #############
  4. Arrival                0.398  ############
     tags: sci-fi drama aliens language emotional thoughtful
```

(Exact scores depend on the preferences you enter.)

## Dependencies

- `scikit-learn`
- `numpy`
