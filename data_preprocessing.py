"""
Data Preprocessing for Sentiment Analysis.
Handles: loading, cleaning, tokenization, padding, label encoding, train/test split.
"""

import re
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from config import (
    DATA_PATH, MAX_VOCAB_SIZE, MAX_SEQUENCE_LENGTH,
    NUM_CLASSES, VALIDATION_SPLIT, TEST_SPLIT, TOKENIZER_PATH
)


def load_data(filepath=DATA_PATH):
    """Load the Amazon Reviews CSV."""
    df = pd.read_csv(filepath, on_bad_lines="skip", engine="python")
    print(f"Loaded {len(df)} rows")
    return df


def extract_rating(rating_str):
    """Extract numeric rating from 'Rated X out of 5 stars' string."""
    if pd.isna(rating_str):
        return None
    match = re.search(r"Rated (\d) out of 5", str(rating_str))
    return int(match.group(1)) if match else None


def clean_text(text):
    """Clean a single review text."""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", "", text)          # URLs
    text = re.sub(r"<.*?>", "", text)                       # HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)                 # non-alpha
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)                        # multiple spaces
    return text


def preprocess(df):
    """Full preprocessing pipeline. Returns X_train, X_val, X_test, y_train, y_val, y_test, class_weights."""

    # --- Extract numeric rating ---
    df["rating"] = df["Rating"].apply(extract_rating)
    df = df.dropna(subset=["rating", "Review Text"]).copy()
    df["rating"] = df["rating"].astype(int)

    print(f"After dropping nulls: {len(df)} rows")
    print("\nRating distribution:")
    print(df["rating"].value_counts().sort_index())

    # --- Clean text ---
    print("\nCleaning text...")
    df["clean_text"] = df["Review Text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    # --- Tokenization ---
    print("Tokenizing...")
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["clean_text"])
    sequences = tokenizer.texts_to_sequences(df["clean_text"])

    # Save tokenizer for inference
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)

    vocab_size = min(len(tokenizer.word_index) + 1, MAX_VOCAB_SIZE)
    print(f"Vocabulary size: {vocab_size}")

    # --- Padding ---
    X = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")

    # --- Labels (0-indexed: rating 1 -> class 0, ..., rating 5 -> class 4) ---
    y = df["rating"].values - 1
    y_cat = to_categorical(y, num_classes=NUM_CLASSES)

    # --- Class weights (handle imbalance) ---
    weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y)
    class_weights = dict(enumerate(weights))
    print(f"\nClass weights: {class_weights}")

    # --- Train / Val / Test split ---
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y_cat, test_size=TEST_SPLIT, random_state=42, stratify=y
    )
    val_ratio = VALIDATION_SPLIT / (1 - TEST_SPLIT)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp.argmax(axis=1)
    )

    print(f"\nSplit sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test, class_weights, vocab_size


if __name__ == "__main__":
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test, cw, vs = preprocess(df)
    print("\nPreprocessing complete.")
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
