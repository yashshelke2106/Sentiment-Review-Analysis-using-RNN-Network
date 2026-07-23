"""
Manual Prediction - test the trained model on custom user-input sentences.
"""

import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from data_preprocessing import clean_text
from config import MAX_SEQUENCE_LENGTH, CLASS_NAMES, MODEL_DIR, TOKENIZER_PATH


def load_resources(model_name="DeepRNN"):
    """Load saved model and tokenizer."""
    import os
    model_path = os.path.join(MODEL_DIR, f"{model_name}.keras")
    model = load_model(model_path)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    return model, tokenizer


def predict_sentiment(text, model, tokenizer):
    """Predict sentiment for a single text input."""
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]
    pred_class = np.argmax(probs)

    print(f"\nInput:      {text}")
    print(f"Cleaned:    {cleaned}")
    print(f"Prediction: {CLASS_NAMES[pred_class]}")
    print(f"Confidence: {probs[pred_class]:.2%}")
    print("All probabilities:")
    for i, name in enumerate(CLASS_NAMES):
        bar = "#" * int(probs[i] * 40)
        print(f"  {name:<10} {probs[i]:.4f} {bar}")
    return pred_class, probs


def interactive_mode(model_name="DeepRNN"):
    """Run interactive prediction loop."""
    print("Loading model and tokenizer...")
    model, tokenizer = load_resources(model_name)
    print(f"Model '{model_name}' loaded. Type 'quit' to exit.\n")

    while True:
        text = input("\nEnter a review (or 'quit'): ").strip()
        if text.lower() == "quit":
            print("Exiting.")
            break
        if not text:
            print("Empty input, try again.")
            continue
        predict_sentiment(text, model, tokenizer)


if __name__ == "__main__":
    import sys
    model_name = sys.argv[1] if len(sys.argv) > 1 else "DeepRNN"
    interactive_mode(model_name)
