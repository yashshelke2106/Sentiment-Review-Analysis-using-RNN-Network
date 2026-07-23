"""
Main Pipeline - Orchestrates preprocessing, training, evaluation, and sample predictions.
"""

import os
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from config import MODEL_DIR, EPOCHS, BATCH_SIZE, CLASS_NAMES
from data_preprocessing import load_data, preprocess
from model_building import get_all_models
from model_evaluation import evaluate_model, compare_models
from predict import load_resources, predict_sentiment


def train_model(model, model_name, X_train, y_train, X_val, y_val, class_weights):
    """Train a single model with early stopping and LR reduction."""
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # Save model
    save_path = os.path.join(MODEL_DIR, f"{model_name}.keras")
    model.save(save_path)
    print(f"Model saved: {save_path}")

    return history


def run_sample_predictions(model_name):
    """Run predictions on a few example sentences."""
    model, tokenizer = load_resources(model_name)

    samples = [
        "Absolutely love this product! Best purchase I've ever made. Fast delivery and great quality.",
        "Terrible experience. The product broke after one day and customer service was unhelpful.",
        "It's okay, nothing special. Does the job but nothing to write home about.",
        "Good value for money. Not perfect but I'm satisfied with my purchase.",
        "Complete waste of money. Arrived damaged and they refused to give me a refund.",
    ]

    print(f"\n{'='*60}")
    print(f"SAMPLE PREDICTIONS ({model_name})")
    print(f"{'='*60}")
    for text in samples:
        predict_sentiment(text, model, tokenizer)


def main():
    # --- Step 1: Preprocessing ---
    print("STEP 1: Data Preprocessing")
    print("=" * 60)
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test, class_weights, vocab_size = preprocess(df)

    # --- Step 2: Build & Train Models ---
    print("\n\nSTEP 2: Model Building & Training")
    print("=" * 60)
    models = get_all_models(vocab_size)
    results = []
    histories = {}

    for name, model in models.items():
        history = train_model(model, name, X_train, y_train, X_val, y_val, class_weights)
        histories[name] = history

    # --- Step 3: Evaluation ---
    print("\n\nSTEP 3: Model Evaluation")
    print("=" * 60)
    for name, model in models.items():
        result = evaluate_model(model, X_test, y_test, name, histories[name])
        results.append(result)

    best_model_name = compare_models(results)

    # --- Step 4: Sample Predictions ---
    print("\n\nSTEP 4: Sample Predictions")
    print("=" * 60)
    run_sample_predictions(best_model_name)

    print("\n\nPipeline complete. Check the 'plots/' folder for visualizations.")
    print(f"Best model: {best_model_name}")
    print("Run 'python predict.py' for interactive predictions.")


if __name__ == "__main__":
    main()
