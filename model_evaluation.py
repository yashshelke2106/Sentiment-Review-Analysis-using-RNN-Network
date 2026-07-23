"""
Model Evaluation for Sentiment Analysis.
Generates: accuracy/loss curves, confusion matrix, classification report.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from config import CLASS_NAMES, PLOTS_DIR


def plot_training_history(history, model_name):
    """Plot accuracy and loss curves for training and validation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title(f"{model_name} - Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    # Loss
    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title(f"{model_name} - Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{model_name}_training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved training curves: {path}")


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Plot and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix: {path}")


def evaluate_model(model, X_test, y_test, model_name, history=None):
    """Run full evaluation: loss, accuracy, confusion matrix, classification report."""
    # Test loss and accuracy
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(f"Test Loss:     {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    # Predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    # Plots
    if history:
        plot_training_history(history, model_name)
    plot_confusion_matrix(y_true, y_pred, model_name)

    return {"model_name": model_name, "loss": loss, "accuracy": accuracy}


def compare_models(results):
    """Print a summary comparison table of all models."""
    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}")
    print(f"{'Model':<15} {'Test Loss':<12} {'Test Accuracy':<15}")
    print("-" * 42)
    for r in results:
        print(f"{r['model_name']:<15} {r['loss']:<12.4f} {r['accuracy']:<15.4f}")

    best = max(results, key=lambda x: x["accuracy"])
    print(f"\nBest model: {best['model_name']} (accuracy: {best['accuracy']:.4f})")
    return best["model_name"]
