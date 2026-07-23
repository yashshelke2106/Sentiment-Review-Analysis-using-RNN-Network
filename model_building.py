"""
Model Building for Sentiment Analysis.
Defines three architectures: Simple RNN, LSTM, and Deep RNN (stacked LSTM).
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, SimpleRNN, LSTM, GRU, Dense, Dropout,
    Bidirectional, SpatialDropout1D
)
from config import MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, NUM_CLASSES


def build_simple_rnn(vocab_size):
    """Baseline Simple RNN model."""
    model = Sequential([
        Embedding(vocab_size, EMBEDDING_DIM, input_length=MAX_SEQUENCE_LENGTH),
        SpatialDropout1D(0.3),
        SimpleRNN(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(NUM_CLASSES, activation="softmax")
    ])
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model


def build_lstm(vocab_size):
    """Single-layer LSTM model."""
    model = Sequential([
        Embedding(vocab_size, EMBEDDING_DIM, input_length=MAX_SEQUENCE_LENGTH),
        SpatialDropout1D(0.3),
        LSTM(128, return_sequences=False),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(NUM_CLASSES, activation="softmax")
    ])
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model


def build_deep_rnn(vocab_size):
    """Deep RNN with stacked Bidirectional LSTM layers."""
    model = Sequential([
        Embedding(vocab_size, EMBEDDING_DIM, input_length=MAX_SEQUENCE_LENGTH),
        SpatialDropout1D(0.3),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(NUM_CLASSES, activation="softmax")
    ])
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model


def get_all_models(vocab_size):
    """Return dict of model_name -> model."""
    return {
        "SimpleRNN": build_simple_rnn(vocab_size),
        "LSTM": build_lstm(vocab_size),
        "DeepRNN": build_deep_rnn(vocab_size),
    }


if __name__ == "__main__":
    # Quick test: print model summaries
    vocab = 20000
    for name, model in get_all_models(vocab).items():
        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print(f"{'='*60}")
        model.summary()
