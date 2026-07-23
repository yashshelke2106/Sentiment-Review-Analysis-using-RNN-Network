"""
Shared configuration for Sentiment Analysis project.
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Amazon_Reviews.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.pickle")

# Preprocessing
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 200
EMBEDDING_DIM = 128

# Training
BATCH_SIZE = 64
EPOCHS = 10
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Labels (5-class: ratings 1-5)
NUM_CLASSES = 5
CLASS_NAMES = ["1 Star", "2 Stars", "3 Stars", "4 Stars", "5 Stars"]

# Create directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
