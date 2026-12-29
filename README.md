# Sentiment Analysis Using RNN / Deep RNN

> **Known problems**
>
> - **The test scores are too high.** Rare classes were oversampled before the data was split: 885 three-star reviews became 5,000. Copies of the same review therefore end up in both the training and the test data. The split has to come first, and only the training part should be oversampled.
> - **It can't be run as it stands.** `download_data.py`, `app.py`, `eda_visualization.py` and `requirements.txt` are described below but aren't in the repository.

A deep learning project that classifies Amazon product reviews into 5 sentiment categories (1–5 stars) using Recurrent Neural Networks. Three architectures are trained and compared: Simple RNN, LSTM, and Bidirectional LSTM (Deep RNN).

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit&logoColor=white)

---

## Problem Statement

Online product reviews carry implicit sentiment through star ratings (1–5). Manually analyzing thousands of reviews is impractical. This project automates sentiment classification using deep learning on sequential text data, comparing three RNN-based architectures to determine which best captures the patterns in review text.

## Dataset

- **Source:** Amazon Product Reviews
- **Size:** ~21,000 original reviews, balanced to ~25,000 (5,000 per class)
- **Classes:** 5 (1 Star → 5 Stars)
- **Challenge:** Heavy class imbalance — 62% of original reviews are 1-star

| Rating | Original Count | Original % | Balanced Count | Balanced % |
|--------|---------------|------------|----------------|------------|
| 1 Star | 13,123 | 62.3% | 5,000 | 20% |
| 2 Stars | 1,227 | 5.8% | 5,000 | 20% |
| 3 Stars | 885 | 4.2% | 5,000 | 20% |
| 4 Stars | 1,292 | 6.1% | 5,000 | 20% |
| 5 Stars | 4,528 | 21.5% | 5,000 | 20% |

## Model Architectures

### Simple RNN
```
Embedding(20K, 128) → SpatialDropout1D(0.3) → SimpleRNN(64) → Dropout(0.3) → Dense(32, ReLU) → Dropout(0.2) → Dense(5, Softmax)
```

### LSTM
```
Embedding(20K, 128) → SpatialDropout1D(0.3) → LSTM(128) → Dropout(0.3) → Dense(64, ReLU) → Dropout(0.2) → Dense(5, Softmax)
```

### Deep RNN (Bidirectional LSTM)
```
Embedding(20K, 128) → SpatialDropout1D(0.3) → BiLSTM(128, return_seq) → Dropout(0.3) → BiLSTM(64) → Dropout(0.3) → Dense(64, ReLU) → Dropout(0.2) → Dense(5, Softmax)
```

## Project Structure

```
├── config.py                  # Centralized hyperparameters and paths
├── data_preprocessing.py      # Data loading, cleaning, tokenization, splitting
├── model_building.py          # Three RNN model architectures
├── model_evaluation.py        # Evaluation metrics, plots, model comparison
├── main.py                    # Full training pipeline
├── predict.py                 # CLI-based prediction tool
├── app.py                     # Streamlit web application
├── eda_visualization.py       # EDA plot generation script
├── download_data.py           # Dataset balancing / download utility
├── requirements.txt           # Python dependencies
├── models/
│   ├── SimpleRNN.keras        # Trained Simple RNN model
│   ├── LSTM.keras             # Trained LSTM model
│   ├── DeepRNN.keras          # Trained Deep RNN model
│   └── tokenizer.pickle       # Fitted Keras tokenizer
├── plots/
│   ├── rating_distribution.png
│   ├── sentiment_distribution.png
│   ├── review_length_distribution.png
│   ├── top_words.png
│   ├── avg_review_length.png
│   ├── class_imbalance.png
│   ├── *_training_curves.png
│   └── *_confusion_matrix.png
├── Sentiment_Analysis_Project_Manual.pdf
└── Sentiment_Analysis_Presentation.pptx / .pdf
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/sentiment-analysis-rnn.git
cd sentiment-analysis-rnn

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- TensorFlow 2.15+
- pandas, numpy, scikit-learn
- matplotlib, seaborn
- streamlit (for web app)

## Usage

### 1. Balance the Dataset
```bash
python download_data.py
```
Creates a balanced dataset with equal samples per class.

### 2. Generate EDA Visualizations
```bash
python eda_visualization.py
```
Saves 6 analysis plots to the `plots/` directory.

### 3. Train All Models
```bash
python main.py
```
Trains Simple RNN, LSTM, and Deep RNN sequentially. Saves models to `models/` and training plots to `plots/`.

### 4. Run Predictions (CLI)
```bash
python predict.py DeepRNN
```
Interactive command-line tool for single review predictions.

### 5. Launch Web App
```bash
streamlit run app.py
```
Opens a browser-based UI with:
- **Predict tab** — single review analysis with probability charts
- **Batch Analysis tab** — upload CSV for bulk predictions
- **Data Explorer tab** — interactive EDA with filtering
- **Models tab** — architecture details and training results

## Text Preprocessing Pipeline

1. Remove URLs and HTML tags
2. Remove special characters and digits
3. Convert to lowercase
4. Tokenize using Keras Tokenizer (top 20,000 words)
5. Pad/truncate sequences to 200 tokens
6. One-hot encode labels (5 classes)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Vocabulary Size | 20,000 |
| Embedding Dimension | 128 |
| Max Sequence Length | 200 |
| Batch Size | 64 |
| Epochs | 15 (with early stopping) |
| Optimizer | Adam (lr=0.001) |
| Loss Function | Categorical Cross-Entropy |
| Early Stopping | Patience = 3 |
| LR Reduction | Factor = 0.5, Patience = 2 |
| Class Weights | Balanced (computed automatically) |
| Train/Val/Test Split | 72% / 18% / 10% (stratified) |

## EDA Visualizations

<p align="center">
  <img src="plots/rating_distribution.png" width="45%" />
  <img src="plots/class_imbalance.png" width="45%" />
</p>
<p align="center">
  <img src="plots/sentiment_distribution.png" width="45%" />
  <img src="plots/avg_review_length.png" width="45%" />
</p>
<p align="center">
  <img src="plots/review_length_distribution.png" width="45%" />
  <img src="plots/top_words.png" width="45%" />
</p>

## Key Findings

- **Class Imbalance:** 62% of original reviews are 1-star, addressed via oversampling to create a balanced dataset
- **Review Length:** Negative reviews (1-star) tend to be longer than positive reviews (5-star), suggesting dissatisfied customers provide more detailed feedback
- **Deep RNN (BiLSTM)** outperforms both Simple RNN and LSTM due to its ability to capture bidirectional context and long-range dependencies in text

## Future Improvements

- Use pre-trained word embeddings (GloVe / Word2Vec)
- Implement attention mechanism for better focus on key words
- Add BERT or transformer-based models for comparison
- Expand to aspect-based sentiment analysis
- Deploy on cloud (AWS / Heroku / Streamlit Cloud)

## Tech Stack

- **Language:** Python 3
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** pandas, NumPy, scikit-learn
- **Visualization:** matplotlib, seaborn
- **Web App:** Streamlit
- **NLP:** Keras Tokenizer

## Author

**Yash Shelke**

---

*College Project — Sentiment Analysis Using RNN / Deep RNN*
