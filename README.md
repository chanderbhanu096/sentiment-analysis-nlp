# 🧠 Sentiment Analysis using Deep Learning (PyTorch)

A complete sentiment classification pipeline on customer reviews using **Machine Learning** and **Deep Learning (PyTorch)** models.  
We compare TF-IDF baselines with LSTM and CNN architectures for performance and interpretability.

---

## 📁 Project Structure

| Folder | Description |
|---------|-------------|
| `data/` | Raw and preprocessed datasets |
| `notebooks/` | All Jupyter notebooks for each stage |
| `models/` | Saved PyTorch model files |
| `results/` | Evaluation metrics, plots, and logs |
| `images/` | Visualizations and figures for reports |

| Notebook | Description |
|-----------|-------------|
| `1_EDA_Preprocessing.ipynb` | Data cleaning, tokenization, vocabulary building |
| `2_Baseline.ipynb` | TF-IDF + Logistic Regression / SVM baseline |
| `3_LSTM.ipynb` | Bidirectional LSTM model in PyTorch |
| `4_CNN.ipynb` | CNN model in PyTorch |

---

## 📊 Model Performance

| Model | Accuracy | F1 Score | Improvement |
|--------|-----------|----------|--------------|
| **Baseline (TF-IDF)** | 0.8436 | 0.8440 | — |
| **LSTM (PyTorch)** | 0.8778 | 0.8759 | 🔼 +3.9% F1 |
| **CNN (PyTorch)** | 0.8670 | 0.8670 | 🔼 +2.3% F1 |

---

## 🧠 Detailed Results

🔹 Baseline (TF-IDF)
Accuracy: 0.8436
F1 Score: 0.8440
Slightly more errors on negative reviews.

🔹 LSTM (PyTorch)
Accuracy: 0.8778
F1 Score: 0.8759
Balanced performance across classes.

🔹 CNN (PyTorch)
Accuracy: 0.8670
F1 Score: 0.8670
Precision and recall equal for both classes.

---
🧰 Tech Stack

Python

PyTorch

Scikit-learn

Pandas

NumPy

Matplotlib / Seaborn

NLP preprocessing tools

---

🏆 Highlights

LSTM captured long-term text dependencies → +3.9% F1 improvement

CNN extracted local n-gram patterns effectively

Baseline provided a strong ML benchmark at 84% accuracy

All models reproducible via Jupyter notebooks
