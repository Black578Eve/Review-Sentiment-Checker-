# 💬 Review Sentiment Checker

A machine learning web app that reads a customer review and predicts if it is **Positive, Negative, or Neutral**, with a confidence percentage.

## 📌 Problem
Businesses receive many customer reviews every day. Reading all of them manually is slow. This project uses Natural Language Processing (NLP) to automatically understand the feeling behind a review.

## 📊 Dataset
15 sample reviews created for learning:
- 5 Positive reviews
- 5 Negative reviews
- 5 Neutral reviews

## 🤖 Model
- **Text Processing:** TF-IDF Vectorizer (turns words into numbers)
- **Algorithm:** Logistic Regression
- **Classes:** Positive, Negative, Neutral

## ✨ Features
- Paste any review and get an instant prediction
- Confidence percentage for the result
- Score breakdown for all three classes with progress bars
- Cherry pink Streamlit theme

## 🛠️ Tech Stack
Python, Streamlit, Scikit-learn