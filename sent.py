import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.title("💬 Review Sentiment Checker")
st.write("Paste a customer review. The AI will tell you if it is Positive, Negative, or Neutral.")

# Small training data
reviews = [
    "I love this product, it is amazing and fast",
    "Excellent service, I am very happy",
    "Great quality, I will buy again",
    "This is wonderful, best purchase ever",
    "Good product and nice delivery",
    "I hate this, it is terrible and slow",
    "Bad quality, waste of money",
    "Very disappointed, it stopped working",
    "Awful service, I will never buy again",
    "Poor product, I am angry",
    "It is okay, nothing special",
    "Average product, delivery was normal",
    "It works, not good not bad",
    "Fair price for what you get",
    "Okay experience overall",
]
labels = ["Positive"]*5 + ["Negative"]*5 + ["Neutral"]*5

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(reviews)
model = LogisticRegression(max_iter=1000)
model.fit(X, labels)

# User input
text = st.text_area("Write your review here:", "I love this product, delivery was fast")

if st.button("💌Check Sentiment"):
    if text.strip() == "":
        st.warning("Please write something first.")
    else:
        X_new = vectorizer.transform([text])
        prediction = model.predict(X_new)[0]
        proba = model.predict_proba(X_new)[0]
        confidence = max(proba) * 100

        if prediction == "Positive":
            st.success(f"😊 Positive - {confidence:.1f}% confident")
        elif prediction == "Negative":
            st.error(f"😡 Negative - {confidence:.1f}% confident")
        else:
            st.info(f"😐 Neutral - {confidence:.1f}% confident")

        st.write("**All scores:**")
        for label, score in zip(model.classes_, proba):
            st.write(f"{label}: {score*100:.1f}%")
            st.progress(float(score))