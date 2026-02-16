import streamlit as st
import joblib
import re

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Clean input text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

# App UI
st.title("📰 Fake News Detector")
st.write("Enter a news article below to check whether it is Real or Fake")

news = st.text_area("Paste news text here")

if st.button("Check News"):
    if news.strip() == "":
        st.warning("Please enter some news text")
    else:
        cleaned = clean_text(news)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        if prediction[0] == 0:
            st.error("🚨 Fake News Detected")
        else:
            st.success("✅ Real News Detected")
