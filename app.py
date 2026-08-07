import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

st.title("📧 Spam Email Detector")

user_input = st.text_area("Enter your email text:")

if st.button("Predict"):
    if user_input:
        data = vectorizer.transform([user_input])
        prediction = model.predict(data)[0]
        st.write("Prediction:", "🚫 Spam" if prediction == 1 else "✅ Ham")
    else:
        st.warning("Please enter some text.")
