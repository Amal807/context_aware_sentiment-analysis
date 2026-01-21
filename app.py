
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from utils.preprocess import clean_text

# Load Models
@st.cache_resource
def load_models():
    try:
        sent_model = pickle.load(open("models/sentiment_model.pkl", "rb"))
        emo_model = pickle.load(open("models/emotion_model.pkl", "rb"))
        tfidf = pickle.load(open("models/vectorizer.pkl", "rb"))
        return sent_model, emo_model, tfidf
    except FileNotFoundError:
        st.error("Models not found. Please train the models first.")
        return None, None, None

sentiment_model, emotion_model, vectorizer = load_models()

# Page config
st.set_page_config(page_title="Context-Aware Sentiment Analysis", layout="wide")

# Custom CSS for "Chat" look
st.markdown("""
<style>
.chat-box {
    padding: 20px;
    border-radius: 10px;
    background-color: #f0f2f6;
    margin-bottom: 20px;
}
.user-msg {
    background-color: #dcf8c6;
    padding: 10px;
    border-radius: 10px;
    display: inline-block;
}
</style>
""", unsafe_allow_html=True)

st.title("📱 Context-Aware Sentiment Analysis")
st.markdown("Analyze informal text conversations for **Sentiment** and **Emotion**.")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat Analysis")
    user_input = st.text_area("Enter a message:", height=100, placeholder="e.g., omggg i used to love this! :D")
    
    if st.button("Analyze", type="primary"):
        if user_input and vectorizer:
            # Preprocess
            clean = clean_text(user_input)
            vec = vectorizer.transform([clean])
            
            # Predict
            sent_pred = sentiment_model.predict(vec)[0]
            sent_prob = sentiment_model.predict_proba(vec)[0]
            
            emo_pred = emotion_model.predict(vec)[0]
            emo_prob = emotion_model.predict_proba(vec)[0]
            
            # Display Results
            st.markdown("### Results")
            
            # Sentiment Card
            st.info(f"**Sentiment:** {sent_pred}")
            st.progress(max(sent_prob))
            
            # Emotion Card
            st.success(f"**Emotion:** {emo_pred}")
            
            # Visualization of Probabilities
            st.subheader("Confidence Scores")
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            
            # Sentiment Plot
            classes = sentiment_model.classes_
            sns.barplot(x=classes, y=sent_prob, ax=ax1, palette="viridis")
            ax1.set_title("Sentiment Probability")
            ax1.set_ylim(0, 1)
            
            # Emotion Plot
            classes_e = emotion_model.classes_
            sns.barplot(x=classes_e, y=emo_prob, ax=ax2, palette="magma")
            ax2.set_title("Emotion Probability")
            ax2.set_ylim(0, 1)
            
            st.pyplot(fig)
            
        else:
            st.warning("Please enter some text.")

with col2:
    st.subheader("About")
    st.markdown("""
    This system uses **Machine Learning (SVM/Logistic Regression)** and **TF-IDF** to understand text.
    
    **Features:**
    - Handles Slang (idk, brb)
    - Processes Emojis (😀 -> happy)
    - Detects Sentiment & Emotion
    """)
    
    st.markdown("---")
    st.markdown("**Model Info**")
    st.text("Type: SVM / LogReg")
    st.text("Features: TF-IDF (1-2 ngrams)")

st.markdown("---")
st.caption("Developed for Advanced NLP Project")
