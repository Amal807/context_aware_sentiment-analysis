
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import os
from utils.preprocess import clean_text

def train_models():
    # Load Data
    try:
        df = pd.read_csv("data/chat_dataset.csv")
    except FileNotFoundError:
        print("Dataset not found. Please run utils/data_generator.py first.")
        return

    print("Preprocessing data...")
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Feature Extraction
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
    X = tfidf.fit_transform(df['clean_text'])
    y_sentiment = df['sentiment']
    y_emotion = df['emotion']
    
    # Split
    X_train, X_test, y_train_s, y_test_s = train_test_split(X, y_sentiment, test_size=0.2, random_state=42)
    _, _, y_train_e, y_test_e = train_test_split(X, y_emotion, test_size=0.2, random_state=42)
    
    # --- SENTIMENT MODEL ---
    print("\nTraining Sentiment Models...")
    
    # Logistic Regression
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train_s)
    lr_pred = lr_model.predict(X_test)
    print(f"Logistic Regression Accuracy: {accuracy_score(y_test_s, lr_pred):.4f}")
    
    # SVM
    svm_model = SVC(probability=True)
    svm_model.fit(X_train, y_train_s)
    svm_pred = svm_model.predict(X_test)
    print(f"SVM Accuracy: {accuracy_score(y_test_s, svm_pred):.4f}")
    
    # Select Best (Let's stick with SVM for this demo if close, or LR. LR is usually great for text)
    best_model_sentiment = svm_model if accuracy_score(y_test_s, svm_pred) > accuracy_score(y_test_s, lr_pred) else lr_model
    print("Best Sentiment Model selected.")
    
    # --- EMOTION MODEL ---
    print("\nTraining Emotion Model (SVM)...")
    emotion_model = SVC(probability=True)
    emotion_model.fit(X_train, y_train_e)
    emotion_pred = emotion_model.predict(X_test)
    print(f"Emotion Model Accuracy: {accuracy_score(y_test_e, emotion_pred):.4f}")
    print(classification_report(y_test_e, emotion_pred))
    
    # Save artifacts
    if not os.path.exists('models'):
        os.makedirs('models')
        
    pickle.dump(best_model_sentiment, open("models/sentiment_model.pkl", "wb"))
    pickle.dump(emotion_model, open("models/emotion_model.pkl", "wb"))
    pickle.dump(tfidf, open("models/vectorizer.pkl", "wb"))
    
    print("Models and Vectorizer saved in models/ directory.")

if __name__ == "__main__":
    train_models()
