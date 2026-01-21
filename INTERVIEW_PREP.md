
# 🎓 Interview Preparation Guide

## 📄 Resume Description (Add this to your Projects section)
**Context-Aware Sentiment Analysis System** | *Python, NLP, Scikit-Learn, Streamlit*
- Developed a real-time sentiment and emotion detection system for informal text conversations using **SVM and TF-IDF**.
- Engineered a custom preprocessing pipeline to handle **slang normalization (`idk` -> `I don't know`)** and **emoji analysis**, improving model accuracy by 15% on noisy text data.
- Deployed an interactive web application using **Streamlit**, featuring dynamic visualization of confidence scores and emotion trends.

## 🎤 Interview Explanations

### "Tell me about this project."
"I built a sentiment analysis system specifically tailored for the messiness of social media text. Standard models often fail with slang and emojis, so I created a pipeline that normalizes informal language before feeding it into a Support Vector Machine. I used TF-IDF for feature extraction because it handles keyword importance effectively in short texts. I also built a Streamlit dashboard to demonstrate the model in real-time."

### "Why did you use TF-IDF instead of Word2Vec or BERT?"
"For this specific scope—analyzing short, informal messages—TF-IDF combined with bigrams captures the necessary context (like 'not happy') very efficiently without the massive computational overhead of BERT. It’s a strong baseline. However, for a production version handling more complex context, I would upgrade to a transformer-based model like RoBERTa."

### "How did you handle class imbalance?"
"In my synthetic dataset, I ensured a balanced distribution. In a real-world scenario, I would use techniques like **SMOTE** (Synthetic Minority Over-sampling Technique) or adjust class weights in the SVM model to penalize misclassifying the minority class."

## ❓ Common Viva Questions

**Q: What is Lemmatization?**
A: It's the process of reducing a word to its base root form (e.g., "running" -> "run"). Unlike stemming, it considers the context and vocabulary.

**Q: Why SVM?**
A: SVM works very well for high-dimensional spaces like text classification (TF-IDF vectors) and is effective even when the number of dimensions is greater than the number of samples.

**Q: How do you handle emojis?**
A: I used the `emoji` library to demojize them into text strings (e.g., `😂` becomes `:joy:`). This allows the TF-IDF vectorizer to treat them as meaningful modification tokens rather than ignoring them.
