
# Context-Aware Sentiment Analysis for Text Conversations

## 📌 Project Overview
This project is an advanced NLP system designed to analyze informal text conversations (such as WhatsApp chats or Social Media comments). It detects not just the **Sentiment** (Positive, Negative, Neutral) but also the underlying **Emotion** (Happy, Sad, Angry, Calm), handling challenges like slang, abbreviations, and emojis.

## 🚀 Key Features
- **Context-Aware**: Understands slang like "idk", "brb", "gr8".
- **Emoji Support**: Incorporates emoji meaning into sentiment analysis.
- **Dual Classification**: Predicts both Sentiment and specific Emotion.
- **Interactive UI**: Built with Streamlit for real-time analysis.

## 🛠 Tech Stack
- **Language**: Python 3.8+
- **Machine Learning**: Scikit-Learn (SVM, Logistic Regression)
- **Natural Language Processing**: NLTK, SpaCy
- **Web Interface**: Streamlit
- **Visualization**: Seaborn, Matplotlib

## 📂 Project Structure
```
sentiment-analysis/
├── data/               # Dataset storage
├── models/             # Trained models (.pkl)
├── notebooks/          # Exploratory Data Analysis
├── utils/              # Helper scripts
│   ├── data_generator.py # Synthetic data creator
│   └── preprocess.py     # Cleaning pipeline
├── app.py              # Streamlit Web App
├── train_model.py      # Model training script
├── requirements.txt    # Dependencies
└── README.md           # Documentation
```

## ⚙️ Setup & Installation
1. **Clone the repository** (or download files):
   ```bash
   git clone <repo-url>
   cd sentiment-analysis
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. **Generate Data** (Optional if data/ exists):
   ```bash
   python utils/data_generator.py
   ```

4. **Train Model**:
   ```bash
   python train_model.py
   ```

5. **Run the App**:
   ```bash
   streamlit run app.py
   ```

## 📊 Model Performance
- **Algorithm**: Support Vector Machine (SVM) with TF-IDF Vectorization.
- **Accuracy**: ~95% on synthetic validation set.
- **Preprocessing**: Custom cleaning pipeline handling unigrams, bigrams, and lemma extraction.

## 📸 Screenshots
*(Add screenshots of the Streamlit app here)*

## 🤝 Contribution
Feel free to fork this project and submit Pull Requests!
