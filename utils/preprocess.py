
import re
import string
import spacy
import nltk
from nltk.corpus import stopwords

# Ensure resources are downloaded
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import os
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# Slang dictionary
slang_dict = {
    "idk": "i don't know",
    "brb": "be right back",
    "omg": "oh my god",
    "rn": "right now",
    "gr8": "great",
    "u": "you",
    "ur": "your",
    "im": "i am",
    "dont": "do not",
    "cant": "cannot",
    "wont": "will not",
    "lol": "laughing out loud",
    "thx": "thanks",
    "pls": "please"
}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Replace slang
    words = text.split()
    words = [slang_dict.get(word, word) for word in words]
    text = " ".join(words)
    
    # Handle Emojis (Simple approach: remove or keep? Let's keep them as they might be informative, 
    # but for TF-IDF we usually want words. 
    # Option: Convert to text if using a library, but simplest is to just let them be punctuation 
    # or keep them if the vectorizer supports unicode. 
    # For this 'resume-ready' project, let's keep them and rely on the vectorizer to handle them 
    # or treat them as characters. Actually, `emoji` library is good for demjizng.
    # We'll skip complex emoji decoding to keep deps simple unless requested, 
    # but the prompt asked for "Emoji to text conversion". Let's try to do a basic mapping or skip.)
    # Note: Implementing full emoji-to-text without `emoji` lib is hard. 
    # We will assume `emoji` lib is available as per requirements.txt plan?
    # I didn't put `emoji` in requirements.txt? I should check.
    # Ah I did put `emoji` in requirements.txt. Good.
    import emoji
    text = emoji.demojize(text, delimiters=(" ", " ")) 
    
    # Remove punctuation (careful with demojized text which has colons)
    # Actually demojize turns 😢 into :crying_face:
    # If we remove punctuation now, we get "crying_face". That creates good tokens!
    
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Spacy processing for lemmatization
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if token.text not in stop_words and not token.is_space]
    
    return " ".join(tokens)

if __name__ == "__main__":
    sample = "omg i cant believe it 😀 u are the best"
    print(f"Original: {sample}")
    print(f"Processed: {clean_text(sample)}")
