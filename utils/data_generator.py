
import pandas as pd
import random

def generate_data():
    # Sample templates for different sentiments and emotions
    
    # Happy / Positive
    happy_templates = [
        "omg this is amazing! {emoji}", 
        "so happy for you {emoji}", 
        "best day ever {emoji}",
        "love this so much {emoji}",
        "yesss finally! {emoji}",
        "cant wait to see you {emoji}",
        "this is pure gold {emoji}",
        "having a blast {emoji}",
        "congrats buddy! {emoji}",
        "absolutely loving the vibe {emoji}"
    ]
    
    # Sad / Negative
    sad_templates = [
        "i feel so down today {emoji}",
        "why does this keep happening {emoji}",
        "miss you so much {emoji}",
        "crying rn {emoji}",
        "this is heartbreaking {emoji}",
        "not feeling it today {emoji}",
        "everything is going wrong {emoji}",
        "so lonely {emoji}",
        "tired of this {emoji}",
        "wish things were different {emoji}"
    ]
    
    # Angry / Negative
    angry_templates = [
        "this is so annoying {emoji}",
        "i hate this! {emoji}",
        "are you kidding me? {emoji}",
        "stop it rn {emoji}",
        "worst experience ever {emoji}",
        "im so mad {emoji}",
        "cant believe you did that {emoji}",
        "shut up {emoji}",
        "leave me alone {emoji}",
        "furious right now {emoji}"
    ]
    
    # Neutral / Neutral
    neutral_templates = [
        "ok check this out",
        "i'll be there in 5",
        "what time is the meeting?",
        "send me the link",
        "brb getting coffee",
        "idk maybe later",
        "did you see that?",
        "coming soon",
        "just posted it",
        "talk to you later"
    ]
    
    # Emojis
    happy_emojis = ["😀", "😍", "🎉", "🔥", "❤️", "😊", "🙌", "✨"]
    sad_emojis = ["😢", "😭", "💔", "😞", "😔", "😿"]
    angry_emojis = ["😡", "🤬", "😠", "😤", "👎"]
    neutral_emojis = ["👍", "🤔", "👀", "🙂", "ok", ""] # Sometimes no emoji

    data = []

    # Generate samples
    for _ in range(300):
        # Happy
        text = random.choice(happy_templates).format(emoji=random.choice(happy_emojis))
        data.append({"text": text, "sentiment": "Positive", "emotion": "Happy"})
        
        # Sad
        text = random.choice(sad_templates).format(emoji=random.choice(sad_emojis))
        data.append({"text": text, "sentiment": "Negative", "emotion": "Sad"})
        
        # Angry
        text = random.choice(angry_templates).format(emoji=random.choice(angry_emojis))
        data.append({"text": text, "sentiment": "Negative", "emotion": "Angry"})
        
        # Neutral
        text = random.choice(neutral_templates) # Neutral often has no emoji or simple ones
        if "{emoji}" in text: # In case we add templates with emoji slots later
             text = text.format(emoji=random.choice(neutral_emojis))
        data.append({"text": text, "sentiment": "Neutral", "emotion": "Calm"})
        
    df = pd.DataFrame(data)
    # Shuffle
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Save
    df.to_csv("data/chat_dataset.csv", index=False)
    print("Dataset generated at data/chat_dataset.csv")
    print(df.head())

if __name__ == "__main__":
    generate_data()
