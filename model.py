import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv")

# Convert labels
data['label'] = data['label'].map({'ham':0,'spam':1})

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)   # remove special characters
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    return text

data['message'] = data['message'].apply(clean_text)

X = data['message']
y = data['label']

# Convert text to numbers
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X,y)

# Prediction function
def predict_spam(message):

    message_vec = vectorizer.transform([message])

    result = model.predict(message_vec)

    if result[0] == 1:
        return "Spam"
    else:
        return "Not Spam"