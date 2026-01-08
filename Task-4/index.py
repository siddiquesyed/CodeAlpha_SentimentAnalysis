# Required Libraries

import pandas as pd
import nltk
from textblob import TextBlob # type: ignore
from nrclex import NRCLex # type: ignore
import string
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud # type: ignore

# Download NLTK Data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Preprocessing function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    if not isinstance(text, str):
        return ''
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

# Load Dataset
df = pd.read_csv('amazon_reviews.csv')

# Handle missing values
df = df.dropna(subset=['reviewText'])
df['cleaned_text'] = df['reviewText'].apply(preprocess)

# Sentiment Analysis using TextBlob
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return 'Positive'
    elif polarity < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

df['sentiment'] = df['cleaned_text'].apply(get_sentiment)

# Emotion Detection using NRCLex
def extract_emotion(text):
    emotion = NRCLex(text)
    return ', '.join([e for e, score in emotion.top_emotions])

df['emotions'] = df['cleaned_text'].apply(extract_emotion)

# Show sample
print(df[['reviewText', 'sentiment', 'emotions']].head())

# Plot Sentiment Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='sentiment', data=df, palette='Set2')
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Generate Word Cloud from Cleaned Text
all_text = ' '.join(df['cleaned_text'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of Amazon Reviews')
plt.tight_layout()
plt.show()
