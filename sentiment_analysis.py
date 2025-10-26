import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import pandas as pd
import os

nltk.download('vader_lexicon')
current_folder = os.path.dirname(__file__)
csv_path = os.path.join(current_folder, "text_data.csv")  
df = pd.read_csv(csv_path)
sia = SentimentIntensityAnalyzer()
def analyze_sentiment(text):
    score = sia.polarity_scores(text)
    
    if score['compound'] > 0.05:
        return 'Positive'
    elif score['compound'] < -0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['sentiment'] = df['text'].apply(analyze_sentiment)
print("🔹 Sentiment Analysis Results:")
print(df)
df.to_csv(os.path.join(current_folder, "text_sentiment_results.csv"), index=False)
print("✅ Results saved to text_sentiment_results.csv")
