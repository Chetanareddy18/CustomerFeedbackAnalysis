import pandas as pd
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson.natural_language_understanding_v1 import Features, SentimentOptions, EmotionOptions
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("IBM_NLU_API_KEY")
url = os.getenv("IBM_NLU_URL")

authenticator = IAMAuthenticator(api_key)
nlu = NaturalLanguageUnderstandingV1(
    version='2022-04-07',
    authenticator=authenticator
)
nlu.set_service_url(url)

# --- Read the CSV ---
df = pd.read_csv("sentiment-analysis.csv")

print("Columns in CSV:", df.columns)

# Choose correct column name based on printed output
text_column = "Feedback"

sentiments = []
emotions = []

print("Analyzing reviews... please wait!\n")

for i, text in enumerate(df[text_column].head(50)):  # analyze first 50 to save API calls
    response = nlu.analyze(
        text=text,
        features=Features(
            sentiment=SentimentOptions(),
            emotion=EmotionOptions()
        )
    ).get_result()

    sentiments.append(response["sentiment"]["document"]["label"])
    emotions.append(response["emotion"]["document"])

df["Sentiment"] = sentiments
df["Emotion"] = emotions

# --- Visualization ---
sentiment_counts = df["Sentiment"].value_counts()

plt.figure(figsize=(6, 4))
sentiment_counts.plot(kind="bar", color=["green", "red", "blue"])
plt.title("Customer Feedback Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.show()
