import json
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from transformers import pipeline

# 🔹 File paths (edit these to your needs)
JSON_INPUT_PATH = "Entirefilev3.json"        # your input JSON file
WORDCLOUD_OUTPUT_PATH = "sentiment_cloud.jpeg"  # output JPEG file

# Load Hugging Face RoBERTa sentiment analysis pipeline
sentiment_analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")

# Load JSON
with open(JSON_INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Collect texts
all_texts = [entry.get("text", "") for entry in data]

# Dictionary to hold sentiment-weighted words
word_sentiments = {}

def sentiment_to_score(sentiment_label, score):
    """Convert RoBERTa labels to sentiment scores: -1 (negative), 0 (neutral), +1 (positive)."""
    if sentiment_label == "LABEL_0":  # Negative
        return -score
    elif sentiment_label == "LABEL_2":  # Positive
        return score
    else:  # Neutral (LABEL_1)
        return 0

# Process each text entry
for text in all_texts:
    if not text.strip():
        continue
    
    # Run sentiment analysis (truncate long text to 512 tokens for RoBERTa)
    result = sentiment_analyzer(text[:512])[0]
    sentiment_score = sentiment_to_score(result["label"], result["score"])
    
    # Split into words
    for word in text.split():
        word = word.lower()
        if len(word) < 3:  # skip very short words
            continue
        word_sentiments[word] = word_sentiments.get(word, 0) + sentiment_score

# Generate sentiment-aware wordcloud
wordcloud = WordCloud(
    width=1600,
    height=800,
    background_color="white",
    colormap="RdYlGn",  # red=negative, yellow=neutral, green=positive
    max_words=200
).generate_from_frequencies(word_sentiments)

# Show word cloud
plt.figure(figsize=(16, 8))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.tight_layout()
plt.show()

# Save as JPEG
wordcloud.to_file(WORDCLOUD_OUTPUT_PATH)
print(f"✅ Sentiment-aware wordcloud saved as {WORDCLOUD_OUTPUT_PATH}")