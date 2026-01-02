# MACHINE LEARNING BASED SENTIMENT ANALYSIS (FINAL WITH OUTPUT GRAPHS)

import pandas as pd
import nltk
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Download stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords

# -------------------------
# 1. LOAD DATA
# -------------------------
data = pd.read_csv("dataset.csv")

# -------------------------
# 2. TEXT CLEANING
# -------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data['cleaned_review'] = data['review'].apply(clean_text)

# -------------------------
# 3. FEATURE EXTRACTION
# -------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['cleaned_review'])
y = data['sentiment']

# -------------------------
# 4. TRAIN-TEST SPLIT
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 5. MODEL TRAINING
# -------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------
# 6. MODEL EVALUATION
# -------------------------
y_pred = model.predict(X_test)

print("🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📄 Classification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------
# 7. CREATE OUTPUT FOLDER (if not exists)
# -------------------------
os.makedirs("output", exist_ok=True)

# -------------------------
# 8. CONFUSION MATRIX GRAPH (SAVE AS IMAGE)
# -------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("output/confusion_matrix.png")
plt.show()

# -------------------------
# 9. SENTIMENT DISTRIBUTION GRAPH (SAVE AS IMAGE)
# -------------------------
plt.figure()
sns.countplot(x=data['sentiment'])
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.savefig("output/sentiment_distribution.png")
plt.show()

# -------------------------
# 10. PREDICT NEW SENTENCE
# -------------------------
def predict_sentiment(text):
    text = clean_text(text)
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)
    return prediction[0]

user_input = input("Enter a review: ")
print("Predicted Sentiment:", predict_sentiment(user_input))
