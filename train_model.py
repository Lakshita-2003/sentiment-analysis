import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------- LOAD DATA ----------------
data = pd.read_csv("data/reviews.csv")

# Assuming columns: review, sentiment
# sentiment: positive = 1, negative = 0
data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})

X = data['review']
y = data['sentiment']

# ---------------- SPLIT DATA ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- TF-IDF ----------------
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------- MODEL ----------------
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# ---------------- SAVE MODEL ----------------
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

# ---------------- EVALUATION ----------------
y_pred = model.predict(X_test_tfidf)
cm = confusion_matrix(y_test, y_pred)

os.makedirs("output", exist_ok=True)

# Confusion Matrix Plot
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("output/confusion_matrix.png")
plt.close()

# Sentiment Distribution Plot
data['sentiment'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.savefig("output/sentiment_distribution.png")
plt.close()

print("✅ Model, vectorizer, and graphs saved successfully!")
