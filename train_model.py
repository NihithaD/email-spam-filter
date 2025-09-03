import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# --- Load the Data from the new CSV file ---
df = pd.read_csv("spam.csv", encoding='latin-1')

# The new dataset columns are 'v1' and 'v2'
# 'v1' is the label (spam/ham) and 'v2' is the message
df = df[['v1', 'v2']]
df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)

# Separate the messages and labels
messages = df['message'].tolist()
labels = df['label'].tolist()

# Convert text labels to numbers (spam=1, ham=0)
numeric_labels = [1 if label == 'spam' else 0 for label in labels]

# --- Vectorize the Text ---
cv = CountVectorizer()
X = cv.fit_transform(messages)

# --- Train the Model ---
model = MultinomialNB()
model.fit(X, numeric_labels)

# --- Save the Model and Vectorizer ---
pickle.dump(model, open("spam_model.pkl", "wb"))
pickle.dump(cv, open("vectorizer.pkl", "wb"))

print("✅ Model and vectorizer saved successfully!")