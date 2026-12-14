import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

tickets = [
    "I was charged twice for my subscription",
    "The app crashes when I open settings",
    "Please reset my password, cannot log in",
    "Refund not received for cancelled order",
    "Error 500 when uploading a file",
    "How do I change my registered email",
]


def preprocess_and_tokenize(text: str) -> list[str]:
  cleaned = re.sub(r"[^a-z0-9\s]", "", text.lower())
  return cleaned.split()


print("=== 1. Preprocessing & Tokenisation (6 Tickets) ===")
tokenized_tickets = []
cleaned_texts = []
for i, t in enumerate(tickets, 1):
  tokens = preprocess_and_tokenize(t)
  tokenized_tickets.append(tokens)
  cleaned_texts.append(" ".join(tokens))
  print(f"Ticket {i}: {tokens}")

print("\n=== 2. TF-IDF Features & Top 5 Words of Ticket 1 ===")
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(cleaned_texts)
feature_names = np.array(vectorizer.get_feature_names_out())

print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
t1_scores = tfidf_matrix[0].toarray().ravel()
top5_idx = np.argsort(t1_scores)[::-1][:5]
top5_words = [(feature_names[idx], round(float(t1_scores[idx]), 4)) for idx in top5_idx]
print(f"Top 5 highest-scoring words in Ticket 1: {top5_words}")

print("\n=== 3. Cosine Similarity for 'cannot log in to my account' ===")
query = "cannot log in to my account"
query_cleaned = " ".join(preprocess_and_tokenize(query))
query_vec = vectorizer.transform([query_cleaned])
similarities = cosine_similarity(query_vec, tfidf_matrix).ravel()

for i, score in enumerate(similarities, 1):
  print(f"Ticket {i} similarity: {score:.4f} | '{tickets[i-1]}'")

best_idx = int(np.argmax(similarities))
print(
    f"\nMost similar ticket -> Ticket {best_idx + 1} (score:"
    f" {similarities[best_idx]:.4f}): '{tickets[best_idx]}'"
)

print("\n=== 4. Logistic Regression on 30 Labelled Tickets ===")
# 30 synthetic support tickets across 3 categories:
# 0: Billing/Refund, 1: Technical/Bug, 2: Account/Access
labeled_data = [
    ("I was charged twice for my subscription", 0),
    ("Refund not received for cancelled order", 0),
    ("Double billing on my credit card this month", 0),
    ("Invoice shows wrong amount for annual plan", 0),
    ("Requesting cashback for failed payment", 0),
    ("Subscription renewed after I cancelled it", 0),
    ("Card payment declined but money deducted", 0),
    ("Need tax receipt for my recent payment", 0),
    ("Overcharged on my monthly plan bill", 0),
    ("Refund pending for more than ten days", 0),
    ("The app crashes when I open settings", 1),
    ("Error 500 when uploading a file", 1),
    ("Page freezes whenever I export report", 1),
    ("Push notifications are not arriving on mobile", 1),
    ("Search filter returns blank screen", 1),
    ("App closes unexpectedly during checkout", 1),
    ("Slow loading times on dashboard charts", 1),
    ("Attachment upload fails with timeout error", 1),
    ("Dark mode toggle does not save preference", 1),
    ("Sync button gets stuck at fifty percent", 1),
    ("Please reset my password, cannot log in", 2),
    ("How do I change my registered email", 2),
    ("Forgot username and cannot access account", 2),
    ("Two factor authentication code not working", 2),
    ("Account locked after multiple login attempts", 2),
    ("Unable to update phone number in profile", 2),
    ("Login link expired when verifying email", 2),
    ("Need help unlocking my deactivated account", 2),
    ("Cannot sign in with Google SSO", 2),
    ("How to change security question on account", 2),
]

texts_30 = [" ".join(preprocess_and_tokenize(x[0])) for x in labeled_data]
labels_30 = np.array([x[1] for x in labeled_data])

X_train, X_test, y_train, y_test = train_test_split(
    texts_30, labels_30, test_size=0.25, random_state=42, stratify=labels_30
)

clf_vec = TfidfVectorizer()
X_train_vec = clf_vec.fit_transform(X_train)
X_test_vec = clf_vec.transform(X_test)

clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train_vec, y_train)
y_pred = clf.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"Logistic Regression accuracy on 30-ticket split: {acc:.4f}")

print("\n=== 5. What TF-IDF Measures (3 Lines) ===")
print(
    "1. Term Frequency (TF) measures how often a word appears in a specific"
    " document, giving higher weight to terms repeated within that text.\n"
    "2. Inverse Document Frequency (IDF) penalizes common words that appear"
    " across many documents so rare, distinctive words stand out.\n"
    "3. Multiplying TF by IDF highlights words that are important to a"
    " particular ticket while reducing the noise of generic words."
)