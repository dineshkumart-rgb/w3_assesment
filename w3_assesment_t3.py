import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# 1. Create a labelled dataset of 360 short texts (120 per class)
positive_templates = [
    "the app runs smoothly and fast",
    "great customer support team resolved my issue quickly",
    "love the clean design and easy navigation",
    "very reliable service with zero downtime today",
    "super helpful response and clear instructions",
    "smooth checkout experience and instant confirmation",
    "awesome update that fixed all the bugs",
    "happy with the performance and speed improvements",
    "easy to set up and works right out of the box",
    "friendly staff and quick delivery experience",
]

negative_templates = [
    "the app crashes every time I open settings",
    "terrible support took days to reply to my ticket",
    "payment failed twice and the page froze",
    "very slow loading times and frequent errors",
    "confusing layout that makes simple tasks hard",
    "disappointed with the poor quality and lag",
    "login keeps failing even with the right password",
    "notifications are broken and never arrive on time",
    "worst experience after the latest software update",
    "billing charge is wrong and no one answers",
]

neutral_templates = [
    "the package arrived at noon on monday",
    "updated the profile details in the account tab",
    "received the monthly statement via email",
    "scheduled the meeting for tomorrow morning",
    "exported the report as a csv file",
    "changed the password and logged out",
    "checked the order status on the portal",
    "installed version two point four on my laptop",
    "submitted the form with standard details",
    "viewed the schedule for next week",
]

rows = []
for i in range(120):
    rows.append({"text": f"{positive_templates[i % len(positive_templates)]} #{i+1}", "label": "positive"})
    rows.append({"text": f"{negative_templates[i % len(negative_templates)]} #{i+1}", "label": "negative"})
    rows.append({"text": f"{neutral_templates[i % len(neutral_templates)]} #{i+1}", "label": "neutral"})

df = pd.DataFrame(rows)
print(f"Total rows: {len(df)} | Class counts:\n{df['label'].value_counts().to_dict()}\n")

# 2. Clean text (lowercase, punctuation removal, tokenisation)
def clean_and_tokenize(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [tok for tok in text.split() if len(tok) > 1 or tok.isalpha()]
    return tokens

df["tokens"] = df["text"].apply(clean_and_tokenize)
df["clean_text"] = df["tokens"].apply(lambda toks: " ".join(toks))

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 3. TF-IDF + LogisticRegression pipeline
tfidf_clf = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
tfidf_clf.fit(X_train, y_train)
y_pred_tfidf = tfidf_clf.predict(X_test)

acc_tfidf = accuracy_score(y_test, y_pred_tfidf)
macro_f1_tfidf = classification_report(y_test, y_pred_tfidf, output_dict=True)["macro avg"]["f1-score"]

print("=== TF-IDF + Logistic Regression ===")
print(f"Accuracy: {acc_tfidf:.4f} | Macro F1: {macro_f1_tfidf:.4f}")
print("Confusion Matrix (rows=true, cols=pred):")
print(confusion_matrix(y_test, y_pred_tfidf, labels=["negative", "neutral", "positive"]))
print(classification_report(y_test, y_pred_tfidf, digits=4))

# 4. Top 10 important words per class
vec = tfidf_clf.named_steps["tfidf"]
clf = tfidf_clf.named_steps["clf"]
feature_names = np.array(vec.get_feature_names_out())

print("=== Top 10 Important Words Per Class ===")
for idx, cls_name in enumerate(clf.classes_):
    top_indices = np.argsort(clf.coef_[idx])[::-1][:10]
    top_words = list(feature_names[top_indices])
    print(f"{cls_name}: {top_words}")
print()

# 5. Co-occurrence / Skip-gram style word embeddings (NumPy)
rng = np.random.default_rng(42)
extra_sentences = [
    ["king", "man", "royal", "throne", "ruler", "prince"],
    ["queen", "woman", "royal", "throne", "ruler", "princess"],
    ["king", "queen", "husband", "wife", "monarch"],
    ["man", "woman", "boy", "girl", "person"],
    ["fast", "quick", "rapid", "speed", "smooth"],
    ["slow", "lag", "delay", "freeze", "late"],
]
corpus = list(df["tokens"]) + extra_sentences * 25

vocab = sorted({tok for sent in corpus for tok in sent})
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for i, w in enumerate(vocab)}
V = len(vocab)

# Build co-occurrence matrix with window=3
cooc = np.zeros((V, V), dtype=np.float32)
window = 3
for sent in corpus:
    ids = [word2idx[w] for w in sent if w in word2idx]
    for pos, center_id in enumerate(ids):
        start = max(0, pos - window)
        end = min(len(ids), pos + window + 1)
        for ctx_pos in range(start, end):
            if ctx_pos != pos:
                ctx_id = ids[ctx_pos]
                cooc[center_id, ctx_id] += 1.0

# SVD to get dense word vectors (dim=50)
dim = min(50, V - 1)
U, S, _ = np.linalg.svd(cooc, full_matrices=False)
emb_matrix = U[:, :dim] * np.sqrt(S[:dim])
norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-8
norm_emb = emb_matrix / norms

def nearest_words(target_vec, topn=5, exclude=set()):
    sims = norm_emb @ target_vec
    order = np.argsort(sims)[::-1]
    results = []
    for idx in order:
        w = idx2word[idx]
        if w not in exclude:
            results.append((w, float(sims[idx])))
        if len(results) == topn:
            break
    return results

print("=== Word Embeddings (NumPy SVD Co-occurrence) ===")
for word in ["fast", "slow"]:
    if word in word2idx:
        nbrs = nearest_words(norm_emb[word2idx[word]], topn=5, exclude={word})
        print(f"5 nearest words to '{word}': {[w for w, _ in nbrs]}")

if all(w in word2idx for w in ["king", "man", "woman"]):
    analogy_vec = emb_matrix[word2idx["king"]] - emb_matrix[word2idx["man"]] + emb_matrix[word2idx["woman"]]
    analogy_vec = analogy_vec / (np.linalg.norm(analogy_vec) + 1e-8)
    analogy_top = nearest_words(analogy_vec, topn=3, exclude={"king", "man", "woman"})
    print(f"Analogy (king - man + woman): {analogy_top[0][0]} -> {analogy_top}\n")

# 6. Sentence vectors by averaging word vectors vs TF-IDF
def sentence_vector(tokens):
    vecs = [emb_matrix[word2idx[t]] for t in tokens if t in word2idx]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)

train_idx = X_train.index
test_idx = X_test.index

X_train_emb = np.vstack([sentence_vector(df.loc[i, "tokens"]) for i in train_idx])
X_test_emb = np.vstack([sentence_vector(df.loc[i, "tokens"]) for i in test_idx])

emb_clf = LogisticRegression(max_iter=1000, random_state=42)
emb_clf.fit(X_train_emb, y_train)
y_pred_emb = emb_clf.predict(X_test_emb)

acc_emb = accuracy_score(y_test, y_pred_emb)
macro_f1_emb = classification_report(y_test, y_pred_emb, output_dict=True)["macro avg"]["f1-score"]

print("=== Embedding Average vs TF-IDF Comparison ===")
print(f"TF-IDF + LogReg     -> Accuracy: {acc_tfidf:.4f} | Macro F1: {macro_f1_tfidf:.4f}")
print(f"Avg Word Embeddings -> Accuracy: {acc_emb:.4f} | Macro F1: {macro_f1_emb:.4f}")