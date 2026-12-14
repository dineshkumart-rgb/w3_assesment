import re
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
device_id = 0 if torch.cuda.is_available() else -1

# 1. DistilBERT Tokenizer output for 2 sentences
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

sample_2_sentences = [
    "The new update makes the app super fast and smooth.",
    "Payment failed twice and customer support did not reply.",
]
encoded = tokenizer(sample_2_sentences, padding=True, truncation=True)

print("=== 1. DistilBERT Tokenizer Output (2 Sentences) ===")
for idx, sent in enumerate(sample_2_sentences):
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][idx])
    print(f"\nSentence {idx + 1}: {sent}")
    print(f"Tokens        : {tokens}")
    print(f"Input IDs     : {encoded['input_ids'][idx]}")
    print(f"Attention Mask: {encoded['attention_mask'][idx]}")

# 2. Sentiment-analysis & NER pipelines on 3 sentences each
sentiment_pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=device_id)
ner_pipe = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple", device=device_id)

sent_3_texts = [
    "I really love how quickly the support team solved my issue.",
    "The app keeps crashing whenever I open the settings page.",
    "The package arrived on time with standard delivery.",
]
ner_3_texts = [
    "Dinesh visited Chennai and met Vijay at Yoho Technologies.",
    "Sundar Pichai leads Google in California.",
    "The order was shipped from Bengaluru to Tiruvallur.",
]

print("\n=== 2A. Sentiment Analysis Pipeline (3 Sentences) ===")
for text in sent_3_texts:
    res = sentiment_pipe(text)[0]
    print(f"Text: {text}\n  -> Label: {res['label']} | Score: {res['score']:.4f}")

print("\n=== 2B. NER Pipeline (3 Sentences) ===")
for text in ner_3_texts:
    ents = ner_pipe(text)
    formatted = [(e["word"], e["entity_group"], round(float(e["score"]), 3)) for e in ents]
    print(f"Text: {text}\n  -> Entities: {formatted}")

# 3. Dataset (300 labelled short texts: 0=negative, 1=neutral, 2=positive)
pos_list = [
    "the app runs smoothly and fast",
    "great support team resolved my issue quickly",
    "love the clean design and easy navigation",
    "very reliable service with zero downtime",
    "helpful response and clear instructions",
    "smooth checkout and instant confirmation",
    "awesome update that fixed bugs",
    "happy with the speed improvements",
    "easy setup and works right away",
    "friendly staff and quick delivery",
]
neg_list = [
    "the app crashes every time I open settings",
    "terrible support took days to reply",
    "payment failed twice and page froze",
    "very slow loading and frequent errors",
    "confusing layout makes tasks hard",
    "disappointed with poor quality and lag",
    "login keeps failing with right password",
    "notifications are broken and late",
    "worst experience after software update",
    "billing charge is wrong and unanswered",
]
neu_list = [
    "the package arrived at noon on monday",
    "updated profile details in account tab",
    "received monthly statement via email",
    "scheduled meeting for tomorrow morning",
    "exported report as a csv file",
    "changed password and logged out",
    "checked order status on portal",
    "installed version two point four",
    "submitted form with standard details",
    "viewed schedule for next week",
]

rows = []
for i in range(100):
    rows.append({"text": f"{neg_list[i % len(neg_list)]} item {i+1}", "label": 0})
    rows.append({"text": f"{neu_list[i % len(neu_list)]} item {i+1}", "label": 1})
    rows.append({"text": f"{pos_list[i % len(pos_list)]} item {i+1}", "label": 2})

df = pd.DataFrame(rows)

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(t.split())

df["clean_text"] = df["text"].apply(clean_text)

train_df, val_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])

# 4A. TF-IDF Baseline timing & metrics
t0 = time.perf_counter()
tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
])
tfidf_model.fit(train_df["clean_text"], train_df["label"])
tfidf_train_time = time.perf_counter() - t0

t0 = time.perf_counter()
tfidf_preds = tfidf_model.predict(val_df["clean_text"])
tfidf_inf_time = time.perf_counter() - t0

tfidf_acc = accuracy_score(val_df["label"], tfidf_preds)
tfidf_f1 = f1_score(val_df["label"], tfidf_preds, average="macro")

# 4B. Fine-tune distilbert-base-uncased with Trainer API (2 epochs)
train_ds = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
val_ds = Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True))

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding=True, max_length=64)

train_tok = train_ds.map(tokenize_fn, batched=True)
val_tok = val_ds.map(tokenize_fn, batched=True)

id2label = {0: "negative", 1: "neutral", 2: "positive"}
label2id = {"negative": 0, "neutral": 1, "positive": 2}

bert_model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3, id2label=id2label, label2id=label2id
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

training_args = TrainingArguments(
    output_dir="./distilbert_t4_results",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=3e-5,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="no",
    report_to="none",
    seed=seed,
)

trainer = Trainer(
    model=bert_model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

t0 = time.perf_counter()
trainer.train()
bert_train_time = time.perf_counter() - t0

t0 = time.perf_counter()
pred_output = trainer.predict(val_tok)
bert_inf_time = time.perf_counter() - t0

bert_preds = np.argmax(pred_output.predictions, axis=-1)
bert_acc = accuracy_score(val_df["label"], bert_preds)
bert_f1 = f1_score(val_df["label"], bert_preds, average="macro")

# Save fine-tuned model & tokenizer for FastAPI serving
save_dir = "./saved_distilbert_t4"
bert_model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"\nSaved fine-tuned model to '{save_dir}'.")

# 5. Comparison Table
comp_df = pd.DataFrame([
    {
        "Model": "TF-IDF + LogReg",
        "Accuracy": round(float(tfidf_acc), 4),
        "Macro F1": round(float(tfidf_f1), 4),
        "Train Time (s)": round(float(tfidf_train_time), 4),
        "Inference Time (s)": round(float(tfidf_inf_time), 4),
    },
    {
        "Model": "DistilBERT (Fine-tuned)",
        "Accuracy": round(float(bert_acc), 4),
        "Macro F1": round(float(bert_f1), 4),
        "Train Time (s)": round(float(bert_train_time), 4),
        "Inference Time (s)": round(float(bert_inf_time), 4),
    },
])

print("\n=== 3. Model Comparison Table ===")
print(comp_df.to_string(index=False))

# 6. BERT (Encoder) vs GPT (Decoder) - 5 Lines
bert_vs_gpt_5_lines = """
=== 4. BERT (Encoder) vs GPT (Decoder) ===
1. BERT uses a bidirectional encoder to read context from both left and right simultaneously, whereas GPT uses a causal decoder that predicts tokens left-to-right.
2. Encoder models excel at understanding, classification, and extraction tasks, while decoder models excel at open-ended text generation.
3. BERT uses masked language modeling during pre-training, whereas GPT uses next-token prediction across large text sequences.
4. For this text classification task, BERT/DistilBERT is better suited because full-sentence context helps assign accurate class labels efficiently.
5. GPT can still perform classification via prompting or fine-tuning, but a compact encoder like DistilBERT is faster and lighter for serving /predict.
"""
print(bert_vs_gpt_5_lines.strip())