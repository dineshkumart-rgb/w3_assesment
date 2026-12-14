import os
import urllib.request
from datasets import Dataset, DatasetDict
import evaluate
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
)

# 1. Load cached ag_news parquet files (fast & no HF URI error)
os.makedirs(r"C:\Users\Dell\data\ag_news_cache", exist_ok=True)
train_parquet = r"C:\Users\Dell\data\ag_news_cache\train.parquet"
test_parquet = r"C:\Users\Dell\data\ag_news_cache\test.parquet"

if not os.path.exists(train_parquet):
  urllib.request.urlretrieve(
      "https://huggingface.co/datasets/ag_news/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
      train_parquet,
  )
if not os.path.exists(test_parquet):
  urllib.request.urlretrieve(
      "https://huggingface.co/datasets/ag_news/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
      test_parquet,
  )

dataset = DatasetDict({
    "train": Dataset.from_parquet(train_parquet),
    "test": Dataset.from_parquet(test_parquet),
})

# Use the same split for both DistilBERT and TF-IDF baseline
train_dataset = dataset["train"].shuffle(seed=42).select(range(1200))
eval_dataset = dataset["test"].shuffle(seed=42).select(range(300))

label_names = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
id2label = label_names
label2id = {v: k for k, v in label_names.items()}

# 2. Tokenize
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize(batch):
  return tokenizer(
      batch["text"], padding="max_length", truncation=True, max_length=128
  )


tokenized_train = train_dataset.map(tokenize, batched=True)
tokenized_eval = eval_dataset.map(tokenize, batched=True)

# 3. Load Model & Metrics
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=4, id2label=id2label, label2id=label2id
)

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")


def compute_metrics(eval_pred):
  logits, labels = eval_pred
  preds = np.argmax(logits, axis=-1)
  acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
  f1 = f1_metric.compute(
      predictions=preds, references=labels, average="weighted"
  )["f1"]
  return {"accuracy": acc, "f1": f1}


# 4. Train with Trainer.train() and print metrics for each epoch
training_args = TrainingArguments(
    output_dir=r"C:\Users\Dell\data\distilbert_task2_tmp",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    compute_metrics=compute_metrics,
)

print("=== 1. Fine-Tuning DistilBERT ===")
trainer.train()

# 5. Evaluate on validation set & print confusion matrix
print("\n=== 2. Validation Evaluation & Confusion Matrix ===")
eval_results = trainer.evaluate()
print(
    f"DistilBERT Validation -> Accuracy: {eval_results['eval_accuracy']:.4f},"
    f" F1: {eval_results['eval_f1']:.4f}"
)

preds_out = trainer.predict(tokenized_eval)
y_true = preds_out.label_ids
y_pred = np.argmax(preds_out.predictions, axis=-1)

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\nClassification Report:")
print(
    classification_report(
        y_true, y_pred, target_names=list(label_names.values()), digits=4
    )
)

# 6. Save model & tokenizer with save_pretrained and reload in a pipeline
save_dir = r"C:\Users\Dell\data\saved_distilbert_task2"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"\nModel and tokenizer saved to: {save_dir}")

clf_pipeline = pipeline(
    "text-classification", model=save_dir, tokenizer=save_dir
)

# 7. Test 5 new sentences and show label and confidence
print("\n=== 3. Testing 5 New Sentences with Reloaded Pipeline ===")
new_sentences = [
    (
        "The Prime Minister met European leaders to discuss international"
        " climate treaties."
    ),
    (
        "India won the thrilling final match by six wickets in the last over"
        " yesterday."
    ),
    (
        "Global stock markets rallied after the central bank announced lower"
        " interest rates."
    ),
    (
        "Researchers unveiled a new quantum processor capable of faster AI"
        " computations."
    ),
    (
        "Tech startups are raising record venture capital funding for cloud"
        " security tools."
    ),
]

for idx, text in enumerate(new_sentences, 1):
  result = clf_pipeline(text)[0]
  print(
      f"{idx}. Text: {text}\n   -> Predicted Label: {result['label']} |"
      f" Confidence: {result['score']:.4f}"
  )

# 8. Compare with TF-IDF + Logistic Regression baseline on the same split
print("\n=== 4. TF-IDF + Logistic Regression Baseline Comparison ===")
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_tfidf = vectorizer.fit_transform(train_dataset["text"])
X_eval_tfidf = vectorizer.transform(eval_dataset["text"])

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, train_dataset["label"])
lr_preds = lr_model.predict(X_eval_tfidf)

tfidf_acc = accuracy_score(eval_dataset["label"], lr_preds)
tfidf_f1 = f1_score(eval_dataset["label"], lr_preds, average="weighted")

print(
    f"DistilBERT: accuracy {eval_results['eval_accuracy']:.4f}, F1"
    f" {eval_results['eval_f1']:.4f} | TF-IDF baseline: accuracy"
    f" {tfidf_acc:.4f}, F1 {tfidf_f1:.4f}"
)