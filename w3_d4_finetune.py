import os
import urllib.request
from datasets import Dataset, DatasetDict
import evaluate
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# 1. Download ag_news parquet files locally to avoid hf:// URI parser error
os.makedirs(r"C:\Users\Dell\data\ag_news_cache", exist_ok=True)
train_parquet = r"C:\Users\Dell\data\ag_news_cache\train.parquet"
test_parquet = r"C:\Users\Dell\data\ag_news_cache\test.parquet"

train_url = "https://huggingface.co/datasets/ag_news/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
test_url = "https://huggingface.co/datasets/ag_news/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"

if not os.path.exists(train_parquet):
  urllib.request.urlretrieve(train_url, train_parquet)
if not os.path.exists(test_parquet):
  urllib.request.urlretrieve(test_url, test_parquet)

dataset = DatasetDict({
    "train": Dataset.from_parquet(train_parquet),
    "test": Dataset.from_parquet(test_parquet),
})

# Use a compact subset so CPU runs smoothly without hanging
train_dataset = dataset["train"].shuffle(seed=42).select(range(1200))
eval_dataset = dataset["test"].shuffle(seed=42).select(range(300))

num_labels = len(set(train_dataset["label"]))
print(f"Train dataset size: {len(train_dataset)}")
print(f"Validation dataset size: {len(eval_dataset)}")
print(f"Number of labels: {num_labels}")

train_labels, train_counts = np.unique(
    train_dataset["label"], return_counts=True
)
print(
    "Train label distribution:",
    dict(zip(train_labels.tolist(), train_counts.tolist())),
)

val_labels, val_counts = np.unique(eval_dataset["label"], return_counts=True)
print(
    "Validation label distribution:",
    dict(zip(val_labels.tolist(), val_counts.tolist())),
)

# 2. Tokenise with map(tokenize, batched=True)
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize(batch):
  return tokenizer(
      batch["text"], padding="max_length", truncation=True, max_length=128
  )


tokenized_train = train_dataset.map(tokenize, batched=True)
tokenized_eval = eval_dataset.map(tokenize, batched=True)

# 3. Load DistilBERT for Sequence Classification
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=num_labels
)

# 4. Define compute_metrics with accuracy and weighted F1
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


# 5. TrainingArguments (learning_rate 2e-5, 2 epochs, batch 16, eval each epoch)
training_args = TrainingArguments(
    output_dir=r"C:\Users\Dell\data\distilbert_ag_news_out",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
)

# 6. Trainer setup
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    compute_metrics=compute_metrics,
)

# --- TASK 2: Train and Evaluate ---
print("\n--- Starting Training (Trainer.train) ---")
train_result = trainer.train()
print("Training summary metrics:", train_result.metrics)

print("\n--- Evaluating on Validation Set ---")
eval_results = trainer.evaluate()
print("Validation evaluation metrics:", eval_results)

predictions_output = trainer.predict(tokenized_eval)
y_true = predictions_output.label_ids
y_pred = np.argmax(predictions_output.predictions, axis=-1)

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_true, y_pred))

print("\n--- Classification Report ---")
print(classification_report(y_true, y_pred, digits=4))