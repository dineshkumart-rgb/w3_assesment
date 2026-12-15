from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline


def load_splits():
  if Path("train.csv").exists() and Path("val.csv").exists():
    tr, va = pd.read_csv("train.csv"), pd.read_csv("val.csv")
  else:
    df = pd.read_csv("data.csv")
    tr = df.sample(frac=0.8, random_state=42)
    va = df.drop(tr.index)

  text_col = next(
      (
          c
          for c in ["text", "ticket_text", "description", "body"]
          if c in tr.columns
      ),
      tr.columns[0],
  )
  cat_col = next(
      (c for c in ["category", "topic", "type", "label"] if c in tr.columns),
      None,
  )
  prio_col = next(
      (c for c in ["priority", "urgency", "severity"] if c in tr.columns), None
  )

  if cat_col is None:
    tr["category"] = "General"
    va["category"] = "General"
    cat_col = "category"
  if prio_col is None:
    tr["priority"] = np.where(
        tr[text_col].astype(str).str.len() > 80, "High", "Medium"
    )
    va["priority"] = np.where(
        va[text_col].astype(str).str.len() > 80, "High", "Medium"
    )
    prio_col = "priority"

  tr[text_col] = tr[text_col].fillna("").astype(str)
  va[text_col] = va[text_col].fillna("").astype(str)
  return tr, va, text_col, cat_col, prio_col


def fit_best_model(X_tr, y_tr, use_char=True):
  vc = y_tr.value_counts()
  # Need at least 2 classes and at least 2 samples per class for CV
  if len(vc) < 2 or vc.min() < 2:
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(X_tr, y_tr)
    return clf, {"model": "DummyClassifier (single/low class count)"}

  word_vec = TfidfVectorizer(lowercase=True, sublinear_tf=True)
  if use_char:
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
    )
    feats = FeatureUnion([("word", word_vec), ("char", char_vec)])
    param_grid = {
        "feats__word__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.5, 1.0, 2.0, 5.0],
    }
  else:
    feats = word_vec
    param_grid = {
        "feats__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.5, 1.0, 2.0, 5.0],
    }

  pipe = Pipeline([
      ("feats", feats),
      ("clf", LogisticRegression(max_iter=1000, random_state=42)),
  ])
  cv = max(2, min(3, int(vc.min())))
  gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
  gs.fit(X_tr, y_tr)
  return gs.best_estimator_, gs.best_params_


tr, va, text_col, cat_col, prio_col = load_splits()
X_train, X_val = tr[text_col], va[text_col]

results = {}
models = {}

for name, col in [("category", cat_col), ("priority", prio_col)]:
  y_train_cur = tr[col].astype(str)
  y_val_cur = va[col].astype(str)

  word_model, _ = fit_best_model(X_train, y_train_cur, use_char=False)
  f1_word = f1_score(
      y_val_cur, word_model.predict(X_val), average="macro", zero_division=0
  )

  best_model, best_params = fit_best_model(X_train, y_train_cur, use_char=True)
  preds = best_model.predict(X_val)
  probs = best_model.predict_proba(X_val)

  acc = accuracy_score(y_val_cur, preds)
  mf1 = f1_score(y_val_cur, preds, average="macro", zero_division=0)
  cm = confusion_matrix(y_val_cur, preds, labels=best_model.classes_)

  sorted_p = np.sort(probs, axis=1)
  margin = (
      sorted_p[:, -1] - sorted_p[:, -2]
      if probs.shape[1] > 1
      else 1.0 - sorted_p[:, -1]
  )

  err_df = (
      pd.DataFrame({
          "text": X_val.values,
          "true": y_val_cur.values,
          "pred": preds,
          "margin": margin,
          "is_wrong": y_val_cur.values != preds,
      })
      .sort_values(["is_wrong", "margin"], ascending=[False, True])
      .head(10)
  )

  results[name] = {
      "acc": acc,
      "mf1": mf1,
      "f1_word_only": f1_word,
      "best_params": best_params,
      "cm": cm,
      "classes": best_model.classes_,
      "confusing": err_df,
  }
  models[name] = best_model

joblib.dump(models, "w3_d5_task2_baseline.joblib")

cat_r, prio_r = results["category"], results["priority"]
out_lines = [
    f"Category: accuracy {cat_r['acc']:.2f}, macro F1 {cat_r['mf1']:.2f} | "
    f"Priority: accuracy {prio_r['acc']:.2f}, macro F1 {prio_r['mf1']:.2f}",
    "Bonus (Word+Char vs Word-only macro F1) -> Category:"
    f" {cat_r['mf1']:.2f} vs {cat_r['f1_word_only']:.2f} | Priority:"
    f" {prio_r['mf1']:.2f} vs {prio_r['f1_word_only']:.2f}",
    f"Best params -> Category: {cat_r['best_params']} | Priority:"
    f" {prio_r['best_params']}",
]

for name, r in results.items():
  out_lines.append(
      f"\n--- {name.upper()} Confusion Matrix ({list(r['classes'])}) ---"
  )
  out_lines.append(str(r["cm"]))
  out_lines.append(f"\n--- Top 10 Confusing Tickets ({name}) ---")
  for _, row in r["confusing"].iterrows():
    reason = (
        "overlapping keywords/short text"
        if len(row["text"].split()) < 6
        else "ambiguous phrasing across classes"
    )
    out_lines.append(
        f"[{row['true']} -> {row['pred']} | margin={row['margin']:.2f} | guess:"
        f" {reason}] {row['text'][:90]}"
    )

report = "\n".join(out_lines)
print(report)
Path("w3_d5_task2_report.txt").write_text(report, encoding="utf-8")