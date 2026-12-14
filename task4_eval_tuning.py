from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(r"C:\Users\Dell\data\loan_default.csv")
ROC_PATH = Path(r"C:\Users\Dell\data\task4_roc_curves.png")

df = pd.read_csv(DATA_PATH)
if len(df) > 15000:
    df = df.sample(n=15000, random_state=42).reset_index(drop=True)

candidate_targets = ["default", "loan_default", "target", "y", "status", "is_default"]
target_col = next((c for c in candidate_targets if c in df.columns), None)
if target_col is None:
    non_id_cols = [c for c in df.columns if c.lower() not in {"id", "loan_id", "customer_id"}]
    target_col = non_id_cols[-1] if non_id_cols else df.columns[-1]

y_raw = df[target_col]
if y_raw.dtype == object or str(y_raw.dtype).startswith("category"):
    unique_vals = list(y_raw.dropna().unique())
    known_labels = {"yes", "no", "true", "false", "1", "0", "default", "paid"}
    if all(str(v).lower() in known_labels for v in unique_vals):
        mapping = {v: (1 if str(v).lower() in {"yes", "true", "1", "default"} else 0) for v in unique_vals}
        y = y_raw.map(mapping)
    else:
        codes, _ = pd.factorize(y_raw)
        y = pd.Series(codes, index=df.index)
else:
    y = pd.to_numeric(y_raw, errors="coerce")

valid_mask = y.notna()
df = df.loc[valid_mask].copy()
y = y.loc[valid_mask].astype(int)
X_raw = df.drop(columns=[target_col]).copy()

num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()[:15]
cat_cols = [c for c in X_raw.columns if c not in num_cols and X_raw[c].nunique(dropna=True) <= 15][:10]

X_temp, X_test, y_temp, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp if y_temp.nunique() > 1 else None
)

transformers = []
if num_cols:
    transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
if cat_cols:
    transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols))

pre = ColumnTransformer(transformers=transformers, remainder="drop")
X_tr_p = pre.fit_transform(X_train)
X_va_p = pre.transform(X_val)
X_te_p = pre.transform(X_test)

avg_mode = "binary" if y.nunique() == 2 else "macro"

classifiers = {
    "LogisticRegression": LogisticRegression(max_iter=200),
    "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1),
    "GradientBoosting": HistGradientBoostingClassifier(max_iter=50, max_depth=5, random_state=42),
}

print("=== CLASSIFIER METRICS ON VALIDATION SET ===", flush=True)
val_probs = {}
for name, model in classifiers.items():
    model.fit(X_tr_p, y_train)
    preds = model.predict(X_va_p)
    acc = accuracy_score(y_val, preds)
    prec = precision_score(y_val, preds, average=avg_mode, zero_division=0)
    rec = recall_score(y_val, preds, average=avg_mode, zero_division=0)
    f1 = f1_score(y_val, preds, average=avg_mode, zero_division=0)
    cm = confusion_matrix(y_val, preds)
    print(f"\n[{name}] Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}", flush=True)
    print(f"Confusion Matrix:\n{cm}", flush=True)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_va_p)
        val_probs[name] = probs[:, 1] if probs.shape[1] == 2 else None

print("\nWhy accuracy misleads under class imbalance: When one class dominates, predicting only the majority class gives high accuracy while missing minority cases (low recall/F1).", flush=True)

roc_models = [k for k, v in val_probs.items() if v is not None][:3]
plt.figure(figsize=(7, 5))
best_roc_model = None
best_roc_auc = -1.0
for m_name in roc_models:
    fpr, tpr, _ = roc_curve(y_val, val_probs[m_name])
    auc_val = roc_auc_score(y_val, val_probs[m_name])
    plt.plot(fpr, tpr, label=f"{m_name} (AUC = {auc_val:.4f})")
    print(f"ROC-AUC [{m_name}]: {auc_val:.4f}", flush=True)
    if auc_val > best_roc_auc:
        best_roc_auc = auc_val
        best_roc_model = m_name

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves (3 Models)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(ROC_PATH, dpi=150)
plt.close()
print(f"Saved ROC plot to: {ROC_PATH}", flush=True)

if y.nunique() == 2 and best_roc_model in val_probs and val_probs[best_roc_model] is not None:
    y_scores = val_probs[best_roc_model]
    prec_c, rec_c, thresh_c = precision_recall_curve(y_val, y_scores)
    valid_idx = np.where(rec_c[:-1] >= 0.75)[0]
    if len(valid_idx) > 0:
        best_i = valid_idx[np.argmax(prec_c[valid_idx])]
        chosen_th = float(thresh_c[best_i])
        chosen_prec = float(prec_c[best_i])
        chosen_rec = float(rec_c[best_i])
    else:
        chosen_th = 0.5
        chosen_prec = float(precision_score(y_val, (y_scores >= 0.5).astype(int), zero_division=0))
        chosen_rec = float(recall_score(y_val, (y_scores >= 0.5).astype(int), zero_division=0))
    print(f"\nThreshold (>=75% recall) on {best_roc_model}: threshold={chosen_th:.4f} | Recall={chosen_rec:.4f} | Precision={chosen_prec:.4f}", flush=True)

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=1),
    param_grid={
        "n_estimators": [30, 50],
        "max_depth": [5, 8],
        "min_samples_split": [2],
    },
    cv=2,
    scoring="f1" if y.nunique() == 2 else "accuracy",
    n_jobs=1,
)
rf_grid.fit(X_tr_p, y_train)
print(f"\nGridSearchCV RandomForest best params: {rf_grid.best_params_} | best score: {rf_grid.best_score_:.4f}", flush=True)

gb_rand = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=42),
    param_distributions={
        "max_iter": [40, 60, 80],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
    },
    n_iter=5,
    cv=2,
    scoring="f1" if y.nunique() == 2 else "accuracy",
    random_state=42,
    n_jobs=1,
)
gb_rand.fit(X_tr_p, y_train)
print(f"RandomizedSearchCV Boosting best params: {gb_rand.best_params_} | best score: {gb_rand.best_score_:.4f}", flush=True)

if len(num_cols) >= 2:
    reg_t = num_cols[0]
    reg_f = num_cols[1:]
    X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(X_raw[reg_f], X_raw[reg_t], test_size=0.2, random_state=42)
    imp_r = SimpleImputer(strategy="median")
    X_r_tr_i = imp_r.fit_transform(X_r_tr)
    X_r_te_i = imp_r.transform(X_r_te)
    y_r_tr_i = pd.Series(y_r_tr).fillna(pd.Series(y_r_tr).median()).values
    y_r_te_i = pd.Series(y_r_te).fillna(pd.Series(y_r_tr).median()).values

    reg_model = LinearRegression().fit(X_r_tr_i, y_r_tr_i)
    reg_pred = reg_model.predict(X_r_te_i)
    base_pred = np.full_like(y_r_te_i, fill_value=np.mean(y_r_tr_i), dtype=float)

    print(f"\n=== REGRESSION ON '{reg_t}' vs MEAN BASELINE ===", flush=True)
    print(f"Model    | MAE: {mean_absolute_error(y_r_te_i, reg_pred):.4f} | RMSE: {np.sqrt(mean_squared_error(y_r_te_i, reg_pred)):.4f} | R2: {r2_score(y_r_te_i, reg_pred):.4f}", flush=True)
    print(f"Baseline | MAE: {mean_absolute_error(y_r_te_i, base_pred):.4f} | RMSE: {np.sqrt(mean_squared_error(y_r_te_i, base_pred)):.4f} | R2: {r2_score(y_r_te_i, base_pred):.4f}", flush=True)

best_final_model = gb_rand.best_estimator_ if gb_rand.best_score_ >= rf_grid.best_score_ else rf_grid.best_estimator_
best_final_name = "Boosting (tuned)" if gb_rand.best_score_ >= rf_grid.best_score_ else "RandomForest (tuned)"
test_preds = best_final_model.predict(X_te_p)
test_f1 = f1_score(y_test, test_preds, average=avg_mode, zero_division=0)
test_acc = accuracy_score(y_test, test_preds)
test_auc = (
    roc_auc_score(y_test, best_final_model.predict_proba(X_te_p)[:, 1])
    if y.nunique() == 2 and hasattr(best_final_model, "predict_proba")
    else np.nan
)
print(f"\n=== FINAL TEST SET EVALUATION (SINGLE BEST MODEL: {best_final_name}) ===", flush=True)
print(f"Best model: {best_final_name} | Test Acc: {test_acc:.4f} | F1: {test_f1:.4f} | ROC-AUC: {test_auc:.4f}", flush=True)