from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA_PATH = Path(r"C:\Users\Dell\data\loan_default.csv")
MODEL_PATH = Path(r"C:\Users\Dell\data\task2_pipeline.joblib")

df = pd.read_csv(DATA_PATH)

candidate_targets = ["default", "loan_default", "target", "y", "status", "is_default"]
target_col = next((c for c in candidate_targets if c in df.columns), None)
if target_col is None:
    non_id_cols = [c for c in df.columns if c.lower() not in {"id", "loan_id", "customer_id"}]
    target_col = non_id_cols[-1] if non_id_cols else df.columns[-1]

y_raw = df[target_col]
if y_raw.dtype == object or str(y_raw.dtype).startswith("category"):
    unique_vals = list(y_raw.dropna().unique())
    if set(str(v).lower() for v in unique_vals) <= {"yes", "no", "true", "false", "1", "0", "default", "paid"}:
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

# 1. Date decomposition
date_cols = [c for c in X_raw.columns if "date" in c.lower() or "dt" in c.lower()]
created_date_feat = False
for dc in date_cols:
    parsed = pd.to_datetime(X_raw[dc], errors="coerce")
    if parsed.notna().sum() > 0:
        X_raw[f"{dc}_year"] = parsed.dt.year
        X_raw[f"{dc}_month"] = parsed.dt.month
        X_raw[f"{dc}_dayofweek"] = parsed.dt.dayofweek
        X_raw = X_raw.drop(columns=[dc])
        created_date_feat = True
        break

if not created_date_feat:
    X_raw["synthetic_quarter"] = ((np.arange(len(X_raw)) % 12) // 3) + 1

# 2. Interaction feature
num_cols_initial = X_raw.select_dtypes(include=[np.number]).columns.tolist()
income_col = next((c for c in num_cols_initial if "income" in c.lower()), None)
loan_col = next((c for c in num_cols_initial if "loan" in c.lower() and "income" not in c.lower()), None)

if income_col and loan_col:
    X_raw["income_to_loan_ratio"] = X_raw[income_col] / X_raw[loan_col].replace(0, np.nan)
elif len(num_cols_initial) >= 2:
    c1, c2 = num_cols_initial[0], num_cols_initial[1]
    X_raw[f"{c1}_div_{c2}"] = X_raw[c1] / X_raw[c2].replace(0, np.nan)
elif len(num_cols_initial) == 1:
    c1 = num_cols_initial[0]
    X_raw[f"{c1}_x2"] = X_raw[c1] * 2

# 3. Log transform
num_cols_updated = X_raw.select_dtypes(include=[np.number]).columns.tolist()
if num_cols_updated:
    skew_scores = {
        c: abs(float(pd.to_numeric(X_raw[c], errors="coerce").dropna().skew()))
        for c in num_cols_updated
        if pd.to_numeric(X_raw[c], errors="coerce").dropna().nunique() > 1
    }
    skew_col = max(skew_scores, key=skew_scores.get) if skew_scores else num_cols_updated[0]
    s_vals = pd.to_numeric(X_raw[skew_col], errors="coerce")
    min_val = float(s_vals.min()) if s_vals.notna().any() else 0.0
    shift = abs(min_val) + 1.0 if min_val < 0 else 0.0
    X_raw[f"{skew_col}_log1p"] = np.log1p(np.maximum(0.0, s_vals + shift))

# 4. Columns பிரித்தல்
numeric_features = X_raw.select_dtypes(include=[np.number]).columns.tolist()
categorical_all = [c for c in X_raw.columns if c not in numeric_features]

ordinal_features = []
onehot_features = []
for col in categorical_all:
    n_uniq = X_raw[col].nunique(dropna=True)
    if len(ordinal_features) == 0 and 2 <= n_uniq <= 8:
        ordinal_features.append(col)
    elif 2 <= n_uniq <= 50:
        onehot_features.append(col)

if numeric_features:
    knn_test = KNNImputer(n_neighbors=5)
    knn_imputed_sample = knn_test.fit_transform(X_raw[numeric_features].head(min(200, len(X_raw))))
    print(f"KNNImputer sample check shape: {knn_imputed_sample.shape}", flush=True)

transformers = []
if numeric_features:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers.append(("num", num_pipe, numeric_features))

if ordinal_features:
    ord_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    transformers.append(("ord", ord_pipe, ordinal_features))

if onehot_features:
    ohe_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers.append(("ohe", ohe_pipe, onehot_features))

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

clf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=300)),
    ]
)

print("Running cross-validation...", flush=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf_pipeline, X_raw, y, cv=cv, scoring="accuracy", n_jobs=1)
print(f"Target column: {target_col}", flush=True)
print(f"Pipeline CV accuracy: {cv_scores.mean():.4f}", flush=True)

clf_pipeline.fit(X_raw, y)
joblib.dump(clf_pipeline, MODEL_PATH)

loaded_pipeline = joblib.load(MODEL_PATH)
sample_3_raw = X_raw.sample(n=min(3, len(X_raw)), random_state=42)
preds_3 = loaded_pipeline.predict(sample_3_raw)
print(f"Predictions for 3 new rows: {preds_3}", flush=True)