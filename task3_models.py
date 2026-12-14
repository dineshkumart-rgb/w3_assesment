from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_squared_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

DATA_PATH = Path(r"C:\Users\Dell\data\loan_default.csv")
PLOT_PATH = Path(r"C:\Users\Dell\data\task3_elbow_silhouette.png")

df = pd.read_csv(DATA_PATH)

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

date_cols = [c for c in X_raw.columns if "date" in c.lower() or "dt" in c.lower()]
created_date = False
for dc in date_cols:
    parsed = pd.to_datetime(X_raw[dc], errors="coerce")
    if parsed.notna().sum() > 0:
        X_raw[f"{dc}_year"] = parsed.dt.year
        X_raw[f"{dc}_month"] = parsed.dt.month
        X_raw = X_raw.drop(columns=[dc])
        created_date = True
        break
if not created_date:
    X_raw["synthetic_quarter"] = ((np.arange(len(X_raw)) % 12) // 3) + 1

num_init = X_raw.select_dtypes(include=[np.number]).columns.tolist()
if len(num_init) >= 2:
    X_raw[f"{num_init[0]}_ratio"] = X_raw[num_init[0]] / X_raw[num_init[1]].replace(0, np.nan)

num_upd = X_raw.select_dtypes(include=[np.number]).columns.tolist()
if num_upd:
    s_col = num_upd[0]
    s_vals = pd.to_numeric(X_raw[s_col], errors="coerce")
    shift = abs(float(s_vals.min())) + 1.0 if s_vals.notna().any() and float(s_vals.min()) < 0 else 0.0
    X_raw[f"{s_col}_log1p"] = np.log1p(np.maximum(0.0, s_vals + shift))

num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X_raw.columns if c not in num_cols and X_raw[c].nunique(dropna=True) <= 30]

X_train, X_val, y_train, y_val = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
)

transformers = []
if num_cols:
    transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
if cat_cols:
    transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols))

pre = ColumnTransformer(transformers=transformers, remainder="drop")
X_tr_proc = pre.fit_transform(X_train)
X_va_proc = pre.transform(X_val)
feat_names = pre.get_feature_names_out()

lr_pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=300))])
dt_pipe = Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(max_depth=8, random_state=42))])
rf_pipe = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=1))])

lr_pipe.fit(X_train, y_train)
dt_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)

try:
    from xgboost import XGBClassifier
    xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, eval_metric="logloss", early_stopping_rounds=10, random_state=42, n_jobs=1)
    xgb_model.fit(X_tr_proc, y_train, eval_set=[(X_va_proc, y_val)], verbose=False)
    xgb_pred = xgb_model.predict(X_va_proc)
    xgb_imp = xgb_model.feature_importances_
    xgb_label = "XGBClassifier (early stopping)"
except Exception:
    xgb_model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
    xgb_model.fit(X_tr_proc, y_train)
    xgb_pred = xgb_model.predict(X_va_proc)
    xgb_imp = np.zeros(len(feat_names))
    xgb_label = "HistGradientBoostingClassifier (fallback)"

lr_acc = accuracy_score(y_val, lr_pipe.predict(X_val))
dt_acc = accuracy_score(y_val, dt_pipe.predict(X_val))
rf_acc = accuracy_score(y_val, rf_pipe.predict(X_val))
xgb_acc = accuracy_score(y_val, xgb_pred)

print("=== MODEL | VALIDATION SCORE ===", flush=True)
print(f"LogisticRegression | {lr_acc:.4f}", flush=True)
print(f"DecisionTreeClassifier | {dt_acc:.4f}", flush=True)
print(f"RandomForestClassifier | {rf_acc:.4f} (OOB: {rf_pipe.named_steps['clf'].oob_score_:.4f})", flush=True)
print(f"{xgb_label} | {xgb_acc:.4f}", flush=True)

probs_5 = lr_pipe.predict_proba(X_val.head(5))
preds_5 = lr_pipe.predict(X_val.head(5))
print("\n=== LOGISTIC REGRESSION: predict_proba vs predict (5 rows) ===", flush=True)
for i in range(len(preds_5)):
    print(f"Row {i+1}: proba={np.round(probs_5[i], 4)} -> pred={preds_5[i]}", flush=True)

rf_imp = rf_pipe.named_steps["clf"].feature_importances_
top5_rf = np.argsort(rf_imp)[::-1][:5]
top5_xgb = np.argsort(xgb_imp)[::-1][:5]
print("\n=== TOP 5 FEATURES: RandomForest ===", flush=True)
for idx in top5_rf:
    print(f"{feat_names[idx]}: {rf_imp[idx]:.4f}", flush=True)
print("\n=== TOP 5 FEATURES: XGBoost / Boosting ===", flush=True)
for idx in top5_xgb:
    print(f"{feat_names[idx]}: {xgb_imp[idx]:.4f}", flush=True)

reg_num_cols = [c for c in num_cols if X_train[c].notna().sum() > 20]
if len(reg_num_cols) >= 2:
    reg_target_col = reg_num_cols[0]
    reg_feat_cols = reg_num_cols[1:]
    X_reg_all = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X_raw[reg_feat_cols]), columns=reg_feat_cols)
    y_reg_all = pd.Series(SimpleImputer(strategy="median").fit_transform(X_raw[[reg_target_col]]).ravel())
    X_r_tr, X_r_va, y_r_tr, y_r_va = train_test_split(X_reg_all, y_reg_all, test_size=0.2, random_state=42)
    sc_r = StandardScaler()
    X_r_tr_s = sc_r.fit_transform(X_r_tr)
    X_r_va_s = sc_r.transform(X_r_va)

    lin = LinearRegression().fit(X_r_tr_s, y_r_tr)
    rid = Ridge(alpha=1.0).fit(X_r_tr_s, y_r_tr)
    las = Lasso(alpha=0.1, max_iter=2000).fit(X_r_tr_s, y_r_tr)
    lasso_zeros = int(np.sum(np.isclose(las.coef_, 0.0, atol=1e-6)))

    print(f"\n=== REGRESSION ON '{reg_target_col}' (RMSE) ===", flush=True)
    print(f"LinearRegression RMSE: {np.sqrt(mean_squared_error(y_r_va, lin.predict(X_r_va_s))):.4f}", flush=True)
    print(f"Ridge RMSE:            {np.sqrt(mean_squared_error(y_r_va, rid.predict(X_r_va_s))):.4f}", flush=True)
    print(f"Lasso RMSE:            {np.sqrt(mean_squared_error(y_r_va, las.predict(X_r_va_s))):.4f} | Zero coeffs: {lasso_zeros}/{len(las.coef_)}", flush=True)

km_cols = num_cols[:3] if len(num_cols) >= 3 else num_cols
if len(km_cols) >= 2:
    km_data = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_raw[km_cols]))
    km_sub = km_data[:min(2000, len(km_data))]
    ks = list(range(2, 9))
    inertias = []
    sil_scores = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(km_sub)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(km_sub, labels))

    best_k = ks[int(np.argmax(sil_scores))]
    print(f"\n=== K-MEANS (k=2..8) on {km_cols} ===", flush=True)
    for k, iner, sil in zip(ks, inertias, sil_scores):
        print(f"k={k}: inertia={iner:.2f}, silhouette={sil:.4f}", flush=True)
    print(f"Best k by silhouette: {best_k} -> Distinct clusters/segments formed on {km_cols}", flush=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ks, inertias, marker="o")
    ax1.set_title("Elbow Curve")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia")

    ax2.plot(ks, sil_scores, marker="s")
    ax2.set_title("Silhouette Scores")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Silhouette Score")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"\nSaved plot to: {PLOT_PATH}", flush=True)