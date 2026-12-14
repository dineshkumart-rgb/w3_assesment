import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

df = pd.read_csv("loan_default.csv")
print("Loaded:", df.shape)
print("Columns:", list(df.columns))

candidate_targets = ["default", "loan_default", "is_default", "Default", "target", "TARGET", "y"]
target_col = next((c for c in candidate_targets if c in df.columns), df.columns[-1])
print("Target column:", target_col)

df = df.dropna(subset=[target_col]).copy()

y = df[target_col]
if y.dtype == "object" or y.dtype.name == "category":
    y = pd.factorize(y)[0]
elif y.nunique() > 10:
    y = (y > y.median()).astype(int)

X = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).copy()
X = X.dropna(axis=1, how="all")

imputer = SimpleImputer(strategy="median")
X_clean = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

X_temp, X_test, y_temp, y_test = train_test_split(
    X_clean, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

depths = [1, 3, 5, 10, None]
train_accs = []
val_accs = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, clf.predict(X_train))
    va_acc = accuracy_score(y_val, clf.predict(X_val))
    train_accs.append(tr_acc)
    val_accs.append(va_acc)
    print(f"Depth {str(d):4s}: train {tr_acc:.2f} val {va_acc:.2f}")

plt.figure(figsize=(8, 5))
plt.plot([str(d) for d in depths], train_accs, marker="o", label="Train Accuracy")
plt.plot([str(d) for d in depths], val_accs, marker="s", label="Validation Accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("task1_overfitting_plot.png", dpi=150)
plt.show()

X_train_val = pd.concat([X_train, X_val], axis=0)
y_train_val = pd.concat([pd.Series(y_train), pd.Series(y_val)], axis=0) if isinstance(y, np.ndarray) else pd.concat([y_train, y_val], axis=0)

scaler_cv = StandardScaler()
X_tv_scaled = scaler_cv.fit_transform(X_train_val)

lr = LogisticRegression(max_iter=1000, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(lr, X_tv_scaled, y_train_val, cv=cv, scoring="accuracy")
print(f"CV: {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")

scaler_leaky = StandardScaler()
X_leaky_scaled = scaler_leaky.fit_transform(X_clean)
X_tr_leak, X_va_leak, y_tr_leak, y_va_leak = train_test_split(
    X_leaky_scaled, y, test_size=0.20, random_state=42, stratify=y
)
model_leak = LogisticRegression(max_iter=1000, random_state=42)
model_leak.fit(X_tr_leak, y_tr_leak)
acc_leak = accuracy_score(y_va_leak, model_leak.predict(X_va_leak))

X_tr_clean, X_va_clean, y_tr_clean, y_va_clean = train_test_split(
    X_clean, y, test_size=0.20, random_state=42, stratify=y
)
scaler_proper = StandardScaler()
X_tr_prop = scaler_proper.fit_transform(X_tr_clean)
X_va_prop = scaler_proper.transform(X_va_clean)

model_proper = LogisticRegression(max_iter=1000, random_state=42)
model_proper.fit(X_tr_prop, y_tr_clean)
acc_proper = accuracy_score(y_va_clean, model_proper.predict(X_va_prop))

print(f"Leakage val accuracy: {acc_leak:.4f}")
print(f"Proper val accuracy : {acc_proper:.4f}")