import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")

text_col = "text" if "text" in df.columns else df.columns[0]
target_col = "category" if "category" in df.columns else df.columns[-1]

df = df[[text_col, target_col]].dropna().copy()
df.columns = ["text", "target"]
df["text"] = df["text"].astype(str).str.lower().str.strip()
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

counts = df["target"].value_counts()
keep_targets = counts[counts >= 6].index
df = df[df["target"].isin(keep_targets)].reset_index(drop=True)

train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=42, stratify=df["target"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df["target"]
)

train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

summary = (
    f"Rows: {len(df)} | Train: {len(train_df)} | Val: {len(val_df)} | Test:"
    f" {len(test_df)}\n"
    + df["target"].value_counts().to_string()
)
print(summary)
open("task1_summary.txt", "w", encoding="utf-8").write(summary + "\n")
open("README.md", "a", encoding="utf-8").write(
    "\n## Task 1 Dataset\n"
    f"Rows: {len(df)} (Train {len(train_df)}, Val {len(val_df)}, Test"
    f" {len(test_df)})\n"
)