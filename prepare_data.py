from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
OUT = BASE / "output"

df = pd.read_csv(BASE / "Shop_orders.csv")
log = []

def add_log(step, affected, reason):
    log.append({"step": step, "rows_affected": int(affected),
                "rows_left": len(df), "reason": reason})

add_log("Load shop_orders.csv", 0, "Raw data, original file is not changed")

# 1. Spellings
fixes = {
    "city": {"lahore": "Lahore", "KARACHI": "Karachi",
             "karachi": "Karachi", "Isb": "Islamabad"},
    "product": {"wireless mouse": "Wireless Mouse", "USB-C hub": "USB-C Hub"},
    "payment_method": {"card": "Card", "COD": "Cash on Delivery",
                       "jazzcash": "JazzCash"},
}
for column, mapping in fixes.items():
    before = df[column].copy()
    df[column] = df[column].str.strip().replace(mapping)
    changed = (before != df[column]) & before.notna()
    add_log(f"Standardise {column}", changed.sum(), "Same value, different spelling")

# 2. Duplicates
count = df.duplicated().sum()
df = df.drop_duplicates()
add_log("Remove duplicates", count, "A copy would count one order twice")
add_log("Missing unit_price_usd found", df["unit_price_usd"].isna().sum(),
        "Blank in raw data, row dropped later")
# 3. Impossible values become missing
rules = {
    "unit_price_usd": ((df["unit_price_usd"] <= 0) | (df["unit_price_usd"] > 500),
                       "Price must be above 0 and at most $500"),
    "quantity": (df["quantity"] <= 0, "Quantity must be at least 1"),
    "customer_rating": ((df["customer_rating"] < 1) | (df["customer_rating"] > 5),
                        "Rating must be 1 to 5"),
}
for column, (bad, reason) in rules.items():
    df[column] = df[column].mask(bad)
    add_log(f"Invalid {column} set to missing", bad.sum(), reason)

# 4. Missing values
for column in ["city", "payment_method"]:
    count = df[column].isna().sum()
    df[column] = df[column].fillna("Unknown")
    add_log(f"Missing {column} set to Unknown", count, "Cannot be guessed")

add_log("Missing customer_rating kept", df["customer_rating"].isna().sum(),
        "Not used as a feature")

before = len(df)
df = df.dropna(subset=["unit_price_usd", "quantity"]).copy()
df["quantity"] = df["quantity"].astype(int)
add_log("Drop rows without price or quantity", before - len(df),
        "Target cannot be calculated")

# 5. Target
df["is_large"] = (df["quantity"] * df["unit_price_usd"] > 100).astype(int)
add_log("Create target is_large", len(df), "Order value above $100")

# 6. Features (X) and target (y)
# quantity is left out: it is part of the target formula (data leakage)
# customer_rating is left out: it is only known after the order
categories = ["product", "city", "payment_method"]
numbers = ["unit_price_usd"]
X = df[categories + numbers]
y = df["is_large"]

# 7. Split first, so test data cannot influence encoding or scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
add_log("Split: training set", len(X_train), "80%, random_state=42, stratified on is_large")
add_log("Split: test set", len(X_test), "20%, held out")

# 8. One-hot encoding and scaling, fitted on training data only
prep = ColumnTransformer([
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ("scale", StandardScaler(), numbers),
], verbose_feature_names_out=False)
train_values = prep.fit_transform(X_train)
test_values = prep.transform(X_test)
columns = prep.get_feature_names_out()
train = pd.DataFrame(train_values, columns=columns)
test = pd.DataFrame(test_values, columns=columns)
train["is_large"] = y_train.to_numpy()
test["is_large"] = y_test.to_numpy()
add_log("One-hot encode categories", len(df),
        "1/2/3 would invent an order between cities or products")
add_log("Scale unit_price_usd", len(df), "Mean and std taken from training data only")

# 9. Save the datasets and the preparation log
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / "cleaned_orders.csv", index=False)
train.to_csv(OUT / "train.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)

lines = [
    "# Data Preparation Log", "",
    "Task: predict whether an order is large (quantity x unit price above $100).", "",
    "| Step | Rows affected | Rows left | Reason |",
    "|---|---|---|---|",
]
for row in log:
    lines.append("| {step} | {rows_affected} | {rows_left} | {reason} |".format(**row))

lines += ["", "## Split check", "",
          "| Set | Rows | Large orders | Large share |", "|---|---|---|---|"]
for name, target in [("Train", y_train), ("Test", y_test)]:
    lines.append(f"| {name} | {len(target)} | {target.sum()} | {target.mean():.1%} |")

lines += [
    "", "## Features and target", "",
    "- X: product, city, payment_method, unit_price_usd",
    "- y: is_large",
    "- Left out: quantity (leaks the target), customer_rating (known after the order), "
    "order_id and order_date (not used in this first version)",
    "", "## Notes", "",
    "- Cleaning rules are fixed values; no median or average is taken from the data.",
    "- Unusual but possible values (quantity 50, a $70.23 mouse) were kept.",
    "- To repeat: pip install -r requirements.txt, then python prepare_data.py",
]
(OUT / "preparation_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\n".join(lines))


