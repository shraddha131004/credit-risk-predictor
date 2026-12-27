import pandas as pd

# 1. Load the dataset
df = pd.read_csv("data/credit_risk_dataset.csv")

# 2. Check the shape (rows, columns)
print("=== SHAPE ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

# 3. Preview the first 5 rows
print("\n=== FIRST 5 ROWS ===")
print(df.head())

# 4. Check column names and data types (numbers vs. text/categories)
print("\n=== COLUMN INFO ===")
print(df.info())

# 5. Check for missing values
print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

# 6. Check basic statistics (spot weird outliers like age = 144!)
print("\n=== SUMMARY STATS (NUMERIC) ===")
print(df.describe())

# 7. Check the target column balance (0 = Paid / Good, 1 = Default / Bad)
print("\n=== TARGET BALANCE (loan_status) ===")
print(df["loan_status"].value_counts())
print(df["loan_status"].value_counts(normalize=True) * 100)
