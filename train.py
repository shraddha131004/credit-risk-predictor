import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("data/credit_risk_dataset.csv")

# 2. Remove obvious data-entry outliers
# (In this dataset, there are a few impossible ages like 144 and emp_length like 123)
df = df[df["person_age"] <= 100].copy()
df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60)].copy()

# 3. Separate Features (X) and Target (y)
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# 4. Train-Test Split (80% train, 20% test)
# stratify=y keeps the exact 78% / 22% ratio in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Identify numeric vs. categorical columns
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "str"]).columns.tolist()

# 6. Build Preprocessing Pipelines (prevents data leakage!)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),  # fills missing values with train median
        ("scaler", StandardScaler()),                   # scales numbers for Logistic Regression
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# 7. Calculate imbalance ratio for XGBoost (negatives / positives)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# 8. Define the 3 models to compare
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

# 9. Train, evaluate, and pick the best model by ROC-AUC
best_model_name = None
best_auc = 0.0
best_pipeline = None

print("=== MODEL COMPARISON ===")
for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    print(f"\n--- {name} ---")
    print(f"ROC-AUC: {auc:.4f} | F1-Score: {f1:.4f} | Recall (Defaults): {rec:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Paid (0)", "Default (1)"]))

    if auc > best_auc:
        best_auc = auc
        best_model_name = name
        best_pipeline = pipe

# 10. Save the winning pipeline
print(f"\n🏆 Winner: {best_model_name} (ROC-AUC: {best_auc:.4f})")
joblib.dump(best_pipeline, "models/credit_risk_pipeline.joblib")
print("Saved winning pipeline to models/credit_risk_pipeline.joblib")
