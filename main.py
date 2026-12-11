import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
warnings.filterwarnings("ignore")
DATA_PATH = os.path.join("dataset", "heart_disease_uci.csv")
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("=" * 75)
print("HEART DISEASE CLASSIFICATION USING MACHINE LEARNING")
print("=" * 75)
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset file not found: {DATA_PATH}\n"
        "Put heart_disease_uci.csv inside the dataset folder."
    )
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.lower()
df = df.replace(["?", " ?", "", " "], np.nan)
required_columns = {
    "age", "sex", "dataset", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalch", "exang", "oldpeak", "slope", "ca", "thal", "num"
}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(
        "The CSV does not contain the expected columns. "
        f"Missing: {sorted(missing_columns)}. "
        f"Found: {list(df.columns)}"
    )
numeric_columns = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca", "num"]
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
print("\n[1] DATASET OVERVIEW")
print("Dataset shape (rows, columns):", df.shape)
print("\nFirst five records:")
print(df.head())
print("\nDataset information:")
df.info()
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nMissing-value percentage per column:")
print((df.isnull().mean() * 100).round(2))
print("\nExact duplicate rows:", df.duplicated().sum())
print("\nOriginal target distribution (num):")
print(df["num"].value_counts(dropna=False).sort_index())
print("\n[2] DATA CLEANING")
before = len(df)
df = df[df["num"].isin([0, 1, 2, 3, 4])].copy()
print("Rows removed due to missing/invalid target:", before - len(df))
duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Exact duplicate rows removed:", duplicate_count)
df["target"] = (df["num"] > 0).astype(int)
print("\nBinary target distribution:")
print(
    df["target"].value_counts()
    .rename(index={0: "No disease", 1: "Disease"})
)
print("\nTarget distribution percentages:")
print((df["target"].value_counts(normalize=True) * 100).round(2))
columns_to_drop = ["num", "target", "id", "dataset"]
X = df.drop(columns=[c for c in columns_to_drop if c in df.columns]).copy()
y = df["target"].copy()
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()
for col in categorical_features:
    X[col] = X[col].map(
        lambda value: np.nan if pd.isna(value) else str(value)
    ).astype(object)
print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)
print("\nMissing feature values before preprocessing:")
print(X.isnull().sum())
missing_report = pd.DataFrame({
    "Missing Count": X.isnull().sum(),
    "Missing Percentage": (X.isnull().mean() * 100).round(2),
})
missing_report.to_csv(
    os.path.join(OUTPUT_DIR, "missing_values_report.csv")
)
print("\n[3] EXPLORATORY DATA ANALYSIS")
X[numeric_features].describe().to_csv(
    os.path.join(OUTPUT_DIR, "numeric_descriptive_statistics.csv")
)
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Heart Disease Target Distribution")
plt.xlabel("Target (0 = No disease, 1 = Disease)")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "target_distribution.png"), dpi=300)
plt.close()
plt.figure(figsize=(10, 5))
X.isnull().sum().sort_values(ascending=False).plot(kind="bar")
plt.title("Missing Values per Feature")
plt.xlabel("Feature")
plt.ylabel("Number of missing values")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "missing_values.png"), dpi=300)
plt.close()
X[numeric_features].hist(figsize=(12, 9), bins=20)
plt.suptitle("Numeric Feature Distributions")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "numeric_feature_distributions.png"),
    dpi=300
)
plt.close()
corr_data = X[numeric_features].copy()
for col in numeric_features:
    corr_data[col] = corr_data[col].fillna(corr_data[col].median())
corr_data["target"] = y
plt.figure(figsize=(10, 7))
sns.heatmap(corr_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=300)
plt.close()
for col in categorical_features:
    plt.figure(figsize=(8, 4))
    plot_data = X[col].fillna("Missing").astype(str)
    order = plot_data.value_counts().index
    sns.countplot(x=plot_data, order=order)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    safe_name = col.replace("/", "_").replace(" ", "_")
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"category_{safe_name}.png"),
        dpi=300
    )
    plt.close()
print("EDA charts and descriptive statistics saved in the outputs folder.")
print("\n[4] TRAIN / TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("\nTraining target distribution:")
print(y_train.value_counts())
print("\nTesting target distribution:")
print(y_test.value_counts())
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])
def build_pipeline(classifier):
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])
models_and_grids = {
    "Logistic Regression": (
        LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
        {
            "classifier__C": [0.1, 1, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    ),
    "KNN": (
        KNeighborsClassifier(),
        {
            "classifier__n_neighbors": [3, 5, 7, 9],
            "classifier__weights": ["uniform", "distance"]
        }
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {
            "classifier__max_depth": [None, 3, 5, 8],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 5, 10],
            "classifier__min_samples_split": [2, 5],
            "classifier__class_weight": [None, "balanced"]
        }
    ),
    "SVM": (
        SVC(probability=True, random_state=RANDOM_STATE),
        {
            "classifier__C": [0.1, 1, 10],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__class_weight": [None, "balanced"]
        }
    )
}
print("\n[5] CROSS-VALIDATION AND GRID SEARCH")
print("Training and tuning five models. This may take a few minutes.")
cv = StratifiedKFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)
results = []
best_estimators = {}
grid_search_objects = {}
for model_name, (classifier, parameter_grid) in models_and_grids.items():
    print(f"\nTuning {model_name}...")
    grid_search = GridSearchCV(
        estimator=build_pipeline(classifier),
        param_grid=parameter_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    best_estimators[model_name] = best_model
    grid_search_objects[model_name] = grid_search
    train_predictions = best_model.predict(X_train)
    test_predictions = best_model.predict(X_test)
    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    best_index = grid_search.best_index_
    cv_train_f1 = grid_search.cv_results_["mean_train_score"][best_index]
    cv_validation_f1 = grid_search.best_score_
    cv_f1_gap = cv_train_f1 - cv_validation_f1
    result = {
        "Model": model_name,
        "Best CV F1": cv_validation_f1,
        "CV Train F1": cv_train_f1,
        "CV F1 Gap": cv_f1_gap,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy,
        "Precision": precision_score(
            y_test, test_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, test_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, test_predictions, zero_division=0
        ),
        "Accuracy Gap": train_accuracy - test_accuracy,
        "Best Parameters": str(grid_search.best_params_)
    }
    results.append(result)
    print("Best CV F1:", round(cv_validation_f1, 4))
    print("CV training F1:", round(cv_train_f1, 4))
    print("Best parameters:", grid_search.best_params_)
    print("Test accuracy:", round(result["Test Accuracy"], 4))
    print("Test precision:", round(result["Precision"], 4))
    print("Test recall:", round(result["Recall"], 4))
    print("Test F1:", round(result["F1 Score"], 4))
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Best CV F1",
    ascending=False
).reset_index(drop=True)
results_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"),
    index=False
)
print("\n[6] MODEL COMPARISON")
print(results_df.to_string(index=False))
best_model_name = results_df.loc[0, "Model"]
best_model = best_estimators[best_model_name]
best_row = results_df.iloc[0]
print("\nBest model selected using CV F1:", best_model_name)
print(
    "Note: the model with the highest test score may differ. "
    "The test set is reserved for final evaluation."
)
print("\n[7] FINAL MODEL EVALUATION")
final_predictions = best_model.predict(X_test)
final_probabilities = best_model.predict_proba(X_test)[:, 1]
print("\nClassification report:")
report_text = classification_report(
    y_test,
    final_predictions,
    labels=[0, 1],
    target_names=["No Heart Disease", "Heart Disease"],
    zero_division=0
)
print(report_text)
with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as report_file:
    report_file.write(report_text)
final_accuracy = accuracy_score(y_test, final_predictions)
final_precision = precision_score(
    y_test, final_predictions, zero_division=0
)
final_recall = recall_score(
    y_test, final_predictions, zero_division=0
)
final_f1 = f1_score(y_test, final_predictions, zero_division=0)
final_roc_auc = roc_auc_score(y_test, final_probabilities)
print("Final Test Accuracy:", round(final_accuracy, 4))
print("Final Test Precision:", round(final_precision, 4))
print("Final Test Recall:", round(final_recall, 4))
print("Final Test F1:", round(final_f1, 4))
print("Final Test ROC-AUC:", round(final_roc_auc, 4))
cm = confusion_matrix(y_test, final_predictions, labels=[0, 1])
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "best_model_confusion_matrix.png"),
    dpi=300
)
plt.close()
RocCurveDisplay.from_predictions(y_test, final_probabilities)
plt.title(f"ROC Curve - {best_model_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "best_model_roc_curve.png"), dpi=300)
plt.close()
print("\n[8] OVERFITTING / UNDERFITTING CHECK")
cv_train_f1 = float(best_row["CV Train F1"])
cv_validation_f1 = float(best_row["Best CV F1"])
cv_f1_gap = float(best_row["CV F1 Gap"])
train_accuracy = float(best_row["Train Accuracy"])
test_accuracy = float(best_row["Test Accuracy"])
accuracy_gap = float(best_row["Accuracy Gap"])
print("Cross-validation training F1:", round(cv_train_f1, 4))
print("Cross-validation validation F1:", round(cv_validation_f1, 4))
print("Cross-validation F1 gap:", round(cv_f1_gap, 4))
print("Training accuracy:", round(train_accuracy, 4))
print("Testing accuracy:", round(test_accuracy, 4))
print("Train-test accuracy gap:", round(accuracy_gap, 4))
if cv_f1_gap > 0.10 or accuracy_gap > 0.10:
    fit_diagnosis = (
        "Possible overfitting: training performance is noticeably "
        "higher than validation/test performance."
    )
elif cv_train_f1 < 0.70 and cv_validation_f1 < 0.70:
    fit_diagnosis = (
        "Possible underfitting: both cross-validation training and "
        "validation F1 scores are low."
    )
else:
    fit_diagnosis = (
        "No strong overfitting/underfitting signal from these "
        "simple score-gap checks."
    )
print(fit_diagnosis)
with open(
    os.path.join(OUTPUT_DIR, "fit_diagnosis.txt"),
    "w",
    encoding="utf-8"
) as diagnosis_file:
    diagnosis_file.write(fit_diagnosis + "\n")
joblib.dump(
    best_model,
    os.path.join(OUTPUT_DIR, "best_heart_disease_model.joblib")
)
summary = pd.DataFrame([{
    "Best Model": best_model_name,
    "Best CV F1": cv_validation_f1,
    "CV Train F1": cv_train_f1,
    "CV F1 Gap": cv_f1_gap,
    "Test Accuracy": final_accuracy,
    "Precision": final_precision,
    "Recall": final_recall,
    "F1 Score": final_f1,
    "ROC-AUC": final_roc_auc,
    "Fit Diagnosis": fit_diagnosis
}])
summary.to_csv(
    os.path.join(OUTPUT_DIR, "final_summary.csv"),
    index=False
)
print("\n" + "=" * 75)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 75)
print("Generated files are saved in the outputs folder:")
print("- model_comparison.csv")
print("- final_summary.csv")
print("- missing_values_report.csv")
print("- numeric_descriptive_statistics.csv")
print("- classification_report.txt")
print("- fit_diagnosis.txt")
print("- target_distribution.png")
print("- missing_values.png")
print("- numeric_feature_distributions.png")
print("- correlation_heatmap.png")
print("- categorical feature charts")
print("- best_model_confusion_matrix.png")
print("- best_model_roc_curve.png")
print("- best_heart_disease_model.joblib")
print("\nEducational research only: this model is not a clinical diagnostic tool.")
