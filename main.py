from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


# ==========================================
# STEP 1: PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

def load_data():

    DATA.mkdir(exist_ok=True)

    file_path = DATA / "Telco-Customer-Churn.csv"

    if file_path.exists():

        print("Loading local dataset...")

        df = pd.read_csv(file_path)

    else:

        print("Downloading IBM dataset...")

        df = pd.read_csv(URL)

        df.to_csv(file_path, index=False)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Rows:")
    print(df.head())

    return df


# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

def clean_data(df):

    print("\nCleaning data...")

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    # Convert TotalCharges to numeric

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Zero-tenure customers with blank charges

    mask = (
        df["TotalCharges"].isna()
        & df["tenure"].eq(0)
    )

    df.loc[mask, "TotalCharges"] = 0

    # Convert target to binary

    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    if df["Churn"].isna().any():
        raise ValueError("Unexpected Churn values")

    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs found")

    print("\nChurn Distribution:")
    print(df["Churn"].value_counts())

    return df


# ==========================================
# STEP 4: EXPLORATORY DATA ANALYSIS
# ==========================================

def perform_eda(df, train_index):

    print("\nPerforming EDA...")

    # Use training rows for exploration

    train_data = df.loc[train_index]

    churn_rate = train_data["Churn"].mean() * 100

    print(f"\nTraining Churn Rate: {churn_rate:.2f}%")

    # Graph 1: Churn Distribution

    counts = train_data["Churn"].value_counts()

    counts = counts.reindex([0, 1], fill_value=0)

    plt.figure(figsize=(6, 4))

    plt.bar(
        ["Stayed", "Churned"],
        counts.values
    )

    plt.title("Customer Churn Distribution")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "churn_distribution.png",
        dpi=140
    )

    plt.close()

    # Graph 2: Contract vs Churn

    contract_churn = (
        train_data.groupby("Contract")["Churn"]
        .mean()
        .mul(100)
        .sort_values()
    )

    print("\nChurn Rate by Contract:")
    print(contract_churn)

    plt.figure(figsize=(8, 5))

    contract_churn.plot(kind="bar")

    plt.title("Churn Rate by Contract")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "churn_by_contract.png",
        dpi=140
    )

    plt.close()

    # Graph 3: Monthly Charges

    plt.figure(figsize=(6, 4))

    train_data.boxplot(
        column="MonthlyCharges",
        by="Churn"
    )

    plt.suptitle("")
    plt.title("Monthly Charges vs Churn")

    plt.xlabel("Churn: 0 = No, 1 = Yes")
    plt.ylabel("Monthly Charges")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "monthly_charges.png",
        dpi=140
    )

    plt.close()

    print("\nEDA graphs saved.")


# ==========================================
# STEP 5: MODEL EVALUATION
# ==========================================

def evaluate_model(y_true, probabilities):

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {

        "Accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Average Precision": average_precision_score(
            y_true,
            probabilities
        )

    }


# ==========================================
# STEP 6: MAIN FUNCTION
# ==========================================

def main():

    OUTPUT.mkdir(exist_ok=True)

    # Load and clean data

    df = load_data()

    df = clean_data(df)

    # Features and target

    X = df.drop(
        columns=["customerID", "Churn"]
    )

    y = df["Churn"]

    print("\nFeatures Shape:")
    print(X.shape)

    print("\nTarget Shape:")
    print(y.shape)

    # ======================================
    # STEP 7: TRAIN / VALIDATION / TEST
    # ======================================

    X_train, X_temp, y_train, y_temp = train_test_split(

        X,
        y,

        test_size=0.4,

        random_state=42,

        stratify=y

    )

    X_val, X_test, y_val, y_test = train_test_split(

        X_temp,
        y_temp,

        test_size=0.5,

        random_state=42,

        stratify=y_temp

    )

    print("\nTraining Rows:", len(X_train))
    print("Validation Rows:", len(X_val))
    print("Testing Rows:", len(X_test))

    # Run EDA

    perform_eda(df, X_train.index)

    # ======================================
    # STEP 8: PREPROCESSING
    # ======================================

    numeric_cols = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    print("\nNumeric Columns:")
    print(numeric_cols)

    print("\nCategorical Columns:")
    print(categorical_cols)

    # Numeric preprocessing

    numeric_pipeline = Pipeline([

        ("imputer", SimpleImputer(
            strategy="median"
        )),

        ("scaler", StandardScaler())

    ])

    # Categorical preprocessing

    categorical_pipeline = Pipeline([

        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),

        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))

    ])

    preprocessor = ColumnTransformer([

        (
            "numeric",
            numeric_pipeline,
            numeric_cols
        ),

        (
            "categorical",
            categorical_pipeline,
            categorical_cols
        )

    ])

    # ======================================
    # STEP 9: LOGISTIC REGRESSION
    # ======================================

    print("\nTraining Logistic Regression...")

    logistic_model = Pipeline([

        ("preprocessor", clone(preprocessor)),

        ("model", LogisticRegression(
            max_iter=1000
        ))

    ])

    logistic_model.fit(
        X_train,
        y_train
    )

    logistic_prob = logistic_model.predict_proba(
        X_val
    )[:, 1]

    logistic_results = evaluate_model(
        y_val,
        logistic_prob
    )

    print("\nLogistic Regression Results:")

    print(logistic_results)

    # ======================================
    # STEP 10: RANDOM FOREST
    # ======================================

    print("\nTraining Random Forest...")

    rf_model = Pipeline([

        ("preprocessor", clone(preprocessor)),

        ("model", RandomForestClassifier(

            n_estimators=200,

            min_samples_leaf=3,

            random_state=42,

            n_jobs=-1

        ))

    ])

    rf_model.fit(
        X_train,
        y_train
    )

    rf_prob = rf_model.predict_proba(
        X_val
    )[:, 1]

    rf_results = evaluate_model(
        y_val,
        rf_prob
    )

    print("\nRandom Forest Results:")

    print(rf_results)

    # ======================================
    # STEP 11: COMPARE MODELS
    # ======================================

    results = pd.DataFrame({

        "Logistic Regression": logistic_results,

        "Random Forest": rf_results

    }).T

    print("\nModel Comparison:")

    print(results.round(3))

    results.to_csv(

        OUTPUT / "validation_metrics.csv"

    )

    # Select using validation Average Precision

    if (
        logistic_results["Average Precision"]
        >= rf_results["Average Precision"]
    ):

        best_model = logistic_model

        best_name = "Logistic Regression"

    else:

        best_model = rf_model

        best_name = "Random Forest"

    print("\nBest Model:", best_name)

    # ======================================
    # STEP 12: FINAL TEST
    # ======================================

    test_prob = best_model.predict_proba(

        X_test

    )[:, 1]

    test_results = evaluate_model(

        y_test,

        test_prob

    )

    print("\nFinal Test Results:")

    for metric, value in test_results.items():

        print(f"{metric}: {value:.3f}")

    pd.Series(

        test_results,

        name="value"

    ).to_csv(

        OUTPUT / "test_metrics.csv"

    )

    # ======================================
    # STEP 13: SAVE MODEL
    # ======================================

    joblib.dump(

        best_model,

        OUTPUT / "churn_model.joblib"

    )

    print("\nModel saved successfully.")

    # ======================================
    # STEP 14: CUSTOMER PREDICTIONS
    # ======================================

    report = pd.DataFrame({

        "customerID": df.loc[
            X_test.index,
            "customerID"
        ].values,

        "churn_probability": test_prob

    })

    # Risk classification

    report["risk"] = np.select(

        [

            report["churn_probability"] >= 0.70,

            report["churn_probability"] >= 0.40

        ],

        [

            "High",

            "Medium"

        ],

        default="Low"

    )

    report = report.sort_values(

        "churn_probability",

        ascending=False

    )

    print("\nTop 10 Customers:")

    print(report.head(10))

    # ======================================
    # STEP 15: SAVE CSV REPORT
    # ======================================

    report.to_csv(

        OUTPUT / "churn_report.csv",

        index=False

    )

    # ======================================
    # STEP 16: WEEKLY REPORT SUMMARY
    # ======================================

    print("\n========== CHURN REPORT ==========")

    print("Total Customers:", len(report))

    print(

        "High Risk:",

        (report["risk"] == "High").sum()

    )

    print(

        "Medium Risk:",

        (report["risk"] == "Medium").sum()

    )

    print(

        "Low Risk:",

        (report["risk"] == "Low").sum()

    )

    print("==================================")

    print("\nProject completed successfully!")

    print("Files saved in:", OUTPUT)


# ==========================================
# RUN PROJECT
# ==========================================

if __name__ == "__main__":

    main()



import shutil

# Replace with your actual Google Drive folder path
drive_folder = Path(r"G:\My Drive\ChurnSync")

drive_folder.mkdir(parents=True, exist_ok=True)

shutil.copy2(
    OUTPUT / "churn_report.csv",
    drive_folder / "churn_report.csv"
)

print("Report copied to Google Drive!")