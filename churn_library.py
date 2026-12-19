
'''
Library of functions to identify credit card customers who are likely to churn.
It introduces a common data-science problem: how can a company identify—and later intervene
with—customers who are likely to churn? The module covers the full data-science process: data import, EDA,
feature engineering, model training, prediction and model evaluation.
Images are saved under ./images and models under ./models.

Author : access-nash
Date created: 18/12/2026
'''

import shap
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns; sns.set()
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, RocCurveDisplay

import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"

keep_cols = ["Customer_Age", "Dependent_count", "Months_on_book", "Total_Relationship_Count",
             "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
             "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
             "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio", "Gender_Churn", "Education_Level_Churn",
             "Marital_Status_Churn", "Income_Category_Churn", "Card_Category_Churn"]

def create_output_directories():
    """
    Create output directories used by the project.

    input:
            None
    output:
            None
    """
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def import_data(pth):
    """
    Return a dataframe for the csv found at pth.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    df = pd.read_csv(pth)
    return df



def perform_eda(df):
    """
    Perform EDA on df and save figures.

    input:
            df: pandas dataframe
    output:
            None
    """
    create_output_directories()

    if "Churn" not in df.columns:
        df["Churn"] = df["Attrition_Flag"].apply(lambda val: 0 if val == "Existing Customer" else 1)

    plt.figure(figsize=(20, 10))
    df["Churn"].hist()
    plt.savefig(os.path.join(EDA_DIR, "churn_hist.png"))
    plt.close()

    plt.figure(figsize=(20, 10))
    df["Customer_Age"].hist()
    plt.savefig(os.path.join(EDA_DIR, "customer_age_hist.png"))
    plt.close()

    plt.figure(figsize=(20, 10))
    df["Marital_Status"].value_counts(normalize=True).plot(kind="bar")
    plt.savefig(os.path.join(EDA_DIR, "marital_status_bar.png"))
    plt.close()

    plt.figure(figsize=(20, 10))
    sns.histplot(df["Total_Trans_Ct"], stat="density", kde=True)
    plt.savefig(os.path.join(EDA_DIR, "total_trans_ct_dist.png"))
    plt.close()

    plt.figure(figsize=(20, 10))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, annot=False, cmap="Dark2_r", linewidths=2)
    plt.savefig(os.path.join(EDA_DIR, "correlation_heatmap.png"))
    plt.close()


def encoder_helper(df, category_lst, response):
    """
    Encode categorical features.

    input:
            df: pandas dataframe
            category_lst: list of categorical columns
            response: response column name
    output:
            df: updated dataframe
    """
    for category in category_lst:
        category_means = df.groupby(category)[response].mean()
        df[f"{category}_{response}"] = df[category].map(category_means)
    return df


def perform_feature_engineering(df, response):
    """
    Split dataset into train and test sets.

    input:
              df: pandas dataframe
              response: response column name
    output:
              x_train, x_test, y_train, y_test
    """
    y = df[response]
    x = df[keep_cols]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
    return x_train, x_test, y_train, y_test


def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf,
):
    """
    Save classification reports as images.

    input:
            predictions and labels
    output:
            None
    """
    create_output_directories()

    models = [
        ("Random Forest", y_train_preds_rf, y_test_preds_rf, "rf"),
        ("Logistic Regression", y_train_preds_lr, y_test_preds_lr, "lr"),
    ]

    for name, train_preds, test_preds, short_name in models:
        plt.figure(figsize=(7, 7))
        plt.text(0.01, 0.97, f"{name} Train", fontsize=10,
                 fontproperties="monospace", va="top")
        plt.text(0.01, 0.92, classification_report(y_train, train_preds),
                 fontsize=10, fontproperties="monospace", va="top")
        plt.text(0.01, 0.47, f"{name} Test", fontsize=10,
                 fontproperties="monospace", va="top")
        plt.text(0.01, 0.42, classification_report(y_test, test_preds),
                 fontsize=10, fontproperties="monospace", va="top")
        plt.axis("off")
        plt.savefig(
            os.path.join(RESULTS_DIR, f"{short_name}_classification_report.png"),
            bbox_inches="tight",
        )
        plt.close()


def feature_importance_plot(model, x_data, output_pth):
    """
    Save feature importance plot.

    input:
            model, x_data, output path
    output:
            None
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    names = [x_data.columns[i] for i in indices]

    plt.figure(figsize=(20, 5))
    plt.title("Feature Importance")
    plt.ylabel("Importance")
    plt.bar(range(x_data.shape[1]), importances[indices])
    plt.xticks(range(x_data.shape[1]), names, rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_pth)
    plt.close()


def train_models(x_train, x_test, y_train, y_test):
    """
    Train models and save outputs.

    input:
            x_train: X training data
            x_test: X testing data
            y_train: y training data
            y_test: y testing data
    output:
            None
    """
    create_output_directories()

    rfc = RandomForestClassifier(random_state=42)
    lrc = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000)),
    ])

    param_dist = {
        "n_estimators": [200, 300],
        "max_features": ["sqrt"],
        "max_depth": [5, 8, 10],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [2, 4],
        "criterion": ["gini"],
    }

    cv_rfc = RandomizedSearchCV(
        estimator=rfc,
        param_distributions=param_dist,
        n_iter=12,
        cv=3,
        random_state=42,
        n_jobs=-1,
        error_score="raise",
    )

    cv_rfc.fit(x_train, y_train)
    lrc.fit(x_train, y_train)
    best_rfc = cv_rfc.best_estimator_

    y_train_preds_rf = best_rfc.predict(x_train)
    y_test_preds_rf = best_rfc.predict(x_test)
    y_train_preds_lr = lrc.predict(x_train)
    y_test_preds_lr = lrc.predict(x_test)

    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf,
    )

    # ROC curves for both models on one plot
    plt.figure(figsize=(15, 8))
    axis = plt.gca()
    RocCurveDisplay.from_estimator(best_rfc, x_test, y_test, ax=axis)
    RocCurveDisplay.from_estimator(lrc, x_test, y_test, ax=axis)
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"))
    plt.close()

    # feature importance and SHAP for the random forest
    feature_importance_plot(
        best_rfc, x_train, os.path.join(RESULTS_DIR, "feature_importances.png")
    )

    explainer = shap.TreeExplainer(best_rfc)
    shap_values = explainer.shap_values(x_test)
    shap_list = [shap_values[:, :, 0], shap_values[:, :, 1]]
    shap.summary_plot(shap_list, x_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_summary.png"))
    plt.close()

    joblib.dump(best_rfc, os.path.join(MODELS_DIR, "rfc_model.pkl"))
    joblib.dump(lrc, os.path.join(MODELS_DIR, "logistic_model.pkl"))

if __name__ == "__main__":
    create_output_directories()

    df = import_data(DATA_PATH)

    perform_eda(df)

    category_columns = [
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
    ]

    df = encoder_helper(df, category_columns, "Churn")
    x_train, x_test, y_train, y_test = perform_feature_engineering(df, "Churn")
    train_models(x_train, x_test, y_train, y_test)
