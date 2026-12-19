'''
Each test checks one function of the library with assertions, logs an INFO
message on success and an ERROR message on failure. Log output is written to
 ./logs/churn_library.log.

Author - access-nash
Date created - 19/12/2026

'''

import logging
import os

import churn_library as cls
os.makedirs("./logs", exist_ok=True)
LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"

logging.basicConfig(filename="./logs/churn_library.log", level=logging.INFO, filemode="w",
    format="%(name)s - %(levelname)s - %(message)s")

cat_columns = ['Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category']
eda_files = ["churn_hist.png", "customer_age_hist.png", "marital_status_bar.png", "total_trans_ct_dist.png",
            "correlation_heatmap.png"]

result_files = ["rf_classification_report.png", "lr_classification_report.png", "roc_curves.png",
                 "feature_importances.png", "shap_summary.png"]

model_files = ["rfc_model.pkl", "logistic_model.pkl"]

def remove_old_files(folder, file_names):
    """
    Delete earlier outputs so the tests prove the files are created again.

    input:
            folder: folder holding the files
            file_names: list of file names to delete if they exist
    output:
            None
    """
    for name in file_names:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            os.remove(path)

def load_data_with_churn():
    """
    Import the data and add the binary Churn response column
    input:
            None
    output:
            df: dataframe with the Churn column

    """
    df = cls.import_data(DATA_PATH)
    df["Churn"] = df["Attrition_Flag"].apply(lambda val: 0 if val == "Existing Customer" else 1)
    return df

def test_import(import_data):
    """
    Test import_data: the dataframe must have rows and columns.

    input:
            import_data: the import_data function to test
    output:
            None
    """
    try:
        df = import_data(DATA_PATH)
        logging.info("Testing import_data: SUCCESS - file read")

    except FileNotFoundError as err:
        logging.error("Testing import_data: file not found at %s",DATA_PATH)

        raise err

    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0

    except AssertionError as err:
        logging.error("Testing import_data: FAILED - %r", err)

        raise err


def test_eda(perform_eda):
    """
    Test perform_eda: the Churn column and all EDA images must be created.

    input:
            perform_eda: the perform_eda function to test
    output:
            None
    """
    remove_old_files(cls.EDA_DIR, eda_files)
    try:
        df = cls.import_data(DATA_PATH)
        perform_eda(df)
        assert "Churn" in df.columns
        for name in eda_files:
            path = os.path.join(cls.EDA_DIR, name)
            assert os.path.isfile(path)
        logging.info("Testing perform_eda: SUCCESS - function ran, Churn column and %d images created",
                     len(eda_files))

    except Exception as err:
        logging.error("Testing perform_eda: a needed column is missing: %s",err)

        raise err


def test_encoder_helper(encoder_helper):
    """
    Test encoder_helper: one new filled column per categorical column.

    input:
            encoder_helper: the encoder_helper function to test
    output:
            None
    """
    try:
        df = load_data_with_churn()
        df = encoder_helper(df, cat_columns, "Churn")
        logging.info("Testing encoder_helper: SUCCESS - function ran")
        for column in cat_columns:
            new_column = f"{column}_Churn"
            assert new_column in df.columns
            assert df[new_column].notnull().all()
        logging.info("Testing encoder_helper: SUCCESS - %d encoded columns with no missing values",
                     len(cat_columns))

    except Exception as err:
        logging.error("Testing encoder_helper: FAILED - %r", err)

        raise err


def test_perform_feature_engineering(perform_feature_engineering):
    """
    Test perform_feature_engineering: train/test sets must be non-empty
    and consistent with each other.

    input:
            perform_feature_engineering: the function to test
    output:
            None
    """
    try:
        df = load_data_with_churn()
        df = cls.encoder_helper(df, cat_columns, "Churn")
        x_train, x_test, y_train, y_test = perform_feature_engineering(df, "Churn")
        logging.info("Testing perform_feature_engineering: SUCCESS - function ran")
        assert x_train.shape[0] > 0, "x_train is empty"
        assert x_test.shape[0] > 0, "x_test is empty"
        assert x_train.shape[0] == y_train.shape[0], "x_train/y_train differ"
        assert x_test.shape[0] == y_test.shape[0], "x_test/y_test differ"
        assert list(x_train.columns) == cls.keep_cols, "columns not as expected"
        logging.info("Testing perform_feature_engineering: SUCCESS - "
                     "train %d rows, test %d rows",x_train.shape[0], x_test.shape[0])

    except Exception as err:
        logging.error("Testing perform_feature_engineering: FAILED - %r", err)

        raise err



def test_train_models(train_models):
    """
    Test train_models: model files and result images must be created.

    input:
            train_models: the train_models function to test
    output:
            None
    """
    remove_old_files(cls.RESULTS_DIR, result_files)
    remove_old_files(cls.MODELS_DIR, model_files)
    try:
        df = load_data_with_churn()
        df = cls.encoder_helper(df, cat_columns, "Churn")
        x_train, x_test, y_train, y_test = cls.perform_feature_engineering(df, "Churn")
        train_models(x_train, x_test, y_train, y_test)
        logging.info("Testing train_models: SUCCESS - function ran")
        for name in result_files:
            path = os.path.join(cls.RESULTS_DIR, name)
            assert os.path.isfile(path)
        for name in model_files:
            path = os.path.join(cls.MODELS_DIR, name)
            assert os.path.isfile(path)
        logging.info("Testing train_models: SUCCESS - %d result images and "
                     "%d model files created",len(result_files), len(model_files))

    except Exception as err:
        logging.error("Testing train_models: FAILED - %r", err)

        raise err


if __name__ == "__main__":
    test_import(cls.import_data)
    test_eda(cls.perform_eda)
    test_encoder_helper(cls.encoder_helper)
    test_perform_feature_engineering(cls.perform_feature_engineering)
    test_train_models(cls.train_models)

    print("Tests completed. Check logs for details.")
