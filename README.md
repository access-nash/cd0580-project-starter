# Predict Customer Churn

- Project **Predict Customer Churn** of ML DevOps Engineer Nanodegree (Udacity)

---

## Project Description

Credit card companies lose revenue when customers close their accounts ("churn"). This project identifies the customers who are most likely to churn so that a company can intervene before they leave.

The original analysis is from the churn_notebook.ipynb file, which my project refactors into a documented, tested and logged end-to-end project that follows PEP8 guidelines. The pipeline does the following:

1. Import the customer data from a csv file
2. EDA: creates the target Churn variable and saves exploratoy plots
3. Feature engineering: encodes each categorical column as the mean churn rate of its category and splits the data into 70% training and 30% test sets
4. Model training: trains 2 classifier models - a Random forest model tuned with a 3-fold cross validation and a Logistic regression model with feature scaling
5. Prediction & Evaluation: predicts on the tests sets, saves classification reports, ROC curves, feature importances and SHAP value as images. Both models are saved to directory

## Files and Data Description

### Main Files

- `churn_library.py`  
  The library with all pipeline functions: import_data, perform_eda, encoder_helper, perform_feature_engineering, classification_report_image, feature_importance_plot and train_models. Running it as a script executes the    whole pipeline.

- `churn_script_logging_and_tests.py`  
 Tests every function in churn_library.py. Each test uses assertions and writes INFO and raises error to a log file.

- `churn_notebook.ipynb`  
  The original notebook provided as the starting point. It is kept for reference only and is not needed to run the project.

---

### Data

- `data/bank_data.csv`  
  Credit card customer records, one row per customer. The target is derived from the Attrition_Flag column (Existing Customer or Attrited Customer) as Churn.

---

### Output Directories

After running the project, outputs will be saved to:

- EDA images → `images/eda/`
- Model results → `images/results/`
- Models → `models/`
- Logs → `logs/churn_library.log`

---

## Running the Files

### 1. Run the Pipeline

```bash
python churn_library.py
```

This loads data/bank_data.csv, runs the EDA, encodes the categorical columns, splits the data, trains both models and saves all plots and models. Output folders are created automatically if they do not exist.

---

### 2. Run Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

The test script deletes earlier outputs, runs every function in churn_library.py, and checks that the results are not empty and that the expected image and model files were created. It prints Tests completed. Check logs for details. when finished.

---

## Expected Outputs

Minimum expected outputs:

- Models:
  - `models/rfc_model.pkl` : best Random Forest from the randomized search
  - `models/logistic_model.pkl` : Logistic Regression pipeline

- Images:
  - EDA plots in `images/eda/`
        churn_hist.png: churn versus non-churn counts
        customer_age_hist.png: distribution of customer age
        marital_status_bar.png: share of customers by marital status
        total_trans_ct_dist.png: distribution of total transaction count
        correlation_heatmap.png: correlation between numeric columns
    
  - Model evaluation plots in `images/results/`
 
        rf_classification_report.png: train and test report, Random Forest
        lr_classification_report.png: train and test report, Logistic Regression
        roc_curves.png: ROC curves of both models on the test set
        feature_importances.png: Random Forest feature importances
        shap_summary.png: SHAP summary of the Random Forest

- Logs:
  - `logs/churn_library.log`

---

## Notes

- Running either script retrains the models and overwrites the files in models/ and images/.


