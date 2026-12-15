# Student Dropout Prediction

A machine-learning project that predicts whether a student is at risk of
dropout using early engagement, assessment, course, and demographic
information. The workflow in `Machine_Learning.ipynb` uses Apache Spark
/ PySpark MLlib and includes data preparation, model training,
hyperparameter tuning, evaluation, SHAP explainability, and Fairlearn
fairness analysis.

## Project workflow

1.  Load the processed Parquet dataset into a Spark DataFrame.
2.  Inspect data quality, missing values, duplicates, and target
    distribution.
3.  Create missing-value indicator columns and handle missing values.
4.  Split the data into training and testing sets (80/20, seed 42).
5.  Build a preprocessing pipeline with `StringIndexer`,
    `OneHotEncoder`, and `VectorAssembler`.
6.  Train three classifiers:
    -   Logistic Regression
    -   Decision Tree
    -   Random Forest
7.  Tune hyperparameters using 3-fold cross-validation and ROC-AUC.
8.  Evaluate tuned models on the test set and generate confusion
    matrices.
9.  Explain the selected Random Forest model using SHAP and
    feature-importance analysis.
10. Examine group performance using Fairlearn across gender, region, and
    education level.

## Dataset

The notebook loads a processed Parquet dataset containing **32,593 rows
and 42 columns**. After adding missing-value indicator features and
handling missing values, the saved modeling table contains **32,593 rows
and 50 columns**.

The target column is `dropout_target`: - `1`: dropout - `0`: non-dropout

The target distribution in the cleaned dataset is:

  Target     Students
  -------- ----------
  0            22,437
  1            10,156

The notebook excludes `id_student` and `dropout_target` from the model
input features. It uses 39 numerical columns and 9 categorical columns
before encoding. The resulting assembled feature vector has 88
attributes.

> The notebook uses an 80/20 random split with `seed=42`: 26,012
> training rows and 6,581 testing rows.

## Model results

The following metrics are from the notebook's evaluation of the tuned
models on the 6,581-row test set. Precision, recall, and F1 are
evaluated for the dropout class (`1`).

  Model                   Accuracy   Precision   Recall   F1-score      ROC-AUC
  --------------------- ---------- ----------- -------- ---------- ------------
  Logistic Regression       0.8099      0.7794   0.5453     0.6416       0.8222
  Decision Tree             0.7747      0.6623   0.5672     0.6111       0.6389
  Random Forest             0.8099      0.7854   0.5380     0.6385   **0.8275**

### Model selection

The tuned Random Forest has the highest ROC-AUC (0.8275) and the highest
precision (0.7854), so it is selected as the strongest overall model
when ranking performance and precision are prioritized.

However, dropout recall is important to the project objective. The
Decision Tree has the highest recall (0.5672), compared with 0.5453 for
Logistic Regression and 0.5380 for Random Forest. This means the
selected Random Forest misses more actual dropout cases than the
Decision Tree at the current classification threshold. The final choice
should therefore consider the cost of missed at-risk students, not
ROC-AUC alone.

## Confusion matrices

Rows represent actual labels and columns represent predicted labels.

### Logistic Regression

  Actual     Predicted 0   Predicted 1
  -------- ------------- -------------
  0                4,210           317
  1                  934         1,120

### Decision Tree

  Actual     Predicted 0   Predicted 1
  -------- ------------- -------------
  0                3,933           594
  1                  889         1,165

### Random Forest

  Actual     Predicted 0   Predicted 1
  -------- ------------- -------------
  0                4,225           302
  1                  949         1,105

## Explainability (SHAP)

The notebook applies SHAP to a sample of 100 test records and uses 88
feature names. It generates a SHAP summary plot and saves it in the
Databricks volume as:

`/Volumes/workspace/default/ml_temp/shap_summary_plot.png`

The Random Forest feature-importance output highlights early assessment
and engagement variables. The highest-ranked features shown in the
notebook include: - `n_missed_assessments_early` -
`last_activity_date_early` - `max_daily_clicks_early` -
`avg_score_early` - `n_unique_activity_types_early` -
`total_clicks_early` - `n_unique_resources_early` -
`clicks_week_4_early`

Feature importance indicates how much a feature contributes to the
model; it does not establish causation. SHAP values describe the model's
contribution patterns for the sampled observations and should be
interpreted as model explanations, not causal effects.

## Fairness analysis (Fairlearn)

The notebook evaluates the tuned Random Forest predictions across
gender, region, and highest education level.

### Gender

-   Demographic Parity Difference: **0.0280**
-   Equalized Odds Difference: **0.0264**

### Region

-   Demographic Parity Difference: **0.1667**
-   Equalized Odds Difference: **0.2883**

The regional disparities are larger than the gender disparities in these
reported aggregate measures. This is a signal for further investigation,
not proof by itself that the model is fair or unfair. Group sample sizes
differ (for example, Ireland has 220 records, while Scotland has 682),
so subgroup metrics should be interpreted alongside sample counts and
uncertainty.

The notebook also calculates group metrics by education level and
creates recall visualizations for region and education. The
education-level metric table is displayed in the notebook, but its
numeric values are not preserved in the saved cell output.

## Technologies

-   Python
-   Apache Spark / PySpark
-   PySpark MLlib
-   SHAP
-   Fairlearn
-   pandas
-   NumPy
-   Matplotlib
-   Databricks

## Running the notebook

The notebook was developed for a Databricks environment and uses Spark,
Databricks tables, and Unity Catalog Volumes.

1.  Import `Machine_Learning.ipynb` into a Databricks workspace.
2.  Make the processed Parquet dataset available at the path expected by
    the notebook, or update the data-loading cell.
3.  Ensure the required Spark and Python libraries are available (`shap`
    and `fairlearn` are installed in the notebook).
4.  Review and update the Unity Catalog table and Volume paths to match
    your workspace.
5.  Run the notebook cells in order.

The notebook references these workspace locations: - Table:
`workspace.default.modeling_dataset_clean` - Temporary/model output
directory: `/Volumes/workspace/default/ml_temp/`

These paths are environment-specific and may need to be changed before
running in another workspace.

## Limitations and responsible use

-   The random train/test split is not a substitute for validation on
    later course presentations or future cohorts.
-   The reported dropout recall values show that a substantial share of
    actual dropout cases are not detected at the current threshold.
-   Group-level fairness metrics vary across regions; subgroup sizes and
    uncertainty should be examined before deployment.
-   Demographic attributes should be handled carefully and only used for
    legitimate auditing or modeling purposes under applicable
    institutional policy.
-   Predictions should support timely human intervention, not be used as
    the sole basis for punitive or high-impact decisions about students.
-   Feature importance and SHAP explanations describe model behavior,
    not causal relationships.
-   Before deployment, assess calibration, threshold choices, subgroup
    confidence intervals, data drift, privacy, and operational
    monitoring.

## Repository structure (suggested)

``` text
Student-Dropout-Prediction/
├── Machine_Learning.ipynb
├── README.md
├── data/
│   └── README.md              # Document dataset source; do not commit private student data
├── models/
│   └── README.md              # Document the approved model artifact location
├── evaluation/
│   ├── model_comparison.docx
│   ├── evaluation_metrics.docx
│   └── confusion_matrices.docx
├── explainability/
│   ├── shap_results.docx
│   └── shap_summary_plot.png
├── fairness/
│   └── fairlearn_analysis.docx
└── documentation/
    ├── model_saving_guide.docx
    └── handover_guide_for_aya.docx
```

Only add artifacts that actually exist. Do not commit student-level
data, credentials, access tokens, or other sensitive information.
