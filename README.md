# Customer Churn Prediction

A machine learning project for predicting customer churn in a telecommunications company, with a focus on **cost-sensitive classification and decision threshold optimization**.

The project explores multiple classification algorithms, evaluates their performance under an asymmetric misclassification cost structure, and selects a model based on business-oriented validation costs. It also includes a prediction API built with FastAPI.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Workflow](#project-workflow)
- [Models](#models)
- [Cost-Sensitive Threshold Optimization](#cost-sensitive-threshold-optimization)
- [Model Evaluation](#model-evaluation)
- [Results](#results)
- [API](#api)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Testing](#testing)
- [Technologies](#technologies)

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave allows companies to take proactive retention measures.

The objective of this project is to develop a machine learning pipeline that predicts whether a customer will churn based on demographic information, subscribed services, account details, and billing information.

Rather than relying solely on conventional classification metrics, this project incorporates business considerations into model selection by assigning different costs to False Negatives and False Positives.

## Problem Statement

The dataset contains customer information from a telecommunications company, with the target variable `Churn` indicating whether a customer has discontinued the service.

The main challenge is that different prediction errors have different business consequences:

- **False Negative (FN):** A customer who will churn is incorrectly classified as staying. This may result in a lost customer and missed retention opportunities.
- **False Positive (FP):** A customer who will stay is incorrectly classified as churning. This may result in unnecessary retention expenses.

Since missing a customer who is about to churn is considered more costly, the project assigns a higher penalty to False Negatives.

The objective is therefore to minimize the total misclassification cost rather than simply maximize accuracy.

## Project Workflow

The project follows a structured machine learning workflow:

1. **Data Loading:** Load the Telco Customer Churn dataset.
2. **Data Preprocessing:** Remove irrelevant customer identifiers and handle missing values in `TotalCharges`.
3. **Data Splitting:** Divide the dataset into training, validation, and test sets using stratified sampling.
4. **Feature Encoding:** Apply One-Hot Encoding to categorical features while preserving numerical features.
5. **Model Training:** Train and compare multiple classification algorithms.
6. **Threshold Optimization:** Find the decision threshold that minimizes business-defined classification costs using the validation set.
7. **Model Evaluation:** Evaluate each trained model on the independent test set.
8. **Model Persistence:** Save the selected model and its corresponding decision threshold.
9. **API Development:** Expose the prediction functionality through a FastAPI endpoint.

### Data Splitting

The dataset is divided into three subsets:

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Stratified sampling is used to preserve the target class distribution across all three subsets.

The validation set is used for decision threshold optimization, while the test set is reserved for final model evaluation.

## Models

Four classification algorithms are implemented and compared against a Dummy Classifier baseline.

| Model | Description |
|---|---|
| Dummy Classifier | Baseline using the most frequent class |
| Logistic Regression | Linear classification model |
| Random Forest | Ensemble of decision trees |
| K-Nearest Neighbors (KNN) | Distance-based classification |
| XGBoost | Gradient boosting-based classification |

Scikit-learn Pipelines are used to combine preprocessing and model training.

One-Hot Encoding is applied to categorical features. StandardScaler is additionally used for Logistic Regression and KNN, while tree-based models operate without feature scaling.

## Cost-Sensitive Threshold Optimization

A default classification threshold of 0.5 is not necessarily optimal for business applications.

Instead of using the default threshold, this project searches for an optimal decision threshold using validation-set prediction probabilities.

The cost function is defined as:

\[
Total\ Cost = (FN \times C_{FN}) + (FP \times C_{FP})
\]

Where:

- \(FN\): Number of False Negatives
- \(FP\): Number of False Positives
- \(C_{FN}\): Cost assigned to False Negatives
- \(C_{FP}\): Cost assigned to False Positives

The cost configuration used in this project is:

| Error Type | Assigned Cost |
|---|---:|
| False Negative | 100 |
| False Positive | 30 |

The optimization process evaluates 101 candidate thresholds between 0 and 1, selecting the threshold that produces the lowest total validation cost.

The optimized threshold is then used for final evaluation on the test set.

**Important:** Threshold optimization is performed exclusively on the validation set to avoid using test data for model selection.

## Model Evaluation

The models are evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Precision | Measures how many predicted churn cases are actually churn cases. |
| Recall | Measures how many actual churn cases are successfully identified. |
| F1-Score | Balances precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between classes. |
| PR-AUC | Evaluates the precision-recall trade-off, particularly useful for imbalanced classification. |
| Total Cost | Measures the business-defined cost of classification errors. |

In addition to these metrics, the confusion matrix is used to examine the distribution of True Positives, True Negatives, False Positives, and False Negatives.

## Results

The following results are obtained from the saved test evaluation reports using the optimized validation thresholds.

| Model | Threshold | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.26 | 0.5105 | 0.7794 | 0.6169 | 0.8448 | 0.6572 | 12,500 |
| Random Forest | 0.24 | 0.4865 | 0.7722 | 0.5970 | 0.8155 | 0.6187 | 13,270 |
| KNN | 0.21 | 0.4743 | 0.7224 | 0.5726 | 0.7729 | 0.4976 | 14,550 |
| XGBoost | 0.23 | 0.4924 | 0.8114 | 0.6129 | 0.8347 | 0.6599 | **12,350** |

### Key Observations

- XGBoost achieves the lowest test misclassification cost among the evaluated models.
- XGBoost also achieves the highest recall (81.14%), identifying a larger proportion of customers who actually churn.
- Logistic Regression achieves the highest ROC-AUC (0.8448).
- XGBoost achieves the highest PR-AUC (0.6599).

These results demonstrate why evaluating classification models using business-oriented cost functions can provide a different perspective from relying exclusively on conventional performance metrics.

*Note: The model selection process uses validation costs. The table above reports test-set results and should not be interpreted as the model-selection procedure.*

## API

A REST API is implemented using FastAPI to make churn predictions for individual customers.

The API accepts customer information, validates the input using Pydantic, and returns:

- Predicted churn status (`Yes` or `No`).
- Churn probability.
- Decision threshold used for classification.

### Input Feature Engineering

The API accepts the customer's actual age (`age`) instead of requiring users to provide the `SeniorCitizen` feature directly.

Since the original dataset represents `SeniorCitizen` as a binary feature (0 or 1), the API derives this feature automatically from the provided age.

The transformation is defined as follows:

- `SeniorCitizen = 1` if age is 65 or older.
- `SeniorCitizen = 0` otherwise.

This approach keeps feature engineering on the server side, simplifies the API input requirements, and prevents users from having to understand the dataset's internal feature representation.

The derived feature is then passed to the trained ML pipeline for prediction.

### Endpoint

`POST /prediction`

Example request:

```json
{
    "gender": "Male",
    "age": 45,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0
}
```

Example response:

```json
{
    "prediction": "Yes",
    "churn_probability": 0.78,
    "threshold": 0.23
}
```

The response values above are illustrative.

## Project Structure

```text
churn_detection/
│
├── Data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── app/
│   ├── main.py
│   ├── preprocessing.py
│   └── schemas.py
│
├── model/
│   └── XGB.joblib
│
│
├── results/
│   ├── test/
│   │   ├── KNN.json
│   │   ├── Logistic Regression.json
│   │   ├── Random Forest.json
│   │   └── XGB.json
│   │
│   └── visualization/
│
├── src/
│   ├── data/
│   │   ├── load.py
│   │   ├── data_processing.py
│   │   ├── encoding.py
│   │   └── split.py
│   │
│   ├── evaluation/
│   │   ├── evaluation.py
│   │   └── threshold_optimizer.py
│   │
│   ├── model/
│   │   └── train.py
│   │
│   ├── pipeline/
│   │   └── data_pipeline.py
│   │
│   └── main.py
│
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_data_pipeline.py
│   ├── test_data_processing.py
│   ├── test_encoding.py
│   ├── test_evaluation.py
│   ├── test_main.py
│   ├── test_model.py
│   ├── test_persistence.py
│   ├── test_split.py
│   └── test_threshold_optimizer.py
│
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone://github.com/Radin2142/customer-churn-prediction.git
cd customer-churn-prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### 1. Train and Evaluate Models

From the project root:

```bash
cd src
python main.py
```

This executes the training pipeline, optimizes decision thresholds using validation data, evaluates models on the test set, and saves the selected model artifact.

### 2. Run the API

From the project root:

```bash
cd app
uvicorn main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

## Testing

The project includes unit and integration tests written with Pytest.

Tests cover:

- Data preprocessing
- Feature encoding
- Data splitting
- Data pipeline
- Model training
- Threshold optimization
- Model evaluation
- Model persistence
- API endpoints

Run the test suite from the project root:

```bash
pytest -v
```

Run a specific test module:

```bash
pytest -v tests/test_threshold_optimizer.py
```

## Technologies

- **Python** – Core programming language
- **Pandas & NumPy** – Data manipulation and numerical computing
- **Scikit-learn** – Preprocessing, classification pipelines, and evaluation
- **XGBoost** – Gradient boosting classification
- **FastAPI** – REST API development
- **Pydantic** – Input validation and data schemas
- **Joblib** – Model persistence
- **Pytest** – Automated testing
- **Jupyter Notebook** – Exploratory data analysis and visualization

---

**Project Focus:** Machine Learning Engineering, Classification, Cost-sensitive Learning, Decision Threshold Optimization, Model Evaluation, and API Development.