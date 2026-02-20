# House Price Prediction API

## Description
This project implements a machine learning model for house price prediction and deploys it as a REST API using FastAPI, Docker, and Google Cloud Run.

The goal is to demonstrate the full machine learning lifecycle from data preprocessing to cloud deployment.

---

## Dataset
The dataset used is:
House Prices - Advanced Regression Techniques (Kaggle)

The task is a regression problem to predict the house sale price based on various features such as size, quality, and location.

---

## Model Development
Two models were trained and evaluated:

- Linear Regression (baseline)
- Random Forest Regressor (final model)

Evaluation metrics:
- MAE
- RMSE
- R²

Random Forest achieved better performance and was selected for deployment.

---

## Preprocessing
The preprocessing pipeline includes:

- Missing value handling (median for numerical, most frequent for categorical)
- Feature scaling using StandardScaler
- One-hot encoding for categorical variables

The full pipeline was saved using joblib and reused during inference.

---

## Deployment Architecture
The system architecture includes:

User → FastAPI → ML Model → Prediction

Technologies used:
- FastAPI (API)
- Docker (containerization)
- Google Cloud Run (deployment)
- Artifact Registry (image storage)

---

## API Usage

Endpoint:
POST /predict

Example request:

```json
{
    "feature1": 100,
    "feature2": 3
}
