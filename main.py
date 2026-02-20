from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("house_price_model.pkl")

class HouseFeatures(BaseModel):
    OverallQual: int
    GrLivArea: float
    GarageCars: int
    TotalBsmtSF: float
    FullBath: int
    YearBuilt: int

@app.get("/")
def root():
    return {"message": "House Price Prediction API is running"}

# 预测接口
@app.post("/predict")
def predict(features: dict):
    input_df = pd.DataFrame([features])
    input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)
    prediction = model.predict(input_df)
    return {"predicted_price": float(prediction[0])}
