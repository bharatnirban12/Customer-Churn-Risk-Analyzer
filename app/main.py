import sys
import os

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal
from datetime import datetime

from src.pipeline.prediction_pipeline import PredictionPipeline
from src.utils.logger import logging


# REQUEST SCHEMA
class CustomerData(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["Fiber optic", "DSL", "No"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    OnlineBackup: Literal["No", "Yes", "No internet service"]
    DeviceProtection: Literal["No", "Yes", "No internet service"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    StreamingTV: Literal["No", "Yes", "No internet service"]
    StreamingMovies: Literal["No", "Yes", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check",
                            "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float
    TotalCharges: float


# Load pipeline lazily
pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    try:
        pipeline = PredictionPipeline()
        logging.info("Model pipeline loaded successfully on startup.")
    except Exception as e:
        logging.error(f"Failed to load model pipeline: {e}")
        pipeline = None
    yield

# APP INIT
app = FastAPI(title="Customer Churn Prediction API", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"], # Restricted to Streamlit frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# HEALTH CHECK
@app.get("/health")
def health():
    return {
        "status": "healthy" if pipeline is not None else "degraded",
        "model_loaded": pipeline is not None,
        "timestamp": str(datetime.now())
    }

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}


# PREDICTION ENDPOINT
@app.post("/predict")
def predict(data: CustomerData):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not available. Please check the server logs.")
    
    try:
        request_time = datetime.now()

        logging.info(f"Request received at {request_time}")
        logging.info(f"Input Data: {data.model_dump()}")

        result = pipeline.predict(data.model_dump())

        logging.info(f"Prediction Output: {result}")

        return {
            "success": True,
            "timestamp": str(request_time),
            "data": result
        }

    except Exception as e:
        logging.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))