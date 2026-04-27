import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_home():
    """Verify that the home endpoint returns 200 and the correct message."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Churn Prediction API is running"}

def test_predict_validation_error():
    """Verify that passing an invalid categorical value (e.g. gender: Banana) returns a 422 error."""
    payload = {
        "gender": "Banana",  # Invalid, must be "Male" or "Female"
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 50.0,
        "TotalCharges": 600.0
    }
    
    response = client.post("/predict", json=payload)
    
    assert response.status_code == 422
    assert "gender" in response.text
