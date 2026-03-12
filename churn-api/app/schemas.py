"""
app/schemas.py — Request & Response schemas
Pydantic validation — rejects bad input before it hits the model
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime


class PredictionRequest(BaseModel):
    tenure:             int   = Field(..., ge=0, le=100,   description="Months as customer")
    MonthlyCharges:     float = Field(..., ge=0, le=200,   description="Monthly bill ($)")
    TotalCharges:       float = Field(..., ge=0,            description="Total charges ($)")
    Contract:           str   = Field(...,                  description="Month-to-Month | One Year | Two Year")
    PaymentMethod:      str   = Field(...,                  description="Payment method")
    InternetService:    str   = Field(...,                  description="Fiber Optic | DSL | No")
    OnlineSecurity:     str   = Field("No",                 description="Yes | No")
    TechSupport:        str   = Field("No",                 description="Yes | No")
    PaperlessBilling:   int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    SeniorCitizen:      int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    Partner:            int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    Dependents:         int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    PhoneService:       int   = Field(1, ge=0, le=1,       description="1 = Yes, 0 = No")
    MultipleLines:      int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    StreamingTV:        int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    StreamingMovies:    int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    DeviceProtection:   int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")
    OnlineBackup:       int   = Field(0, ge=0, le=1,       description="1 = Yes, 0 = No")

    @validator("Contract")
    def validate_contract(cls, v):
        valid = ["Month-to-Month", "One Year", "Two Year"]
        if v not in valid:
            raise ValueError(f"Contract must be one of {valid}")
        return v

    @validator("InternetService")
    def validate_internet(cls, v):
        valid = ["Fiber Optic", "DSL", "No"]
        if v not in valid:
            raise ValueError(f"InternetService must be one of {valid}")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "tenure": 3,
                "MonthlyCharges": 85.5,
                "TotalCharges": 256.5,
                "Contract": "Month-to-Month",
                "PaymentMethod": "Electronic Check",
                "InternetService": "Fiber Optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaperlessBilling": 1,
                "SeniorCitizen": 0,
                "Partner": 0,
                "Dependents": 0,
                "PhoneService": 1,
                "MultipleLines": 0,
                "StreamingTV": 1,
                "StreamingMovies": 0,
                "DeviceProtection": 0,
                "OnlineBackup": 0,
            }
        }


class PredictionResponse(BaseModel):
    prediction_id:      str
    churn_probability:  float = Field(..., description="Probability of churn 0-1")
    churn_prediction:   bool  = Field(..., description="True = likely to churn")
    risk_level:         str   = Field(..., description="LOW | MEDIUM | HIGH")
    top_risk_factors:   List[str]
    confidence:         str
    recommendation:     str
    timestamp:          str


class BatchRequest(BaseModel):
    customers: List[PredictionRequest] = Field(..., min_items=1, max_items=1000)


class BatchPrediction(BaseModel):
    customer_index:     int
    prediction_id:      str
    churn_probability:  float
    churn_prediction:   bool
    risk_level:         str
    recommendation:     str


class BatchResponse(BaseModel):
    total_customers:    int
    predicted_churners: int
    churn_rate:         float
    high_risk_count:    int
    predictions:        List[BatchPrediction]
    processing_time_ms: float
