
# This file creates a FastAPI application and loads the trained patent classification model.

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
# This imports the patent similarity API router.
from backend.routes.similarity import router as similarity_router
# Import the technology trend API router.
from backend.routes.trend import router as trend_router
# Import the innovation landscape API router.
from backend.routes.innovation import router as innovation_router


# Find the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the saved advanced ML pipeline.
MODEL_PATH = PROJECT_ROOT / "models" / "advanced_tfidf_svm_pipeline.joblib"


# Load the trained model.
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# Create the FastAPI application.
app = FastAPI(
    title="Patent & Innovation Intelligence System",
    description="API for patent CPC classification.",
    version="1.0.0"
)

# Register the innovation landscape API endpoint.
app.include_router(innovation_router)

# Register the technology trend API.
app.include_router(trend_router)
# This registers the patent similarity endpoint.
app.include_router(similarity_router)

# Define the structure of incoming patent data.
class PatentRequest(BaseModel):

    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)


# Define the home endpoint.
@app.get("/")
def home():

    return {
        "message": "Patent Intelligence API is running!"
    }


# Check whether the API and model are ready.
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Predict the CPC category of a patent.
@app.post("/predict-cpc")
def predict_cpc(patent: PatentRequest):

    try:

        # Combine title and abstract like the training dataset.
        patent_text = (
            patent.title.strip() + " " +
            patent.abstract.strip()
        )

        # Generate the CPC category prediction.
        prediction = model.predict([patent_text])[0]

        return {
            "title": patent.title,
            "predicted_cpc": str(prediction),
            "message": "Patent classification successful!"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
