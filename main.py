from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from typing import List

# Load model on startup
model = joblib.load('model.pkl')

# Species mapping
species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

# Initialize FastAPI app
app = FastAPI(title='Iris Classification API', description='API for Iris species prediction')

# Input schema
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str  # Species name
    confidence: float = None  # Max probability (bonus)

@app.get('/')
def health_check():
    return {'status': 'healthy', 'message': 'Iris Classification API is running'}

@app.post('/predict', response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        # Convert input to numpy array
        features = np.array([[input_data.sepal_length, input_data.sepal_width,
                              input_data.petal_length, input_data.petal_width]])
        # Predict
        pred_prob = model.predict_proba(features)[0]
        prediction = model.predict(features)[0]
        species = species_map.get(prediction, 'unknown')
        confidence = float(np.max(pred_prob))
        return PredictionOutput(prediction=species, confidence=confidence)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get('/model-info')
def model_info():
    return {
        'model_type': 'LogisticRegression',
        'problem_type': 'classification',
        'features': ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    }