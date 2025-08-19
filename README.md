# ML Model Inference with FastAPI Assignment

## Selected Problem
Option A: Iris Flower Classification
- Dataset: Built-in scikit-learn Iris dataset.
- Goal: Predict iris species (setosa, versicolor, virginica) using sepal length, sepal width, petal length, petal width.

## Model Choice Justification
- Model: LogisticRegression
- Reason: Simple, interpretable, achieves ~100% accuracy on linearly separable Iris data.
- Evaluation: Accuracy on 20% test split (~100%).

## API Usage Examples
Run: `uvicorn main:app --reload`
Docs: http://localhost:8000/docs

- GET /: `{"status": "healthy", "message": "Iris Classification API is running"}`
- GET /model-info: `{"model_type": "LogisticRegression", "problem_type": "classification", "features": [...]}`

- POST /predict:
  - Example 1: `{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}`
    - Response: `{"prediction": "setosa", "confidence": 0.99}`
  - Example 2: `{"sepal_length": 7.0, "sepal_width": 3.2, "petal_length": 4.7, "petal_width": 1.4}`
    - Response: `{"prediction": "versicolor", "confidence": 0.96}`

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Train model (if needed): `python train_model.py`
3. Run API: `uvicorn main:app --reload`
4. Test: Visit http://localhost:8000/docs

## Assumptions/Limitations
- Inputs: Positive floats (no range validation beyond type).
- No preprocessing: Features are similar in scale.
- Confidence: Max probability from predict_proba.
- Limitation: Small dataset; real-world use needs more data.