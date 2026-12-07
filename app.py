from fastapi import FastAPI

app = FastAPI(
    title="ML Prediction API",
    description="API de prédiction Machine Learning",
    version="1.0"
)

@app.get("/")
def home():
    return {"message": "ML Prediction API is running"}

@app.post("/predict")
def predict(data: dict):
    return {
        "prediction": "test",
        "input": data
    }
