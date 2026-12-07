import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://host.docker.internal:5000")

from fastapi import FastAPI
from pydantic import BaseModel

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =========================
# FASTAPI
# =========================

app = FastAPI(
    title="ML Prediction API + MLflow",
    description="API de prédiction avec suivi MLflow",
    version="1.0"
)


# =========================
# MODELE
# =========================

model = None


# =========================
# DONNEES D'ENTREE
# =========================

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# =========================
# ENTRAINEMENT + MLFLOW
# =========================

def train_model():

    global model

    data = load_iris()

    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    n_estimators = 100

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )

    with mlflow.start_run():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        mlflow.log_param(
            "n_estimators",
            n_estimators
        )

        mlflow.log_metric(
            "accuracy",
            accuracy
        )

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print("================================")
        print("Modèle entraîné avec succès")
        print(f"Accuracy : {accuracy:.4f}")
        print("Modèle enregistré dans MLflow")
        print("================================")


# =========================
# DEMARRAGE
# =========================

@app.on_event("startup")
def startup_event():

    train_model()


# =========================
# ROUTES FASTAPI
# =========================

@app.get("/")
def home():

    return {
        "message": "ML Prediction API is running",
        "mlflow": "enabled"
    }


@app.post("/predict")
def predict(data: IrisInput):

    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = model.predict(features)

    class_names = [
        "setosa",
        "versicolor",
        "virginica"
    ]

    return {
        "prediction": int(prediction[0]),
        "class": class_names[prediction[0]]
    }


# =========================
# EXECUTION DIRECTE
# =========================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "model_pipeline:app",
        host="0.0.0.0",
        port=8000
    )
