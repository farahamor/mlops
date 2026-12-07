import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Données
data = load_iris()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Versions du modèle
versions = [
    {
        "version": "V1",
        "n_estimators": 50,
        "max_depth": None
    },
    {
        "version": "V2",
        "n_estimators": 100,
        "max_depth": None
    },
    {
        "version": "V3",
        "n_estimators": 200,
        "max_depth": 10
    },
    {
        "version": "V4",
        "n_estimators": 300,
        "max_depth": 10
    }
]

best_accuracy = 0
best_version = None

for config in versions:

    model = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        random_state=42
    )

    with mlflow.start_run(run_name=config["version"]):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        # Paramètres
        mlflow.log_param(
            "version",
            config["version"]
        )

        mlflow.log_param(
            "n_estimators",
            config["n_estimators"]
        )

        mlflow.log_param(
            "max_depth",
            config["max_depth"]
        )

        # Métrique
        mlflow.log_metric(
            "accuracy",
            accuracy
        )

        # Modèle
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree"
            ]
        )

        print("--------------------------------")
        print(f"Version : {config['version']}")
        print(f"n_estimators : {config['n_estimators']}")
        print(f"max_depth : {config['max_depth']}")
        print(f"Accuracy : {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_version = config["version"]

print("\n================================")
print("MEILLEURE VERSION")
print("================================")
print(f"Version : {best_version}")
print(f"Accuracy : {best_accuracy:.4f}")
