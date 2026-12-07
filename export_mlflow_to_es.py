import mlflow
from mlflow.tracking import MlflowClient
from elasticsearch import Elasticsearch, helpers
from datetime import datetime, timezone

MLFLOW_URI = "http://localhost:5000"
ES_URI = "http://localhost:9200"
INDEX_NAME = "mlflow-metrics"

client = MlflowClient(tracking_uri=MLFLOW_URI)
es = Elasticsearch(ES_URI)

def export_runs():
    actions = []

    if not es.ping():
        raise RuntimeError("Elasticsearch inaccessible")

    experiments = client.search_experiments()

    for experiment in experiments:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=1000
        )

        for run in runs:
            info = run.info
            params = run.data.params
            metrics = run.data.metrics

            start = info.start_time
            end = info.end_time

            document = {
                "@timestamp": datetime.fromtimestamp(
                    start / 1000, tz=timezone.utc
                ).isoformat() if start else datetime.now(timezone.utc).isoformat(),
                "run_id": info.run_id,
                "run_name": info.run_name or "",
                "experiment_id": info.experiment_id,
                "experiment_name": experiment.name,
                "status": info.status,
                "duration_seconds": (end - start) / 1000 if start and end else 0,
                "params": params,
                "metrics": metrics
            }

            if "accuracy" in metrics:
                document["metric_train_accuracy"] = metrics["accuracy"]
            if "prediction" in metrics:
                document["metric_prediction"] = metrics["prediction"]
            if "n_estimators" in params:
                document["param_n_estimators"] = params["n_estimators"]
            if "max_depth" in params:
                document["param_max_depth"] = params["max_depth"]

            actions.append({
                "_index": INDEX_NAME,
                "_id": info.run_id,
                "_source": document
            })

    if actions:
        success, errors = helpers.bulk(es, actions, raise_on_error=False)
        print(f"Documents envoyés : {success}")
        if errors:
            print("Erreurs :", errors)
    else:
        print("Aucune exécution MLflow trouvée.")

if __name__ == "__main__":
    export_runs()
