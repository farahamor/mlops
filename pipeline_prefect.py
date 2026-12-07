import subprocess
from prefect import flow, task

@task
def check_api():
    print("Verification de l'API Docker...")
    result = subprocess.run(
        ["curl", "-f", "http://localhost:8000/"],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError("L'API Docker ne repond pas")

    print("API accessible :", result.stdout)

@flow(name="ml-api")
def api():
    check_api()

if __name__ == "__main__":
    api()
