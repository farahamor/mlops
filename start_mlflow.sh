#!/bin/bash

source venv/bin/activate

mlflow ui \
  --host 0.0.0.0 \
  --port 5000
