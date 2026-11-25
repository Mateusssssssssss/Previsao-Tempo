"""Loader do flavor pyfunc incluído no pacote MLflow do XGBoost."""

import joblib


def _load_pyfunc(data_path):
    return joblib.load(data_path)["pipeline"]
