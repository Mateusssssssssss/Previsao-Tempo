"""Loader do flavor pyfunc incluído no pacote MLflow do XGBoost."""

import joblib


def _load_pyfunc(data_path):
    """Devolve ao MLflow o pipeline contido no pacote Joblib gerado pelo treino."""
    return joblib.load(data_path)["pipeline"]
