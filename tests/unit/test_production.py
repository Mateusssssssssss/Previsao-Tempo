import pytest
from weather_forecast_mlops.modeling.production import load_approved

def test_unapproved_model_is_not_loaded(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_approved(tmp_path)
