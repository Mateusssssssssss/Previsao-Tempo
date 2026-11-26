import pytest

from weather_forecast_mlops.data.open_meteo import parse_daily, request_parameters


def test_parse_complete_era5_response(data_config, archive_payload):
    """Verifica a conversão da resposta diária ERA5 em observações meteorológicas."""
    start, end = data_config.history_start, data_config.history_end
    rows = parse_daily(archive_payload, data_config, start, end)
    assert rows[0].valid_on == start
    assert rows[-1].valid_on == end
    assert rows[1].precipitation_sum == 12.7
    assert request_parameters(data_config, start, end)["models"] == "era5"


@pytest.mark.parametrize(
    ("section", "key", "replacement", "message"),
    [
        ("daily", "time", ["2020-01-01", "2020-01-01", "2020-01-03"], "datas faltantes"),
        ("daily", "temperature_2m_max", [31, None, 32], "não numérico"),
        ("daily", "precipitation_sum", [0, float("inf"), 1], "não numérico"),
        ("daily", "temperature_2m_max", [31, 15, 32], "faixa plausível"),
        ("daily_units", "temperature_2m_max", "°F", "Unidades"),
    ],
)
def test_invalid_archive_batch(data_config, archive_payload, section, key, replacement, message):
    """Verifica a rejeição de respostas fora do contrato da Open-Meteo."""
    archive_payload[section][key] = replacement
    with pytest.raises(ValueError, match=message):
        parse_daily(
            archive_payload, data_config, data_config.history_start, data_config.history_end
        )
