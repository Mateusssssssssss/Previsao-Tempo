from unittest.mock import Mock

import pytest
from sqlalchemy import func, select

from weather_forecast_mlops.data.storage import ingest_window, load_history, observations, runs


def test_ingestion_is_idempotent_and_tracks_revisions(postgres, data_config, archive_payload):
    """Confere que repetir a coleta mantém as linhas e que mudanças incrementam a revisão."""
    client = Mock()
    client.get.return_value.json.return_value = archive_payload
    start, end = data_config.history_start, data_config.history_end
    assert ingest_window(postgres, client, data_config, start, end) == 3
    assert ingest_window(postgres, client, data_config, start, end) == 3
    with postgres.connect() as conn:
        assert conn.execute(select(observations.c.revision)).scalars().all() == [1, 1, 1]
        assert conn.scalar(select(func.count(runs.c.id))) == 2
        assert conn.scalar(select(func.count(func.distinct(runs.c.payload_hash)))) == 1

    archive_payload["daily"]["temperature_2m_max"][0] = 31.4
    ingest_window(postgres, client, data_config, start, end)
    assert load_history(postgres, data_config).iloc[0].temperature_2m_max == 31.4
    with postgres.connect() as conn:
        assert (
            conn.scalar(select(observations.c.revision).where(observations.c.valid_on == start))
            == 2
        )

    archive_payload["daily"]["temperature_2m_max"][0] = None
    with pytest.raises(ValueError):
        ingest_window(postgres, client, data_config, start, end)
    assert load_history(postgres, data_config).iloc[0].temperature_2m_max == 31.4
    with postgres.connect() as conn:
        failed = conn.execute(select(runs).where(runs.c.status == "failed")).one()
        assert failed.error_type == "ValueError"
