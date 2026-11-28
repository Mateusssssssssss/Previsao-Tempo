"""Deduplica incidentes de drift e dispara o CT do GitHub Actions."""

import os
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from hashlib import sha256

import requests
from sqlalchemy import Engine, select, text
from sqlalchemy.dialects.postgresql import insert

from weather_forecast_mlops.data.forecasts import drift_notifications


@dataclass(frozen=True)
class GitHubDispatch:
    repository: str
    token: str = field(repr=False)

    def start(self, event_id: str, version: str, window_end: date) -> None:
        url = f"https://api.github.com/repos/{self.repository}/actions/workflows/ct.yml/dispatches"
        try:
            response = requests.post(
                url,
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {self.token}",
                    "X-GitHub-Api-Version": "2026-03-10",
                },
                json={
                    "ref": "main",
                    "inputs": {
                        "event_id": event_id,
                        "model_version": version,
                        "window_end": window_end.isoformat(),
                    },
                },
                timeout=(5, 15),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("Falha de comunicação ao disparar o CT no GitHub.") from None
        if response.status_code not in (200, 204):
            raise RuntimeError(f"O GitHub recusou o disparo do CT. HTTP {response.status_code}.")


def github_from_env() -> GitHubDispatch | None:
    repository = os.getenv("WEATHER_DRIFT_GITHUB_REPOSITORY", "")
    token = os.getenv("WEATHER_DRIFT_GITHUB_TOKEN", "")
    if not repository and not token:
        return None
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not token:
        raise ValueError("Configure WEATHER_DRIFT_GITHUB_REPOSITORY e WEATHER_DRIFT_GITHUB_TOKEN.")
    return GitHubDispatch(repository, token)


def notify(
    engine: Engine,
    github: GitHubDispatch,
    *,
    location: str,
    version: str,
    window_end: date,
    status: str,
) -> str | None:
    if status not in {"ok", "drift"}:
        return None

    table = drift_notifications
    model = (table.c.location == location) & (table.c.model_version == version)
    query = select(table).where(model)
    lock = text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))")
    key = {"key": f"weather-drift:{location}:{version}"}

    with engine.begin() as connection:
        connection.execute(lock, key)
        previous = connection.execute(query).mappings().one_or_none()
        if previous is not None and window_end < previous["window_end"]:
            return None
        if previous is None or window_end > previous["window_end"]:
            started_on = delivered_at = None
            if status == "drift":
                started_on = window_end
                if previous is not None and previous["alert_started_on"] is not None:
                    started_on = previous["alert_started_on"]
                    delivered_at = previous["dispatched_at"]
            fields = {
                "window_end": window_end,
                "alert_started_on": started_on,
                "dispatched_at": delivered_at,
            }
            connection.execute(
                insert(table)
                .values(location=location, model_version=version, **fields)
                .on_conflict_do_update(
                    index_elements=[table.c.location, table.c.model_version], set_=fields
                )
            )

    if status == "ok":
        return None
    # O início já foi persistido. O próximo run retoma o mesmo evento após falha.
    with engine.begin() as connection:
        connection.execute(lock, key)
        incident = connection.execute(query).mappings().one()
        started_on = incident["alert_started_on"]
        if started_on is None or started_on > window_end or incident["dispatched_at"] is not None:
            return None
        event_id = sha256(f"{location}|{version}|{started_on.isoformat()}".encode()).hexdigest()
        github.start(event_id, version, started_on)
        connection.execute(table.update().where(model).values(dispatched_at=datetime.now(UTC)))
    return event_id
