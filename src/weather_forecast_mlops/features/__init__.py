"""Features disponíveis na data de emissão simulada."""

import numpy as np
import pandas as pd

from weather_forecast_mlops.config import DataConfig

TARGET = "temperature_2m_max"
BASELINES = {"persistence": "max_latest", "seasonal_naive": "max_previous_year"}
FEATURES = (
    "max_latest",
    "max_week_before_latest",
    "max_mean_7d",
    "min_latest",
    "rain_sum_7d",
    "annual_sin",
    "annual_cos",
)


def build_examples(history: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Monta exemplos diários indexados pela data da máxima que será prevista.

    As defasagens combinam o horizonte de previsão com o atraso de publicação
    da ERA5. As janelas móveis terminam no último dia elegível. A saída inclui
    as features do modelo, as referências simples e os horários de emissão e corte.
    """
    if history.empty or not history.index.equals(
        pd.date_range(history.index[0], periods=len(history), name=history.index.name)
    ):
        raise ValueError("As features exigem uma série diária contínua em ordem crescente.")
    # O índice é a data alvo. Para chegar ao último dado conhecido, recua até a
    # emissão e depois aplica o atraso de publicação da reanálise.
    lag = config.availability_lag_days + config.horizon_days
    maximum = history[TARGET]
    # Seno e cosseno aproximam datas vizinhas na virada do ano.
    annual_angle = 2 * np.pi * (history.index.dayofyear - 1) / 365.2425
    issue_days = history.index - pd.Timedelta(days=config.horizon_days)
    issue_clock = pd.Timedelta(
        hours=config.issue_time.hour,
        minutes=config.issue_time.minute,
        seconds=config.issue_time.second,
        microseconds=config.issue_time.microsecond,
    )
    issued_at = (issue_days + issue_clock).tz_localize(config.timezone).tz_convert("UTC")
    examples = pd.DataFrame(
        {
            TARGET: maximum,
            "issued_at": issued_at,
            "feature_cutoff_at": issued_at,
            "last_reference_date": history.index - pd.Timedelta(days=lag),
            "max_latest": maximum.shift(lag),
            "max_week_before_latest": maximum.shift(lag + 7),
            "max_previous_year": maximum.reindex(
                history.index - pd.DateOffset(years=1)
            ).to_numpy(),
            "max_mean_7d": maximum.shift(lag).rolling(7).mean(),
            "min_latest": history["temperature_2m_min"].shift(lag),
            "rain_sum_7d": history["precipitation_sum"].shift(lag).rolling(7).sum(),
            "annual_sin": np.sin(annual_angle),
            "annual_cos": np.cos(annual_angle),
        },
        index=history.index.rename("target_date"),
    )
    # Apenas o início da série não possui a janela histórica completa.
    return examples.iloc[lag + 7 :]
