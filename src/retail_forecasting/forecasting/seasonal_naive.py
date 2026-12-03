"""Modelo baseline Seasonal Naive para forecasting."""

from datetime import date, timedelta

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    FORECAST_HORIZON,
    SEASONAL_PERIOD,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)

PREDICTION_COLUMN = "prediction"


def seasonal_naive_forecast(
    train: pl.DataFrame,
    forecast_origin: date,
    horizon: int = FORECAST_HORIZON,
    seasonal_period: int = SEASONAL_PERIOD,
) -> pl.DataFrame:
    """Generar pronósticos utilizando ciclos estacionales históricos."""

    if horizon <= 0:
        raise ValueError(
            "El horizonte debe ser positivo"
        )

    if seasonal_period <= 0:
        raise ValueError(
            "El periodo estacional debe ser positivo"
        )

    required_columns = {
        DATE_COLUMN,
        *SERIES_COLUMNS,
        TARGET_COLUMN,
    }

    missing_columns = (
        required_columns - set(train.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    if train.is_empty():
        raise ValueError(
            "El histórico de entrenamiento está vacío"
        )

    if train.schema[DATE_COLUMN] != pl.Date:
        raise ValueError(
            "La columna de fecha debe ser de tipo Date"
        )

    keys = [*SERIES_COLUMNS, DATE_COLUMN]

    if train.select(keys).null_count().sum_horizontal().item():
        raise ValueError(
            "El histórico contiene claves nulas"
        )

    if train.select(keys).is_duplicated().any():
        raise ValueError(
            "El histórico contiene claves duplicadas"
        )

    if train.filter(
        pl.col(DATE_COLUMN) > forecast_origin
    ).height > 0:
        raise ValueError(
            "El histórico contiene fechas posteriores al origen"
        )

    history = train.select(
        DATE_COLUMN,
        *SERIES_COLUMNS,
        pl.col(TARGET_COLUMN).cast(pl.Float64),
    )

    invalid_sales = history.filter(
        pl.col(TARGET_COLUMN).is_null()
        | ~pl.col(TARGET_COLUMN).is_finite()
        | (pl.col(TARGET_COLUMN) < 0)
    )

    if not invalid_sales.is_empty():
        raise ValueError(
            "El histórico contiene ventas inválidas"
        )

    epoch = date(1970, 1, 1)

    seasonal_expression = (
        (pl.col(DATE_COLUMN) - pl.lit(epoch))
        .dt.total_days()
        % seasonal_period
    ).alias("_seasonal_position")

    seasonal_history = history.with_columns(
        seasonal_expression
    )

    seasonal_keys = [
        *SERIES_COLUMNS,
        "_seasonal_position",
    ]

    latest_seasonal_values = (
        seasonal_history
        .sort(DATE_COLUMN)
        .group_by(seasonal_keys)
        .agg(
            pl.col(TARGET_COLUMN)
            .last()
            .alias(PREDICTION_COLUMN)
        )
    )

    future_dates = pl.DataFrame(
        {
            DATE_COLUMN: [
                forecast_origin + timedelta(days=day)
                for day in range(1, horizon + 1)
            ]
        }
    ).with_columns(seasonal_expression)

    series = history.select(
        SERIES_COLUMNS
    ).unique()

    future_grid = series.join(
        future_dates,
        how="cross",
    )

    predictions = future_grid.join(
        latest_seasonal_values,
        on=seasonal_keys,
        how="left",
        validate="m:1",
    )

    if predictions[PREDICTION_COLUMN].null_count() > 0:
        raise ValueError(
            "Histórico estacional insuficiente para pronosticar"
        )

    return (
        predictions
        .select(
            DATE_COLUMN,
            *SERIES_COLUMNS,
            PREDICTION_COLUMN,
        )
        .sort([*SERIES_COLUMNS, DATE_COLUMN])
    )