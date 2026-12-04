"""Alineación de ventas reales y pronósticos."""

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)

PREDICTION_COLUMN = "prediction"


def _validate_frame(
    df: pl.DataFrame,
    value_column: str,
    name: str,
) -> None:
    """Validar claves y valores de un conjunto de evaluación."""

    keys = [DATE_COLUMN, *SERIES_COLUMNS]

    required_columns = {
        *keys,
        value_column,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes en {name}: "
            f"{sorted(missing_columns)}"
        )

    if df.is_empty():
        raise ValueError(
            f"El conjunto {name} está vacío"
        )

    if df.schema[DATE_COLUMN] != pl.Date:
        raise ValueError(
            f"La fecha en {name} debe ser de tipo Date"
        )

    if df.select(keys).null_count().sum_horizontal().item():
        raise ValueError(
            f"Claves nulas en {name}"
        )

    if df.select(keys).is_duplicated().any():
        raise ValueError(
            f"Claves duplicadas en {name}"
        )

    if not df.schema[value_column].is_numeric():
        raise ValueError(
            f"La columna {value_column} debe ser numérica"
        )

    invalid_values = df.filter(
        pl.col(value_column).is_null()
        | ~pl.col(value_column).is_finite()
        | (pl.col(value_column) < 0)
    )

    if not invalid_values.is_empty():
        raise ValueError(
            f"Valores inválidos en {name}: "
            f"{invalid_values.height}"
        )


def align_predictions(
    actual: pl.DataFrame,
    predictions: pl.DataFrame,
) -> pl.DataFrame:
    """Alinear ventas reales y pronósticos por claves."""

    _validate_frame(
        df=actual,
        value_column=TARGET_COLUMN,
        name="ventas reales",
    )

    _validate_frame(
        df=predictions,
        value_column=PREDICTION_COLUMN,
        name="pronósticos",
    )

    keys = [DATE_COLUMN, *SERIES_COLUMNS]

    for key in keys:
        if actual.schema[key] != predictions.schema[key]:
            raise ValueError(
                f"Tipos incompatibles para la clave {key}"
            )

    actual_keys = actual.select(keys)

    prediction_keys = predictions.select(keys)

    missing_predictions = actual_keys.join(
        prediction_keys,
        on=keys,
        how="anti",
    )

    if not missing_predictions.is_empty():
        raise ValueError(
            "Pronósticos faltantes: "
            f"{missing_predictions.height}"
        )

    extra_predictions = prediction_keys.join(
        actual_keys,
        on=keys,
        how="anti",
    )

    if not extra_predictions.is_empty():
        raise ValueError(
            "Pronósticos adicionales: "
            f"{extra_predictions.height}"
        )

    return (
        actual
        .select(
            *keys,
            pl.col(TARGET_COLUMN).cast(pl.Float64),
        )
        .join(
            predictions.select(
                *keys,
                pl.col(PREDICTION_COLUMN).cast(pl.Float64),
            ),
            on=keys,
            how="inner",
            validate="1:1",
        )
        .sort([*SERIES_COLUMNS, DATE_COLUMN])
    )