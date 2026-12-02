"""Validaciones de datos para el modelado de forecasting."""

import polars as pl

from retail_forecasting.config.settings import (
    ROLLING_WINDOWS,
    SALES_LAGS,
)


def validate_modeling_schema(
    lf: pl.LazyFrame,
) -> None:
    """Validar las columnas y tipos requeridos para modelado."""

    expected_schema: dict[str, pl.DataType] = {
        "date": pl.Date(),
        "store_nbr": pl.Int32(),
        "family": pl.String(),
        "sales": pl.Float64(),
        "onpromotion": pl.Int32(),
        "is_missing_date": pl.Boolean(),
        "year": pl.Int32(),
        "month": pl.Int32(),
        "day_of_month": pl.Int32(),
        "day_of_week": pl.Int32(),
        "day_of_year": pl.Int32(),
        "week_of_year": pl.Int32(),
        "quarter": pl.Int32(),
        "is_weekend": pl.Int32(),
    }

    for lag in SALES_LAGS:
        expected_schema[f"sales_lag_{lag}"] = pl.Float64()

    for window in ROLLING_WINDOWS:
        expected_schema[f"sales_rolling_mean_{window}"] = (
            pl.Float64()
        )
        expected_schema[f"sales_rolling_std_{window}"] = (
            pl.Float64()
        )

    actual_schema = lf.collect_schema()

    missing_columns = (
        set(expected_schema) - set(actual_schema)
    )

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    invalid_types = {
        column: (
            str(actual_schema[column]),
            str(expected_type),
        )
        for column, expected_type in expected_schema.items()
        if actual_schema[column] != expected_type
    }

    if invalid_types:
        raise ValueError(
            f"Tipos de datos incorrectos: {invalid_types}"
        )

def validate_modeling_data(
    lf: pl.LazyFrame,
) -> None:
    """Validar el contenido del dataset para forecasting."""

    validate_modeling_schema(lf)

    keys = ["date", "store_nbr", "family"]

    historical_features = [
        f"sales_lag_{lag}"
        for lag in SALES_LAGS
    ]

    for window in ROLLING_WINDOWS:
        historical_features.extend(
            [
                f"sales_rolling_mean_{window}",
                f"sales_rolling_std_{window}",
            ]
        )

    summary = lf.select(
        pl.len().alias("total_records"),

        pl.any_horizontal(
            pl.col(column).is_null()
            for column in keys
        ).sum().alias("null_keys"),

        pl.struct(keys)
        .is_duplicated()
        .sum()
        .alias("duplicate_keys"),

        pl.col("is_missing_date")
        .is_null()
        .sum()
        .alias("null_missing_flags"),

        (
            ~pl.col("is_missing_date")
            & (
                pl.col("sales").is_null()
                | ~pl.col("sales").is_finite()
                | (pl.col("sales") < 0)
            )
        ).sum().alias("invalid_sales"),

        (
            ~pl.col("is_missing_date")
            & (
                pl.col("onpromotion").is_null()
                | (pl.col("onpromotion") < 0)
            )
        ).sum().alias("invalid_promotions"),

        (
            pl.col("is_missing_date")
            & (
                pl.col("sales").is_not_null()
                | pl.col("onpromotion").is_not_null()
            )
        ).sum().alias("invalid_missing_dates"),

        pl.any_horizontal(
            (
                pl.col(column).is_not_null()
                & (
                    ~pl.col(column).is_finite()
                    | (pl.col(column) < 0)
                )
            )
            for column in historical_features
        ).sum().alias("invalid_historical_features"),

        (
            ~pl.col("is_missing_date")
        ).sum().alias("observed_records"),

    ).collect()

    results = summary.row(0, named=True)

    if results["total_records"] == 0:
        raise ValueError("El dataset de modelado está vacío")

    validations = {
        "null_keys": "Claves con valores nulos",
        "duplicate_keys": "Claves duplicadas",
        "null_missing_flags": "Indicadores de fecha nulos",
        "invalid_sales": "Ventas inválidas",
        "invalid_promotions": "Promociones inválidas",
        "invalid_missing_dates": "Fechas generadas inválidas",
        "invalid_historical_features": (
            "Características históricas inválidas"
        ),
    }

    for metric, message in validations.items():
        if results[metric] > 0:
            raise ValueError(
                f"{message}: {results[metric]}"
            )

    if results["observed_records"] == 0:
        raise ValueError("No existen observaciones reales")