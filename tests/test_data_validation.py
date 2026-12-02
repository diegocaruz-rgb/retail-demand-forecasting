"""Pruebas del módulo de validación para forecasting."""

from datetime import date

import polars as pl
import pytest

from retail_forecasting.config.settings import (
    ROLLING_WINDOWS,
    SALES_LAGS,
)
from retail_forecasting.forecasting.data_validation import (
    validate_modeling_data,
    validate_modeling_schema,
)


@pytest.fixture
def datos_validos() -> pl.LazyFrame:
    """Construir un dataset válido para modelado."""

    df = pl.DataFrame(
        {
            "date": [
                date(2017, 1, 1),
                date(2017, 1, 2),
                date(2017, 1, 3),
            ],
            "store_nbr": [3, 3, 3],
            "family": ["DAIRY", "DAIRY", "DAIRY"],
            "sales": [100.0, 200.0, 300.0],
            "onpromotion": [0, 1, 2],
            "is_missing_date": [False, False, False],
            "year": [2017, 2017, 2017],
            "month": [1, 1, 1],
            "day_of_month": [1, 2, 3],
            "day_of_week": [6, 0, 1],
            "day_of_year": [1, 2, 3],
            "week_of_year": [52, 1, 1],
            "quarter": [1, 1, 1],
            "is_weekend": [1, 0, 0],
        },
        schema_overrides={
            "store_nbr": pl.Int32,
            "onpromotion": pl.Int32,
            "year": pl.Int32,
            "month": pl.Int32,
            "day_of_month": pl.Int32,
            "day_of_week": pl.Int32,
            "day_of_year": pl.Int32,
            "week_of_year": pl.Int32,
            "quarter": pl.Int32,
            "is_weekend": pl.Int32,
        },
    )

    expressions: list[pl.Expr] = []

    for lag in SALES_LAGS:
        expressions.append(
            pl.lit(100.0).alias(f"sales_lag_{lag}")
        )

    for window in ROLLING_WINDOWS:
        expressions.extend(
            [
                pl.lit(100.0).alias(
                    f"sales_rolling_mean_{window}"
                ),
                pl.lit(10.0).alias(
                    f"sales_rolling_std_{window}"
                ),
            ]
        )

    return df.with_columns(expressions).lazy()


def test_valid_schema(
    datos_validos: pl.LazyFrame,
) -> None:
    validate_modeling_schema(datos_validos)


@pytest.mark.parametrize(
    "column",
    [
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion",
        "is_missing_date",
        "day_of_week",
        "sales_lag_16",
        "sales_rolling_mean_7",
        "sales_rolling_std_28",
    ],
)
def test_missing_column(
    datos_validos: pl.LazyFrame,
    column: str,
) -> None:
    invalid = datos_validos.drop(column)

    with pytest.raises(
        ValueError,
        match="Columnas faltantes",
    ):
        validate_modeling_schema(invalid)


@pytest.mark.parametrize(
    "column",
    [
        "date",
        "store_nbr",
        "sales",
        "onpromotion",
        "sales_lag_16",
    ],
)
def test_invalid_column_type(
    datos_validos: pl.LazyFrame,
    column: str,
) -> None:
    invalid = datos_validos.with_columns(
        pl.col(column).cast(pl.String)
    )

    with pytest.raises(
        ValueError,
        match="Tipos de datos incorrectos",
    ):
        validate_modeling_schema(invalid)


def test_additional_columns_allowed(
    datos_validos: pl.LazyFrame,
) -> None:
    result = datos_validos.with_columns(
        pl.lit(1).alias("extra_column")
    )

    validate_modeling_schema(result)


def test_valid_modeling_data(
    datos_validos: pl.LazyFrame,
) -> None:
    validate_modeling_data(datos_validos)


def test_empty_dataset(
    datos_validos: pl.LazyFrame,
) -> None:
    with pytest.raises(
        ValueError,
        match="dataset de modelado está vacío",
    ):
        validate_modeling_data(
            datos_validos.head(0)
        )


@pytest.mark.parametrize(
    "column",
    ["date", "store_nbr", "family"],
)
def test_null_keys(
    datos_validos: pl.LazyFrame,
    column: str,
) -> None:
    dtype = datos_validos.collect_schema()[column]

    invalid = datos_validos.with_columns(
        pl.lit(None, dtype=dtype).alias(column)
    )

    with pytest.raises(
        ValueError,
        match="Claves con valores nulos",
    ):
        validate_modeling_data(invalid)


def test_duplicate_keys(
    datos_validos: pl.LazyFrame,
) -> None:
    invalid = pl.concat(
        [datos_validos, datos_validos.head(1)]
    )

    with pytest.raises(
        ValueError,
        match="Claves duplicadas",
    ):
        validate_modeling_data(invalid)


def test_null_missing_flag(
    datos_validos: pl.LazyFrame,
) -> None:
    invalid = datos_validos.with_columns(
        pl.lit(None, dtype=pl.Boolean)
        .alias("is_missing_date")
    )

    with pytest.raises(
        ValueError,
        match="Indicadores de fecha nulos",
    ):
        validate_modeling_data(invalid)


@pytest.mark.parametrize(
    "value",
    [
        None,
        -100.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_sales(
    datos_validos: pl.LazyFrame,
    value: float | None,
) -> None:
    invalid = datos_validos.with_columns(
        pl.lit(value, dtype=pl.Float64)
        .alias("sales")
    )

    with pytest.raises(
        ValueError,
        match="Ventas inválidas",
    ):
        validate_modeling_data(invalid)


@pytest.mark.parametrize(
    "value",
    [None, -1],
)
def test_invalid_promotions(
    datos_validos: pl.LazyFrame,
    value: int | None,
) -> None:
    invalid = datos_validos.with_columns(
        pl.lit(value, dtype=pl.Int32)
        .alias("onpromotion")
    )

    with pytest.raises(
        ValueError,
        match="Promociones inválidas",
    ):
        validate_modeling_data(invalid)


def test_invalid_generated_date(
    datos_validos: pl.LazyFrame,
) -> None:
    invalid = datos_validos.with_columns(
        pl.lit(True).alias("is_missing_date")
    )

    with pytest.raises(
        ValueError,
        match="Fechas generadas inválidas",
    ):
        validate_modeling_data(invalid)


def test_valid_generated_date(
    datos_validos: pl.LazyFrame,
) -> None:
    condition = (
        pl.col("date") == date(2017, 1, 2)
    )

    result = datos_validos.with_columns(
        condition.alias("is_missing_date"),

        pl.when(condition)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("sales"))
        .alias("sales"),

        pl.when(condition)
        .then(pl.lit(None, dtype=pl.Int32))
        .otherwise(pl.col("onpromotion"))
        .alias("onpromotion"),
    )

    validate_modeling_data(result)


@pytest.mark.parametrize(
    "column",
    [
        "sales_lag_16",
        "sales_rolling_mean_7",
        "sales_rolling_std_7",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_historical_features(
    datos_validos: pl.LazyFrame,
    column: str,
    value: float,
) -> None:
    invalid = datos_validos.with_columns(
        pl.lit(value, dtype=pl.Float64)
        .alias(column)
    )

    with pytest.raises(
        ValueError,
        match="Características históricas inválidas",
    ):
        validate_modeling_data(invalid)


def test_null_historical_features_allowed(
    datos_validos: pl.LazyFrame,
) -> None:
    result = datos_validos.with_columns(
        pl.lit(None, dtype=pl.Float64)
        .alias("sales_lag_364")
    )

    validate_modeling_data(result)


def test_zero_sales_allowed(
    datos_validos: pl.LazyFrame,
) -> None:
    result = datos_validos.with_columns(
        pl.lit(0.0).alias("sales")
    )

    validate_modeling_data(result)


def test_no_observed_records(
    datos_validos: pl.LazyFrame,
) -> None:
    invalid = datos_validos.with_columns(
        pl.lit(True).alias("is_missing_date"),
        pl.lit(None, dtype=pl.Float64).alias("sales"),
        pl.lit(None, dtype=pl.Int32).alias("onpromotion"),
    )

    with pytest.raises(
        ValueError,
        match="No existen observaciones reales",
    ):
        validate_modeling_data(invalid)