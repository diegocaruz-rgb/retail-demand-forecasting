"""Pruebas de preparación de datos para forecasting."""

from datetime import date

import polars as pl
import pytest

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    EXCLUDED_FEATURES,
    MODEL_FEATURES,
    ROLLING_WINDOWS,
    SALES_LAGS,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)
from retail_forecasting.forecasting.data_preparation import (
    prepare_modeling_data,
)


@pytest.fixture
def datos_gold() -> pl.LazyFrame:
    """Construir datos Gold sintéticos y desordenados."""

    df = pl.DataFrame(
        {
            "id": [3, 1, 4, None, 2],
            "date": [
                date(2017, 1, 3),
                date(2017, 1, 1),
                date(2017, 1, 1),
                date(2017, 1, 2),
                date(2017, 1, 2),
            ],
            "store_nbr": [3, 3, 11, 3, 3],
            "family": [
                "DAIRY",
                "DAIRY",
                "MEATS",
                "DAIRY",
                "MEATS",
            ],
            "sales": [
                300.0,
                100.0,
                400.0,
                None,
                200.0,
            ],
            "onpromotion": [2, 0, 1, None, 1],
            "is_missing_date": [
                False,
                False,
                False,
                True,
                False,
            ],
        },
        schema_overrides={
            "id": pl.Int64,
            "store_nbr": pl.Int32,
            "sales": pl.Float64,
            "onpromotion": pl.Int32,
        },
    )

    df = df.with_columns(
        pl.col("date").dt.year().cast(pl.Int32)
        .alias("year"),

        pl.col("date").dt.month().cast(pl.Int32)
        .alias("month"),

        pl.col("date").dt.day().cast(pl.Int32)
        .alias("day_of_month"),

        (pl.col("date").dt.weekday() - 1)
        .cast(pl.Int32)
        .alias("day_of_week"),

        pl.col("date").dt.ordinal_day()
        .cast(pl.Int32)
        .alias("day_of_year"),

        pl.col("date").dt.week().cast(pl.Int32)
        .alias("week_of_year"),

        pl.col("date").dt.quarter().cast(pl.Int32)
        .alias("quarter"),

        (pl.col("date").dt.weekday() >= 6)
        .cast(pl.Int32)
        .alias("is_weekend"),
    )

    expressions: list[pl.Expr] = []

    for lag in SALES_LAGS:
        expressions.append(
            pl.lit(None, dtype=pl.Float64)
            .alias(f"sales_lag_{lag}")
        )

    for window in ROLLING_WINDOWS:
        expressions.extend(
            [
                pl.lit(None, dtype=pl.Float64)
                .alias(f"sales_rolling_mean_{window}"),

                pl.lit(None, dtype=pl.Float64)
                .alias(f"sales_rolling_std_{window}"),
            ]
        )

    return df.with_columns(expressions).lazy()


def test_returns_lazyframe(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(datos_gold)

    assert isinstance(result, pl.LazyFrame)


def test_expected_dimensions(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    assert result.shape == (4, 25)


def test_expected_column_order(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    expected = [
        DATE_COLUMN,
        *MODEL_FEATURES,
        TARGET_COLUMN,
    ]

    assert result.columns == expected


def test_generated_dates_removed(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    assert result["sales"].null_count() == 0

    assert result["sales"].to_list() == [
        100.0,
        300.0,
        200.0,
        400.0,
    ]


def test_sorted_by_series_and_date(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    expected = result.sort(
        [*SERIES_COLUMNS, DATE_COLUMN]
    )

    assert result.equals(expected)


def test_historical_nulls_preserved(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    assert result["sales_lag_364"].null_count() == 4

    assert (
        result["sales_rolling_mean_7"].null_count()
        == 4
    )


def test_excluded_features_not_in_x(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    X = result.select(MODEL_FEATURES)

    assert set(X.columns).isdisjoint(
        EXCLUDED_FEATURES
    )


def test_unnecessary_columns_removed(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    assert "id" not in result.columns
    assert "is_missing_date" not in result.columns


def test_features_target_metadata_alignment(
    datos_gold: pl.LazyFrame,
) -> None:
    result = prepare_modeling_data(
        datos_gold
    ).collect()

    X = result.select(MODEL_FEATURES)

    y = result.get_column(TARGET_COLUMN)

    metadata = result.select(
        DATE_COLUMN,
        *SERIES_COLUMNS,
    )

    assert X.height == len(y) == metadata.height

    assert X.shape == (4, 23)
    assert y.shape == (4,)
    assert metadata.shape == (4, 3)


def test_zero_sales_preserved(
    datos_gold: pl.LazyFrame,
) -> None:
    source = datos_gold.with_columns(
        pl.when(~pl.col("is_missing_date"))
        .then(pl.lit(0.0))
        .otherwise(pl.col("sales"))
        .alias("sales")
    )

    result = prepare_modeling_data(
        source
    ).collect()

    assert result.height == 4
    assert result["sales"].sum() == 0.0


def test_missing_required_column(
    datos_gold: pl.LazyFrame,
) -> None:
    source = datos_gold.drop("sales")

    with pytest.raises(
        ValueError,
        match="Columnas faltantes",
    ):
        prepare_modeling_data(source)


def test_invalid_schema(
    datos_gold: pl.LazyFrame,
) -> None:
    source = datos_gold.with_columns(
        pl.col("sales").cast(pl.String)
    )

    with pytest.raises(
        ValueError,
        match="Tipos de datos incorrectos",
    ):
        prepare_modeling_data(source)


def test_original_data_unchanged(
    datos_gold: pl.LazyFrame,
) -> None:
    original = datos_gold.collect()

    prepare_modeling_data(datos_gold).collect()

    assert datos_gold.collect().equals(original)