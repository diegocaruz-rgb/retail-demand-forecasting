"""Pruebas de ausencia de fuga temporal en Gold."""

from collections.abc import Generator
from datetime import date, timedelta

import pytest
from pyspark.sql import DataFrame, SparkSession

from retail_forecasting.medallion.gold.features import (
    add_sales_lags,
    add_sales_rolling_features,
)


@pytest.fixture(scope="module")
def spark() -> Generator[SparkSession, None, None]:
    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("test-gold-temporal-leakage")
        .getOrCreate()
    )

    yield session
    session.stop()


def test_future_sales_do_not_change_historical_features(
    spark: SparkSession,
) -> None:
    """Las ventas futuras no deben afectar las features del horizonte."""

    start_date = date(2025, 1, 1)
    forecast_origin = start_date + timedelta(days=39)

    original_rows = []
    modified_rows = []

    for store_nbr in (1, 2):
        for day in range(56):
            current_date = start_date + timedelta(days=day)

            sales = float(day + store_nbr)

            modified_sales = (
                999999.0
                if current_date > forecast_origin
                else sales
            )

            original_rows.append(
                (current_date, store_nbr, "BEVERAGES", sales)
            )

            modified_rows.append(
                (
                    current_date,
                    store_nbr,
                    "BEVERAGES",
                    modified_sales,
                )
            )

    columns = [
        "date",
        "store_nbr",
        "family",
        "sales",
    ]

    original_df = spark.createDataFrame(
        original_rows,
        columns,
    )

    modified_df = spark.createDataFrame(
        modified_rows,
        columns,
    )

    def build_features(df: DataFrame) -> DataFrame:
        return add_sales_rolling_features(
            add_sales_lags(
                df,
                lags=(16, 21, 28, 35),
            ),
            windows=(7, 14, 28),
            shift=16,
        )

    original_features = build_features(original_df)
    modified_features = build_features(modified_df)

    feature_columns = [
        column
        for column in original_features.columns
        if column.startswith("sales_lag_")
        or column.startswith("sales_rolling_")
    ]

    def get_future_features(
        df: DataFrame,
    ) -> list[tuple[object, ...]]:
        return [
            tuple(row)
            for row in (
                df
                .filter(
                    (df.date > forecast_origin)
                    & (
                        df.date
                        <= forecast_origin + timedelta(days=16)
                    )
                )
                .select(
                    "date",
                    "store_nbr",
                    "family",
                    *feature_columns,
                )
                .orderBy(
                    "store_nbr",
                    "family",
                    "date",
                )
                .collect()
            )
        ]

    original_values = get_future_features(
        original_features
    )

    modified_values = get_future_features(
        modified_features
    )

    assert len(original_values) == 32
    assert original_values == modified_values