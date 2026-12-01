
"""Validaciones de calidad de la capa Gold."""

from datetime import date
from itertools import product

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from retail_forecasting.medallion.gold.calendar import (
    find_missing_dates,
)


def validate_gold_data(df: DataFrame) -> None:
    """Validar la integridad de los datos históricos Gold."""

    required_columns = {
        "id",
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion",
        "is_missing_date",
        "year",
        "month",
        "day_of_month",
        "day_of_week",
        "day_of_year",
        "week_of_year",
        "quarter",
        "is_weekend",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    if df.limit(1).count() == 0:
        raise ValueError("El DataFrame Gold está vacío")

    # Validar identificadores de las series.
    invalid_keys = df.filter(
        F.col("date").isNull()
        | F.col("store_nbr").isNull()
        | F.col("family").isNull()
        | F.col("is_missing_date").isNull()
    )

    if invalid_keys.limit(1).count() > 0:
        raise ValueError("Existen identificadores nulos")

    # Validar unicidad de las observaciones.
    duplicates = (
        df.groupBy("date", "store_nbr", "family")
        .count()
        .filter(F.col("count") > 1)
    )

    if duplicates.limit(1).count() > 0:
        raise ValueError("Existen registros duplicados")

    # Validar continuidad del calendario.
    if find_missing_dates(df).limit(1).count() > 0:
        raise ValueError("Existen fechas faltantes")

    # Validar registros originales.
    invalid_original = df.filter(
        (~F.col("is_missing_date"))
        & (
            F.col("id").isNull()
            | F.col("sales").isNull()
            | F.col("onpromotion").isNull()
            | F.isnan("sales")
            | (F.abs(F.col("sales")) == float("inf"))
            | (F.col("sales") < 0)
            | (F.col("onpromotion") < 0)
        )
    )

    if invalid_original.limit(1).count() > 0:
        raise ValueError("Existen registros originales inválidos")

    # Validar registros generados por el calendario.
    invalid_generated = df.filter(
        F.col("is_missing_date")
        & (
            F.col("id").isNotNull()
            | F.col("sales").isNotNull()
            | F.col("onpromotion").isNotNull()
        )
    )

    if invalid_generated.limit(1).count() > 0:
        raise ValueError("Existen registros generados inválidos")

    # Validar características temporales.
    calendar_columns = (
        "year",
        "month",
        "day_of_month",
        "day_of_week",
        "day_of_year",
        "week_of_year",
        "quarter",
        "is_weekend",
    )

    null_condition = F.lit(False)

    for column in calendar_columns:
        null_condition = null_condition | F.col(column).isNull()

    if df.filter(null_condition).limit(1).count() > 0:
        raise ValueError("Existen características temporales nulas")

    # Validar rangos de las características temporales.
    invalid_calendar = df.filter(
        (~F.col("month").between(1, 12))
        | (~F.col("day_of_month").between(1, 31))
        | (~F.col("day_of_week").between(0, 6))
        | (~F.col("day_of_year").between(1, 366))
        | (~F.col("week_of_year").between(1, 53))
        | (~F.col("quarter").between(1, 4))
        | (~F.col("is_weekend").isin(0, 1))
    )

    if invalid_calendar.limit(1).count() > 0:
        raise ValueError("Existen características temporales inválidas")


def validate_sales_features(
    df: DataFrame,
    lags: tuple[int, ...],
    rolling_windows: tuple[int, ...],
) -> None:
    """Validar las características derivadas de las ventas."""

    lag_columns = [
        f"sales_lag_{lag}"
        for lag in lags
    ]

    mean_columns = [
        f"sales_rolling_mean_{size}"
        for size in rolling_windows
    ]

    std_columns = [
        f"sales_rolling_std_{size}"
        for size in rolling_windows
    ]

    feature_columns = (
        lag_columns + mean_columns + std_columns
    )

    if not feature_columns:
        raise ValueError(
            "No existen características para validar"
        )

    missing_columns = set(feature_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Características faltantes: {sorted(missing_columns)}"
        )

    if df.limit(1).count() == 0:
        raise ValueError("El DataFrame Gold está vacío")

    invalid_condition = F.lit(False)

    for column in feature_columns:
        value = F.col(column)

        invalid_value = value.isNotNull() & (
            F.isnan(value)
            | (F.abs(value) == float("inf"))
            | (value < 0)
        )

        invalid_condition = (
            invalid_condition | invalid_value
        )

    if df.filter(invalid_condition).limit(1).count() > 0:
        raise ValueError(
            "Existen características de ventas inválidas"
        )


def validate_series_coverage(
    df: DataFrame,
    stores: tuple[int, ...],
    families: tuple[str, ...],
    start_date: date,
    end_date: date,
) -> None:
    """Validar la cobertura completa de las series temporales."""

    required_columns = {
        "date",
        "store_nbr",
        "family",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    if not stores or not families:
        raise ValueError(
            "La selección de tiendas o familias está vacía"
        )

    if start_date > end_date:
        raise ValueError("El rango temporal es inválido")

    expected_series = set(product(stores, families))

    expected_days = (end_date - start_date).days + 1

    coverage = (
        df.groupBy("store_nbr", "family")
        .agg(
            F.min("date").alias("min_date"),
            F.max("date").alias("max_date"),
            F.count("*").alias("total_records"),
            F.countDistinct("date").alias("distinct_dates"),
        )
        .collect()
    )

    actual_series = {
        (row["store_nbr"], row["family"])
        for row in coverage
    }

    missing_series = expected_series - actual_series

    unexpected_series = actual_series - expected_series

    if missing_series:
        raise ValueError(
            f"Series faltantes: {sorted(missing_series)}"
        )

    if unexpected_series:
        raise ValueError(
            f"Series inesperadas: {sorted(unexpected_series, key=str)}"
        )

    for row in coverage:
        if (
            row["min_date"] != start_date
            or row["max_date"] != end_date
            or row["total_records"] != expected_days
            or row["distinct_dates"] != expected_days
        ):
            raise ValueError(
                "Cobertura temporal incorrecta para "
                f"tienda {row['store_nbr']}, "
                f"familia {row['family']}"
            )
