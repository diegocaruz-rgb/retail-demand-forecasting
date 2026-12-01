
"""Ingeniería de características de la capa Gold."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def add_calendar_features(df: DataFrame) -> DataFrame:
    """Agregar características temporales para forecasting."""

    if "date" not in df.columns:
        raise ValueError("La columna date es obligatoria")

    return (
        df
        .withColumn("year", F.year("date"))
        .withColumn("month", F.month("date"))
        .withColumn("day_of_month", F.dayofmonth("date"))
        .withColumn("day_of_week", F.weekday("date"))
        .withColumn("day_of_year", F.dayofyear("date"))
        .withColumn("week_of_year", F.weekofyear("date"))
        .withColumn("quarter", F.quarter("date"))
        .withColumn(
            "is_weekend",
            F.col("day_of_week").isin(5, 6).cast("integer"),
        )
    )


def add_sales_lags(
    df: DataFrame,
    lags: tuple[int, ...] = (16, 21, 28, 35, 56, 364),
) -> DataFrame:
    """Agregar rezagos históricos de ventas por tienda y familia."""

    required_columns = {
        "date",
        "store_nbr",
        "family",
        "sales",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    if not lags:
        raise ValueError("La selección de lags está vacía")

    if any(lag <= 0 for lag in lags):
        raise ValueError("Los lags deben ser positivos")

    if len(set(lags)) != len(lags):
        raise ValueError("Los lags no deben estar duplicados")

    window = (
        Window.partitionBy("store_nbr", "family")
        .orderBy("date")
    )

    result = df

    for lag in lags:
        result = result.withColumn(
            f"sales_lag_{lag}",
            F.lag("sales", lag).over(window),
        )

    return result


def add_sales_rolling_features(
    df: DataFrame,
    windows: tuple[int, ...] = (7, 14, 28),
    shift: int = 16,
) -> DataFrame:
    """Agregar estadísticas móviles de ventas históricas."""

    required_columns = {
        "date",
        "store_nbr",
        "family",
        "sales",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    if not windows:
        raise ValueError("La selección de ventanas está vacía")

    if any(size < 2 for size in windows):
        raise ValueError(
            "Las ventanas deben contener al menos dos días"
        )

    if len(set(windows)) != len(windows):
        raise ValueError("Las ventanas no deben estar duplicadas")

    if shift <= 0:
        raise ValueError("El desplazamiento debe ser positivo")

    base_window = (
        Window.partitionBy("store_nbr", "family")
        .orderBy("date")
    )

    result = df

    for size in windows:
        rolling_window = base_window.rowsBetween(
            -(shift + size - 1),
            -shift,
        )

        result = (
            result
            .withColumn(
                f"sales_rolling_mean_{size}",
                F.avg("sales").over(rolling_window),
            )
            .withColumn(
                f"sales_rolling_std_{size}",
                F.stddev_samp("sales").over(rolling_window),
            )
        )

    return result
