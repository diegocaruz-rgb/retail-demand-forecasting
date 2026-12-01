
"""Utilidades de calendario para las series temporales."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def find_missing_dates(df: DataFrame) -> DataFrame:
    """Identificar fechas ausentes en cada combinación tienda-familia."""

    required_columns = {"date", "store_nbr", "family"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    date_ranges = df.groupBy("store_nbr", "family").agg(
        F.min("date").alias("min_date"),
        F.max("date").alias("max_date"),
    )

    complete_calendar = date_ranges.select(
        "store_nbr",
        "family",
        F.explode(
            F.sequence(
                F.col("min_date"),
                F.col("max_date"),
                F.expr("interval 1 day"),
            )
        ).alias("date"),
    )

    existing_dates = df.select(
        "store_nbr",
        "family",
        "date",
    ).distinct()

    return complete_calendar.join(
        existing_dates,
        on=["store_nbr", "family", "date"],
        how="left_anti",
    )


def complete_daily_calendar(df: DataFrame) -> DataFrame:
    """Completar el calendario diario sin imputar ventas."""

    missing_dates = find_missing_dates(df)

    original_data = df.withColumn(
        "is_missing_date",
        F.lit(False),
    )

    missing_data = missing_dates.withColumn(
        "is_missing_date",
        F.lit(True),
    )

    return original_data.unionByName(
        missing_data,
        allowMissingColumns=True,
    )
