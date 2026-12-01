
"""Pruebas del calendario diario de la capa Gold."""

from collections.abc import Iterator
from datetime import date

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from retail_forecasting.medallion.gold.calendar import (
    complete_daily_calendar,
    find_missing_dates,
)


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    """Crear una sesión Spark para las pruebas."""

    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("GoldCalendarTests")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()


@pytest.fixture
def datos_incompletos(spark: SparkSession) -> DataFrame:
    """Crear dos series con una fecha ausente cada una."""

    return spark.createDataFrame(
        [
            (1, date(2016, 12, 24), 3, "DAIRY", 100.0, 2),
            (2, date(2016, 12, 26), 3, "DAIRY", 150.0, 0),
            (3, date(2016, 12, 24), 11, "MEATS", 200.0, 1),
            (4, date(2016, 12, 26), 11, "MEATS", 250.0, 0),
        ],
        ["id", "date", "store_nbr", "family", "sales", "onpromotion"],
    )


def test_find_missing_dates(
    datos_incompletos: DataFrame,
) -> None:
    """Identificar las fechas ausentes de cada serie."""

    result = find_missing_dates(datos_incompletos)

    rows = result.collect()

    assert len(rows) == 2
    assert all(row["date"] == date(2016, 12, 25) for row in rows)
    assert {row["store_nbr"] for row in rows} == {3, 11}


def test_complete_daily_calendar(
    datos_incompletos: DataFrame,
) -> None:
    """Completar el calendario de ambas series."""

    result = complete_daily_calendar(datos_incompletos)

    assert result.count() == 6
    assert find_missing_dates(result).count() == 0


def test_preserve_original_data(
    datos_incompletos: DataFrame,
) -> None:
    """Comprobar que los registros originales no cambian."""

    result = complete_daily_calendar(datos_incompletos)

    original = result.filter(
        ~F.col("is_missing_date")
    ).select(*datos_incompletos.columns)

    assert original.exceptAll(datos_incompletos).count() == 0
    assert datos_incompletos.exceptAll(original).count() == 0


def test_generated_rows_have_nulls(
    datos_incompletos: DataFrame,
) -> None:
    """Verificar que no se inventan ventas ni promociones."""

    result = complete_daily_calendar(datos_incompletos)

    generated = result.filter(F.col("is_missing_date"))

    rows = generated.collect()

    assert len(rows) == 2

    for row in rows:
        assert row["id"] is None
        assert row["sales"] is None
        assert row["onpromotion"] is None


def test_calendar_without_missing_dates(
    datos_incompletos: DataFrame,
) -> None:
    """No generar registros si el calendario ya está completo."""

    complete = complete_daily_calendar(
        datos_incompletos
    ).drop("is_missing_date")

    result = complete_daily_calendar(complete)

    assert result.count() == complete.count()
    assert result.filter(F.col("is_missing_date")).count() == 0


def test_missing_required_columns(
    spark: SparkSession,
) -> None:
    """Rechazar datos sin las columnas obligatorias."""

    df = spark.createDataFrame(
        [(3, "DAIRY")],
        ["store_nbr", "family"],
    )

    with pytest.raises(ValueError, match="Columnas faltantes"):
        find_missing_dates(df)
