
"""Pruebas de integración del pipeline Gold."""

from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import pytest
from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from retail_forecasting.medallion.gold.pipeline import build_gold_dataframe
from retail_forecasting.medallion.gold.quality import (
    validate_gold_data,
    validate_sales_features,
    validate_series_coverage,
)


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    """Crear una sesión Spark para las pruebas."""

    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("GoldPipelineIntegrationTests")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()


@pytest.fixture
def datos_silver(spark: SparkSession) -> DataFrame:
    """Crear un histórico Silver con una fecha ausente."""

    start_date = date(2016, 1, 1)

    rows = [
        (
            day + 1,
            start_date + timedelta(days=day),
            3,
            "DAIRY",
            float(day + 1) * 100,
            2,
        )
        for day in range(60)
        if day != 10
    ]

    schema = (
        "id long, "
        "date date, "
        "store_nbr int, "
        "family string, "
        "sales double, "
        "onpromotion int"
    )

    return spark.createDataFrame(rows, schema=schema)


def test_build_gold_dimensions(
    datos_silver: DataFrame,
) -> None:
    """Verificar las dimensiones del resultado integrado."""

    df_gold = build_gold_dataframe(datos_silver)

    assert datos_silver.count() == 59
    assert df_gold.count() == 60
    assert len(df_gold.columns) == 27


def test_build_gold_missing_date(
    datos_silver: DataFrame,
) -> None:
    """Verificar la integración del calendario diario."""

    df_gold = build_gold_dataframe(datos_silver)

    generated = df_gold.filter(
        F.col("is_missing_date")
    ).collect()

    assert len(generated) == 1
    assert generated[0]["date"] == date(2016, 1, 11)
    assert generated[0]["sales"] is None
    assert generated[0]["id"] is None
    assert generated[0]["onpromotion"] is None


def test_build_gold_preserves_original_data(
    datos_silver: DataFrame,
) -> None:
    """Comprobar que las transformaciones preservan Silver."""

    df_gold = build_gold_dataframe(datos_silver)

    original = (
        df_gold
        .filter(~F.col("is_missing_date"))
        .select(*datos_silver.columns)
    )

    assert datos_silver.exceptAll(original).count() == 0
    assert original.exceptAll(datos_silver).count() == 0


def test_build_gold_feature_values(
    datos_silver: DataFrame,
) -> None:
    """Comprobar valores derivados después de completar fechas."""

    df_gold = build_gold_dataframe(datos_silver)

    row = df_gold.filter(
        F.col("date") == F.lit(date(2016, 2, 1))
    ).first()

    assert row is not None
    assert row["sales"] == 3200.0
    assert row["sales_lag_16"] == 1600.0
    assert row["sales_rolling_mean_7"] == pytest.approx(
        8000.0 / 6
    )


def test_build_gold_quality(
    datos_silver: DataFrame,
) -> None:
    """Comprobar todas las validaciones sobre el resultado."""

    df_gold = build_gold_dataframe(datos_silver)

    validate_gold_data(df_gold)

    validate_sales_features(
        df=df_gold,
        lags=(16, 21, 28, 35, 56, 364),
        rolling_windows=(7, 14, 28),
    )

    validate_series_coverage(
        df=df_gold,
        stores=(3,),
        families=("DAIRY",),
        start_date=date(2016, 1, 1),
        end_date=date(2016, 2, 29),
    )


def test_gold_parquet_persistence(
    spark: SparkSession,
    datos_silver: DataFrame,
    tmp_path: Path,
) -> None:
    """Verificar la persistencia y recuperación de Gold."""

    df_gold = build_gold_dataframe(datos_silver)

    destination = tmp_path / "gold" / "train"

    df_gold.write.mode("errorifexists").parquet(
        str(destination)
    )

    assert destination.is_dir()
    assert (destination / "_SUCCESS").is_file()
    assert list(destination.glob("*.parquet"))

    recovered = spark.read.parquet(str(destination))

    assert recovered.count() == 60
    assert len(recovered.columns) == 27

    assert recovered.dtypes == df_gold.dtypes

    assert df_gold.exceptAll(recovered).count() == 0
    assert recovered.exceptAll(df_gold).count() == 0


def test_gold_parquet_quality_after_read(
    spark: SparkSession,
    datos_silver: DataFrame,
    tmp_path: Path,
) -> None:
    """Validar la calidad después de recuperar Gold."""

    df_gold = build_gold_dataframe(datos_silver)

    destination = tmp_path / "gold" / "train"

    df_gold.write.mode("errorifexists").parquet(
        str(destination)
    )

    recovered = spark.read.parquet(str(destination))

    validate_gold_data(recovered)

    validate_sales_features(
        df=recovered,
        lags=(16, 21, 28, 35, 56, 364),
        rolling_windows=(7, 14, 28),
    )

    validate_series_coverage(
        df=recovered,
        stores=(3,),
        families=("DAIRY",),
        start_date=date(2016, 1, 1),
        end_date=date(2016, 2, 29),
    )


def test_gold_parquet_prevents_overwrite(
    datos_silver: DataFrame,
    tmp_path: Path,
) -> None:
    """Proteger los datos Gold contra sobrescrituras."""

    df_gold = build_gold_dataframe(datos_silver)

    destination = tmp_path / "gold" / "train"

    df_gold.write.mode("errorifexists").parquet(
        str(destination)
    )

    with pytest.raises(AnalysisException):
        df_gold.write.mode("errorifexists").parquet(
            str(destination)
        )
