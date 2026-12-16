"""Pruebas de integración del Medallion Runner."""

from pathlib import Path

import pytest
from pyspark.sql import SparkSession


@pytest.mark.integration
def test_gold_reproducibility() -> None:
    """Verificar equivalencia entre Gold original y reproducido."""

    original_path = Path("data/gold/train")
    reproduced_path = Path(
        "tmp/medallion_integration/gold/train"
    )

    if not original_path.exists():
        pytest.skip("Gold original no disponible")

    if not reproduced_path.exists():
        pytest.skip("Gold reproducido no disponible")

    spark = (
        SparkSession.builder
        .appName("MedallionReproducibilityTest")
        .master("local[2]")
        .getOrCreate()
    )

    try:
        original = spark.read.parquet(str(original_path))
        reproduced = spark.read.parquet(str(reproduced_path))

        assert original.schema == reproduced.schema
        assert original.count() == reproduced.count()

        columns = sorted(original.columns)

        original = original.select(*columns)
        reproduced = reproduced.select(*columns)

        assert original.exceptAll(reproduced).count() == 0
        assert reproduced.exceptAll(original).count() == 0

    finally:
        spark.stop()