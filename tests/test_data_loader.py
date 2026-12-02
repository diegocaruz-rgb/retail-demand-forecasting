"""Pruebas unitarias del módulo de carga de datos."""

from pathlib import Path

import polars as pl
import pytest

from retail_forecasting.forecasting.data_loader import (
    scan_gold_data,
)


@pytest.fixture
def datos_prueba() -> pl.DataFrame:
    """Generar un dataset pequeño para las pruebas."""
    return pl.DataFrame(
        {
            "store_nbr": [3, 3, 11],
            "family": ["DAIRY", "MEATS", "DAIRY"],
            "sales": [100.0, 200.0, 300.0],
        }
    )


@pytest.fixture
def directorio_gold(
    tmp_path: Path,
    datos_prueba: pl.DataFrame,
) -> Path:
    """Crear un directorio Gold temporal."""
    path = tmp_path / "gold" / "train"

    path.mkdir(parents=True)

    datos_prueba.write_parquet(
        path / "part-00000.parquet"
    )

    return path


def test_scan_returns_lazyframe(
    directorio_gold: Path,
) -> None:
    result = scan_gold_data(directorio_gold)

    assert isinstance(result, pl.LazyFrame)


def test_scan_preserves_data(
    directorio_gold: Path,
    datos_prueba: pl.DataFrame,
) -> None:
    result = scan_gold_data(
        directorio_gold
    ).collect()

    assert result.equals(datos_prueba)


def test_scan_multiple_parquet_files(
    directorio_gold: Path,
    datos_prueba: pl.DataFrame,
) -> None:
    datos_prueba.write_parquet(
        directorio_gold / "part-00001.parquet"
    )

    result = scan_gold_data(
        directorio_gold
    ).collect()

    expected = pl.concat(
        [datos_prueba, datos_prueba]
    )

    assert result.height == 6
    assert result.width == 3
    assert result.equals(expected)


def test_scan_accepts_string_path(
    directorio_gold: Path,
) -> None:
    result = scan_gold_data(
        str(directorio_gold)
    ).collect()

    assert result.height == 3


def test_scan_missing_directory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "inexistente"

    with pytest.raises(
        FileNotFoundError,
        match="No existe el directorio Gold",
    ):
        scan_gold_data(path)


def test_scan_empty_directory(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        FileNotFoundError,
        match="No existen archivos Parquet",
    ):
        scan_gold_data(tmp_path)


def test_scan_directory_without_parquet(
    tmp_path: Path,
) -> None:
    (tmp_path / "datos.csv").write_text(
        "sales\n100\n",
        encoding="utf-8",
    )

    with pytest.raises(
        FileNotFoundError,
        match="No existen archivos Parquet",
    ):
        scan_gold_data(tmp_path)


def test_scan_ignores_auxiliary_files(
    directorio_gold: Path,
    datos_prueba: pl.DataFrame,
) -> None:
    (directorio_gold / "_SUCCESS").touch()

    result = scan_gold_data(
        directorio_gold
    ).collect()

    assert result.equals(datos_prueba)