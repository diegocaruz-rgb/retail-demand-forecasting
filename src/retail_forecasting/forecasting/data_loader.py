"""Carga de datos históricos para forecasting."""

from pathlib import Path

import polars as pl


def scan_gold_data(
    source_path: str | Path,
) -> pl.LazyFrame:
    """Cargar datos Gold mediante ejecución diferida.

    Args:
        source_path: Directorio que contiene los archivos
            Parquet de la capa Gold.

    Returns:
        LazyFrame con los datos históricos.

    Raises:
        FileNotFoundError: Si el directorio no existe
            o no contiene archivos Parquet.
    """
    path = Path(source_path).resolve()

    if not path.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio Gold: {path}"
        )

    parquet_files = sorted(
        path.glob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No existen archivos Parquet en: {path}"
        )

    return pl.scan_parquet(
        [str(file) for file in parquet_files]
    )