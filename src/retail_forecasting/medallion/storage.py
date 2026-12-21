
"""Funciones compartidas de almacenamiento para Medallion."""

import shutil
from pathlib import Path
from uuid import uuid4

from pyspark.sql import DataFrame


def write_parquet_safely(
    df: DataFrame,
    destination_path: str | Path,
) -> None:
    """Escribir Parquet temporalmente y publicar al finalizar."""

    destination = Path(destination_path).resolve()

    if destination.exists():
        raise FileExistsError(
            f"El destino definitivo ya existe: {destination}"
        )

    temporary = destination.with_name(
        f".{destination.name}.{uuid4().hex}.tmp"
    )

    try:
        df.write.mode("errorifexists").parquet(
            str(temporary)
        )

        if destination.exists():
            raise FileExistsError(
                f"El destino definitivo ya existe: {destination}"
            )

        temporary.rename(destination)

    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
