
"""Pruebas unitarias del almacenamiento Medallion."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from retail_forecasting.medallion.storage import (
    write_parquet_safely,
)


def test_write_parquet_safely_success(
    tmp_path: Path,
) -> None:
    """Publicar el directorio definitivo tras una escritura exitosa."""

    destination = tmp_path / "bronze" / "train"
    destination.parent.mkdir(parents=True)

    df = MagicMock()

    def fake_parquet(path: str) -> None:
        """Simular la escritura de Spark en el directorio temporal."""
        temporary = Path(path)
        temporary.mkdir()
        (temporary / "part-00000.parquet").write_text(
            "datos simulados",
            encoding="utf-8",
        )

    df.write.mode.return_value.parquet.side_effect = fake_parquet

    write_parquet_safely(
        df=df,
        destination_path=destination,
    )

    assert destination.is_dir()
    assert (destination / "part-00000.parquet").exists()
    assert not list(destination.parent.glob("*.tmp"))
    df.write.mode.assert_called_once_with("errorifexists")


def test_write_parquet_safely_existing_destination(
    tmp_path: Path,
) -> None:
    """Rechazar la escritura si el destino definitivo ya existe."""

    destination = tmp_path / "bronze" / "train"
    destination.mkdir(parents=True)

    original_file = destination / "part-00000.parquet"
    original_file.write_text(
        "datos originales",
        encoding="utf-8",
    )

    df = MagicMock()

    with pytest.raises(FileExistsError):
        write_parquet_safely(
            df=df,
            destination_path=destination,
        )

    assert original_file.read_text(
        encoding="utf-8",
    ) == "datos originales"

    df.write.mode.assert_not_called()


def test_write_parquet_safely_failed_write(
    tmp_path: Path,
) -> None:
    """Eliminar archivos temporales si la escritura falla."""

    destination = tmp_path / "bronze" / "train"
    destination.parent.mkdir(parents=True)

    df = MagicMock()

    def fake_failed_parquet(path: str) -> None:
        """Simular una escritura parcial seguida de un error."""
        temporary = Path(path)
        temporary.mkdir()

        (temporary / "part-00000.parquet").write_text(
            "datos incompletos",
            encoding="utf-8",
        )

        raise RuntimeError("Error simulado de Spark")

    df.write.mode.return_value.parquet.side_effect = (
        fake_failed_parquet
    )

    with pytest.raises(
        RuntimeError,
        match="Error simulado de Spark",
    ):
        write_parquet_safely(
            df=df,
            destination_path=destination,
        )

    assert not destination.exists()
    assert not list(destination.parent.glob("*.tmp"))
    df.write.mode.assert_called_once_with("errorifexists")
