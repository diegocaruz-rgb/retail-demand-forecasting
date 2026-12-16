"""Pruebas unitarias del ejecutor Medallion."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from retail_forecasting.medallion.runner import (
    run_medallion_pipeline,
)


def test_runner_executes_layers_in_order(tmp_path: Path) -> None:
    """Ejecutar Bronze, Silver y Gold en orden."""

    source = tmp_path / "raw" / "train.csv"
    source.parent.mkdir()
    source.touch()

    bronze = tmp_path / "bronze" / "train"
    silver = tmp_path / "silver" / "train"
    gold = tmp_path / "gold" / "train"

    with (
        patch(
            "retail_forecasting.medallion.runner.run_bronze_pipeline"
        ) as run_bronze,
        patch(
            "retail_forecasting.medallion.runner.run_silver_pipeline"
        ) as run_silver,
        patch(
            "retail_forecasting.medallion.runner.run_gold_pipeline"
        ) as run_gold,
    ):
        #manager = pytest.MonkeyPatch()
        calls = []

        run_bronze.side_effect = lambda *_: calls.append("bronze")
        run_silver.side_effect = lambda *_: calls.append("silver")
        run_gold.side_effect = lambda *_: calls.append("gold")

        run_medallion_pipeline(source, bronze, silver, gold)

        assert calls == ["bronze", "silver", "gold"]
        run_bronze.assert_called_once_with(source, bronze)
        run_silver.assert_called_once_with(bronze, silver)
        run_gold.assert_called_once_with(silver, gold)


def test_runner_rejects_missing_source(tmp_path: Path) -> None:
    """Rechazar un archivo de origen inexistente."""

    with pytest.raises(FileNotFoundError):
        run_medallion_pipeline(
            tmp_path / "missing.csv",
            tmp_path / "bronze",
            tmp_path / "silver",
            tmp_path / "gold",
        )


@pytest.mark.parametrize("existing_layer", ["bronze", "silver", "gold"])
def test_runner_rejects_existing_outputs(
    tmp_path: Path,
    existing_layer: str,
) -> None:
    """No sobrescribir ninguna capa existente."""

    source = tmp_path / "train.csv"
    source.touch()

    paths = {
        "bronze": tmp_path / "bronze",
        "silver": tmp_path / "silver",
        "gold": tmp_path / "gold",
    }

    paths[existing_layer].mkdir()

    with pytest.raises(FileExistsError):
        run_medallion_pipeline(
            source,
            paths["bronze"],
            paths["silver"],
            paths["gold"],
        )


def test_runner_stops_when_silver_fails(tmp_path: Path) -> None:
    """No ejecutar Gold cuando Silver falla."""

    source = tmp_path / "train.csv"
    source.touch()

    with (
        patch(
            "retail_forecasting.medallion.runner.run_bronze_pipeline"
        ),
        patch(
            "retail_forecasting.medallion.runner.run_silver_pipeline",
            side_effect=RuntimeError("Silver failed"),
        ),
        patch(
            "retail_forecasting.medallion.runner.run_gold_pipeline"
        ) as run_gold,
    ):
        with pytest.raises(RuntimeError, match="Silver failed"):
            run_medallion_pipeline(
                source,
                tmp_path / "bronze",
                tmp_path / "silver",
                tmp_path / "gold",
            )

        run_gold.assert_not_called()

def test_runner_rejects_nested_outputs(
    tmp_path: Path,
) -> None:
    """Rechazar rutas de salida anidadas."""

    source = tmp_path / "train.csv"
    source.touch()

    bronze = tmp_path / "bronze"
    silver = bronze / "silver"
    gold = tmp_path / "gold"

    with pytest.raises(ValueError, match="anidadas"):
        run_medallion_pipeline(
            source,
            bronze,
            silver,
            gold,
        )

def test_runner_rejects_output_containing_source(
    tmp_path: Path,
) -> None:
    """Impedir que una salida contenga el CSV original."""

    source = tmp_path / "raw" / "train.csv"
    source.parent.mkdir()
    source.touch()

    with pytest.raises(ValueError):
        run_medallion_pipeline(
            source_path=source,
            bronze_path=tmp_path / "raw",
            silver_path=tmp_path / "silver",
            gold_path=tmp_path / "gold",
        )

def test_runner_cli_passes_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verificar que el CLI transmite correctamente las rutas."""

    source = tmp_path / "train.csv"
    bronze = tmp_path / "bronze"
    silver = tmp_path / "silver"
    gold = tmp_path / "gold"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--source",
            str(source),
            "--bronze",
            str(bronze),
            "--silver",
            str(silver),
            "--gold",
            str(gold),
        ],
    )

    with patch(
        "retail_forecasting.medallion.runner.run_medallion_pipeline"
    ) as mocked_pipeline:
        from retail_forecasting.medallion.runner import main

        main()

    mocked_pipeline.assert_called_once_with(
        source_path=source,
        bronze_path=bronze,
        silver_path=silver,
        gold_path=gold,
    )