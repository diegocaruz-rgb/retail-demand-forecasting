"""Orquestación local de las capas Medallion."""

import argparse
from pathlib import Path

from retail_forecasting.medallion.bronze.pipeline import (
    run_bronze_pipeline,
)
from retail_forecasting.medallion.gold.pipeline import (
    run_gold_pipeline,
)
from retail_forecasting.medallion.silver.pipeline import (
    run_silver_pipeline,
)


def validate_pipeline_paths(
    source_path: Path,
    bronze_path: Path,
    silver_path: Path,
    gold_path: Path,
) -> None:
    """Validar rutas antes de ejecutar cualquier etapa."""

    if not source_path.is_file():
        raise FileNotFoundError(
            f"No existe el CSV de origen: {source_path}"
        )

    output_paths = {
        "Bronze": bronze_path,
        "Silver": silver_path,
        "Gold": gold_path,
    }

    resolved_source = source_path.resolve()
    resolved_outputs = [
        path.resolve() for path in output_paths.values()
    ]

    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ValueError(
            "Las rutas de salida deben ser diferentes"
        )

    for layer, path in output_paths.items():
        resolved_path = path.resolve()

        if (
            resolved_path == resolved_source
            or resolved_path in resolved_source.parents
        ):
            raise ValueError(
                f"La salida {layer} coincide con el origen "
                "o contiene el archivo CSV original"
            )

        if path.exists():
            raise FileExistsError(
                f"La salida {layer} ya existe: {path}"
            )
    for index, first_path in enumerate(resolved_outputs):
        for second_path in resolved_outputs[index + 1:]:
            if (
                first_path in second_path.parents
                or second_path in first_path.parents
            ):
                raise ValueError(
                    "Las rutas de salida no pueden estar anidadas"
                )


def run_medallion_pipeline(
    source_path: Path,
    bronze_path: Path,
    silver_path: Path,
    gold_path: Path,
) -> None:
    """Ejecutar secuencialmente Bronze, Silver y Gold."""

    validate_pipeline_paths(
        source_path=source_path,
        bronze_path=bronze_path,
        silver_path=silver_path,
        gold_path=gold_path,
    )

    print("Iniciando pipeline Medallion...")

    print("[1/3] Ejecutando Bronze...")
    run_bronze_pipeline(source_path, bronze_path)

    print("[2/3] Ejecutando Silver...")
    run_silver_pipeline(bronze_path, silver_path)

    print("[3/3] Ejecutando Gold...")
    run_gold_pipeline(silver_path, gold_path)

    print("Pipeline Medallion completado correctamente.")

def main() -> None:
    """Ejecutar el pipeline Medallion desde la terminal."""

    parser = argparse.ArgumentParser(
        description="Ejecutar pipeline Medallion completo",
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Ruta del CSV original",
    )

    parser.add_argument(
        "--bronze",
        type=Path,
        required=True,
        help="Directorio de salida Bronze",
    )

    parser.add_argument(
        "--silver",
        type=Path,
        required=True,
        help="Directorio de salida Silver",
    )

    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="Directorio de salida Gold",
    )

    args = parser.parse_args()

    run_medallion_pipeline(
        source_path=args.source,
        bronze_path=args.bronze,
        silver_path=args.silver,
        gold_path=args.gold,
    )


if __name__ == "__main__":
    main()