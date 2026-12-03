"""Extracción y validación de particiones temporales."""

from dataclasses import dataclass

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    SERIES_COLUMNS,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalWindow,
)


@dataclass(frozen=True, slots=True)
class TemporalPartition:
    """Agrupar los datos de una partición temporal."""

    window: TemporalWindow
    train: pl.DataFrame
    evaluation: pl.DataFrame


def extract_temporal_partition(
    lf: pl.LazyFrame,
    window: TemporalWindow,
    stores: tuple[int, ...],
    families: tuple[str, ...],
) -> TemporalPartition:
    """Extraer y validar los datos de una ventana temporal."""

    if not stores or not families:
        raise ValueError("La selección de series está vacía")

    if not (
        window.train_start
        <= window.train_end
        < window.evaluation_start
        <= window.evaluation_end
    ):
        raise ValueError("Ventana temporal inválida")

    required_columns = {
        DATE_COLUMN,
        *SERIES_COLUMNS,
    }

    missing_columns = (
        required_columns - set(lf.collect_schema())
    )

    if missing_columns:
        raise ValueError(
            f"Columnas faltantes: {sorted(missing_columns)}"
        )

    lf_train = lf.filter(
        pl.col(DATE_COLUMN).is_between(
            window.train_start,
            window.train_end,
            closed="both",
        )
    )

    lf_evaluation = lf.filter(
        pl.col(DATE_COLUMN).is_between(
            window.evaluation_start,
            window.evaluation_end,
            closed="both",
        )
    )

    train, evaluation = pl.collect_all(
        [lf_train, lf_evaluation]
    )

    if train.is_empty():
        raise ValueError("Partición de entrenamiento vacía")

    if evaluation.is_empty():
        raise ValueError("Partición de evaluación vacía")

    expected_series = {
        (store, family)
        for store in stores
        for family in families
    }

    keys = [*SERIES_COLUMNS, DATE_COLUMN]

    for name, frame in (
        ("entrenamiento", train),
        ("evaluación", evaluation),
    ):
        if frame.select(keys).null_count().sum_horizontal().item():
            raise ValueError(f"Claves nulas en {name}")

        if frame.select(keys).is_duplicated().any():
            raise ValueError(f"Claves duplicadas en {name}")

        actual_series = set(
            frame.select(SERIES_COLUMNS)
            .unique()
            .iter_rows()
        )

        if actual_series != expected_series:
            raise ValueError(
                f"Cobertura incorrecta de series en {name}"
            )

    coverage = (
        evaluation
        .group_by(SERIES_COLUMNS)
        .agg(
            pl.col(DATE_COLUMN)
            .n_unique()
            .alias("observations")
        )
    )

    incomplete_series = coverage.filter(
        pl.col("observations") != window.evaluation_days
    )

    if not incomplete_series.is_empty():
        raise ValueError(
            "Series con cobertura temporal incompleta "
            "en evaluación"
        )

    return TemporalPartition(
        window=window,
        train=train,
        evaluation=evaluation,
    )