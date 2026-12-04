"""Motor de backtesting temporal para modelos de forecasting."""

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    FORECAST_HORIZON,
    MODEL_FEATURES,
    SELECTED_FAMILIES,
    SELECTED_STORES,
    TARGET_COLUMN,
)
from retail_forecasting.evaluation.alignment import (
    align_predictions,
)
from retail_forecasting.evaluation.metrics import (
    calculate_metrics,
)
from retail_forecasting.evaluation.results import (
    BacktestResult,
    FoldResult,
)
from retail_forecasting.forecasting.contracts import (
    ForecastModel,
)
from retail_forecasting.forecasting.partitioning import (
    extract_temporal_partition,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalSplit,
)


def run_backtest(
    lf: pl.LazyFrame,
    model: ForecastModel,
    model_name: str,
    temporal_split: TemporalSplit,
    stores: tuple[int, ...] = SELECTED_STORES,
    families: tuple[str, ...] = SELECTED_FAMILIES,
) -> BacktestResult:
    """Evaluar un modelo mediante ventanas temporales expansivas."""

    if not model_name.strip():
        raise ValueError(
            "El nombre del modelo no puede estar vacío"
        )

    windows = temporal_split.validation_windows

    if not windows:
        raise ValueError(
            "No existen ventanas de validación"
        )

    fold_ids = [window.fold for window in windows]

    if len(fold_ids) != len(set(fold_ids)):
        raise ValueError(
            "Existen identificadores de fold duplicados"
        )

    for index, window in enumerate(windows):
        if window.train_start > window.train_end:
            raise ValueError(
                "Las fechas de entrenamiento son inválidas"
            )

        if window.evaluation_start > window.evaluation_end:
            raise ValueError(
                "Las fechas de evaluación son inválidas"
            )

        if (
            window.evaluation_end
            >= temporal_split.test_window.evaluation_start
        ):
            raise ValueError(
                "Una ventana de validación invade el test final"
            )

        forecast_distance = (
            window.evaluation_end - window.train_end
        ).days

        if forecast_distance > FORECAST_HORIZON:
            raise ValueError(
                "La ventana excede el horizonte seguro "
                "de las características predictivas"
            )

        if (
            window.evaluation_start - window.train_end
        ).days != 1:
            raise ValueError(
                "La evaluación debe comenzar inmediatamente "
                "después del entrenamiento"
            )

        if window.train_start != windows[0].train_start:
            raise ValueError(
                "Las ventanas deben conservar el mismo "
                "inicio de entrenamiento"
            )

        if index > 0:
            previous_window = windows[index - 1]

            if (
                window.evaluation_start
                <= previous_window.evaluation_end
            ):
                raise ValueError(
                    "Las ventanas de validación deben estar "
                    "ordenadas y no presentar solapamientos"
                )

    fold_results: list[FoldResult] = []

    for window in windows:
        partition = extract_temporal_partition(
            lf=lf,
            window=window,
            stores=stores,
            families=families,
        )

        future = partition.evaluation.select(
            DATE_COLUMN,
            *MODEL_FEATURES,
        )

        predictions = model(
            train=partition.train,
            future=future,
            forecast_origin=window.train_end,
        )

        aligned = align_predictions(
            actual=partition.evaluation,
            predictions=predictions,
        )

        metrics = calculate_metrics(
            aligned[TARGET_COLUMN].to_numpy(),
            aligned["prediction"].to_numpy(),
        )

        fold_result = FoldResult(
            window=window,
            n_train=partition.train.height,
            metrics=metrics,
            predictions=aligned,
        )

        fold_results.append(fold_result)

    return BacktestResult(
        model_name=model_name,
        folds=tuple(fold_results),
    )