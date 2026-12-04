"""Pruebas unitarias de las estructuras de resultados."""

from datetime import date, timedelta
from math import log1p, sqrt
from statistics import mean, pstdev

import polars as pl
import pytest

from retail_forecasting.evaluation.metrics import calculate_metrics
from retail_forecasting.evaluation.results import (
    BacktestResult,
    FoldResult,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalWindow,
)


def _make_fold(
    fold: int,
    train_end: date,
    actual: list[float],
    predicted: list[float],
) -> FoldResult:
    """Construir un resultado de fold para las pruebas."""

    evaluation_start = train_end + timedelta(days=1)

    evaluation_end = train_end + timedelta(
        days=len(actual)
    )

    window = TemporalWindow(
        fold=fold,
        train_start=date(2017, 1, 1),
        train_end=train_end,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
    )

    predictions = pl.DataFrame(
        {
            "date": [
                evaluation_start + timedelta(days=index)
                for index in range(len(actual))
            ],
            "store_nbr": [3] * len(actual),
            "family": ["DAIRY"] * len(actual),
            "sales": actual,
            "prediction": predicted,
        }
    )

    metrics = calculate_metrics(actual, predicted)

    return FoldResult(
        window=window,
        n_train=window.training_days,
        metrics=metrics,
        predictions=predictions,
    )


@pytest.fixture
def first_fold() -> FoldResult:
    """Construir el primer fold."""

    return _make_fold(
        fold=1,
        train_end=date(2017, 1, 10),
        actual=[100.0, 200.0],
        predicted=[90.0, 180.0],
    )


@pytest.fixture
def second_fold() -> FoldResult:
    """Construir el segundo fold."""

    return _make_fold(
        fold=2,
        train_end=date(2017, 1, 12),
        actual=[10.0, 20.0],
        predicted=[20.0, 50.0],
    )


@pytest.fixture
def result(
    first_fold: FoldResult,
    second_fold: FoldResult,
) -> BacktestResult:
    """Construir un resultado completo de backtesting."""

    return BacktestResult(
        model_name="Seasonal Naive",
        folds=(first_fold, second_fold),
    )


def test_fold_result_properties(
    first_fold: FoldResult,
) -> None:
    """Verificar las propiedades de un fold."""

    assert first_fold.fold == 1
    assert first_fold.n_train == 10
    assert first_fold.n_evaluation == 2

    assert first_fold.predictions.shape == (2, 5)

    assert first_fold.metrics.mae == pytest.approx(15.0)

    assert first_fold.metrics.wape == pytest.approx(10.0)


def test_backtest_result_properties(
    result: BacktestResult,
) -> None:
    """Verificar las propiedades del resultado completo."""

    assert result.model_name == "Seasonal Naive"
    assert result.n_folds == 2
    assert result.n_predictions == 4


def test_to_metrics_frame(
    result: BacktestResult,
) -> None:
    """Verificar la tabla de métricas por fold."""

    frame = result.to_metrics_frame()

    assert frame.shape == (2, 11)

    assert frame.columns == [
        "model",
        "fold",
        "train_start",
        "train_end",
        "evaluation_start",
        "evaluation_end",
        "n_train",
        "n_evaluation",
        "rmsle",
        "wape",
        "mae",
    ]

    assert frame["fold"].to_list() == [1, 2]

    assert frame["model"].to_list() == [
        "Seasonal Naive",
        "Seasonal Naive",
    ]

    assert frame["n_train"].to_list() == [10, 12]

    assert frame["n_evaluation"].to_list() == [2, 2]

    assert frame["mae"].to_list() == pytest.approx(
        [15.0, 20.0]
    )


def test_to_predictions_frame(
    result: BacktestResult,
) -> None:
    """Verificar la consolidación de predicciones."""

    frame = result.to_predictions_frame()

    assert frame.shape == (4, 7)

    assert set(frame.columns) == {
        "date",
        "store_nbr",
        "family",
        "sales",
        "prediction",
        "model",
        "fold",
    }

    assert frame["fold"].to_list() == [1, 1, 2, 2]

    assert frame["sales"].to_list() == [
        100.0,
        200.0,
        10.0,
        20.0,
    ]

    assert frame["prediction"].to_list() == [
        90.0,
        180.0,
        20.0,
        50.0,
    ]

    assert frame["model"].to_list() == [
        "Seasonal Naive"
    ] * 4


def test_global_metrics(
    result: BacktestResult,
) -> None:
    """Verificar independientemente las métricas globales."""

    actual = [100.0, 200.0, 10.0, 20.0]

    predicted = [90.0, 180.0, 20.0, 50.0]

    absolute_errors = [
        abs(y - y_hat)
        for y, y_hat in zip(
            actual,
            predicted,
            strict=True,
        )
    ]

    squared_log_errors = [
        (log1p(y) - log1p(y_hat)) ** 2
        for y, y_hat in zip(
            actual,
            predicted,
            strict=True,
        )
    ]

    expected_mae = mean(absolute_errors)

    expected_wape = (
        sum(absolute_errors)
        / sum(actual)
        * 100
    )

    expected_rmsle = sqrt(
        mean(squared_log_errors)
    )

    metrics = result.global_metrics()

    assert metrics.n_observations == 4

    assert metrics.mae == pytest.approx(
        expected_mae
    )

    assert metrics.wape == pytest.approx(
        expected_wape
    )

    assert metrics.rmsle == pytest.approx(
        expected_rmsle
    )


def test_global_wape_differs_from_fold_mean(
    result: BacktestResult,
) -> None:
    """Distinguir el WAPE global del promedio por fold."""

    global_wape = result.global_metrics().wape

    fold_wape_mean = mean(
        fold.metrics.wape
        for fold in result.folds
    )

    assert global_wape == pytest.approx(
        70.0 / 330.0 * 100
    )

    assert fold_wape_mean == pytest.approx(
        (10.0 + 40.0 / 30.0 * 100) / 2
    )

    assert global_wape != pytest.approx(
        fold_wape_mean
    )


def test_summary(
    result: BacktestResult,
) -> None:
    """Verificar el resumen estadístico del backtesting."""

    summary = result.summary()

    assert summary.shape == (1, 12)

    row = summary.row(0, named=True)

    assert row["model"] == "Seasonal Naive"
    assert row["n_folds"] == 2
    assert row["n_predictions"] == 4

    rmsle_values = [
        fold.metrics.rmsle
        for fold in result.folds
    ]

    wape_values = [
        fold.metrics.wape
        for fold in result.folds
    ]

    mae_values = [
        fold.metrics.mae
        for fold in result.folds
    ]

    assert row["rmsle_mean"] == pytest.approx(
        mean(rmsle_values)
    )

    assert row["rmsle_std"] == pytest.approx(
        pstdev(rmsle_values)
    )

    assert row["wape_mean"] == pytest.approx(
        mean(wape_values)
    )

    assert row["wape_std"] == pytest.approx(
        pstdev(wape_values)
    )

    assert row["mae_mean"] == pytest.approx(
        mean(mae_values)
    )

    assert row["mae_std"] == pytest.approx(
        pstdev(mae_values)
    )

    global_metrics = result.global_metrics()

    assert row["rmsle_global"] == pytest.approx(
        global_metrics.rmsle
    )

    assert row["wape_global"] == pytest.approx(
        global_metrics.wape
    )

    assert row["mae_global"] == pytest.approx(
        global_metrics.mae
    )


def test_single_fold_summary(
    first_fold: FoldResult,
) -> None:
    """Verificar el resumen cuando existe un solo fold."""

    result = BacktestResult(
        model_name="Seasonal Naive",
        folds=(first_fold,),
    )

    row = result.summary().row(0, named=True)

    assert row["n_folds"] == 1
    assert row["n_predictions"] == 2

    assert row["rmsle_std"] == pytest.approx(0.0)
    assert row["wape_std"] == pytest.approx(0.0)
    assert row["mae_std"] == pytest.approx(0.0)

    assert row["rmsle_mean"] == pytest.approx(
        row["rmsle_global"]
    )

    assert row["wape_mean"] == pytest.approx(
        row["wape_global"]
    )

    assert row["mae_mean"] == pytest.approx(
        row["mae_global"]
    )


def test_results_are_sorted_by_fold(
    first_fold: FoldResult,
    second_fold: FoldResult,
) -> None:
    """Verificar el orden de las tablas consolidadas."""

    result = BacktestResult(
        model_name="Seasonal Naive",
        folds=(second_fold, first_fold),
    )

    metrics = result.to_metrics_frame()

    predictions = result.to_predictions_frame()

    assert metrics["fold"].to_list() == [1, 2]

    assert predictions["fold"].to_list() == [
        1, 1, 2, 2
    ]


@pytest.mark.parametrize(
    "model_name",
    ["", " ", "\t"],
)
def test_rejects_empty_model_name(
    first_fold: FoldResult,
    model_name: str,
) -> None:
    """Rechazar nombres de modelo vacíos."""

    with pytest.raises(
        ValueError,
        match="nombre del modelo no puede estar vacío",
    ):
        BacktestResult(
            model_name=model_name,
            folds=(first_fold,),
        )


def test_rejects_empty_folds() -> None:
    """Rechazar resultados sin folds."""

    with pytest.raises(
        ValueError,
        match="al menos un fold",
    ):
        BacktestResult(
            model_name="Seasonal Naive",
            folds=(),
        )


def test_rejects_duplicate_folds(
    first_fold: FoldResult,
) -> None:
    """Rechazar identificadores de fold duplicados."""

    with pytest.raises(
        ValueError,
        match="identificadores de fold duplicados",
    ):
        BacktestResult(
            model_name="Seasonal Naive",
            folds=(first_fold, first_fold),
        )


def test_preserves_original_predictions(
    result: BacktestResult,
) -> None:
    """Verificar que las operaciones no modifican los folds."""

    original_predictions = [
        fold.predictions.clone()
        for fold in result.folds
    ]

    result.to_metrics_frame()
    result.to_predictions_frame()
    result.global_metrics()
    result.summary()

    for fold, original in zip(
        result.folds,
        original_predictions,
        strict=True,
    ):
        assert fold.predictions.equals(original)

        assert "model" not in fold.predictions.columns
        assert "fold" not in fold.predictions.columns