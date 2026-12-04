"""Pruebas unitarias del motor de backtesting."""

from dataclasses import replace
from datetime import date, timedelta
from math import log1p, sqrt

import polars as pl
import pytest

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    MODEL_FEATURES,
    TARGET_COLUMN,
)
from retail_forecasting.evaluation import backtesting
from retail_forecasting.evaluation.results import BacktestResult
from retail_forecasting.forecasting.contracts import ForecastModel
from retail_forecasting.forecasting.partitioning import TemporalPartition
from retail_forecasting.forecasting.temporal_split import (
    TemporalSplit,
    TemporalWindow,
)

STORES = (3,)
FAMILIES = ("DAIRY",)


class RecordingModel:
    """Modelo sintético que registra sus llamadas."""

    def __init__(self) -> None:
        self.calls: list[
            tuple[pl.DataFrame, pl.DataFrame, date]
        ] = []

    def __call__(
        self,
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        """Registrar entradas y devolver predicciones constantes."""

        self.calls.append(
            (
                train.clone(),
                future.clone(),
                forecast_origin,
            )
        )

        return future.select(
            "date",
            "store_nbr",
            "family",
            pl.lit(100.0).alias("prediction"),
        )


@pytest.fixture
def split() -> TemporalSplit:
    """Construir dos ventanas y un test final."""

    first = TemporalWindow(
        fold=1,
        train_start=date(2017, 1, 1),
        train_end=date(2017, 1, 4),
        evaluation_start=date(2017, 1, 5),
        evaluation_end=date(2017, 1, 6),
    )

    second = TemporalWindow(
        fold=2,
        train_start=date(2017, 1, 1),
        train_end=date(2017, 1, 6),
        evaluation_start=date(2017, 1, 7),
        evaluation_end=date(2017, 1, 8),
    )

    test = TemporalWindow(
        fold=3,
        train_start=date(2017, 1, 1),
        train_end=date(2017, 1, 8),
        evaluation_start=date(2017, 1, 9),
        evaluation_end=date(2017, 1, 10),
    )

    return TemporalSplit(
        validation_windows=(first, second),
        test_window=test,
    )


def _make_frame(
    start: date,
    end: date,
) -> pl.DataFrame:
    """Construir datos sintéticos para una ventana."""

    n_days = (end - start).days + 1

    frame = pl.DataFrame(
        {
            "date": [
                start + timedelta(days=day)
                for day in range(n_days)
            ],
            "store_nbr": [3] * n_days,
            "family": ["DAIRY"] * n_days,
            "sales": [
                float((day + 1) * 100)
                for day in range(n_days)
            ],
        },
        schema_overrides={
            "store_nbr": pl.Int32,
            "sales": pl.Float64,
        },
    )

    return frame.with_columns(
        [
            pl.lit(0).alias(feature)
            for feature in MODEL_FEATURES
            if feature not in frame.columns
        ]
        + [
            pl.lit("metadata").alias("extra_column"),
        ]
    )


@pytest.fixture
def partition_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[TemporalWindow]:
    """Sustituir temporalmente el particionamiento real."""

    calls: list[TemporalWindow] = []

    def fake_extract(
        lf: pl.LazyFrame,
        window: TemporalWindow,
        stores: tuple[int, ...],
        families: tuple[str, ...],
    ) -> TemporalPartition:
        """Devolver una partición sintética controlada."""

        assert stores == STORES
        assert families == FAMILIES

        calls.append(window)

        return TemporalPartition(
            window=window,
            train=_make_frame(
                window.train_start,
                window.train_end,
            ),
            evaluation=_make_frame(
                window.evaluation_start,
                window.evaluation_end,
            ),
        )

    monkeypatch.setattr(
        backtesting,
        "extract_temporal_partition",
        fake_extract,
    )

    return calls


def _run(
    model: ForecastModel,
    split: TemporalSplit,
    model_name: str = "Recording Model",
) -> BacktestResult:
    """Ejecutar el motor con parámetros de prueba."""

    return backtesting.run_backtest(
        lf=pl.DataFrame().lazy(),
        model=model,
        model_name=model_name,
        temporal_split=split,
        stores=STORES,
        families=FAMILIES,
    )


def test_backtest_respects_model_contract(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Comprobar llamadas, fechas y aislamiento del target."""

    model = RecordingModel()

    result = _run(model, split)

    assert partition_calls == list(
        split.validation_windows
    )

    assert split.test_window not in partition_calls

    assert len(model.calls) == 2
    assert result.n_folds == 2

    for call, window in zip(
        model.calls,
        split.validation_windows,
        strict=True,
    ):
        train, future, origin = call

        assert origin == window.train_end

        assert train["date"].min() == (
            window.train_start
        )

        assert train["date"].max() == (
            window.train_end
        )

        assert future["date"].min() == (
            window.evaluation_start
        )

        assert future["date"].max() == (
            window.evaluation_end
        )

        assert TARGET_COLUMN in train.columns
        assert TARGET_COLUMN not in future.columns

        assert "extra_column" not in future.columns

        assert future.columns == [
            DATE_COLUMN,
            *MODEL_FEATURES,
        ]

        assert future.height == 2


def test_backtest_calculates_expected_metrics(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Comprobar resultados matemáticos del motor."""

    result = _run(
        RecordingModel(),
        split,
    )

    expected_rmsle = sqrt(
        (log1p(200.0) - log1p(100.0)) ** 2
        / 2
    )

    assert result.model_name == "Recording Model"
    assert result.n_predictions == 4

    assert [
        fold.n_train
        for fold in result.folds
    ] == [4, 6]

    for fold in result.folds:
        assert fold.n_evaluation == 2

        assert fold.metrics.rmsle == pytest.approx(
            expected_rmsle
        )

        assert fold.metrics.wape == pytest.approx(
            100.0 / 300.0 * 100
        )

        assert fold.metrics.mae == pytest.approx(
            50.0
        )

    global_metrics = result.global_metrics()

    assert global_metrics.rmsle == pytest.approx(
        expected_rmsle
    )

    assert global_metrics.wape == pytest.approx(
        100.0 / 300.0 * 100
    )

    assert global_metrics.mae == pytest.approx(
        50.0
    )

    assert global_metrics.n_observations == 4

    assert result.to_predictions_frame().shape == (
        4,
        7,
    )


def test_backtest_rejects_missing_predictions(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Comprobar que el motor detecta predicciones faltantes."""

    def incomplete_model(
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        return future.head(1).select(
            "date",
            "store_nbr",
            "family",
            pl.lit(100.0).alias("prediction"),
        )

    with pytest.raises(
        ValueError,
        match="Pronósticos faltantes",
    ):
        _run(incomplete_model, split)

    assert len(partition_calls) == 1


def test_backtest_rejects_extra_predictions(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Comprobar que el motor detecta predicciones adicionales."""

    def extra_model(
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        predictions = future.select(
            "date",
            "store_nbr",
            "family",
            pl.lit(100.0).alias("prediction"),
        )

        extra = predictions.head(1).with_columns(
            pl.lit(
                forecast_origin + timedelta(days=3)
            ).alias("date")
        )

        return pl.concat(
            [predictions, extra]
        )

    with pytest.raises(
        ValueError,
        match="Pronósticos adicionales",
    ):
        _run(extra_model, split)

    assert len(partition_calls) == 1


def test_backtest_propagates_model_error(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Comprobar que los errores del modelo no se ocultan."""

    def failing_model(
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        raise RuntimeError(
            "Error durante el entrenamiento"
        )

    with pytest.raises(
        RuntimeError,
        match="Error durante el entrenamiento",
    ):
        _run(failing_model, split)

    assert len(partition_calls) == 1


@pytest.mark.parametrize(
    "model_name",
    ["", " ", "   "],
)
def test_backtest_rejects_invalid_model_name(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
    model_name: str,
) -> None:
    """Rechazar nombres inválidos antes de procesar datos."""

    with pytest.raises(
        ValueError,
        match="nombre del modelo no puede estar vacío",
    ):
        _run(
            RecordingModel(),
            split,
            model_name=model_name,
        )

    assert partition_calls == []


def test_backtest_rejects_empty_windows(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar una configuración sin ventanas."""

    invalid_split = replace(
        split,
        validation_windows=(),
    )

    with pytest.raises(
        ValueError,
        match="No existen ventanas de validación",
    ):
        _run(
            RecordingModel(),
            invalid_split,
        )

    assert partition_calls == []


def test_backtest_rejects_duplicate_folds(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar identificadores duplicados."""

    first = split.validation_windows[0]

    invalid_split = replace(
        split,
        validation_windows=(first, first),
    )

    with pytest.raises(
        ValueError,
        match="identificadores de fold duplicados",
    ):
        _run(
            RecordingModel(),
            invalid_split,
        )

    assert partition_calls == []


def test_backtest_rejects_test_overlap(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Impedir que una validación invada el test final."""

    invalid_window = replace(
        split.validation_windows[1],
        evaluation_end=(
            split.test_window.evaluation_start
        ),
    )

    invalid_split = replace(
        split,
        validation_windows=(
            split.validation_windows[0],
            invalid_window,
        ),
    )

    with pytest.raises(
        ValueError,
        match="invade el test final",
    ):
        _run(
            RecordingModel(),
            invalid_split,
        )

    assert partition_calls == []


def test_backtest_rejects_unsafe_horizon(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Impedir horizontes superiores al límite seguro."""

    invalid_window = replace(
        split.validation_windows[0],
        train_start=date(2016, 12, 1),
        train_end=date(2016, 12, 15),
    )

    invalid_split = replace(
        split,
        validation_windows=(invalid_window,),
    )

    with pytest.raises(
        ValueError,
        match="excede el horizonte seguro",
    ):
        _run(
            RecordingModel(),
            invalid_split,
        )

    assert partition_calls == []

def test_backtest_rejects_invalid_training_dates(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar intervalos de entrenamiento invertidos."""

    invalid_window = replace(
        split.validation_windows[0],
        train_start=date(2017, 1, 5),
    )

    invalid_split = replace(
        split,
        validation_windows=(invalid_window,),
    )

    with pytest.raises(
        ValueError,
        match="fechas de entrenamiento son inválidas",
    ):
        _run(RecordingModel(), invalid_split)

    assert partition_calls == []


def test_backtest_rejects_invalid_evaluation_dates(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar intervalos de evaluación invertidos."""

    invalid_window = replace(
        split.validation_windows[0],
        evaluation_end=date(2017, 1, 4),
    )

    invalid_split = replace(
        split,
        validation_windows=(invalid_window,),
    )

    with pytest.raises(
        ValueError,
        match="fechas de evaluación son inválidas",
    ):
        _run(RecordingModel(), invalid_split)

    assert partition_calls == []


def test_backtest_rejects_gap_before_evaluation(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar huecos entre entrenamiento y evaluación."""

    invalid_window = replace(
        split.validation_windows[0],
        evaluation_start=date(2017, 1, 6),
    )

    invalid_split = replace(
        split,
        validation_windows=(invalid_window,),
    )

    with pytest.raises(
        ValueError,
        match="evaluación debe comenzar inmediatamente",
    ):
        _run(RecordingModel(), invalid_split)

    assert partition_calls == []


def test_backtest_rejects_different_training_start(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Garantizar que el entrenamiento sea expansivo."""

    invalid_window = replace(
        split.validation_windows[1],
        train_start=date(2017, 1, 2),
    )

    invalid_split = replace(
        split,
        validation_windows=(
            split.validation_windows[0],
            invalid_window,
        ),
    )

    with pytest.raises(
        ValueError,
        match="mismo inicio de entrenamiento",
    ):
        _run(RecordingModel(), invalid_split)

    assert partition_calls == []


def test_backtest_rejects_overlapping_windows(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar fechas de validación compartidas."""

    invalid_window = replace(
        split.validation_windows[1],
        train_end=date(2017, 1, 5),
        evaluation_start=date(2017, 1, 6),
    )

    invalid_split = replace(
        split,
        validation_windows=(
            split.validation_windows[0],
            invalid_window,
        ),
    )

    with pytest.raises(
        ValueError,
        match="no presentar solapamientos",
    ):
        _run(RecordingModel(), invalid_split)

    assert partition_calls == []


def test_backtest_rejects_unordered_windows(
    split: TemporalSplit,
    partition_calls: list[TemporalWindow],
) -> None:
    """Rechazar ventanas fuera de orden cronológico."""

    invalid_split = replace(
        split,
        validation_windows=tuple(
            reversed(split.validation_windows)
        ),
    )

    with pytest.raises(
        ValueError,
        match="deben estar ordenadas",
    ):
        _run(RecordingModel(), invalid_split)

    assert partition_calls == []