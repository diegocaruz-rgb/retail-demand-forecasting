"""Pruebas de integración del motor de backtesting."""

from datetime import date, timedelta
from math import log1p, sqrt
from statistics import mean

import polars as pl
import pytest

from retail_forecasting.config.settings import (
    MODEL_FEATURES,
)
from retail_forecasting.evaluation.backtesting import (
    run_backtest,
)
from retail_forecasting.evaluation.results import (
    BacktestResult,
)
from retail_forecasting.forecasting.adapters import (
    SeasonalNaiveAdapter,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalSplit,
    generate_temporal_splits,
)

STORES = (3, 11)
FAMILIES = ("DAIRY", "MEATS")

HISTORY_START = date(2017, 1, 1)
HISTORY_END = date(2017, 3, 10)

HORIZON = 16
SEASONAL_PERIOD = 7

KEYS = ["date", "store_nbr", "family"]


@pytest.fixture
def modeling_data() -> pl.LazyFrame:
    """Construir cuatro series con tendencia y estacionalidad."""

    n_days = (HISTORY_END - HISTORY_START).days + 1

    rows = [
        {
            "date": HISTORY_START + timedelta(days=day),
            "store_nbr": store,
            "family": family,
            "sales": float(
                multiplier
                * (
                    100
                    + 10 * (day % 7)
                    + 20 * (day // 7)
                )
            ),
        }
        for multiplier, (store, family) in enumerate(
            (
                (3, "DAIRY"),
                (3, "MEATS"),
                (11, "DAIRY"),
                (11, "MEATS"),
            ),
            start=1,
        )
        for day in range(n_days)
    ]

    frame = pl.DataFrame(
        rows,
        schema_overrides={
            "store_nbr": pl.Int32,
            "sales": pl.Float64,
        },
    )

    frame = frame.with_columns(
        [
            pl.lit(
                0.0 if feature.startswith("sales_") else 0
            )
            .cast(
                pl.Float64
                if feature.startswith("sales_")
                else pl.Int32
            )
            .alias(feature)
            for feature in MODEL_FEATURES
            if feature not in frame.columns
        ]
    )

    return frame.select(
        "date",
        *MODEL_FEATURES,
        "sales",
    ).lazy()


@pytest.fixture
def temporal_split() -> TemporalSplit:
    """Generar las ventanas mediante el componente real."""

    return generate_temporal_splits(
        history_start=HISTORY_START,
        history_end=HISTORY_END,
        forecast_horizon=HORIZON,
        n_folds=2,
        step=HORIZON,
        test_horizon=HORIZON,
    )


def _run_backtest(
    lf: pl.LazyFrame,
    temporal_split: TemporalSplit,
) -> BacktestResult:
    """Ejecutar el motor con Seasonal Naive real."""

    return run_backtest(
        lf=lf,
        model=SeasonalNaiveAdapter(
            seasonal_period=SEASONAL_PERIOD,
        ),
        model_name="Seasonal Naive",
        temporal_split=temporal_split,
        stores=STORES,
        families=FAMILIES,
    )


@pytest.fixture
def result(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
) -> BacktestResult:
    """Ejecutar el backtesting completo."""

    return _run_backtest(
        modeling_data,
        temporal_split,
    )


def test_integration_result_dimensions(
    result: BacktestResult,
) -> None:
    """Comprobar las dimensiones de los resultados."""

    assert result.model_name == "Seasonal Naive"

    assert result.n_folds == 2
    assert result.n_predictions == 128

    assert [
        fold.n_train
        for fold in result.folds
    ] == [84, 148]

    assert [
        fold.n_evaluation
        for fold in result.folds
    ] == [64, 64]

    assert result.to_metrics_frame().shape == (2, 11)

    assert result.to_predictions_frame().shape == (
        128,
        7,
    )

    assert result.summary().shape == (1, 12)


def test_integration_temporal_coverage(
    result: BacktestResult,
    temporal_split: TemporalSplit,
) -> None:
    """Comprobar cobertura de fechas y series."""

    for fold, window in zip(
        result.folds,
        temporal_split.validation_windows,
        strict=True,
    ):
        predictions = fold.predictions

        assert predictions["date"].min() == (
            window.evaluation_start
        )

        assert predictions["date"].max() == (
            window.evaluation_end
        )

        assert predictions["date"].n_unique() == HORIZON

        assert (
            predictions.select(
                "store_nbr",
                "family",
            ).unique().height
            == 4
        )

        assert predictions.select(KEYS).unique().height == (
            predictions.height
        )

        counts = predictions.group_by(
            "store_nbr",
            "family",
        ).len()

        assert counts["len"].to_list() == [16] * 4


def test_integration_seasonal_predictions(
    modeling_data: pl.LazyFrame,
    result: BacktestResult,
) -> None:
    """Verificar cada pronóstico contra su histórico real."""

    historical = {
        (row["date"], row["store_nbr"], row["family"]): (
            row["sales"]
        )
        for row in modeling_data.collect().iter_rows(
            named=True
        )
    }

    for fold in result.folds:
        origin = fold.window.train_end

        for row in fold.predictions.iter_rows(
            named=True
        ):
            target_date = row["date"]

            source_date = target_date - timedelta(
                days=SEASONAL_PERIOD
            )

            while source_date > origin:
                source_date -= timedelta(
                    days=SEASONAL_PERIOD
                )

            expected = historical[
                (
                    source_date,
                    row["store_nbr"],
                    row["family"],
                )
            ]

            assert source_date <= origin

            assert row["prediction"] == pytest.approx(
                expected
            )

            assert row["sales"] == pytest.approx(
                historical[
                    (
                        target_date,
                        row["store_nbr"],
                        row["family"],
                    )
                ]
            )


def test_integration_global_metrics(
    result: BacktestResult,
) -> None:
    """Verificar independientemente las métricas globales."""

    predictions = result.to_predictions_frame()

    actual = predictions["sales"].to_list()
    predicted = predictions["prediction"].to_list()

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

    assert metrics.mae == pytest.approx(
        expected_mae
    )

    assert metrics.wape == pytest.approx(
        expected_wape
    )

    assert metrics.rmsle == pytest.approx(
        expected_rmsle
    )

    assert metrics.n_observations == 128

    assert metrics.mae > 0
    assert metrics.wape > 0
    assert metrics.rmsle > 0


def test_integration_excludes_final_test(
    result: BacktestResult,
    temporal_split: TemporalSplit,
) -> None:
    """Comprobar que el test final no aparece en resultados."""

    predictions = result.to_predictions_frame()

    last_validation_date = (
        temporal_split.validation_windows[-1]
        .evaluation_end
    )

    assert predictions["date"].max() == (
        last_validation_date
    )

    test_records = predictions.filter(
        pl.col("date")
        >= temporal_split.test_window.evaluation_start
    )

    assert test_records.is_empty()


def test_integration_test_target_independence(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
    result: BacktestResult,
) -> None:
    """Modificar el target del test sin afectar la validación."""

    modified = modeling_data.with_columns(
        pl.when(
            pl.col("date")
            >= temporal_split.test_window.evaluation_start
        )
        .then(pl.col("sales") * 1000)
        .otherwise(pl.col("sales"))
        .alias("sales")
    )

    modified_result = _run_backtest(
        modified,
        temporal_split,
    )

    assert modified_result.to_predictions_frame().equals(
        result.to_predictions_frame()
    )

    assert modified_result.to_metrics_frame().equals(
        result.to_metrics_frame()
    )

    assert modified_result.summary().equals(
        result.summary()
    )


def test_integration_independent_of_input_order(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
    result: BacktestResult,
) -> None:
    """Comprobar independencia del orden físico de los datos."""

    shuffled = (
        modeling_data.collect()
        .sample(
            fraction=1.0,
            shuffle=True,
            seed=42,
        )
        .lazy()
    )

    shuffled_result = _run_backtest(
        shuffled,
        temporal_split,
    )

    assert shuffled_result.to_predictions_frame().equals(
        result.to_predictions_frame()
    )

    assert shuffled_result.to_metrics_frame().equals(
        result.to_metrics_frame()
    )


def test_integration_rejects_incomplete_evaluation(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
) -> None:
    """Rechazar una evaluación con observaciones faltantes."""

    missing_date = (
        temporal_split.validation_windows[0]
        .evaluation_start
    )

    incomplete = modeling_data.filter(
        ~(
            (pl.col("date") == missing_date)
            & (pl.col("store_nbr") == 3)
            & (pl.col("family") == "DAIRY")
        )
    )

    with pytest.raises(ValueError):
        _run_backtest(
            incomplete,
            temporal_split,
        )