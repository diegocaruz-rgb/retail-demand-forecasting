"""Pruebas de integracion de XGBoost con backtesting."""

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)
from retail_forecasting.config.xgboost_config import (
    XGBoostConfig,
    XGBoostVariant,
)
from retail_forecasting.evaluation.alignment import (
    align_predictions,
)
from retail_forecasting.evaluation.backtesting import (
    run_backtest,
)
from retail_forecasting.forecasting.adapters import (
    XGBoostAdapter,
)
from retail_forecasting.forecasting.partitioning import (
    extract_temporal_partition,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalSplit,
    generate_temporal_splits,
)

STORES = (3, 11)
FAMILIES = ("DAIRY", "PRODUCE")

HISTORY_START = date(2017, 1, 1)
HISTORY_END = date(2017, 3, 10)

HORIZON = 16
N_FOLDS = 2

@pytest.fixture
def modeling_data() -> pl.LazyFrame:
    """Genera datos sinteticos para cuatro series."""

    n_days = (HISTORY_END - HISTORY_START).days + 1

    rows = [
        (
            HISTORY_START + timedelta(days=day),
            store,
            family,
            day,
        )
        for day in range(n_days)
        for store in STORES
        for family in FAMILIES
    ]

    df = pl.DataFrame(
        rows,
        schema=[
            "date",
            "store_nbr",
            "family",
            "day_index",
        ],
        orient="row",
    )

    df = df.with_columns(
        pl.lit(1.0).alias(column)
        for column in NUMERICAL_FEATURES
    )

    df = df.with_columns(
        (pl.col("day_index") % 7).alias("onpromotion"),

        (
            20.0
            + pl.col("day_index") * 0.5
            + pl.col("store_nbr") * 2.0
            + (pl.col("day_index") % 7) * 3.0
            + pl.when(pl.col("family") == "DAIRY")
            .then(10.0)
            .otherwise(25.0)
        ).alias("sales"),
    )

    return df.select(
        DATE_COLUMN,
        *MODEL_FEATURES,
        TARGET_COLUMN,
    ).lazy()


@pytest.fixture
def temporal_split() -> TemporalSplit:
    return generate_temporal_splits(
        history_start=HISTORY_START,
        history_end=HISTORY_END,
        forecast_horizon=HORIZON,
        n_folds=N_FOLDS,
        step=HORIZON,
        test_horizon=HORIZON,
    )


@pytest.fixture
def small_config() -> XGBoostConfig:
    return XGBoostConfig(
        n_estimators=10,
        max_depth=2,
        min_child_weight=1.0,
        n_jobs=1,
        random_state=42,
    )

@pytest.mark.parametrize(
    "variant",
    list(XGBoostVariant),
)
def test_xgboost_backtesting(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
    small_config: XGBoostConfig,
    variant: XGBoostVariant,
) -> None:

    config = replace(
        small_config,
        variant=variant,
    )

    adapter = XGBoostAdapter(config=config)

    result = run_backtest(
        lf=modeling_data,
        model=adapter,
        model_name=variant.value,
        temporal_split=temporal_split,
        stores=STORES,
        families=FAMILIES,
    )

    assert result.n_folds == 2
    assert result.n_predictions == 128

    assert result.folds[0].n_train == 84
    assert result.folds[1].n_train == 148

    assert result.folds[0].n_evaluation == 64
    assert result.folds[1].n_evaluation == 64

    df_metrics = result.to_metrics_frame()
    df_predictions = result.to_predictions_frame()
    df_summary = result.summary()

    assert df_metrics.shape == (2, 11)
    assert df_predictions.shape == (128, 7)
    assert df_summary.shape == (1, 12)

    values = df_predictions.get_column(
        "prediction"
    ).to_numpy()

    assert np.isfinite(values).all()
    assert np.all(values >= 0)

    metrics = result.global_metrics()

    assert metrics.n_observations == 128

    assert np.isfinite(
        [
            metrics.rmsle,
            metrics.wape,
            metrics.mae,
        ]
    ).all()

    assert df_predictions.filter(
        pl.col("date")
        >= temporal_split.test_window.evaluation_start
    ).is_empty()

def test_final_test_does_not_affect_backtesting(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
    small_config: XGBoostConfig,
) -> None:

    adapter = XGBoostAdapter(config=small_config)

    original_result = run_backtest(
        lf=modeling_data,
        model=adapter,
        model_name="XGBoost",
        temporal_split=temporal_split,
        stores=STORES,
        families=FAMILIES,
    )

    modified_data = modeling_data.with_columns(
        pl.when(
            pl.col("date")
            >= temporal_split.test_window.evaluation_start
        )
        .then(pl.col("sales") * 1000.0)
        .otherwise(pl.col("sales"))
        .alias("sales")
    )

    modified_result = run_backtest(
        lf=modified_data,
        model=adapter,
        model_name="XGBoost",
        temporal_split=temporal_split,
        stores=STORES,
        families=FAMILIES,
    )

    assert original_result.to_predictions_frame().equals(
        modified_result.to_predictions_frame()
    )

    assert original_result.to_metrics_frame().equals(
        modified_result.to_metrics_frame()
    )

    assert original_result.summary().equals(
        modified_result.summary()
    )

    assert (
        original_result.global_metrics()
        == modified_result.global_metrics()
    )

def test_backtesting_matches_independent_folds(
    modeling_data: pl.LazyFrame,
    temporal_split: TemporalSplit,
    small_config: XGBoostConfig,
) -> None:

    adapter = XGBoostAdapter(config=small_config)

    result = run_backtest(
        lf=modeling_data,
        model=adapter,
        model_name="XGBoost",
        temporal_split=temporal_split,
        stores=STORES,
        families=FAMILIES,
    )

    for fold_result in result.folds:

        window = fold_result.window

        partition = extract_temporal_partition(
            lf=modeling_data,
            window=window,
            stores=STORES,
            families=FAMILIES,
        )

        future = partition.evaluation.select(
            DATE_COLUMN,
            *MODEL_FEATURES,
        )

        independent_adapter = XGBoostAdapter(
            config=small_config
        )

        independent_predictions = independent_adapter(
            train=partition.train,
            future=future,
            forecast_origin=window.train_end,
        )

        aligned = align_predictions(
            partition.evaluation,
            independent_predictions,
        )

        assert fold_result.predictions.equals(aligned)