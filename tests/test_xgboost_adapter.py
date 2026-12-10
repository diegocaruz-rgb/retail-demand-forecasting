"""Pruebas unitarias del adaptador XGBoost."""

from collections.abc import Callable
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from retail_forecasting.config.settings import (
    FORECAST_HORIZON,
    NUMERICAL_FEATURES,
)
from retail_forecasting.config.xgboost_config import (
    XGBoostConfig,
    XGBoostVariant,
)
from retail_forecasting.forecasting.adapters import XGBoostAdapter
from retail_forecasting.forecasting.xgboost_model import XGBoostModel

ORIGIN = date(2017, 5, 11)


def _make_frame(
    start: date,
    days: int,
) -> pl.DataFrame:
    """Genera datos sinteticos para dos series."""

    dates = [
        start + timedelta(days=day)
        for day in range(days)
    ]

    return pl.DataFrame(
        {
            "date": [
                day
                for day in dates
                for _ in range(2)
            ],
            "store_nbr": [3, 11] * days,
            "family": ["DAIRY", "PRODUCE"] * days,
        }
    ).with_columns(
        pl.lit(1.0).alias(column)
        for column in NUMERICAL_FEATURES
    )


@pytest.fixture
def adapter() -> XGBoostAdapter:
    return XGBoostAdapter()


@pytest.fixture
def train() -> pl.DataFrame:
    return _make_frame(
        start=ORIGIN - timedelta(days=19),
        days=20,
    ).with_columns(
        pl.lit(10.0).alias("sales")
    )


@pytest.fixture
def future() -> pl.DataFrame:
    return _make_frame(
        start=ORIGIN + timedelta(days=1),
        days=FORECAST_HORIZON,
    )

def test_valid_train_and_future(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    adapter._validate_train(train, ORIGIN)
    adapter._validate_future(future)


@pytest.mark.parametrize(
    "dataset",
    ["train", "future"],
)
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda df: df.head(0),
            "vacios",
        ),
        (
            lambda df: df.drop("sales_lag_16"),
            "Faltan columnas",
        ),
        (
            lambda df: df.with_columns(
                pl.col("date").cast(pl.String)
            ),
            "tipo Date",
        ),
        (
            lambda df: df.with_columns(
                pl.lit(None, dtype=pl.Date).alias("date")
            ),
            "valores nulos",
        ),
        (
            lambda df: pl.concat([df, df.head(1)]),
            "llaves duplicadas",
        ),
    ],
)
def test_invalid_structure(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
    future: pl.DataFrame,
    dataset: str,
    mutation: Callable[[pl.DataFrame], pl.DataFrame],
    message: str,
) -> None:

    with pytest.raises(
        (ValueError, TypeError),
        match=message,
    ):
        if dataset == "train":
            adapter._validate_train(
                mutation(train),
                ORIGIN,
            )
        else:
            adapter._validate_future(
                mutation(future)
            )


def test_train_requires_target(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="sales"):
        adapter._validate_train(
            train.drop("sales"),
            ORIGIN,
        )


def test_future_rejects_target(
    adapter: XGBoostAdapter,
    future: pl.DataFrame,
) -> None:
    invalid_future = future.with_columns(
        pl.lit(10.0).alias("sales")
    )

    with pytest.raises(
        ValueError,
        match="variable objetivo",
    ):
        adapter._validate_future(invalid_future)


def test_train_rejects_future_dates(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
) -> None:
    invalid_train = train.with_columns(
        pl.col("date") + pl.duration(days=1)
    )

    with pytest.raises(
        ValueError,
        match="posteriores al origen",
    ):
        adapter._validate_train(
            invalid_train,
            ORIGIN,
        )

@pytest.mark.parametrize("days", [1, 7, 16])
def test_valid_forecast_horizon(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
    days: int,
) -> None:
    future = _make_frame(
        start=ORIGIN + timedelta(days=1),
        days=days,
    )

    adapter._validate_train(train, ORIGIN)
    adapter._validate_future(future)

    adapter._validate_temporal(
        train,
        future,
        ORIGIN,
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda df: df.with_columns(
                pl.col("date") - pl.duration(days=1)
            ),
            "posteriores al origen",
        ),
        (
            lambda df: df.with_columns(
                pl.col("date") + pl.duration(days=1)
            ),
            "horizonte maximo",
        ),
        (
            lambda df: df.filter(
                pl.col("date")
                > ORIGIN + timedelta(days=1)
            ),
            "consecutivas",
        ),
        (
            lambda df: df.filter(
                pl.col("date")
                != ORIGIN + timedelta(days=8)
            ),
            "consecutivas",
        ),
        (
            lambda df: df.filter(
                pl.col("store_nbr") != 3
            ),
            "series futuras no coinciden",
        ),
        (
            lambda df: df.slice(1),
            "cobertura temporal incompleta",
        ),
    ],
)
def test_invalid_temporal_coverage(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
    future: pl.DataFrame,
    mutation: Callable[[pl.DataFrame], pl.DataFrame],
    message: str,
) -> None:
    invalid_future = mutation(future)

    adapter._validate_train(train, ORIGIN)
    adapter._validate_future(invalid_future)

    with pytest.raises(
        ValueError,
        match=message,
    ):
        adapter._validate_temporal(
            train,
            invalid_future,
            ORIGIN,
        )

@pytest.fixture
def small_config() -> XGBoostConfig:
    """Configuracion ligera para pruebas funcionales."""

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
def test_adapter_predictions(
    train: pl.DataFrame,
    future: pl.DataFrame,
    variant: XGBoostVariant,
) -> None:

    config = XGBoostConfig(
        variant=variant,
        n_estimators=10,
        max_depth=2,
        min_child_weight=1.0,
        n_jobs=1,
    )

    adapter = XGBoostAdapter(config=config)

    predictions = adapter(
        train=train,
        future=future,
        forecast_origin=ORIGIN,
    )

    assert predictions.shape == (32, 4)

    assert predictions.columns == [
        "date",
        "store_nbr",
        "family",
        "prediction",
    ]

    assert predictions.schema["prediction"] == pl.Float64

    assert predictions.select(
        "date",
        "store_nbr",
        "family",
    ).equals(
        future.select(
            "date",
            "store_nbr",
            "family",
        )
    )

    values = predictions.get_column(
        "prediction"
    ).to_numpy()

    assert np.isfinite(values).all()
    assert np.all(values >= 0)

def test_adapter_preserves_prediction_order(
    train: pl.DataFrame,
    future: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:

    train = train.with_columns(
        pl.int_range(0, pl.len()).alias("onpromotion")
    ).with_columns(
        (
            10.0 + pl.col("onpromotion") * 2.0
        ).alias("sales")
    )

    future = future.with_columns(
        pl.int_range(0, pl.len()).alias("onpromotion")
    )

    adapter = XGBoostAdapter(config=small_config)

    original_predictions = adapter(
        train,
        future,
        ORIGIN,
    )

    shuffled_future = future.sample(
        fraction=1.0,
        shuffle=True,
        seed=42,
    )

    shuffled_predictions = adapter(
        train,
        shuffled_future,
        ORIGIN,
    )

    keys = ["date", "store_nbr", "family"]

    assert shuffled_predictions.select(keys).equals(
        shuffled_future.select(keys)
    )

    assert original_predictions.get_column(
        "prediction"
    ).n_unique() > 1

    np.testing.assert_allclose(
        original_predictions.sort(keys)
        .get_column("prediction")
        .to_numpy(),
        shuffled_predictions.sort(keys)
        .get_column("prediction")
        .to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

def test_adapter_creates_independent_models(
    train: pl.DataFrame,
    future: pl.DataFrame,
    small_config: XGBoostConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    created_models: list[XGBoostModel] = []

    original_create_model = XGBoostAdapter._create_model

    def tracked_create_model(
        self: XGBoostAdapter,
    ) -> XGBoostModel:

        model = original_create_model(self)

        assert not model.is_fitted

        created_models.append(model)

        return model

    monkeypatch.setattr(
        XGBoostAdapter,
        "_create_model",
        tracked_create_model,
    )

    adapter = XGBoostAdapter(config=small_config)

    first_predictions = adapter(
        train,
        future,
        ORIGIN,
    )

    modified_train = train.with_columns(
        (pl.col("sales") * 10).alias("sales")
    )

    second_predictions = adapter(
        modified_train,
        future,
        ORIGIN,
    )

    assert len(created_models) == 2

    assert created_models[0] is not created_models[1]

    assert created_models[0].is_fitted
    assert created_models[1].is_fitted

    assert not np.allclose(
        first_predictions.get_column(
            "prediction"
        ).to_numpy(),
        second_predictions.get_column(
            "prediction"
        ).to_numpy(),
    )

@pytest.mark.parametrize(
    ("case", "message"),
    [
        (
            "invalid_train",
            "sales",
        ),
        (
            "invalid_future",
            "variable objetivo",
        ),
        (
            "invalid_horizon",
            "horizonte maximo",
        ),
    ],
)
def test_adapter_validates_before_model_creation(
    adapter: XGBoostAdapter,
    train: pl.DataFrame,
    future: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:

    def unexpected_create_model(
        self: XGBoostAdapter,
    ) -> XGBoostModel:

        raise AssertionError(
            "No se debe crear el modelo "
            "con datos invalidos"
        )

    monkeypatch.setattr(
        XGBoostAdapter,
        "_create_model",
        unexpected_create_model,
    )

    if case == "invalid_train":
        train = train.drop("sales")

    elif case == "invalid_future":
        future = future.with_columns(
            pl.lit(10.0).alias("sales")
        )

    elif case == "invalid_horizon":
        future = future.with_columns(
            pl.col("date") + pl.duration(days=1)
        )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        adapter(
            train,
            future,
            ORIGIN,
        )