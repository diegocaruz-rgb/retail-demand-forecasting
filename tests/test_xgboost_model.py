"""Pruebas unitarias del modelo global XGBoost."""

import numpy as np
import polars as pl
import pytest
from numpy.typing import ArrayLike

from retail_forecasting.config.settings import (
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)
from retail_forecasting.config.xgboost_config import (
    XGBoostConfig,
    XGBoostVariant,
)
from retail_forecasting.forecasting.xgboost_model import (
    XGBoostModel,
)


@pytest.fixture
def sample_data() -> pl.DataFrame:
    """Genera datos sinteticos para cuatro series."""

    return pl.DataFrame(
        {
            "store_nbr": [3, 3, 3, 3, 11, 11, 11, 11],
            "family": [
                "DAIRY",
                "DAIRY",
                "PRODUCE",
                "PRODUCE",
                "DAIRY",
                "DAIRY",
                "PRODUCE",
                "PRODUCE",
            ],
            TARGET_COLUMN: [
                0.0, 10.0, 20.0, 30.0,
                40.0, 50.0, 60.0, 70.0,
            ],
        }
    ).with_columns(
        [
            pl.Series(
                column,
                [float(i) for i in range(8)],
            )
            for column in NUMERICAL_FEATURES
        ]
    )


@pytest.fixture
def small_config() -> XGBoostConfig:
    """Configuracion ligera para pruebas unitarias."""

    return XGBoostConfig(
        n_estimators=5,
        max_depth=2,
        min_child_weight=1.0,
        n_jobs=1,
    )

def test_default_configuration() -> None:
    model = XGBoostModel()

    assert model.config == XGBoostConfig()
    assert model.config.variant == XGBoostVariant.LOG_TARGET


def test_custom_configuration(
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    assert model.config is small_config


def test_initial_state() -> None:
    model = XGBoostModel()

    assert not model.is_fitted


def test_feature_names_before_fit() -> None:
    model = XGBoostModel()

    with pytest.raises(RuntimeError, match="no ha sido entrenado"):
        _ = model.feature_names


def test_predict_before_fit(
    sample_data: pl.DataFrame,
) -> None:
    model = XGBoostModel()

    with pytest.raises(RuntimeError, match="no ha sido entrenado"):
        model.predict(sample_data)


@pytest.mark.parametrize("variant", list(XGBoostVariant))
def test_prepare_target(
    sample_data: pl.DataFrame,
    variant: XGBoostVariant,
) -> None:
    model = XGBoostModel(
        config=XGBoostConfig(variant=variant)
    )

    original = sample_data.get_column(
        TARGET_COLUMN
    ).to_numpy()

    result = model._prepare_target(sample_data)

    expected = (
        np.log1p(original)
        if variant == XGBoostVariant.LOG_TARGET
        else original
    )

    np.testing.assert_array_equal(result, expected)

    assert result.dtype == np.float64
    assert result.shape == (8,)


def test_missing_target(
    sample_data: pl.DataFrame,
) -> None:
    model = XGBoostModel()

    with pytest.raises(ValueError, match="Falta la columna objetivo"):
        model.fit(sample_data.drop(TARGET_COLUMN))


def test_empty_training_data(
    sample_data: pl.DataFrame,
) -> None:
    model = XGBoostModel()

    with pytest.raises(ValueError, match="vacio"):
        model.fit(sample_data.head(0))


def test_non_numeric_target(
    sample_data: pl.DataFrame,
) -> None:
    model = XGBoostModel()

    invalid_data = sample_data.with_columns(
        pl.col(TARGET_COLUMN).cast(pl.String)
    )

    with pytest.raises(TypeError, match="debe ser numerica"):
        model.fit(invalid_data)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (None, "valores nulos"),
        (float("nan"), "valores no finitos"),
        (float("inf"), "valores no finitos"),
        (float("-inf"), "valores no finitos"),
        (-1.0, "valores negativos"),
    ],
)
def test_invalid_target(
    sample_data: pl.DataFrame,
    value: float | None,
    message: str,
) -> None:
    model = XGBoostModel()

    invalid_data = sample_data.with_columns(
        pl.lit(value, dtype=pl.Float64).alias(TARGET_COLUMN)
    )

    with pytest.raises(ValueError, match=message):
        model.fit(invalid_data)

    assert not model.is_fitted



@pytest.mark.parametrize("variant", list(XGBoostVariant))
def test_restore_predictions(
    variant: XGBoostVariant,
) -> None:
    model = XGBoostModel(
        config=XGBoostConfig(variant=variant)
    )

    original = np.array(
        [0.0, 10.0, 100.0, 1000.0],
        dtype=np.float64,
    )

    raw = (
        np.log1p(original)
        if model.config.log_target
        else original
    )

    result = model._restore_predictions(raw)

    np.testing.assert_allclose(
        result,
        original,
        rtol=1e-10,
        atol=1e-10,
    )

    assert result.dtype == np.float64


@pytest.mark.parametrize("variant", list(XGBoostVariant))
def test_negative_predictions_clipping(
    variant: XGBoostVariant,
) -> None:
    model = XGBoostModel(
        config=XGBoostConfig(variant=variant)
    )

    result = model._restore_predictions(
        [-10.0, -1.0, -0.5, 0.0]
    )

    np.testing.assert_array_equal(
        result,
        np.zeros(4, dtype=np.float64),
    )


@pytest.mark.parametrize(
    ("predictions", "message"),
    [
        ([], "vacio"),
        ([[1.0, 2.0]], "unidimensionales"),
        ([float("nan")], "valores no finitos"),
        ([float("inf")], "valores no finitos"),
        ([float("-inf")], "valores no finitos"),
    ],
)
def test_invalid_predictions(
    predictions: ArrayLike,
    message: str,
) -> None:
    model = XGBoostModel()

    with pytest.raises(ValueError, match=message):
        model._restore_predictions(predictions)


def test_inverse_transformation_overflow() -> None:
    model = XGBoostModel(
        config=XGBoostConfig(
            variant=XGBoostVariant.LOG_TARGET
        )
    )

    with pytest.raises(
        ValueError,
        match="predicciones restauradas contienen valores no finitos",
    ):
        model._restore_predictions([1000.0])


@pytest.mark.parametrize("variant", list(XGBoostVariant))
def test_fit_and_predict(
    sample_data: pl.DataFrame,
    variant: XGBoostVariant,
) -> None:
    model = XGBoostModel(
        config=XGBoostConfig(
            variant=variant,
            n_estimators=5,
            max_depth=2,
            min_child_weight=1.0,
            n_jobs=1,
        )
    )

    result = model.fit(sample_data)

    assert result is model
    assert model.is_fitted
    assert len(model.feature_names) == 25

    future = sample_data.select(*MODEL_FEATURES)

    predictions = model.predict(future)

    assert predictions.shape == (8,)
    assert predictions.dtype == np.float64
    assert np.isfinite(predictions).all()
    assert np.all(predictions >= 0)


def test_prediction_does_not_require_target(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    model.fit(sample_data)

    with_target = model.predict(sample_data)

    without_target = model.predict(
        sample_data.drop(TARGET_COLUMN)
    )

    np.testing.assert_array_equal(
        with_target,
        without_target,
    )


def test_prediction_ignores_target_values(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    model.fit(sample_data)

    original = model.predict(sample_data)

    modified = sample_data.with_columns(
        pl.lit(999999.0).alias(TARGET_COLUMN)
    )

    predictions = model.predict(modified)

    np.testing.assert_array_equal(
        original,
        predictions,
    )


def test_prediction_preserves_row_order(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    model.fit(sample_data)

    original = model.predict(sample_data)

    reversed_predictions = model.predict(
        sample_data.reverse()
    )

    np.testing.assert_array_equal(
        original[::-1],
        reversed_predictions,
    )


def test_repeated_predictions(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    model.fit(sample_data)

    first = model.predict(sample_data)
    second = model.predict(sample_data)

    np.testing.assert_array_equal(first, second)


def test_failed_first_fit(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    invalid_data = sample_data.drop("family")

    with pytest.raises(ValueError):
        model.fit(invalid_data)

    assert not model.is_fitted

    with pytest.raises(RuntimeError):
        _ = model.feature_names


def test_successful_refit(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    model.fit(sample_data)

    original = model.predict(sample_data)

    modified = sample_data.with_columns(
        (pl.col(TARGET_COLUMN) * 10).alias(TARGET_COLUMN)
    )

    model.fit(modified)

    updated = model.predict(sample_data)

    assert model.is_fitted
    assert not np.array_equal(original, updated)


def test_failed_refit_preserves_previous_model(
    sample_data: pl.DataFrame,
    small_config: XGBoostConfig,
) -> None:
    model = XGBoostModel(config=small_config)

    model.fit(sample_data)

    original_predictions = model.predict(sample_data)
    original_features = model.feature_names

    invalid_data = sample_data.drop("family")

    with pytest.raises(ValueError):
        model.fit(invalid_data)

    assert model.is_fitted
    assert model.feature_names == original_features

    current_predictions = model.predict(sample_data)

    np.testing.assert_array_equal(
        original_predictions,
        current_predictions,
    )