"""Pruebas unitarias de las métricas de forecasting."""

from collections.abc import Callable
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_log_error,
)

from retail_forecasting.evaluation.metrics import (
    MetricResult,
    calculate_metrics,
    mae,
    rmsle,
    wape,
)

MetricFunction = Callable[[ArrayLike, ArrayLike], float]

METRIC_FUNCTIONS = (rmsle, wape, mae)


@pytest.fixture
def datos_evaluacion() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Construir datos con resultados conocidos."""

    actual = np.array(
        [100, 500, 1000],
        dtype=np.float64,
    )

    predicted = np.array(
        [120, 450, 1100],
        dtype=np.float64,
    )

    return actual, predicted


def test_rmsle_known_result(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    assert rmsle(actual, predicted) == pytest.approx(
        0.1326179280271359
    )


def test_wape_known_result(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    assert wape(actual, predicted) == pytest.approx(
        10.625
    )


def test_mae_known_result(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    assert mae(actual, predicted) == pytest.approx(
        56.666666666666664
    )


def test_rmsle_matches_sklearn(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    expected = root_mean_squared_log_error(
        actual,
        predicted,
    )

    assert rmsle(actual, predicted) == pytest.approx(
        expected
    )


def test_mae_matches_sklearn(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    expected = mean_absolute_error(
        actual,
        predicted,
    )

    assert mae(actual, predicted) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_perfect_prediction(
    metric: MetricFunction,
) -> None:
    actual = [100, 200, 300]

    assert metric(actual, actual) == 0.0


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_returns_python_float(
    metric: MetricFunction,
) -> None:
    result = metric(
        [100, 200],
        [110, 190],
    )

    assert type(result) is float


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_single_observation(
    metric: MetricFunction,
) -> None:
    result = metric([100], [120])

    assert np.isfinite(result)
    assert result > 0


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_supported_input_types(
    metric: MetricFunction,
) -> None:
    result_list = metric(
        [100, 200],
        [110, 190],
    )

    result_tuple = metric(
        (100, 200),
        (110, 190),
    )

    result_array = metric(
        np.array([100, 200]),
        np.array([110, 190]),
    )

    assert result_list == pytest.approx(result_tuple)
    assert result_list == pytest.approx(result_array)


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
@pytest.mark.parametrize(
    "actual, predicted",
    [
        ([], []),
        ([], [100]),
        ([100], []),
    ],
)
def test_empty_inputs(
    metric: MetricFunction,
    actual: ArrayLike,
    predicted: ArrayLike,
) -> None:
    with pytest.raises(
        ValueError,
        match="no pueden estar vacías",
    ):
        metric(actual, predicted)


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_different_lengths(
    metric: MetricFunction,
) -> None:
    with pytest.raises(
        ValueError,
        match="misma longitud",
    ):
        metric(
            [100, 200, 300],
            [100, 200],
        )


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
@pytest.mark.parametrize(
    "actual, predicted",
    [
        (100, 100),
        ([[100, 200]], [[110, 190]]),
        ([100, 200], [[110, 190]]),
        ([[100, 200]], [110, 190]),
    ],
)
def test_invalid_dimensions(
    metric: MetricFunction,
    actual: ArrayLike,
    predicted: ArrayLike,
) -> None:
    with pytest.raises(
        ValueError,
        match="unidimensionales",
    ):
        metric(actual, predicted)


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_actual(
    metric: MetricFunction,
    invalid_value: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="ventas reales contienen valores no finitos",
    ):
        metric(
            [100, invalid_value],
            [100, 200],
        )


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_prediction(
    metric: MetricFunction,
    invalid_value: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="pronósticos contienen valores no finitos",
    ):
        metric(
            [100, 200],
            [100, invalid_value],
        )


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_negative_actual(
    metric: MetricFunction,
) -> None:
    with pytest.raises(
        ValueError,
        match="ventas reales no pueden ser negativas",
    ):
        metric(
            [100, -200],
            [100, 200],
        )


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_negative_prediction(
    metric: MetricFunction,
) -> None:
    with pytest.raises(
        ValueError,
        match="pronósticos no pueden ser negativos",
    ):
        metric(
            [100, 200],
            [100, -200],
        )


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_zero_sales_allowed(
    metric: MetricFunction,
) -> None:
    result = metric(
        [0, 100, 200],
        [10, 110, 190],
    )

    assert np.isfinite(result)
    assert result > 0


def test_wape_with_individual_zero_sales() -> None:
    result = wape(
        [0, 100, 200],
        [10, 110, 190],
    )

    assert result == pytest.approx(10.0)


def test_wape_all_actual_zero() -> None:
    with pytest.raises(
        ValueError,
        match="WAPE indefinido",
    ):
        wape(
            [0, 0, 0],
            [10, 20, 30],
        )


def test_wape_all_actual_and_prediction_zero() -> None:
    with pytest.raises(
        ValueError,
        match="WAPE indefinido",
    ):
        wape(
            [0, 0, 0],
            [0, 0, 0],
        )


def test_mae_all_actual_zero() -> None:
    assert mae(
        [0, 0, 0],
        [10, 20, 30],
    ) == pytest.approx(20.0)


def test_rmsle_all_actual_zero() -> None:
    actual = [0, 0, 0]
    predicted = [10, 20, 30]

    expected = root_mean_squared_log_error(
        actual,
        predicted,
    )

    assert rmsle(actual, predicted) == pytest.approx(
        expected
    )


def test_rmsle_all_zero_perfect_prediction() -> None:
    assert rmsle([0, 0], [0, 0]) == 0.0


def test_mae_all_zero_perfect_prediction() -> None:
    assert mae([0, 0], [0, 0]) == 0.0


def test_wape_can_exceed_one_hundred_percent() -> None:
    result = wape(
        [100, 100],
        [300, 300],
    )

    assert result == pytest.approx(200.0)


def test_calculate_metrics_returns_dataclass() -> None:
    result = calculate_metrics(
        [100, 200],
        [110, 190],
    )

    assert isinstance(result, MetricResult)


def test_calculate_metrics_consistency(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    result = calculate_metrics(
        actual,
        predicted,
    )

    assert result.rmsle == pytest.approx(
        rmsle(actual, predicted)
    )

    assert result.wape == pytest.approx(
        wape(actual, predicted)
    )

    assert result.mae == pytest.approx(
        mae(actual, predicted)
    )


def test_calculate_metrics_observation_count() -> None:
    result = calculate_metrics(
        [100, 200, 300],
        [110, 190, 310],
    )

    assert result.n_observations == 3
    assert type(result.n_observations) is int


def test_calculate_metrics_perfect_prediction() -> None:
    result = calculate_metrics(
        [100, 200, 300],
        [100, 200, 300],
    )

    assert result == MetricResult(
        rmsle=0.0,
        wape=0.0,
        mae=0.0,
        n_observations=3,
    )


def test_calculate_metrics_invalid_input() -> None:
    with pytest.raises(
        ValueError,
        match="misma longitud",
    ):
        calculate_metrics(
            [100, 200],
            [100],
        )


def test_calculate_metrics_undefined_wape() -> None:
    with pytest.raises(
        ValueError,
        match="WAPE indefinido",
    ):
        calculate_metrics(
            [0, 0],
            [10, 20],
        )


def test_metric_result_is_immutable() -> None:
    result = calculate_metrics(
        [100, 200],
        [110, 190],
    )

    with pytest.raises(FrozenInstanceError):
        result.mae = 100.0  # type: ignore[misc]


@pytest.mark.parametrize("metric", METRIC_FUNCTIONS)
def test_original_inputs_unchanged(
    metric: MetricFunction,
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    original_actual = actual.copy()
    original_predicted = predicted.copy()

    metric(actual, predicted)

    np.testing.assert_array_equal(
        actual,
        original_actual,
    )

    np.testing.assert_array_equal(
        predicted,
        original_predicted,
    )


def test_calculate_metrics_inputs_unchanged(
    datos_evaluacion: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
    ],
) -> None:
    actual, predicted = datos_evaluacion

    original_actual = actual.copy()
    original_predicted = predicted.copy()

    calculate_metrics(actual, predicted)

    np.testing.assert_array_equal(
        actual,
        original_actual,
    )

    np.testing.assert_array_equal(
        predicted,
        original_predicted,
    )