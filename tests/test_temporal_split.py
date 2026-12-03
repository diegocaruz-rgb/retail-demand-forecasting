"""Pruebas del generador de ventanas temporales."""

from dataclasses import FrozenInstanceError
from datetime import date, timedelta

import pytest

from retail_forecasting.config.settings import (
    BACKTEST_STEP,
    FORECAST_HORIZON,
    HISTORY_END_DATE,
    HISTORY_START_DATE,
    N_BACKTEST_FOLDS,
    SELECTION_CUTOFF,
    TEST_HORIZON,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalSplit,
    TemporalWindow,
    generate_temporal_splits,
)


@pytest.fixture
def particiones() -> TemporalSplit:
    """Generar las ventanas temporales del proyecto."""

    return generate_temporal_splits(
        history_start=HISTORY_START_DATE,
        history_end=HISTORY_END_DATE,
        forecast_horizon=FORECAST_HORIZON,
        n_folds=N_BACKTEST_FOLDS,
        step=BACKTEST_STEP,
        test_horizon=TEST_HORIZON,
    )


def test_returns_temporal_split(
    particiones: TemporalSplit,
) -> None:
    assert isinstance(particiones, TemporalSplit)


def test_number_of_validation_windows(
    particiones: TemporalSplit,
) -> None:
    assert len(particiones.validation_windows) == 5


def test_window_types(
    particiones: TemporalSplit,
) -> None:
    assert all(
        isinstance(window, TemporalWindow)
        for window in particiones.validation_windows
    )

    assert isinstance(
        particiones.test_window,
        TemporalWindow,
    )


def test_fold_numbering(
    particiones: TemporalSplit,
) -> None:
    assert [
        window.fold
        for window in particiones.validation_windows
    ] == [1, 2, 3, 4, 5]

    assert particiones.test_window.fold == 6


def test_first_validation_window(
    particiones: TemporalSplit,
) -> None:
    window = particiones.validation_windows[0]

    assert window.train_start == date(2013, 1, 1)
    assert window.train_end == date(2017, 5, 11)
    assert window.evaluation_start == date(2017, 5, 12)
    assert window.evaluation_end == date(2017, 5, 27)


def test_last_validation_window(
    particiones: TemporalSplit,
) -> None:
    window = particiones.validation_windows[-1]

    assert window.train_end == date(2017, 7, 14)
    assert window.evaluation_start == date(2017, 7, 15)
    assert window.evaluation_end == date(2017, 7, 30)


def test_final_test_window(
    particiones: TemporalSplit,
) -> None:
    window = particiones.test_window

    assert window.train_end == date(2017, 7, 30)
    assert window.evaluation_start == date(2017, 7, 31)
    assert window.evaluation_end == date(2017, 8, 15)


def test_evaluation_days(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    assert all(
        window.evaluation_days == FORECAST_HORIZON
        for window in windows
    )


def test_training_days(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    assert [
        window.training_days
        for window in windows
    ] == [1592, 1608, 1624, 1640, 1656, 1672]


def test_expanding_training_window(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    assert all(
        window.train_start == HISTORY_START_DATE
        for window in windows
    )

    for previous, following in zip(
        windows[:-1],
        windows[1:],
        strict=True,
    ):
        assert following.train_end > previous.train_end

        assert (
            following.training_days
            - previous.training_days
            == BACKTEST_STEP
        )


def test_training_precedes_evaluation(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    for window in windows:
        assert (
            window.train_end + timedelta(days=1)
            == window.evaluation_start
        )


def test_evaluation_windows_do_not_overlap(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    for previous, following in zip(
        windows[:-1],
        windows[1:],
        strict=True,
    ):
        assert (
            previous.evaluation_end
            < following.evaluation_start
        )


def test_consecutive_evaluation_windows(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    for previous, following in zip(
        windows[:-1],
        windows[1:],
        strict=True,
    ):
        assert (
            previous.evaluation_end + timedelta(days=1)
            == following.evaluation_start
        )


def test_evaluation_after_selection_cutoff(
    particiones: TemporalSplit,
) -> None:
    windows = (
        *particiones.validation_windows,
        particiones.test_window,
    )

    assert all(
        window.evaluation_start > SELECTION_CUTOFF
        for window in windows
    )


def test_test_window_ends_at_history_end(
    particiones: TemporalSplit,
) -> None:
    assert (
        particiones.test_window.evaluation_end
        == HISTORY_END_DATE
    )


def test_window_is_immutable(
    particiones: TemporalSplit,
) -> None:
    window = particiones.validation_windows[0]

    with pytest.raises(FrozenInstanceError):
        window.fold = 100  # type: ignore[misc]


@pytest.mark.parametrize(
    "history_start, history_end",
    [
        (date(2017, 1, 1), date(2017, 1, 1)),
        (date(2017, 2, 1), date(2017, 1, 1)),
    ],
)
def test_invalid_history_range(
    history_start: date,
    history_end: date,
) -> None:
    with pytest.raises(
        ValueError,
        match="Rango histórico inválido",
    ):
        generate_temporal_splits(
            history_start=history_start,
            history_end=history_end,
            forecast_horizon=16,
            n_folds=5,
            step=16,
            test_horizon=16,
        )


@pytest.mark.parametrize(
    "horizon",
    [0, -1],
)
def test_invalid_forecast_horizon(
    horizon: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="El horizonte debe ser positivo",
    ):
        generate_temporal_splits(
            history_start=HISTORY_START_DATE,
            history_end=HISTORY_END_DATE,
            forecast_horizon=horizon,
            n_folds=5,
            step=16,
            test_horizon=16,
        )


@pytest.mark.parametrize(
    "n_folds",
    [0, -1],
)
def test_invalid_number_of_folds(
    n_folds: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="El número de folds debe ser positivo",
    ):
        generate_temporal_splits(
            history_start=HISTORY_START_DATE,
            history_end=HISTORY_END_DATE,
            forecast_horizon=16,
            n_folds=n_folds,
            step=16,
            test_horizon=16,
        )


@pytest.mark.parametrize(
    "step",
    [0, -1, 7, 15],
)
def test_invalid_step(
    step: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="desplazamiento no puede ser menor",
    ):
        generate_temporal_splits(
            history_start=HISTORY_START_DATE,
            history_end=HISTORY_END_DATE,
            forecast_horizon=16,
            n_folds=5,
            step=step,
            test_horizon=16,
        )


@pytest.mark.parametrize(
    "test_horizon",
    [0, -1],
)
def test_invalid_test_horizon(
    test_horizon: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="horizonte de prueba debe ser positivo",
    ):
        generate_temporal_splits(
            history_start=HISTORY_START_DATE,
            history_end=HISTORY_END_DATE,
            forecast_horizon=16,
            n_folds=5,
            step=16,
            test_horizon=test_horizon,
        )


@pytest.mark.parametrize(
    "test_horizon",
    [7, 30],
)
def test_incompatible_test_horizon(
    test_horizon: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="horizonte de prueba debe coincidir",
    ):
        generate_temporal_splits(
            history_start=HISTORY_START_DATE,
            history_end=HISTORY_END_DATE,
            forecast_horizon=16,
            n_folds=5,
            step=16,
            test_horizon=test_horizon,
        )


def test_insufficient_history() -> None:
    with pytest.raises(
        ValueError,
        match="Histórico insuficiente",
    ):
        generate_temporal_splits(
            history_start=date(2017, 1, 1),
            history_end=date(2017, 2, 1),
            forecast_horizon=16,
            n_folds=5,
            step=16,
            test_horizon=16,
        )


def test_single_fold() -> None:
    result = generate_temporal_splits(
        history_start=HISTORY_START_DATE,
        history_end=HISTORY_END_DATE,
        forecast_horizon=16,
        n_folds=1,
        step=16,
        test_horizon=16,
    )

    assert len(result.validation_windows) == 1

    assert result.validation_windows[0].fold == 1
    assert result.test_window.fold == 2


def test_step_greater_than_horizon() -> None:
    result = generate_temporal_splits(
        history_start=HISTORY_START_DATE,
        history_end=HISTORY_END_DATE,
        forecast_horizon=16,
        n_folds=3,
        step=30,
        test_horizon=16,
    )

    windows = result.validation_windows

    for previous, following in zip(
        windows[:-1],
        windows[1:],
        strict=True,
    ):
        assert (
            following.evaluation_start
            - previous.evaluation_start
        ).days == 30

        assert (
            following.evaluation_start
            - previous.evaluation_end
        ).days == 15

        assert following.evaluation_days == 16