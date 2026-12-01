
"""Pruebas de configuración del proyecto."""

from datetime import date

import pytest

from retail_forecasting.config.settings import (
    EXPECTED_SERIES,
    FORECAST_HORIZON,
    ROLLING_SHIFT,
    ROLLING_WINDOWS,
    SALES_LAGS,
    SELECTED_FAMILIES,
    SELECTED_STORES,
    SELECTION_CUTOFF,
    validate_feature_config,
)


def test_forecast_horizon() -> None:
    """El horizonte de predicción debe ser de 16 días."""
    assert FORECAST_HORIZON == 16


def test_selection_cutoff() -> None:
    """La selección utiliza datos hasta diciembre de 2016."""
    assert SELECTION_CUTOFF == date(2016, 12, 31)


def test_selected_stores() -> None:
    """Deben existir cinco tiendas únicas."""
    assert len(SELECTED_STORES) == 5
    assert len(set(SELECTED_STORES)) == 5


def test_selected_families() -> None:
    """Deben existir diez familias únicas."""
    assert len(SELECTED_FAMILIES) == 10
    assert len(set(SELECTED_FAMILIES)) == 10


def test_expected_series() -> None:
    """La configuración debe producir exactamente 50 series."""
    assert EXPECTED_SERIES == 50
    assert EXPECTED_SERIES == (
        len(SELECTED_STORES) * len(SELECTED_FAMILIES)
    )


def test_valid_feature_config() -> None:
    """Validar la configuración real del proyecto."""

    validate_feature_config(
        forecast_horizon=FORECAST_HORIZON,
        lags=SALES_LAGS,
        rolling_windows=ROLLING_WINDOWS,
        rolling_shift=ROLLING_SHIFT,
    )


def test_rolling_shift_matches_horizon() -> None:
    """Comprobar la vinculación con el horizonte."""

    assert ROLLING_SHIFT == FORECAST_HORIZON


@pytest.mark.parametrize(
    "horizon",
    [0, -1],
)
def test_invalid_forecast_horizon(
    horizon: int,
) -> None:
    """Rechazar horizontes inválidos."""

    with pytest.raises(ValueError, match="horizonte"):
        validate_feature_config(
            forecast_horizon=horizon,
            lags=SALES_LAGS,
            rolling_windows=ROLLING_WINDOWS,
            rolling_shift=ROLLING_SHIFT,
        )


@pytest.mark.parametrize(
    "lags",
    [(), (0,), (-1,), (7, 16), (16, 16)],
)
def test_invalid_feature_lags(
    lags: tuple[int, ...],
) -> None:
    """Rechazar lags inválidos o inseguros."""

    with pytest.raises(ValueError, match="lags"):
        validate_feature_config(
            forecast_horizon=16,
            lags=lags,
            rolling_windows=ROLLING_WINDOWS,
            rolling_shift=16,
        )


@pytest.mark.parametrize(
    "windows",
    [(), (0,), (1,), (-7,), (7, 7)],
)
def test_invalid_feature_windows(
    windows: tuple[int, ...],
) -> None:
    """Rechazar ventanas inválidas."""

    with pytest.raises(ValueError, match="ventanas"):
        validate_feature_config(
            forecast_horizon=16,
            lags=SALES_LAGS,
            rolling_windows=windows,
            rolling_shift=16,
        )


@pytest.mark.parametrize(
    "shift",
    [-1, 0, 7, 15],
)
def test_unsafe_rolling_shift(
    shift: int,
) -> None:
    """Rechazar desplazamientos que permitan leakage."""

    with pytest.raises(ValueError, match="desplazamiento"):
        validate_feature_config(
            forecast_horizon=16,
            lags=SALES_LAGS,
            rolling_windows=ROLLING_WINDOWS,
            rolling_shift=shift,
        )


def test_larger_forecast_horizon() -> None:
    """Detectar lags incompatibles al ampliar el horizonte."""

    with pytest.raises(ValueError, match="lags"):
        validate_feature_config(
            forecast_horizon=30,
            lags=SALES_LAGS,
            rolling_windows=ROLLING_WINDOWS,
            rolling_shift=30,
        )


def test_valid_custom_feature_config() -> None:
    """Permitir configuraciones alternativas seguras."""

    validate_feature_config(
        forecast_horizon=30,
        lags=(30, 35, 56, 364),
        rolling_windows=(7, 14, 28),
        rolling_shift=30,
    )
