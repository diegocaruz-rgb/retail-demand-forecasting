"""Pruebas del contrato de variables para forecasting."""

from retail_forecasting.config.settings import (
    CALENDAR_FEATURES,
    CATEGORICAL_FEATURES,
    DATE_COLUMN,
    EXCLUDED_FEATURES,
    EXOGENOUS_FEATURES,
    FORECAST_HORIZON,
    LAG_FEATURES,
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    ROLLING_FEATURES,
    ROLLING_SHIFT,
    ROLLING_WINDOWS,
    SALES_LAGS,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)


def test_target_column() -> None:
    assert TARGET_COLUMN == "sales"


def test_date_column() -> None:
    assert DATE_COLUMN == "date"


def test_series_columns() -> None:
    assert SERIES_COLUMNS == ("store_nbr", "family")


def test_categorical_features() -> None:
    assert CATEGORICAL_FEATURES == SERIES_COLUMNS


def test_exogenous_features() -> None:
    assert EXOGENOUS_FEATURES == ("onpromotion",)


def test_calendar_features() -> None:
    assert len(CALENDAR_FEATURES) == 8


def test_lag_features() -> None:
    expected = tuple(
        f"sales_lag_{lag}"
        for lag in SALES_LAGS
    )

    assert LAG_FEATURES == expected


def test_rolling_features() -> None:
    expected = tuple(
        f"sales_rolling_{stat}_{window}"
        for window in ROLLING_WINDOWS
        for stat in ("mean", "std")
    )

    assert ROLLING_FEATURES == expected


def test_numerical_features_count() -> None:
    assert len(NUMERICAL_FEATURES) == 21


def test_model_features_count() -> None:
    assert len(MODEL_FEATURES) == 23


def test_model_features_are_unique() -> None:
    assert len(MODEL_FEATURES) == len(
        set(MODEL_FEATURES)
    )


def test_feature_groups_do_not_overlap() -> None:
    assert set(CATEGORICAL_FEATURES).isdisjoint(
        NUMERICAL_FEATURES
    )


def test_model_features_composition() -> None:
    assert MODEL_FEATURES == (
        CATEGORICAL_FEATURES
        + NUMERICAL_FEATURES
    )


def test_numerical_features_composition() -> None:
    assert NUMERICAL_FEATURES == (
        EXOGENOUS_FEATURES
        + CALENDAR_FEATURES
        + LAG_FEATURES
        + ROLLING_FEATURES
    )


def test_excluded_features() -> None:
    assert set(EXCLUDED_FEATURES) == {
        "id",
        DATE_COLUMN,
        TARGET_COLUMN,
        "is_missing_date",
    }


def test_excluded_features_not_in_model() -> None:
    assert set(MODEL_FEATURES).isdisjoint(
        EXCLUDED_FEATURES
    )


def test_lags_respect_forecast_horizon() -> None:
    assert all(
        lag >= FORECAST_HORIZON
        for lag in SALES_LAGS
    )


def test_rolling_shift_respects_horizon() -> None:
    assert ROLLING_SHIFT >= FORECAST_HORIZON