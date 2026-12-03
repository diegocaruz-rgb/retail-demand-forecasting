
"""Configuración inicial de la plataforma de forecasting."""

from datetime import date

# Horizonte de predicción
FORECAST_HORIZON = 16

# Corte utilizado para seleccionar las series
SELECTION_CUTOFF = date(2016, 12, 31)

# Tiendas seleccionadas
SELECTED_STORES: tuple[int, ...] = (
    3,
    11,
    28,
    40,
    44,
)

# Familias seleccionadas
SELECTED_FAMILIES: tuple[str, ...] = (
    "AUTOMOTIVE",
    "BEVERAGES",
    "CELEBRATION",
    "DAIRY",
    "LIQUOR,WINE,BEER",
    "MAGAZINES",
    "MEATS",
    "PET SUPPLIES",
    "PREPARED FOODS",
    "PRODUCE",
)

# Número esperado de series
EXPECTED_SERIES = (
    len(SELECTED_STORES) * len(SELECTED_FAMILIES)
)

# Configuración de ingeniería de características.
SALES_LAGS: tuple[int, ...] = (16, 21, 28, 35, 56, 364)

ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28)

ROLLING_SHIFT: int = FORECAST_HORIZON

def validate_feature_config(
    forecast_horizon: int,
    lags: tuple[int, ...],
    rolling_windows: tuple[int, ...],
    rolling_shift: int,
) -> None:
    """Validar la configuración temporal de las características."""

    if forecast_horizon <= 0:
        raise ValueError(
            "El horizonte de predicción debe ser positivo"
        )

    if not lags:
        raise ValueError("La selección de lags está vacía")

    if any(lag < forecast_horizon for lag in lags):
        raise ValueError(
            "Los lags no pueden ser menores al horizonte de predicción"
        )

    if len(set(lags)) != len(lags):
        raise ValueError("Los lags no deben estar duplicados")

    if not rolling_windows:
        raise ValueError("La selección de ventanas está vacía")

    if any(size < 2 for size in rolling_windows):
        raise ValueError(
            "Las ventanas deben contener al menos dos días"
        )

    if len(set(rolling_windows)) != len(rolling_windows):
        raise ValueError(
            "Las ventanas no deben estar duplicadas"
        )

    if rolling_shift < forecast_horizon:
        raise ValueError(
            "El desplazamiento rolling no puede ser menor "
            "al horizonte de predicción"
        )

# Cobertura temporal del histórico de entrenamiento.
HISTORY_START_DATE: date = date(2013, 1, 1)
HISTORY_END_DATE: date = date(2017, 8, 15)

# Configuración del modelo de forecasting.

TARGET_COLUMN: str = "sales"

DATE_COLUMN: str = "date"

SERIES_COLUMNS: tuple[str, ...] = (
    "store_nbr",
    "family",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "store_nbr",
    "family",
)

EXOGENOUS_FEATURES: tuple[str, ...] = (
    "onpromotion",
)

CALENDAR_FEATURES: tuple[str, ...] = (
    "year",
    "month",
    "day_of_month",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "quarter",
    "is_weekend",
)

LAG_FEATURES: tuple[str, ...] = tuple(
    f"sales_lag_{lag}"
    for lag in SALES_LAGS
)

ROLLING_FEATURES: tuple[str, ...] = tuple(
    f"sales_rolling_{stat}_{window}"
    for window in ROLLING_WINDOWS
    for stat in ("mean", "std")
)

NUMERICAL_FEATURES: tuple[str, ...] = (
    EXOGENOUS_FEATURES
    + CALENDAR_FEATURES
    + LAG_FEATURES
    + ROLLING_FEATURES
)

MODEL_FEATURES: tuple[str, ...] = (
    CATEGORICAL_FEATURES
    + NUMERICAL_FEATURES
)

EXCLUDED_FEATURES: tuple[str, ...] = (
    "id",
    DATE_COLUMN,
    TARGET_COLUMN,
    "is_missing_date",
)

# Configuración de evaluación temporal.

N_BACKTEST_FOLDS: int = 5

BACKTEST_STEP: int = FORECAST_HORIZON

TEST_HORIZON: int = FORECAST_HORIZON

# Configuración del modelo baseline.
SEASONAL_PERIOD: int = 7