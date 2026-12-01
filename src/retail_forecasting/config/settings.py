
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