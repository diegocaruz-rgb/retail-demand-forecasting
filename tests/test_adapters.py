"""Pruebas de adaptadores de modelos de forecasting."""

from datetime import date, timedelta

import polars as pl
import pytest

from retail_forecasting.forecasting.adapters import (
    SeasonalNaiveAdapter,
)
from retail_forecasting.forecasting.contracts import (
    ForecastModel,
)
from retail_forecasting.forecasting.seasonal_naive import (
    seasonal_naive_forecast,
)

FORECAST_ORIGIN = date(2017, 1, 14)

KEYS = ["date", "store_nbr", "family"]


@pytest.fixture
def train() -> pl.DataFrame:
    """Construir dos series históricas de 14 días."""

    rows = [
        {
            "date": date(2017, 1, day),
            "store_nbr": store,
            "family": family,
            "sales": float(day * multiplier),
        }
        for store, family, multiplier in (
            (3, "DAIRY", 1),
            (11, "MEATS", 10),
        )
        for day in range(1, 15)
    ]

    return pl.DataFrame(
        rows,
        schema_overrides={
            "store_nbr": pl.Int32,
            "sales": pl.Float64,
        },
    )


@pytest.fixture
def future() -> pl.DataFrame:
    """Construir las claves de 16 días futuros."""

    rows = [
        {
            "date": FORECAST_ORIGIN + timedelta(days=day),
            "store_nbr": store,
            "family": family,
        }
        for store, family in (
            (3, "DAIRY"),
            (11, "MEATS"),
        )
        for day in range(1, 17)
    ]

    return pl.DataFrame(
        rows,
        schema_overrides={
            "store_nbr": pl.Int32,
        },
    )


def test_adapter_returns_dataframe(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Comprobar el tipo de resultado."""

    model = SeasonalNaiveAdapter()

    result = model(train, future, FORECAST_ORIGIN)

    assert isinstance(result, pl.DataFrame)


def test_adapter_respects_protocol(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Comprobar compatibilidad con ForecastModel."""

    model: ForecastModel = SeasonalNaiveAdapter()

    result = model(
        train=train,
        future=future,
        forecast_origin=FORECAST_ORIGIN,
    )

    assert result.shape == (32, 4)


def test_adapter_output_columns(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Comprobar las columnas del contrato predictivo."""

    result = SeasonalNaiveAdapter()(
        train, future, FORECAST_ORIGIN
    )

    assert result.columns == [
        "date",
        "store_nbr",
        "family",
        "prediction",
    ]


def test_adapter_matches_original_model(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Comprobar equivalencia con el algoritmo original."""

    result = SeasonalNaiveAdapter()(
        train, future, FORECAST_ORIGIN
    )

    expected = seasonal_naive_forecast(
        train=train,
        forecast_origin=FORECAST_ORIGIN,
        horizon=16,
        seasonal_period=7,
    )

    assert result.equals(expected)


@pytest.mark.parametrize("horizon", [1, 7, 10, 16])
def test_adapter_infers_horizon(
    train: pl.DataFrame,
    future: pl.DataFrame,
    horizon: int,
) -> None:
    """Comprobar la determinación automática del horizonte."""

    limited_future = future.filter(
        pl.col("date")
        <= FORECAST_ORIGIN + timedelta(days=horizon)
    )

    result = SeasonalNaiveAdapter()(
        train, limited_future, FORECAST_ORIGIN
    )

    assert result.height == horizon * 2

    assert result["date"].n_unique() == horizon

    assert result["date"].max() == (
        FORECAST_ORIGIN + timedelta(days=horizon)
    )


@pytest.mark.parametrize("period", [1, 3, 7])
def test_adapter_respects_seasonal_period(
    train: pl.DataFrame,
    future: pl.DataFrame,
    period: int,
) -> None:
    """Comprobar la configuración del periodo estacional."""

    model = SeasonalNaiveAdapter(
        seasonal_period=period
    )

    result = model(
        train, future, FORECAST_ORIGIN
    )

    expected = seasonal_naive_forecast(
        train=train,
        forecast_origin=FORECAST_ORIGIN,
        horizon=16,
        seasonal_period=period,
    )

    assert result.equals(expected)


@pytest.mark.parametrize("period", [0, -1, -7])
def test_adapter_rejects_invalid_period(
    period: int,
) -> None:
    """Rechazar periodos estacionales no positivos."""

    with pytest.raises(
        ValueError,
        match="periodo estacional",
    ):
        SeasonalNaiveAdapter(
            seasonal_period=period
        )


@pytest.mark.parametrize("column", KEYS)
def test_adapter_rejects_missing_columns(
    train: pl.DataFrame,
    future: pl.DataFrame,
    column: str,
) -> None:
    """Rechazar claves futuras faltantes."""

    invalid_future = future.drop(column)

    with pytest.raises(
        ValueError,
        match="Columnas faltantes",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


def test_adapter_rejects_empty_future(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Rechazar un conjunto futuro vacío."""

    with pytest.raises(
        ValueError,
        match="conjunto futuro está vacío",
    ):
        SeasonalNaiveAdapter()(
            train,
            future.head(0),
            FORECAST_ORIGIN,
        )


def test_adapter_rejects_future_target(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Impedir que el modelo reciba ventas reales futuras."""

    invalid_future = future.with_columns(
        pl.lit(100.0).alias("sales")
    )

    with pytest.raises(
        ValueError,
        match="no debe contener el target",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


def test_adapter_rejects_invalid_date_type(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Rechazar fechas con tipos incompatibles."""

    invalid_future = future.with_columns(
        pl.col("date").cast(pl.String)
    )

    with pytest.raises(
        ValueError,
        match="tipo Date",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


@pytest.mark.parametrize("column", KEYS)
def test_adapter_rejects_null_keys(
    train: pl.DataFrame,
    future: pl.DataFrame,
    column: str,
) -> None:
    """Rechazar valores nulos en las claves."""

    invalid_future = future.with_columns(
        pl.lit(
            None,
            dtype=future.schema[column],
        ).alias(column)
    )

    with pytest.raises(
        ValueError,
        match="claves nulas",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


def test_adapter_rejects_duplicate_keys(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Rechazar registros futuros duplicados."""

    invalid_future = pl.concat(
        [future, future.head(1)]
    )

    with pytest.raises(
        ValueError,
        match="claves duplicadas",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


def test_adapter_rejects_nonconsecutive_dates(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Rechazar huecos en el calendario futuro."""

    invalid_future = future.filter(
        pl.col("date") != date(2017, 1, 20)
    )

    with pytest.raises(
        ValueError,
        match="fechas futuras deben ser consecutivas",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


def test_adapter_rejects_incorrect_start_date(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Rechazar fechas que no comienzan después del origen."""

    invalid_future = future.filter(
        pl.col("date") > date(2017, 1, 15)
    )

    with pytest.raises(
        ValueError,
        match="fechas futuras deben ser consecutivas",
    ):
        SeasonalNaiveAdapter()(
            train,
            invalid_future,
            FORECAST_ORIGIN,
        )


def test_adapter_accepts_extra_features(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Aceptar características que el baseline no utiliza."""

    extended_future = future.with_columns(
        pl.lit(5).alias("onpromotion"),
        pl.lit(100.0).alias("sales_lag_16"),
    )

    model = SeasonalNaiveAdapter()

    result = model(
        train, extended_future, FORECAST_ORIGIN
    )

    expected = model(
        train, future, FORECAST_ORIGIN
    )

    assert result.equals(expected)


def test_adapter_does_not_modify_inputs(
    train: pl.DataFrame,
    future: pl.DataFrame,
) -> None:
    """Comprobar que los datos originales se conservan."""

    original_train = train.clone()
    original_future = future.clone()

    SeasonalNaiveAdapter()(
        train, future, FORECAST_ORIGIN
    )

    assert train.equals(original_train)
    assert future.equals(original_future)