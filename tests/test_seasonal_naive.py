"""Pruebas unitarias del modelo Seasonal Naive."""

from datetime import date, timedelta

import polars as pl
import pytest

from retail_forecasting.forecasting.seasonal_naive import (
    seasonal_naive_forecast,
)

FORECAST_ORIGIN = date(2017, 1, 14)


@pytest.fixture
def datos_historicos() -> pl.DataFrame:
    """Generar dos series con 14 días de ventas."""

    rows = []

    for store, family, multiplier in (
        (3, "DAIRY", 1),
        (11, "MEATS", 10),
    ):
        for day in range(1, 15):
            rows.append(
                (
                    date(2017, 1, day),
                    store,
                    family,
                    float(day * multiplier),
                )
            )

    return pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "store_nbr": pl.Int32,
            "family": pl.String,
            "sales": pl.Float64,
        },
        orient="row",
    )


def test_tipo_resultado(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
    )

    assert isinstance(result, pl.DataFrame)


def test_dimensiones(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
        horizon=16,
    )

    assert result.shape == (32, 4)


def test_columnas(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
    )

    assert result.columns == [
        "date",
        "store_nbr",
        "family",
        "prediction",
    ]


def test_tipos_columnas(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
    )

    assert result.schema == {
        "date": pl.Date,
        "store_nbr": pl.Int32,
        "family": pl.String,
        "prediction": pl.Float64,
    }


def test_fechas_pronostico(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
        horizon=16,
    )

    assert result["date"].min() == date(2017, 1, 15)
    assert result["date"].max() == date(2017, 1, 30)
    assert result["date"].n_unique() == 16


def test_ciclo_semanal(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
        horizon=16,
        seasonal_period=7,
    )

    dairy = result.filter(
        pl.col("family") == "DAIRY"
    )

    expected = [
        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
        8.0, 9.0,
    ]

    assert dairy["prediction"].to_list() == expected


def test_independencia_series(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
        horizon=7,
    )

    dairy = result.filter(
        pl.col("family") == "DAIRY"
    )

    meats = result.filter(
        pl.col("family") == "MEATS"
    )

    assert meats["prediction"].to_list() == [
        value * 10
        for value in dairy["prediction"].to_list()
    ]


def test_naive_convencional(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
        horizon=5,
        seasonal_period=1,
    )

    dairy = result.filter(
        pl.col("family") == "DAIRY"
    )

    assert dairy["prediction"].to_list() == [
        14.0
    ] * 5


def test_periodo_estacional_alternativo(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
        horizon=8,
        seasonal_period=3,
    )

    dairy = result.filter(
        pl.col("family") == "DAIRY"
    )

    assert dairy["prediction"].to_list() == [
        12.0, 13.0, 14.0,
        12.0, 13.0, 14.0,
        12.0, 13.0,
    ]


def test_fecha_historica_ausente(
    datos_historicos: pl.DataFrame,
) -> None:
    history = datos_historicos.filter(
        ~(
            (pl.col("family") == "DAIRY")
            & (pl.col("date") == date(2017, 1, 14))
        )
    )

    result = seasonal_naive_forecast(
        history,
        FORECAST_ORIGIN,
        horizon=7,
    )

    dairy = result.filter(
        pl.col("family") == "DAIRY"
    )

    assert dairy["prediction"].to_list() == [
        8.0, 9.0, 10.0, 11.0,
        12.0, 13.0, 7.0,
    ]


def test_historico_desordenado(
    datos_historicos: pl.DataFrame,
) -> None:
    expected = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
    )

    shuffled = datos_historicos.sample(
        fraction=1.0,
        shuffle=True,
        seed=42,
    )

    result = seasonal_naive_forecast(
        shuffled,
        FORECAST_ORIGIN,
    )

    assert result.equals(expected)


def test_sin_claves_duplicadas(
    datos_historicos: pl.DataFrame,
) -> None:
    result = seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
    )

    keys = ["date", "store_nbr", "family"]

    assert not result.select(keys).is_duplicated().any()


def test_ventas_cero_permitidas(
    datos_historicos: pl.DataFrame,
) -> None:
    history = datos_historicos.with_columns(
        pl.lit(0.0).alias("sales")
    )

    result = seasonal_naive_forecast(
        history,
        FORECAST_ORIGIN,
    )

    assert result["prediction"].sum() == 0.0


@pytest.mark.parametrize("horizon", [0, -1])
def test_horizonte_invalido(
    datos_historicos: pl.DataFrame,
    horizon: int,
) -> None:
    with pytest.raises(ValueError, match="horizonte"):
        seasonal_naive_forecast(
            datos_historicos,
            FORECAST_ORIGIN,
            horizon=horizon,
        )


@pytest.mark.parametrize("period", [0, -1])
def test_periodo_invalido(
    datos_historicos: pl.DataFrame,
    period: int,
) -> None:
    with pytest.raises(ValueError, match="periodo"):
        seasonal_naive_forecast(
            datos_historicos,
            FORECAST_ORIGIN,
            seasonal_period=period,
        )


@pytest.mark.parametrize(
    "column",
    ["date", "store_nbr", "family", "sales"],
)
def test_columna_faltante(
    datos_historicos: pl.DataFrame,
    column: str,
) -> None:
    history = datos_historicos.drop(column)

    with pytest.raises(ValueError, match="Columnas faltantes"):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
        )


def test_historico_vacio(
    datos_historicos: pl.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="vacío"):
        seasonal_naive_forecast(
            datos_historicos.head(0),
            FORECAST_ORIGIN,
        )


def test_tipo_fecha_invalido(
    datos_historicos: pl.DataFrame,
) -> None:
    history = datos_historicos.with_columns(
        pl.col("date").cast(pl.String)
    )

    with pytest.raises(ValueError, match="tipo Date"):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
        )


@pytest.mark.parametrize(
    "column",
    ["date", "store_nbr", "family"],
)
def test_claves_nulas(
    datos_historicos: pl.DataFrame,
    column: str,
) -> None:
    history = datos_historicos.with_columns(
        pl.lit(None)
        .cast(datos_historicos.schema[column])
        .alias(column)
    )

    with pytest.raises(ValueError, match="claves nulas"):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
        )


def test_claves_duplicadas(
    datos_historicos: pl.DataFrame,
) -> None:
    history = pl.concat(
        [datos_historicos, datos_historicos.head(1)]
    )

    with pytest.raises(ValueError, match="claves duplicadas"):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
        )


def test_fuga_informacion(
    datos_historicos: pl.DataFrame,
) -> None:
    future_row = datos_historicos.head(1).with_columns(
        pl.lit(
            FORECAST_ORIGIN + timedelta(days=1)
        ).alias("date")
    )

    history = pl.concat(
        [datos_historicos, future_row]
    )

    with pytest.raises(
        ValueError,
        match="fechas posteriores al origen",
    ):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
        )


@pytest.mark.parametrize(
    "value",
    [
        None,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_ventas_invalidas(
    datos_historicos: pl.DataFrame,
    value: float | None,
) -> None:
    history = datos_historicos.with_columns(
        pl.lit(value)
        .cast(pl.Float64)
        .alias("sales")
    )

    with pytest.raises(ValueError, match="ventas inválidas"):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
        )


def test_historico_estacional_insuficiente(
    datos_historicos: pl.DataFrame,
) -> None:
    history = datos_historicos.filter(
        pl.col("date") >= date(2017, 1, 12)
    )

    with pytest.raises(
        ValueError,
        match="Histórico estacional insuficiente",
    ):
        seasonal_naive_forecast(
            history,
            FORECAST_ORIGIN,
            horizon=7,
            seasonal_period=7,
        )


def test_historico_original_sin_modificaciones(
    datos_historicos: pl.DataFrame,
) -> None:
    original = datos_historicos.clone()

    seasonal_naive_forecast(
        datos_historicos,
        FORECAST_ORIGIN,
    )

    assert datos_historicos.equals(original)