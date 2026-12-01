
"""Pruebas de ingeniería de características Gold."""

from collections.abc import Iterator
from datetime import date
from math import sqrt

import pytest
from pyspark.sql import DataFrame, SparkSession

from retail_forecasting.medallion.gold.features import (
    add_calendar_features,
    add_sales_lags,
    add_sales_rolling_features,
)


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    """Crear una sesión Spark para las pruebas."""

    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("GoldFeaturesTests")
        .getOrCreate()
    )

    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()


@pytest.fixture
def datos_calendario(spark: SparkSession) -> DataFrame:
    """Crear fechas representativas para las pruebas."""

    return spark.createDataFrame(
        [
            (date(2016, 1, 1), 100.0),
            (date(2016, 1, 2), 150.0),
            (date(2016, 1, 3), 200.0),
            (date(2016, 1, 4), 250.0),
            (date(2016, 2, 29), 300.0),
            (date(2016, 12, 31), 350.0),
        ],
        ["date", "sales"],
    )


def test_calendar_features_columns(
    datos_calendario: DataFrame,
) -> None:
    """Verificar que se generan las ocho características."""

    result = add_calendar_features(datos_calendario)

    expected_columns = {
        "year",
        "month",
        "day_of_month",
        "day_of_week",
        "day_of_year",
        "week_of_year",
        "quarter",
        "is_weekend",
    }

    assert expected_columns.issubset(result.columns)
    assert len(result.columns) == 10


def test_calendar_feature_values(
    datos_calendario: DataFrame,
) -> None:
    """Verificar los valores de una fecha conocida."""

    result = add_calendar_features(datos_calendario)

    row = result.filter(
        result.date == date(2016, 1, 4)
    ).collect()[0]

    assert row["year"] == 2016
    assert row["month"] == 1
    assert row["day_of_month"] == 4
    assert row["day_of_week"] == 0
    assert row["day_of_year"] == 4
    assert row["week_of_year"] == 1
    assert row["quarter"] == 1
    assert row["is_weekend"] == 0


def test_weekend_indicator(
    datos_calendario: DataFrame,
) -> None:
    """Identificar correctamente sábados y domingos."""

    result = add_calendar_features(datos_calendario)

    rows = result.collect()

    for row in rows:
        expected = int(row["date"].weekday() in (5, 6))

        assert row["is_weekend"] == expected


def test_leap_year(
    datos_calendario: DataFrame,
) -> None:
    """Verificar fechas de un año bisiesto."""

    result = add_calendar_features(datos_calendario)

    rows = {
        row["date"]: row
        for row in result.collect()
    }

    february = rows[date(2016, 2, 29)]
    december = rows[date(2016, 12, 31)]

    assert february["day_of_year"] == 60
    assert february["month"] == 2
    assert december["day_of_year"] == 366
    assert december["quarter"] == 4


def test_preserve_original_data(
    datos_calendario: DataFrame,
) -> None:
    """Preservar los registros y las ventas originales."""

    result = add_calendar_features(datos_calendario)

    original = result.select(*datos_calendario.columns)

    assert result.count() == datos_calendario.count()
    assert original.exceptAll(datos_calendario).count() == 0
    assert datos_calendario.exceptAll(original).count() == 0


def test_missing_date_column(
    spark: SparkSession,
) -> None:
    """Rechazar datos sin la columna date."""

    df = spark.createDataFrame(
        [(100.0,)],
        ["sales"],
    )

    with pytest.raises(ValueError, match="date"):
        add_calendar_features(df)


@pytest.fixture
def datos_lags(spark: SparkSession) -> DataFrame:
    """Crear series independientes con ventas conocidas."""

    return spark.createDataFrame(
        [
            (date(2016, 1, 1), 3, "DAIRY", 100.0),
            (date(2016, 1, 2), 3, "DAIRY", 200.0),
            (date(2016, 1, 3), 3, "DAIRY", None),
            (date(2016, 1, 4), 3, "DAIRY", 400.0),
            (date(2016, 1, 1), 11, "DAIRY", 500.0),
            (date(2016, 1, 2), 11, "DAIRY", 600.0),
            (date(2016, 1, 1), 3, "MEATS", 700.0),
            (date(2016, 1, 2), 3, "MEATS", 800.0),
        ],
        ["date", "store_nbr", "family", "sales"],
    )


def test_sales_lags_columns(
    datos_lags: DataFrame,
) -> None:
    """Verificar la creación de las columnas solicitadas."""

    result = add_sales_lags(datos_lags, lags=(1, 2))

    assert "sales_lag_1" in result.columns
    assert "sales_lag_2" in result.columns
    assert len(result.columns) == 6
    assert result.count() == datos_lags.count()


def test_sales_lag_values(
    datos_lags: DataFrame,
) -> None:
    """Verificar los desplazamientos históricos."""

    result = add_sales_lags(datos_lags, lags=(1, 2))

    rows = (
        result.filter(
            (result.store_nbr == 3)
            & (result.family == "DAIRY")
        )
        .orderBy("date")
        .collect()
    )

    assert rows[0]["sales_lag_1"] is None
    assert rows[1]["sales_lag_1"] == 100.0
    assert rows[2]["sales_lag_1"] == 200.0
    assert rows[2]["sales_lag_2"] == 100.0
    assert rows[3]["sales_lag_2"] == 200.0


def test_sales_lag_preserves_nulls(
    datos_lags: DataFrame,
) -> None:
    """Preservar valores históricos desconocidos."""

    result = add_sales_lags(datos_lags, lags=(1,))

    row = result.filter(
        (result.store_nbr == 3)
        & (result.family == "DAIRY")
        & (result.date == date(2016, 1, 4))
    ).collect()[0]

    assert row["sales_lag_1"] is None


def test_sales_lags_series_independence(
    datos_lags: DataFrame,
) -> None:
    """Evitar que se mezclen tiendas o familias."""

    result = add_sales_lags(datos_lags, lags=(1,))

    rows = {
        (row["store_nbr"], row["family"]): row
        for row in result.filter(
            result.date == date(2016, 1, 2)
        ).collect()
    }

    assert rows[(3, "DAIRY")]["sales_lag_1"] == 100.0
    assert rows[(11, "DAIRY")]["sales_lag_1"] == 500.0
    assert rows[(3, "MEATS")]["sales_lag_1"] == 700.0


@pytest.mark.parametrize(
    "lags",
    [(), (0,), (-1,), (16, 16)],
)
def test_invalid_sales_lags(
    datos_lags: DataFrame,
    lags: tuple[int, ...],
) -> None:
    """Rechazar configuraciones inválidas."""

    with pytest.raises(ValueError):
        add_sales_lags(datos_lags, lags=lags)


def test_sales_lags_missing_columns(
    datos_lags: DataFrame,
) -> None:
    """Rechazar datos sin las columnas requeridas."""

    df = datos_lags.drop("sales")

    with pytest.raises(ValueError, match="Columnas faltantes"):
        add_sales_lags(df)


def test_rolling_features_columns(
    datos_lags: DataFrame,
) -> None:
    """Verificar las columnas generadas."""

    result = add_sales_rolling_features(
        datos_lags,
        windows=(2, 3),
        shift=1,
    )

    expected_columns = {
        "sales_rolling_mean_2",
        "sales_rolling_mean_3",
        "sales_rolling_std_2",
        "sales_rolling_std_3",
    }

    assert expected_columns.issubset(result.columns)
    assert len(result.columns) == 8
    assert result.count() == datos_lags.count()


def test_rolling_feature_values(
    datos_lags: DataFrame,
) -> None:
    """Verificar la media y desviación estándar."""

    result = add_sales_rolling_features(
        datos_lags,
        windows=(2,),
        shift=1,
    )

    row = result.filter(
        (result.store_nbr == 3)
        & (result.family == "DAIRY")
        & (result.date == date(2016, 1, 3))
    ).collect()[0]

    assert row["sales_rolling_mean_2"] == pytest.approx(150.0)

    assert row["sales_rolling_std_2"] == pytest.approx(
        sqrt(5000)
    )


def test_rolling_shift(
    datos_lags: DataFrame,
) -> None:
    """Comprobar el desplazamiento de la ventana."""

    result = add_sales_rolling_features(
        datos_lags,
        windows=(2,),
        shift=2,
    )

    row = result.filter(
        (result.store_nbr == 3)
        & (result.family == "DAIRY")
        & (result.date == date(2016, 1, 4))
    ).collect()[0]

    assert row["sales_rolling_mean_2"] == pytest.approx(150.0)


def test_rolling_handles_nulls(
    datos_lags: DataFrame,
) -> None:
    """Calcular estadísticas ignorando ventas desconocidas."""

    result = add_sales_rolling_features(
        datos_lags,
        windows=(2,),
        shift=1,
    )

    row = result.filter(
        (result.store_nbr == 3)
        & (result.family == "DAIRY")
        & (result.date == date(2016, 1, 4))
    ).collect()[0]

    assert row["sales_rolling_mean_2"] == 200.0
    assert row["sales_rolling_std_2"] is None


def test_rolling_without_history(
    datos_lags: DataFrame,
) -> None:
    """Generar nulos cuando no existe histórico."""

    result = add_sales_rolling_features(
        datos_lags,
        windows=(2,),
        shift=1,
    )

    rows = result.filter(
        result.date == date(2016, 1, 1)
    ).collect()

    for row in rows:
        assert row["sales_rolling_mean_2"] is None
        assert row["sales_rolling_std_2"] is None


def test_rolling_series_independence(
    datos_lags: DataFrame,
) -> None:
    """Evitar que se mezclen tiendas y familias."""

    result = add_sales_rolling_features(
        datos_lags,
        windows=(2,),
        shift=1,
    )

    rows = {
        (row["store_nbr"], row["family"]): row
        for row in result.filter(
            result.date == date(2016, 1, 2)
        ).collect()
    }

    assert rows[(3, "DAIRY")]["sales_rolling_mean_2"] == 100.0
    assert rows[(11, "DAIRY")]["sales_rolling_mean_2"] == 500.0
    assert rows[(3, "MEATS")]["sales_rolling_mean_2"] == 700.0


@pytest.mark.parametrize(
    "windows",
    [(), (0,), (1,), (-2,), (7, 7)],
)
def test_invalid_rolling_windows(
    datos_lags: DataFrame,
    windows: tuple[int, ...],
) -> None:
    """Rechazar ventanas inválidas."""

    with pytest.raises(ValueError):
        add_sales_rolling_features(
            datos_lags,
            windows=windows,
        )


@pytest.mark.parametrize("shift", [0, -1])
def test_invalid_rolling_shift(
    datos_lags: DataFrame,
    shift: int,
) -> None:
    """Rechazar desplazamientos inválidos."""

    with pytest.raises(ValueError):
        add_sales_rolling_features(
            datos_lags,
            shift=shift,
        )


def test_rolling_missing_columns(
    datos_lags: DataFrame,
) -> None:
    """Rechazar datos sin columnas obligatorias."""

    df = datos_lags.drop("sales")

    with pytest.raises(ValueError, match="Columnas faltantes"):
        add_sales_rolling_features(df)
