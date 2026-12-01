
"""Pruebas unitarias de calidad de la capa Gold."""

from collections.abc import Iterator
from datetime import date

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from retail_forecasting.medallion.gold.calendar import (
    complete_daily_calendar,
)
from retail_forecasting.medallion.gold.features import (
    add_calendar_features,
)
from retail_forecasting.medallion.gold.quality import (
    validate_gold_data,
    validate_sales_features,
    validate_series_coverage,
)


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    """Crear una sesión Spark para las pruebas."""

    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("GoldQualityTests")
        .getOrCreate()
    )

    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()


@pytest.fixture
def datos_gold(spark: SparkSession) -> DataFrame:
    """Crear datos Gold válidos con una fecha generada."""

    rows = [
        (1, date(2016, 1, 1), 3, "DAIRY", 100.0, 2),
        (2, date(2016, 1, 2), 3, "DAIRY", 200.0, 3),
        (3, date(2016, 1, 4), 3, "DAIRY", 400.0, 1),
    ]

    schema = (
        "id long, date date, store_nbr int, "
        "family string, sales double, onpromotion int"
    )

    df = spark.createDataFrame(rows, schema=schema)

    df = complete_daily_calendar(df)

    return add_calendar_features(df)


def test_valid_gold_data(datos_gold: DataFrame) -> None:
    """Aceptar datos Gold válidos."""

    validate_gold_data(datos_gold)


def test_missing_columns(datos_gold: DataFrame) -> None:
    """Detectar columnas obligatorias faltantes."""

    df = datos_gold.drop("sales")

    with pytest.raises(ValueError, match="Columnas faltantes"):
        validate_gold_data(df)


def test_empty_dataframe(datos_gold: DataFrame) -> None:
    """Rechazar un DataFrame vacío."""

    df = datos_gold.limit(0)

    with pytest.raises(ValueError, match="vacío"):
        validate_gold_data(df)


@pytest.mark.parametrize(
    "column",
    ["date", "store_nbr", "family", "is_missing_date"],
)
def test_null_identifiers(
    datos_gold: DataFrame,
    column: str,
) -> None:
    """Detectar identificadores nulos."""

    df = datos_gold.withColumn(
        column,
        F.lit(None).cast(datos_gold.schema[column].dataType),
    )

    with pytest.raises(ValueError, match="identificadores nulos"):
        validate_gold_data(df)


def test_duplicate_records(datos_gold: DataFrame) -> None:
    """Detectar observaciones duplicadas."""

    df = datos_gold.unionByName(datos_gold.limit(1))

    with pytest.raises(ValueError, match="duplicados"):
        validate_gold_data(df)


def test_missing_dates(datos_gold: DataFrame) -> None:
    """Detectar discontinuidades en el calendario."""

    df = datos_gold.filter(
        F.col("date") != F.lit(date(2016, 1, 3))
    )

    with pytest.raises(ValueError, match="fechas faltantes"):
        validate_gold_data(df)


@pytest.mark.parametrize(
    "value",
    [-100.0, None, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_original_sales(
    datos_gold: DataFrame,
    value: float | None,
) -> None:
    """Detectar ventas originales inválidas."""

    df = datos_gold.withColumn(
        "sales",
        F.when(
            ~F.col("is_missing_date"),
            F.lit(value).cast("double"),
        ).otherwise(F.col("sales")),
    )

    with pytest.raises(
        ValueError,
        match="registros originales inválidos",
    ):
        validate_gold_data(df)


def test_negative_promotions(datos_gold: DataFrame) -> None:
    """Detectar promociones negativas."""

    df = datos_gold.withColumn(
        "onpromotion",
        F.when(
            ~F.col("is_missing_date"),
            F.lit(-1),
        ).otherwise(F.col("onpromotion")),
    )

    with pytest.raises(
        ValueError,
        match="registros originales inválidos",
    ):
        validate_gold_data(df)


@pytest.mark.parametrize(
    "column",
    ["id", "sales", "onpromotion"],
)
def test_invalid_generated_records(
    datos_gold: DataFrame,
    column: str,
) -> None:
    """Detectar valores artificiales en fechas generadas."""

    df = datos_gold.withColumn(
        column,
        F.when(
            F.col("is_missing_date"),
            F.lit(100).cast(
                datos_gold.schema[column].dataType
            ),
        ).otherwise(F.col(column)),
    )

    with pytest.raises(
        ValueError,
        match="registros generados inválidos",
    ):
        validate_gold_data(df)


def test_null_calendar_feature(datos_gold: DataFrame) -> None:
    """Detectar características temporales nulas."""

    df = datos_gold.withColumn(
        "month",
        F.lit(None).cast("integer"),
    )

    with pytest.raises(
        ValueError,
        match="características temporales nulas",
    ):
        validate_gold_data(df)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("month", 13),
        ("day_of_month", 32),
        ("day_of_week", 7),
        ("day_of_year", 367),
        ("week_of_year", 54),
        ("quarter", 5),
        ("is_weekend", 2),
    ],
)
def test_invalid_calendar_ranges(
    datos_gold: DataFrame,
    column: str,
    value: int,
) -> None:
    """Detectar características fuera de rango."""

    df = datos_gold.withColumn(column, F.lit(value))

    with pytest.raises(
        ValueError,
        match="características temporales inválidas",
    ):
        validate_gold_data(df)


@pytest.fixture
def datos_sales_features(spark: SparkSession) -> DataFrame:
    """Crear características de ventas válidas."""

    rows = [
        (100.0, 150.0, 25.0),
        (200.0, 180.0, 30.0),
        (0.0, 0.0, 0.0),
        (None, None, None),
    ]

    schema = (
        "sales_lag_16 double, "
        "sales_rolling_mean_7 double, "
        "sales_rolling_std_7 double"
    )

    return spark.createDataFrame(rows, schema=schema)


def test_valid_sales_features(
    datos_sales_features: DataFrame,
) -> None:
    """Aceptar características válidas, ceros y nulos."""

    validate_sales_features(
        df=datos_sales_features,
        lags=(16,),
        rolling_windows=(7,),
    )


@pytest.mark.parametrize(
    "column",
    [
        "sales_lag_16",
        "sales_rolling_mean_7",
        "sales_rolling_std_7",
    ],
)
def test_missing_sales_feature(
    datos_sales_features: DataFrame,
    column: str,
) -> None:
    """Detectar características faltantes."""

    df = datos_sales_features.drop(column)

    with pytest.raises(
        ValueError,
        match="Características faltantes",
    ):
        validate_sales_features(
            df=df,
            lags=(16,),
            rolling_windows=(7,),
        )


@pytest.mark.parametrize(
    "column",
    [
        "sales_lag_16",
        "sales_rolling_mean_7",
        "sales_rolling_std_7",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_sales_feature_values(
    datos_sales_features: DataFrame,
    column: str,
    value: float,
) -> None:
    """Rechazar características numéricas inválidas."""

    df = datos_sales_features.withColumn(
        column,
        F.lit(value),
    )

    with pytest.raises(
        ValueError,
        match="características de ventas inválidas",
    ):
        validate_sales_features(
            df=df,
            lags=(16,),
            rolling_windows=(7,),
        )


def test_empty_sales_features_dataframe(
    datos_sales_features: DataFrame,
) -> None:
    """Rechazar un DataFrame vacío."""

    df = datos_sales_features.limit(0)

    with pytest.raises(ValueError, match="vacío"):
        validate_sales_features(
            df=df,
            lags=(16,),
            rolling_windows=(7,),
        )


def test_no_sales_features_configured(
    datos_sales_features: DataFrame,
) -> None:
    """Rechazar una configuración sin características."""

    with pytest.raises(
        ValueError,
        match="No existen características",
    ):
        validate_sales_features(
            df=datos_sales_features,
            lags=(),
            rolling_windows=(),
        )


@pytest.fixture
def datos_coverage(spark: SparkSession) -> DataFrame:
    """Crear cuatro series con cobertura temporal completa."""

    rows = [
        (date(2016, 1, day), store, family)
        for store in (3, 11)
        for family in ("DAIRY", "MEATS")
        for day in (1, 2, 3)
    ]

    schema = "date date, store_nbr int, family string"

    return spark.createDataFrame(rows, schema=schema)


def validar_cobertura_prueba(df: DataFrame) -> None:
    """Aplicar la configuración común de las pruebas."""

    validate_series_coverage(
        df=df,
        stores=(3, 11),
        families=("DAIRY", "MEATS"),
        start_date=date(2016, 1, 1),
        end_date=date(2016, 1, 3),
    )


def test_valid_series_coverage(
    datos_coverage: DataFrame,
) -> None:
    """Aceptar series con cobertura completa."""

    validar_cobertura_prueba(datos_coverage)


def test_missing_series(
    datos_coverage: DataFrame,
) -> None:
    """Detectar una combinación tienda-familia faltante."""

    df = datos_coverage.filter(
        ~(
            (F.col("store_nbr") == 3)
            & (F.col("family") == "DAIRY")
        )
    )

    with pytest.raises(ValueError, match="Series faltantes"):
        validar_cobertura_prueba(df)


def test_unexpected_series(
    datos_coverage: DataFrame,
) -> None:
    """Detectar series que no fueron seleccionadas."""

    extra = datos_coverage.withColumn(
        "store_nbr",
        F.lit(99),
    )

    df = datos_coverage.unionByName(extra)

    with pytest.raises(ValueError, match="Series inesperadas"):
        validar_cobertura_prueba(df)


@pytest.mark.parametrize("day", [1, 2, 3])
def test_incomplete_temporal_coverage(
    datos_coverage: DataFrame,
    day: int,
) -> None:
    """Detectar fechas iniciales, intermedias o finales ausentes."""

    df = datos_coverage.filter(
        F.col("date") != F.lit(date(2016, 1, day))
    )

    with pytest.raises(
        ValueError,
        match="Cobertura temporal incorrecta",
    ):
        validar_cobertura_prueba(df)


def test_duplicate_coverage_records(
    datos_coverage: DataFrame,
) -> None:
    """Detectar registros adicionales por duplicación."""

    df = datos_coverage.unionByName(
        datos_coverage.limit(1)
    )

    with pytest.raises(
        ValueError,
        match="Cobertura temporal incorrecta",
    ):
        validar_cobertura_prueba(df)


def test_unexpected_dates(
    datos_coverage: DataFrame,
) -> None:
    """Detectar fechas fuera del periodo esperado."""

    extra = datos_coverage.limit(1).withColumn(
        "date",
        F.lit(date(2016, 1, 4)),
    )

    df = datos_coverage.unionByName(extra)

    with pytest.raises(
        ValueError,
        match="Cobertura temporal incorrecta",
    ):
        validar_cobertura_prueba(df)


@pytest.mark.parametrize(
    "column",
    ["date", "store_nbr", "family"],
)
def test_missing_coverage_columns(
    datos_coverage: DataFrame,
    column: str,
) -> None:
    """Detectar columnas obligatorias faltantes."""

    df = datos_coverage.drop(column)

    with pytest.raises(ValueError, match="Columnas faltantes"):
        validar_cobertura_prueba(df)


@pytest.mark.parametrize(
    ("stores", "families"),
    [
        ((), ("DAIRY", "MEATS")),
        ((3, 11), ()),
    ],
)
def test_empty_coverage_selection(
    datos_coverage: DataFrame,
    stores: tuple[int, ...],
    families: tuple[str, ...],
) -> None:
    """Rechazar selecciones vacías."""

    with pytest.raises(ValueError, match="vacía"):
        validate_series_coverage(
            df=datos_coverage,
            stores=stores,
            families=families,
            start_date=date(2016, 1, 1),
            end_date=date(2016, 1, 3),
        )


def test_invalid_coverage_date_range(
    datos_coverage: DataFrame,
) -> None:
    """Rechazar rangos temporales invertidos."""

    with pytest.raises(
        ValueError,
        match="rango temporal es inválido",
    ):
        validate_series_coverage(
            df=datos_coverage,
            stores=(3, 11),
            families=("DAIRY", "MEATS"),
            start_date=date(2016, 1, 3),
            end_date=date(2016, 1, 1),
        )


def test_empty_coverage_dataframe(
    datos_coverage: DataFrame,
) -> None:
    """Detectar la ausencia de todas las series."""

    with pytest.raises(ValueError, match="Series faltantes"):
        validar_cobertura_prueba(datos_coverage.limit(0))
