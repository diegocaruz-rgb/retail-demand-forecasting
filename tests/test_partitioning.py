"""Pruebas de extracción y validación de particiones temporales."""

from dataclasses import replace
from datetime import date, timedelta

import polars as pl
import pytest

from retail_forecasting.forecasting.partitioning import (
    TemporalPartition,
    extract_temporal_partition,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalWindow,
)

STORES = (3, 11)
FAMILIES = ("DAIRY", "MEATS")


@pytest.fixture
def datos_preparados() -> pl.LazyFrame:
    """Construir cuatro series con diez días de observaciones."""

    rows = [
        {
            "date": date(2017, 1, 1) + timedelta(days=day),
            "store_nbr": store,
            "family": family,
            "sales": float((day + 1) * 100),
        }
        for store in STORES
        for family in FAMILIES
        for day in range(10)
    ]

    return pl.DataFrame(
        rows,
        schema_overrides={
            "store_nbr": pl.Int32,
            "sales": pl.Float64,
        },
    ).lazy()


@pytest.fixture
def ventana() -> TemporalWindow:
    """Definir una ventana temporal válida."""

    return TemporalWindow(
        fold=1,
        train_start=date(2017, 1, 1),
        train_end=date(2017, 1, 7),
        evaluation_start=date(2017, 1, 8),
        evaluation_end=date(2017, 1, 10),
    )


@pytest.fixture
def particion(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> TemporalPartition:
    """Extraer una partición válida."""

    return extract_temporal_partition(
        datos_preparados,
        ventana,
        STORES,
        FAMILIES,
    )


def test_returns_temporal_partition(
    particion: TemporalPartition,
) -> None:
    assert isinstance(particion, TemporalPartition)


def test_returns_dataframes(
    particion: TemporalPartition,
) -> None:
    assert isinstance(particion.train, pl.DataFrame)
    assert isinstance(particion.evaluation, pl.DataFrame)


def test_expected_dimensions(
    particion: TemporalPartition,
) -> None:
    assert particion.train.shape == (28, 4)
    assert particion.evaluation.shape == (12, 4)


def test_window_preserved(
    particion: TemporalPartition,
    ventana: TemporalWindow,
) -> None:
    assert particion.window == ventana


def test_training_date_range(
    particion: TemporalPartition,
) -> None:
    assert particion.train["date"].min() == date(2017, 1, 1)
    assert particion.train["date"].max() == date(2017, 1, 7)


def test_evaluation_date_range(
    particion: TemporalPartition,
) -> None:
    assert particion.evaluation["date"].min() == date(2017, 1, 8)
    assert particion.evaluation["date"].max() == date(2017, 1, 10)


def test_no_overlapping_dates(
    particion: TemporalPartition,
) -> None:
    train_dates = set(particion.train["date"].to_list())
    evaluation_dates = set(
        particion.evaluation["date"].to_list()
    )

    assert train_dates.isdisjoint(evaluation_dates)


def test_all_series_present(
    particion: TemporalPartition,
) -> None:
    expected = {
        (store, family)
        for store in STORES
        for family in FAMILIES
    }

    for frame in (particion.train, particion.evaluation):
        actual = set(
            frame.select("store_nbr", "family")
            .unique()
            .iter_rows()
        )

        assert actual == expected


def test_complete_evaluation_coverage(
    particion: TemporalPartition,
) -> None:
    coverage = (
        particion.evaluation
        .group_by(["store_nbr", "family"])
        .agg(pl.len().alias("observations"))
    )

    assert coverage.height == 4
    assert (coverage["observations"] == 3).all()


def test_no_records_lost(
    particion: TemporalPartition,
    datos_preparados: pl.LazyFrame,
) -> None:
    combined = pl.concat(
        [particion.train, particion.evaluation]
    )

    keys = ["store_nbr", "family", "date"]

    expected = datos_preparados.collect().sort(keys)

    assert combined.sort(keys).equals(expected)


@pytest.mark.parametrize(
    "stores, families",
    [
        ((), FAMILIES),
        (STORES, ()),
        ((), ()),
    ],
)
def test_empty_series_selection(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
    stores: tuple[int, ...],
    families: tuple[str, ...],
) -> None:
    with pytest.raises(
        ValueError,
        match="selección de series está vacía",
    ):
        extract_temporal_partition(
            datos_preparados,
            ventana,
            stores,
            families,
        )


@pytest.mark.parametrize(
    "invalid_window",
    [
        TemporalWindow(
            1,
            date(2017, 1, 5),
            date(2017, 1, 3),
            date(2017, 1, 8),
            date(2017, 1, 10),
        ),
        TemporalWindow(
            1,
            date(2017, 1, 1),
            date(2017, 1, 8),
            date(2017, 1, 8),
            date(2017, 1, 10),
        ),
        TemporalWindow(
            1,
            date(2017, 1, 1),
            date(2017, 1, 7),
            date(2017, 1, 10),
            date(2017, 1, 8),
        ),
    ],
)
def test_invalid_temporal_window(
    datos_preparados: pl.LazyFrame,
    invalid_window: TemporalWindow,
) -> None:
    with pytest.raises(
        ValueError,
        match="Ventana temporal inválida",
    ):
        extract_temporal_partition(
            datos_preparados,
            invalid_window,
            STORES,
            FAMILIES,
        )


@pytest.mark.parametrize(
    "column",
    ["date", "store_nbr", "family"],
)
def test_missing_required_columns(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
    column: str,
) -> None:
    source = datos_preparados.drop(column)

    with pytest.raises(
        ValueError,
        match="Columnas faltantes",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


def test_empty_training_partition(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    source = datos_preparados.filter(
        pl.col("date") >= ventana.evaluation_start
    )

    with pytest.raises(
        ValueError,
        match="Partición de entrenamiento vacía",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


def test_empty_evaluation_partition(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    source = datos_preparados.filter(
        pl.col("date") <= ventana.train_end
    )

    with pytest.raises(
        ValueError,
        match="Partición de evaluación vacía",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


@pytest.mark.parametrize(
    "day, partition_name",
    [
        (date(2017, 1, 3), "entrenamiento"),
        (date(2017, 1, 9), "evaluación"),
    ],
)
def test_duplicate_keys(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
    day: date,
    partition_name: str,
) -> None:
    duplicate = datos_preparados.filter(
        pl.col("date") == day
    ).limit(1)

    source = pl.concat(
        [datos_preparados, duplicate]
    )

    with pytest.raises(
        ValueError,
        match=f"Claves duplicadas en {partition_name}",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


@pytest.mark.parametrize(
    "column",
    ["store_nbr", "family"],
)
@pytest.mark.parametrize(
    "day, partition_name",
    [
        (date(2017, 1, 3), "entrenamiento"),
        (date(2017, 1, 9), "evaluación"),
    ],
)
def test_null_keys(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
    column: str,
    day: date,
    partition_name: str,
) -> None:
    source = datos_preparados.with_columns(
        pl.when(pl.col("date") == day)
        .then(pl.lit(None))
        .otherwise(pl.col(column))
        .alias(column)
    )

    with pytest.raises(
        ValueError,
        match=f"Claves nulas en {partition_name}",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


@pytest.mark.parametrize(
    "start, end, partition_name",
    [
        (
            date(2017, 1, 1),
            date(2017, 1, 7),
            "entrenamiento",
        ),
        (
            date(2017, 1, 8),
            date(2017, 1, 10),
            "evaluación",
        ),
    ],
)
def test_missing_series(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
    start: date,
    end: date,
    partition_name: str,
) -> None:
    source = datos_preparados.filter(
        ~(
            (pl.col("store_nbr") == 3)
            & (pl.col("family") == "DAIRY")
            & pl.col("date").is_between(start, end)
        )
    )

    with pytest.raises(
        ValueError,
        match=f"Cobertura incorrecta de series en {partition_name}",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


def test_unexpected_series(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    extra = datos_preparados.filter(
        pl.col("store_nbr") == 3
    ).with_columns(
        pl.lit(99, dtype=pl.Int32).alias("store_nbr")
    )

    source = pl.concat(
        [datos_preparados, extra]
    )

    with pytest.raises(
        ValueError,
        match="Cobertura incorrecta de series",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


def test_incomplete_evaluation_coverage(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    source = datos_preparados.filter(
        ~(
            (pl.col("store_nbr") == 3)
            & (pl.col("family") == "DAIRY")
            & (pl.col("date") == date(2017, 1, 9))
        )
    )

    with pytest.raises(
        ValueError,
        match="cobertura temporal incompleta",
    ):
        extract_temporal_partition(
            source,
            ventana,
            STORES,
            FAMILIES,
        )


def test_missing_training_dates_allowed(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    source = datos_preparados.filter(
        pl.col("date") != date(2017, 1, 3)
    )

    result = extract_temporal_partition(
        source,
        ventana,
        STORES,
        FAMILIES,
    )

    assert result.train.height == 24
    assert result.evaluation.height == 12


def test_evaluation_end_outside_history(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    extended_window = replace(
        ventana,
        evaluation_end=date(2017, 1, 11),
    )

    with pytest.raises(
        ValueError,
        match="cobertura temporal incompleta",
    ):
        extract_temporal_partition(
            datos_preparados,
            extended_window,
            STORES,
            FAMILIES,
        )


def test_original_data_unchanged(
    datos_preparados: pl.LazyFrame,
    ventana: TemporalWindow,
) -> None:
    original = datos_preparados.collect()

    extract_temporal_partition(
        datos_preparados,
        ventana,
        STORES,
        FAMILIES,
    )

    assert datos_preparados.collect().equals(original)