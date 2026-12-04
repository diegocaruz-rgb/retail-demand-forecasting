"""Pruebas de alineación de ventas reales y pronósticos."""

from datetime import date

import polars as pl
import pytest

from retail_forecasting.evaluation.alignment import (
    align_predictions,
)

KEYS = ["date", "store_nbr", "family"]


@pytest.fixture
def frames() -> dict[str, pl.DataFrame]:
    """Construir ventas y predicciones en distinto orden."""

    actual = pl.DataFrame(
        {
            "date": [
                date(2017, 1, 2),
                date(2017, 1, 2),
                date(2017, 1, 1),
                date(2017, 1, 1),
            ],
            "store_nbr": [11, 3, 3, 11],
            "family": [
                "MEATS",
                "DAIRY",
                "DAIRY",
                "MEATS",
            ],
            "sales": [400.0, 200.0, 100.0, 300.0],
        },
        schema_overrides={
            "store_nbr": pl.Int32,
            "sales": pl.Float64,
        },
    )

    predictions = pl.DataFrame(
        {
            "date": [
                date(2017, 1, 1),
                date(2017, 1, 2),
                date(2017, 1, 1),
                date(2017, 1, 2),
            ],
            "store_nbr": [11, 3, 3, 11],
            "family": [
                "MEATS",
                "DAIRY",
                "DAIRY",
                "MEATS",
            ],
            "prediction": [330.0, 180.0, 90.0, 410.0],
        },
        schema_overrides={
            "store_nbr": pl.Int32,
            "prediction": pl.Float64,
        },
    )

    return {
        "actual": actual,
        "predictions": predictions,
    }


def test_alignment_correct_values(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Comprobar la correspondencia exacta de los valores."""

    result = align_predictions(**frames)

    assert isinstance(result, pl.DataFrame)

    assert result.shape == (4, 5)

    assert result.columns == [
        "date",
        "store_nbr",
        "family",
        "sales",
        "prediction",
    ]

    assert result["sales"].to_list() == [
        100.0,
        200.0,
        300.0,
        400.0,
    ]

    assert result["prediction"].to_list() == [
        90.0,
        180.0,
        330.0,
        410.0,
    ]

    assert result["store_nbr"].to_list() == [
        3,
        3,
        11,
        11,
    ]

    assert result.equals(
        result.sort(["store_nbr", "family", "date"])
    )


def test_alignment_independent_of_order(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Comprobar independencia del orden de entrada."""

    expected = align_predictions(**frames)

    shuffled = {
        name: frame.sample(
            fraction=1.0,
            shuffle=True,
            seed=42,
        )
        for name, frame in frames.items()
    }

    result = align_predictions(**shuffled)

    assert result.equals(expected)


def test_alignment_normalizes_numeric_types(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Normalizar valores numéricos a Float64."""

    frames["actual"] = frames["actual"].with_columns(
        pl.col("sales").cast(pl.Int64)
    )

    frames["predictions"] = (
        frames["predictions"].with_columns(
            pl.col("prediction").cast(pl.Float32)
        )
    )

    result = align_predictions(**frames)

    assert result.schema["sales"] == pl.Float64
    assert result.schema["prediction"] == pl.Float64


def test_alignment_ignores_extra_columns(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Ignorar columnas ajenas al contrato de evaluación."""

    expected = align_predictions(**frames)

    frames["actual"] = frames["actual"].with_columns(
        pl.lit(10).alias("onpromotion")
    )

    frames["predictions"] = (
        frames["predictions"].with_columns(
            pl.lit("Seasonal Naive").alias("model")
        )
    )

    result = align_predictions(**frames)

    assert result.equals(expected)


def test_alignment_accepts_zero_values(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Aceptar ventas y pronósticos iguales a cero."""

    frames["actual"] = frames["actual"].with_columns(
        pl.lit(0.0).alias("sales")
    )

    frames["predictions"] = (
        frames["predictions"].with_columns(
            pl.lit(0.0).alias("prediction")
        )
    )

    result = align_predictions(**frames)

    assert result["sales"].sum() == 0.0
    assert result["prediction"].sum() == 0.0


def test_alignment_does_not_modify_inputs(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Conservar los DataFrames originales."""

    originals = {
        name: frame.clone()
        for name, frame in frames.items()
    }

    align_predictions(**frames)

    for name, frame in frames.items():
        assert frame.equals(originals[name])


@pytest.mark.parametrize(
    ("side", "column"),
    [
        ("actual", "date"),
        ("actual", "store_nbr"),
        ("actual", "family"),
        ("actual", "sales"),
        ("predictions", "date"),
        ("predictions", "store_nbr"),
        ("predictions", "family"),
        ("predictions", "prediction"),
    ],
)
def test_alignment_rejects_missing_columns(
    frames: dict[str, pl.DataFrame],
    side: str,
    column: str,
) -> None:
    """Rechazar columnas obligatorias faltantes."""

    frames[side] = frames[side].drop(column)

    with pytest.raises(
        ValueError,
        match="Columnas faltantes",
    ):
        align_predictions(**frames)


@pytest.mark.parametrize(
    "side",
    ["actual", "predictions"],
)
def test_alignment_rejects_empty_frames(
    frames: dict[str, pl.DataFrame],
    side: str,
) -> None:
    """Rechazar conjuntos vacíos."""

    frames[side] = frames[side].head(0)

    with pytest.raises(
        ValueError,
        match="está vacío",
    ):
        align_predictions(**frames)


@pytest.mark.parametrize(
    "side",
    ["actual", "predictions"],
)
def test_alignment_rejects_invalid_date_type(
    frames: dict[str, pl.DataFrame],
    side: str,
) -> None:
    """Rechazar fechas que no sean de tipo Date."""

    frames[side] = frames[side].with_columns(
        pl.col("date").cast(pl.String)
    )

    with pytest.raises(
        ValueError,
        match="tipo Date",
    ):
        align_predictions(**frames)


@pytest.mark.parametrize(
    "side",
    ["actual", "predictions"],
)
@pytest.mark.parametrize("column", KEYS)
def test_alignment_rejects_null_keys(
    frames: dict[str, pl.DataFrame],
    side: str,
    column: str,
) -> None:
    """Rechazar valores nulos en claves de alineación."""

    frames[side] = frames[side].with_columns(
        pl.lit(
            None,
            dtype=frames[side].schema[column],
        ).alias(column)
    )

    with pytest.raises(
        ValueError,
        match="Claves nulas",
    ):
        align_predictions(**frames)


@pytest.mark.parametrize(
    "side",
    ["actual", "predictions"],
)
def test_alignment_rejects_duplicate_keys(
    frames: dict[str, pl.DataFrame],
    side: str,
) -> None:
    """Rechazar claves duplicadas en ambas entradas."""

    frames[side] = pl.concat(
        [
            frames[side],
            frames[side].head(1),
        ]
    )

    with pytest.raises(
        ValueError,
        match="Claves duplicadas",
    ):
        align_predictions(**frames)


@pytest.mark.parametrize(
    ("side", "column"),
    [
        ("actual", "sales"),
        ("predictions", "prediction"),
    ],
)
def test_alignment_rejects_non_numeric_values(
    frames: dict[str, pl.DataFrame],
    side: str,
    column: str,
) -> None:
    """Rechazar ventas o pronósticos no numéricos."""

    frames[side] = frames[side].with_columns(
        pl.col(column).cast(pl.String)
    )

    with pytest.raises(
        ValueError,
        match="debe ser numérica",
    ):
        align_predictions(**frames)


@pytest.mark.parametrize(
    ("side", "column"),
    [
        ("actual", "sales"),
        ("predictions", "prediction"),
    ],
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
def test_alignment_rejects_invalid_values(
    frames: dict[str, pl.DataFrame],
    side: str,
    column: str,
    value: float | None,
) -> None:
    """Rechazar valores nulos, negativos o no finitos."""

    frames[side] = frames[side].with_columns(
        pl.lit(
            value,
            dtype=pl.Float64,
        ).alias(column)
    )

    with pytest.raises(
        ValueError,
        match="Valores inválidos",
    ):
        align_predictions(**frames)


def test_alignment_rejects_incompatible_key_types(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Rechazar tipos incompatibles en claves."""

    frames["predictions"] = (
        frames["predictions"].with_columns(
            pl.col("store_nbr").cast(pl.Int64)
        )
    )

    with pytest.raises(
        ValueError,
        match="Tipos incompatibles",
    ):
        align_predictions(**frames)


def test_alignment_rejects_missing_predictions(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Detectar pronósticos faltantes."""

    frames["predictions"] = (
        frames["predictions"].head(3)
    )

    with pytest.raises(
        ValueError,
        match="Pronósticos faltantes: 1",
    ):
        align_predictions(**frames)


def test_alignment_rejects_extra_predictions(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Detectar pronósticos adicionales."""

    extra = frames["predictions"].head(1).with_columns(
        pl.lit(date(2017, 1, 3)).alias("date")
    )

    frames["predictions"] = pl.concat(
        [
            frames["predictions"],
            extra,
        ]
    )

    with pytest.raises(
        ValueError,
        match="Pronósticos adicionales: 1",
    ):
        align_predictions(**frames)


def test_alignment_rejects_different_keys_same_size(
    frames: dict[str, pl.DataFrame],
) -> None:
    """Detectar claves distintas aunque coincidan las dimensiones."""

    frames["predictions"] = (
        frames["predictions"].with_columns(
            pl.when(
                (pl.col("store_nbr") == 3)
                & (pl.col("date") == date(2017, 1, 1))
            )
            .then(pl.lit(date(2017, 1, 3)))
            .otherwise(pl.col("date"))
            .alias("date")
        )
    )

    assert (
        frames["actual"].height
        == frames["predictions"].height
    )

    with pytest.raises(
        ValueError,
        match="Pronósticos faltantes: 1",
    ):
        align_predictions(**frames)