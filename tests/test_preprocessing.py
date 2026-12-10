"""Pruebas unitarias del preprocesador XGBoost."""

import numpy as np
import polars as pl
import pytest

from retail_forecasting.config.settings import (
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
)
from retail_forecasting.forecasting.preprocessing import (
    XGBoostPreprocessor,
)

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def sample_data() -> pl.DataFrame:
    """Genera datos sinteticos para dos tiendas y dos familias."""

    return pl.DataFrame(
        {
            "store_nbr": [3, 3, 11, 11],
            "family": [
                "DAIRY",
                "PRODUCE",
                "DAIRY",
                "PRODUCE",
            ],
        }
    ).with_columns(
        [
            pl.Series(column, [1.0, 2.0, 3.0, 4.0])
            for column in NUMERICAL_FEATURES
        ]
    )


# ============================================================
# Estado interno
# ============================================================


def test_initial_state() -> None:
    preprocessor = XGBoostPreprocessor()

    assert not preprocessor.is_fitted


def test_feature_names_before_fit() -> None:
    preprocessor = XGBoostPreprocessor()

    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        _ = preprocessor.feature_names


def test_transform_before_fit(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        preprocessor.transform(sample_data)


def test_fit_returns_self(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    result = preprocessor.fit(sample_data)

    assert result is preprocessor
    assert preprocessor.is_fitted


# ============================================================
# Validacion de entrada
# ============================================================


def test_empty_dataframe(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    with pytest.raises(ValueError, match="vacio"):
        preprocessor.fit(sample_data.head(0))


@pytest.mark.parametrize("column", MODEL_FEATURES)
def test_missing_feature(
    sample_data: pl.DataFrame,
    column: str,
) -> None:
    preprocessor = XGBoostPreprocessor()

    invalid_data = sample_data.drop(column)

    with pytest.raises(
        ValueError,
        match="Faltan caracteristicas requeridas",
    ):
        preprocessor.fit(invalid_data)


@pytest.mark.parametrize("column", ["store_nbr", "family"])
def test_null_categorical_feature(
    sample_data: pl.DataFrame,
    column: str,
) -> None:
    preprocessor = XGBoostPreprocessor()

    invalid_data = sample_data.with_columns(
        pl.lit(
            None,
            dtype=sample_data.schema[column],
        ).alias(column)
    )

    with pytest.raises(ValueError, match="valores nulos"):
        preprocessor.fit(invalid_data)


def test_invalid_store_type(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    invalid_data = sample_data.with_columns(
        pl.col("store_nbr").cast(pl.Float64)
    )

    with pytest.raises(TypeError, match="store_nbr"):
        preprocessor.fit(invalid_data)


def test_invalid_family_type(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    invalid_data = sample_data.with_columns(
        pl.lit(1).alias("family")
    )

    with pytest.raises(TypeError, match="family"):
        preprocessor.fit(invalid_data)


@pytest.mark.parametrize("column", NUMERICAL_FEATURES)
def test_invalid_numerical_type(
    sample_data: pl.DataFrame,
    column: str,
) -> None:
    preprocessor = XGBoostPreprocessor()

    invalid_data = sample_data.with_columns(
        pl.lit("invalid").alias(column)
    )

    with pytest.raises(TypeError, match="debe ser numerica"):
        preprocessor.fit(invalid_data)


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf")],
)
def test_infinite_numerical_feature(
    sample_data: pl.DataFrame,
    value: float,
) -> None:
    preprocessor = XGBoostPreprocessor()

    invalid_data = sample_data.with_columns(
        pl.lit(value).alias(NUMERICAL_FEATURES[0])
    )

    with pytest.raises(ValueError, match="infinitos"):
        preprocessor.fit(invalid_data)


# ============================================================
# Transformacion
# ============================================================


def test_transform_shape_and_dtype(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    matrix = preprocessor.fit_transform(sample_data)

    assert matrix.shape == (
        4,
        4 + len(NUMERICAL_FEATURES),
    )

    assert matrix.dtype == np.float32


def test_feature_names(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    expected_names = (
        "store_nbr_3",
        "store_nbr_11",
        "family_DAIRY",
        "family_PRODUCE",
    ) + NUMERICAL_FEATURES

    assert preprocessor.feature_names == expected_names


def test_categorical_encoding(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    matrix = preprocessor.fit_transform(sample_data)

    expected = np.array(
        [
            [1, 0, 1, 0],
            [1, 0, 0, 1],
            [0, 1, 1, 0],
            [0, 1, 0, 1],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(
        matrix[:, :4],
        expected,
    )


def test_numerical_values_preserved(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor()

    matrix = preprocessor.fit_transform(sample_data)

    expected = (
        sample_data.select(*NUMERICAL_FEATURES)
        .cast(pl.Float32)
        .to_numpy()
    )

    np.testing.assert_array_equal(
        matrix[:, 4:],
        expected,
    )


# ============================================================
# Valores faltantes
# ============================================================


@pytest.mark.parametrize("value", [None, float("nan")])
def test_missing_numerical_values_preserved(
    sample_data: pl.DataFrame,
    value: float | None,
) -> None:
    column = NUMERICAL_FEATURES[0]

    data = sample_data.with_columns(
        pl.Series(
            column,
            [1.0, value, 3.0, 4.0],
            dtype=pl.Float64,
        )
    )

    preprocessor = XGBoostPreprocessor()

    matrix = preprocessor.fit_transform(data)

    assert np.isnan(matrix[1, 4])
    assert np.isnan(matrix).sum() == 1


# ============================================================
# Consistencia y prevencion de data leakage
# ============================================================


def test_fit_transform_equivalence(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor_1 = XGBoostPreprocessor()

    preprocessor_1.fit(sample_data)

    matrix_1 = preprocessor_1.transform(sample_data)

    preprocessor_2 = XGBoostPreprocessor()

    matrix_2 = preprocessor_2.fit_transform(sample_data)

    np.testing.assert_array_equal(matrix_1, matrix_2)

    assert (
        preprocessor_1.feature_names
        == preprocessor_2.feature_names
    )


@pytest.mark.parametrize(
    "column",
    ["store_nbr", "family"],
)
def test_unknown_category(
    sample_data: pl.DataFrame,
    column: str,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    if column == "store_nbr":
        future = sample_data.with_columns(
            pl.lit(99).alias(column)
        )
    else:
        future = sample_data.with_columns(
            pl.lit("UNKNOWN").alias(column)
        )

    original_names = preprocessor.feature_names

    with pytest.raises(ValueError, match="unknown categories"):
        preprocessor.transform(future)

    assert preprocessor.feature_names == original_names
    assert preprocessor.is_fitted


def test_transform_preserves_feature_names(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    original_names = preprocessor.feature_names

    future = sample_data.head(1)

    matrix = preprocessor.transform(future)

    assert preprocessor.feature_names == original_names
    assert matrix.shape[1] == len(original_names)


def test_row_order_preserved(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    original = preprocessor.transform(sample_data)

    reversed_matrix = preprocessor.transform(
        sample_data.reverse()
    )

    np.testing.assert_array_equal(
        reversed_matrix,
        original[::-1],
    )


def test_column_order_independence(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    original = preprocessor.transform(sample_data)

    reordered = sample_data.select(
        *reversed(sample_data.columns)
    )

    transformed = preprocessor.transform(reordered)

    np.testing.assert_array_equal(
        original,
        transformed,
    )


def test_extra_columns_are_ignored(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    original = preprocessor.transform(sample_data)

    extended_data = sample_data.with_columns(
        pl.lit(999999.0).alias("sales"),
        pl.lit(123).alias("id"),
    )

    transformed = preprocessor.transform(extended_data)

    np.testing.assert_array_equal(
        original,
        transformed,
    )


def test_refit_updates_categories(
    sample_data: pl.DataFrame,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    new_data = sample_data.with_columns(
        pl.lit(99).alias("store_nbr")
    )

    preprocessor.fit(new_data)

    assert preprocessor.is_fitted
    assert "store_nbr_99" in preprocessor.feature_names
    assert "store_nbr_3" not in preprocessor.feature_names
    assert "store_nbr_11" not in preprocessor.feature_names

@pytest.mark.parametrize("value", [1e40, -1e40])
def test_float32_overflow(
    sample_data: pl.DataFrame,
    value: float,
) -> None:
    preprocessor = XGBoostPreprocessor().fit(sample_data)

    invalid_data = sample_data.with_columns(
        pl.lit(
            value,
            dtype=pl.Float64,
        ).alias(NUMERICAL_FEATURES[0])
    )

    with pytest.raises(
        ValueError,
        match="La matriz transformada contiene valores infinitos",
    ):
        preprocessor.transform(invalid_data)