"""Preprocesamiento de caracteristicas para XGBoost."""

from typing import Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.preprocessing import OneHotEncoder

from retail_forecasting.config.settings import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
)


class XGBoostPreprocessor:
    """Preprocesador de caracteristicas para el modelo global."""

    def __init__(self) -> None:
        """Inicializa el preprocesador sin ajustar."""

        self._encoder = OneHotEncoder(
            handle_unknown="error",
            sparse_output=False,
            dtype=np.float32,
        )

        self._is_fitted: bool = False
        self._feature_names: tuple[str, ...] = ()

    @property
    def is_fitted(self) -> bool:
        """Indica si el preprocesador ha sido ajustado."""

        return self._is_fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Devuelve los nombres de las caracteristicas transformadas."""

        if not self._is_fitted:
            raise RuntimeError(
                "El preprocesador no ha sido ajustado"
            )

        return self._feature_names

    @staticmethod
    def _validate_input(df: pl.DataFrame) -> None:
        """Valida las caracteristicas de entrada."""

        if df.is_empty():
            raise ValueError(
                "El DataFrame de entrada esta vacio"
            )

        missing_columns = set(MODEL_FEATURES) - set(df.columns)

        if missing_columns:
            raise ValueError(
                "Faltan caracteristicas requeridas: "
                f"{sorted(missing_columns)}"
            )

        if not df.schema["store_nbr"].is_integer():
            raise TypeError(
                "store_nbr debe ser de tipo entero"
            )

        if df.schema["family"] != pl.String:
            raise TypeError(
                "family debe ser de tipo String"
            )

        for column in CATEGORICAL_FEATURES:
            if df.get_column(column).null_count() > 0:
                raise ValueError(
                    f"La caracteristica categorica {column} "
                    "contiene valores nulos"
                )

        for column in NUMERICAL_FEATURES:
            if not df.schema[column].is_numeric():
                raise TypeError(
                    f"La caracteristica {column} debe ser numerica"
                )

            if df.get_column(column).is_infinite().any():
                raise ValueError(
                    f"La caracteristica {column} "
                    "contiene valores infinitos"
                )
    def fit(self, df: pl.DataFrame) -> Self:
        """Ajusta el preprocesador con datos de entrenamiento."""

        self._validate_input(df)

        self._is_fitted = False
        self._feature_names = ()

        categorical_data = df.select(
            *CATEGORICAL_FEATURES
        ).to_numpy()

        self._encoder.fit(categorical_data)

        categorical_names = tuple(
            str(name)
            for name in self._encoder.get_feature_names_out(
                list(CATEGORICAL_FEATURES)
            )
        )

        feature_names = (
            categorical_names + NUMERICAL_FEATURES
        )

        if len(feature_names) != len(set(feature_names)):
            raise ValueError(
                "Los nombres de las caracteristicas no son unicos"
            )

        self._feature_names = feature_names
        self._is_fitted = True

        return self
    def transform(
        self,
        df: pl.DataFrame,
    ) -> NDArray[np.float32]:
        """Transforma las caracteristicas para XGBoost."""

        if not self._is_fitted:
            raise RuntimeError(
                "El preprocesador no ha sido ajustado"
            )

        self._validate_input(df)

        categorical_data = df.select(
            *CATEGORICAL_FEATURES
        ).to_numpy()

        categorical_matrix = np.asarray(
            self._encoder.transform(categorical_data),
            dtype=np.float32,
        )

        numerical_matrix = np.asarray(
            df.select(*NUMERICAL_FEATURES)
            .cast(pl.Float32)
            .to_numpy(),
            dtype=np.float32,
        )

        matrix = np.concatenate(
            [categorical_matrix, numerical_matrix],
            axis=1,
        )

        expected_shape = (
            df.height,
            len(self._feature_names),
        )

        if matrix.shape != expected_shape:
            raise ValueError(
                f"Dimensiones incorrectas: {matrix.shape}. "
                f"Se esperaba: {expected_shape}"
            )

        if not np.isfinite(categorical_matrix).all():
            raise ValueError(
                "La matriz categorica contiene valores no finitos"
            )

        if np.isinf(matrix).any():
            raise ValueError(
                "La matriz transformada contiene valores infinitos"
            )

        return matrix
    def fit_transform(
        self,
        df: pl.DataFrame,
    ) -> NDArray[np.float32]:
        """Ajusta y transforma los datos de entrenamiento."""

        return self.fit(df).transform(df)