"""Modelo global XGBoost para forecasting."""

from typing import Self

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray
from xgboost import XGBRegressor

from retail_forecasting.config.settings import TARGET_COLUMN
from retail_forecasting.config.xgboost_config import (
    XGBoostConfig,
)
from retail_forecasting.forecasting.preprocessing import (
    XGBoostPreprocessor,
)


class XGBoostModel:
    """Modelo global de forecasting basado en XGBoost."""

    def __init__(
        self,
        config: XGBoostConfig | None = None,
    ) -> None:
        """Inicializa el modelo sin entrenar."""

        self._config = (
            config if config is not None else XGBoostConfig()
        )

        self._preprocessor: XGBoostPreprocessor | None = None
        self._model: XGBRegressor | None = None

    @property
    def config(self) -> XGBoostConfig:
        """Devuelve la configuracion del modelo."""

        return self._config

    @property
    def is_fitted(self) -> bool:
        """Indica si el modelo ha sido entrenado."""

        return (
            self._preprocessor is not None
            and self._model is not None
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Devuelve los nombres de las caracteristicas."""

        if self._preprocessor is None or self._model is None:
            raise RuntimeError(
                "El modelo XGBoost no ha sido entrenado"
            )

        return self._preprocessor.feature_names

    def _prepare_target(
        self,
        df: pl.DataFrame,
    ) -> NDArray[np.float64]:
        """Valida y transforma el target de entrenamiento."""

        if TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"Falta la columna objetivo: {TARGET_COLUMN}"
            )

        if df.is_empty():
            raise ValueError(
                "El DataFrame de entrenamiento esta vacio"
            )

        target = df.get_column(TARGET_COLUMN)

        if not target.dtype.is_numeric():
            raise TypeError(
                "La variable objetivo debe ser numerica"
            )

        if target.null_count() > 0:
            raise ValueError(
                "La variable objetivo contiene valores nulos"
            )

        values = np.asarray(
            target.to_numpy(),
            dtype=np.float64,
        )

        if values.ndim != 1:
            raise ValueError(
                "La variable objetivo debe ser unidimensional"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "La variable objetivo contiene valores no finitos"
            )

        if np.any(values < 0):
            raise ValueError(
                "La variable objetivo contiene valores negativos"
            )

        if self._config.log_target:
            return np.log1p(values)

        return values

    def _restore_predictions(
        self,
        predictions: ArrayLike,
    ) -> NDArray[np.float64]:
        """Restaura y valida las predicciones del modelo."""

        values = np.asarray(
            predictions,
            dtype=np.float64,
        )

        if values.ndim != 1:
            raise ValueError(
                "Las predicciones deben ser unidimensionales"
            )

        if values.size == 0:
            raise ValueError(
                "El arreglo de predicciones esta vacio"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Las predicciones contienen valores no finitos"
            )

        if self._config.log_target:
            with np.errstate(over="ignore", invalid="ignore"):
                values = np.expm1(values)

        if not np.isfinite(values).all():
            raise ValueError(
                "Las predicciones restauradas contienen "
                "valores no finitos"
            )

        return np.maximum(values, 0.0)

    def fit(
        self,
        df: pl.DataFrame,
    ) -> Self:
        """Entrena el modelo global XGBoost."""

        y_train = self._prepare_target(df)

        preprocessor = XGBoostPreprocessor()

        X_train = preprocessor.fit_transform(df)

        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(
                "Las caracteristicas y el target "
                "tienen diferente numero de observaciones"
            )

        params = self._config.to_params()

        del params["objective"]

        model = XGBRegressor(
            objective=self._config.objective,
            **params,
        )

        model.fit(X_train, y_train)

        self._preprocessor = preprocessor
        self._model = model

        return self

    def predict(
        self,
        df: pl.DataFrame,
    ) -> NDArray[np.float64]:
        """Genera predicciones en la escala original de ventas."""

        if self._preprocessor is None or self._model is None:
            raise RuntimeError(
                "El modelo XGBoost no ha sido entrenado"
            )

        X_future = self._preprocessor.transform(df)

        raw_predictions = self._model.predict(X_future)

        predictions = self._restore_predictions(
            raw_predictions
        )

        if predictions.shape[0] != df.height:
            raise ValueError(
                "El numero de predicciones no coincide "
                "con el numero de observaciones"
            )

        return predictions