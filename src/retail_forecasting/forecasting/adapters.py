"""Adaptadores para modelos de forecasting."""

from dataclasses import dataclass, field
from datetime import date, timedelta

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    FORECAST_HORIZON,
    MODEL_FEATURES,
    SEASONAL_PERIOD,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)
from retail_forecasting.config.xgboost_config import (
    XGBoostConfig,
)
from retail_forecasting.forecasting.seasonal_naive import (
    PREDICTION_COLUMN,
    seasonal_naive_forecast,
)
from retail_forecasting.forecasting.xgboost_model import (
    XGBoostModel,
)


@dataclass(frozen=True, slots=True)
class SeasonalNaiveAdapter:
    """Adaptar Seasonal Naive al contrato ForecastModel."""

    seasonal_period: int = SEASONAL_PERIOD

    def __post_init__(self) -> None:
        """Validar la configuración del adaptador."""

        if self.seasonal_period <= 0:
            raise ValueError(
                "El periodo estacional debe ser positivo"
            )

    def __call__(
        self,
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        """Generar pronósticos para las fechas solicitadas."""

        keys = [DATE_COLUMN, *SERIES_COLUMNS]

        missing_columns = set(keys) - set(future.columns)

        if missing_columns:
            raise ValueError(
                f"Columnas faltantes: {sorted(missing_columns)}"
            )

        if future.is_empty():
            raise ValueError(
                "El conjunto futuro está vacío"
            )

        if TARGET_COLUMN in future.columns:
            raise ValueError(
                "El conjunto futuro no debe contener el target"
            )

        if future.schema[DATE_COLUMN] != pl.Date:
            raise ValueError(
                "La columna de fecha debe ser de tipo Date"
            )

        if future.select(keys).null_count().sum_horizontal().item():
            raise ValueError(
                "El conjunto futuro contiene claves nulas"
            )

        if future.select(keys).is_duplicated().any():
            raise ValueError(
                "El conjunto futuro contiene claves duplicadas"
            )

        future_dates = (
            future[DATE_COLUMN]
            .unique()
            .sort()
            .to_list()
        )

        horizon = len(future_dates)

        expected_dates = [
            forecast_origin + timedelta(days=day)
            for day in range(1, horizon + 1)
        ]

        if future_dates != expected_dates:
            raise ValueError(
                "Las fechas futuras deben ser consecutivas "
                "y posteriores al origen"
            )

        return seasonal_naive_forecast(
            train=train,
            forecast_origin=forecast_origin,
            horizon=horizon,
            seasonal_period=self.seasonal_period,
        )

@dataclass(frozen=True, slots=True)
class XGBoostAdapter:
    """Adaptador de XGBoost para el motor de backtesting."""

    config: XGBoostConfig = field(
        default_factory=XGBoostConfig
    )

    def _create_model(self) -> XGBoostModel:
        """Crea una instancia independiente del modelo."""

        return XGBoostModel(config=self.config)

    @staticmethod
    def _validate_train(
        train: pl.DataFrame,
        forecast_origin: date,
    ) -> None:
        """Valida los datos historicos de entrenamiento."""

        required_columns = {
            DATE_COLUMN,
            *MODEL_FEATURES,
            TARGET_COLUMN,
        }

        missing_columns = (
            required_columns - set(train.columns)
        )

        if missing_columns:
            raise ValueError(
                "Faltan columnas de entrenamiento: "
                f"{sorted(missing_columns)}"
            )

        if train.is_empty():
            raise ValueError(
                "Los datos de entrenamiento estan vacios"
            )

        if train.schema[DATE_COLUMN] != pl.Date:
            raise TypeError(
                "La fecha de entrenamiento debe ser de tipo Date"
            )

        key_columns = (
            DATE_COLUMN,
            *SERIES_COLUMNS,
        )

        for column in key_columns:
            if train.get_column(column).null_count() > 0:
                raise ValueError(
                    f"La llave {column} contiene valores nulos"
                )

        if train.select(*key_columns).is_duplicated().any():
            raise ValueError(
                "Los datos de entrenamiento contienen "
                "llaves duplicadas"
            )

        if not train.filter(
            pl.col(DATE_COLUMN) > forecast_origin
        ).is_empty():
            raise ValueError(
                "El entrenamiento contiene fechas "
                "posteriores al origen del forecast"
            )

    @staticmethod
    def _validate_future(
        future: pl.DataFrame,
    ) -> None:
        """Valida los datos futuros para la prediccion."""

        required_columns = {
            DATE_COLUMN,
            *MODEL_FEATURES,
        }

        missing_columns = (
            required_columns - set(future.columns)
        )

        if missing_columns:
            raise ValueError(
                "Faltan columnas de prediccion: "
                f"{sorted(missing_columns)}"
            )

        if future.is_empty():
            raise ValueError(
                "Los datos futuros estan vacios"
            )

        if TARGET_COLUMN in future.columns:
            raise ValueError(
                "Los datos futuros no deben contener "
                "la variable objetivo"
            )

        if future.schema[DATE_COLUMN] != pl.Date:
            raise TypeError(
                "La fecha futura debe ser de tipo Date"
            )

        key_columns = (
            DATE_COLUMN,
            *SERIES_COLUMNS,
        )

        for column in key_columns:
            if future.get_column(column).null_count() > 0:
                raise ValueError(
                    f"La llave {column} contiene valores nulos"
                )

        if future.select(*key_columns).is_duplicated().any():
            raise ValueError(
                "Los datos futuros contienen "
                "llaves duplicadas"
            )

    @staticmethod
    def _validate_temporal(
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> None:
        """Valida el horizonte y la cobertura temporal."""

        future_dates = (
            future.get_column(DATE_COLUMN)
            .unique()
            .sort()
            .to_list()
        )

        if future_dates[0] <= forecast_origin:
            raise ValueError(
                "Las fechas futuras deben ser posteriores "
                "al origen del forecast"
            )

        max_forecast_date = (
            forecast_origin
            + timedelta(days=FORECAST_HORIZON)
        )

        if future_dates[-1] > max_forecast_date:
            raise ValueError(
                "Las fechas futuras exceden "
                "el horizonte maximo permitido"
            )

        expected_dates = [
            forecast_origin + timedelta(days=day)
            for day in range(1, len(future_dates) + 1)
        ]

        if future_dates != expected_dates:
            raise ValueError(
                "Las fechas futuras deben ser consecutivas "
                "desde el dia posterior al origen"
            )

        train_series = set(
            train.select(*SERIES_COLUMNS)
            .unique()
            .rows()
        )

        future_series = set(
            future.select(*SERIES_COLUMNS)
            .unique()
            .rows()
        )

        if train_series != future_series:
            raise ValueError(
                "Las series futuras no coinciden "
                "con las series de entrenamiento"
            )

        incomplete_series = (
            future.group_by(*SERIES_COLUMNS)
            .len()
            .filter(
                pl.col("len") != len(future_dates)
            )
        )

        if not incomplete_series.is_empty():
            raise ValueError(
                "Existen series con cobertura "
                "temporal incompleta"
            )

    def __call__(
        self,
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        """Entrena XGBoost y genera predicciones con sus llaves."""

        self._validate_train(
            train,
            forecast_origin,
        )

        self._validate_future(future)

        self._validate_temporal(
            train,
            future,
            forecast_origin,
        )

        model = self._create_model()

        model.fit(train)

        predictions = model.predict(future)

        return future.select(
            DATE_COLUMN,
            *SERIES_COLUMNS,
        ).with_columns(
            pl.Series(
                name=PREDICTION_COLUMN,
                values=predictions,
                dtype=pl.Float64,
            )
        )