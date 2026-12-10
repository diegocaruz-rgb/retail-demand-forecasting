"""Configuracion del modelo global XGBoost."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class XGBoostVariant(StrEnum):
    """Variantes de entrenamiento soportadas."""

    STANDARD = "standard"
    NATIVE_SLE = "native_sle"
    LOG_TARGET = "log_target"


@dataclass(frozen=True, slots=True)
class XGBoostConfig:
    """Configuracion del modelo global XGBoost."""

    variant: XGBoostVariant = XGBoostVariant.LOG_TARGET

    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 6
    min_child_weight: float = 5.0

    subsample: float = 0.8
    colsample_bytree: float = 0.8

    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    gamma: float = 0.0

    tree_method: str = "hist"
    device: str = "cpu"
    n_jobs: int = 4
    random_state: int = 42
    verbosity: int = 0

    def __post_init__(self) -> None:
        """Valida la configuracion del modelo."""

        if not isinstance(self.variant, XGBoostVariant):
            raise TypeError(
                "variant debe ser una instancia de XGBoostVariant"
            )

        integer_parameters = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "verbosity": self.verbosity,
        }

        for name, integer_value in integer_parameters.items():
            if type(integer_value) is not int:
                raise TypeError(
                    f"{name} debe ser un entero"
                )

        positive_integers = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "n_jobs": self.n_jobs,
        }

        for name, positive_value in positive_integers.items():
            if positive_value < 1:
                raise ValueError(
                    f"{name} debe ser mayor o igual a 1"
                )

        if self.random_state < 0:
            raise ValueError(
                "random_state debe ser mayor o igual a 0"
            )

        if not 0 <= self.verbosity <= 3:
            raise ValueError(
                "verbosity debe estar entre 0 y 3"
            )

        numeric_parameters = {
            "learning_rate": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "gamma": self.gamma,
        }

        for name, numeric_value in numeric_parameters.items():
            if isinstance(numeric_value, bool) or not isinstance(
                numeric_value, (int, float)
            ):
                raise TypeError(
                    f"{name} debe ser numerico"
                )

            if not isfinite(numeric_value):
                raise ValueError(
                    f"{name} debe ser finito"
                )

        proportion_parameters = {
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
        }

        for name, proportion_value in proportion_parameters.items():
            if not 0 < proportion_value <= 1:
                raise ValueError(
                    f"{name} debe estar en el intervalo (0, 1]"
                )

        non_negative_parameters = {
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "gamma": self.gamma,
        }

        for name, non_negative_value in non_negative_parameters.items():
            if non_negative_value < 0:
                raise ValueError(
                    f"{name} debe ser mayor o igual a 0"
                )

        if self.tree_method != "hist":
            raise ValueError(
                "tree_method debe ser hist"
            )

        if self.device not in ("cpu", "cuda"):
            raise ValueError(
                "device debe ser cpu o cuda"
            )   

    @property
    def objective(self) -> str:
        """Funcion objetivo correspondiente a la variante."""

        if self.variant == XGBoostVariant.NATIVE_SLE:
            return "reg:squaredlogerror"

        return "reg:squarederror"

    @property
    def eval_metric(self) -> str:
        """Metrica interna de XGBoost."""

        if self.variant == XGBoostVariant.NATIVE_SLE:
            return "rmsle"

        return "rmse"

    @property
    def log_target(self) -> bool:
        """Indica si debe transformarse el target."""

        return self.variant == XGBoostVariant.LOG_TARGET

    def to_params(self) -> dict[str, int | float | str]:
        """Convierte la configuracion en parametros de XGBoost."""

        return {
            "objective": self.objective,
            "eval_metric": self.eval_metric,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "gamma": self.gamma,
            "tree_method": self.tree_method,
            "device": self.device,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "verbosity": self.verbosity,
        }