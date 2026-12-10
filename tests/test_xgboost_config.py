"""Pruebas unitarias de la configuracion XGBoost."""

from dataclasses import FrozenInstanceError, replace

import pytest

from retail_forecasting.config.xgboost_config import (
    XGBoostConfig,
    XGBoostVariant,
)


def _replace_unchecked(
    config: XGBoostConfig,
    **changes: object,
) -> XGBoostConfig:
    """Permite probar valores invalidos en tiempo de ejecucion."""

    return replace(config, **changes)  # type: ignore[arg-type]

# ============================================================
# Configuracion predeterminada
# ============================================================


def test_default_config() -> None:
    config = XGBoostConfig()

    assert config.variant == XGBoostVariant.LOG_TARGET
    assert config.n_estimators == 300
    assert config.learning_rate == 0.05
    assert config.max_depth == 6
    assert config.min_child_weight == 5.0
    assert config.subsample == 0.8
    assert config.colsample_bytree == 0.8
    assert config.reg_lambda == 1.0
    assert config.reg_alpha == 0.0
    assert config.gamma == 0.0
    assert config.tree_method == "hist"
    assert config.device == "cpu"
    assert config.n_jobs == 4
    assert config.random_state == 42
    assert config.verbosity == 0


# ============================================================
# Variantes del modelo
# ============================================================


@pytest.mark.parametrize(
    "variant,objective,eval_metric,log_target",
    [
        (
            XGBoostVariant.STANDARD,
            "reg:squarederror",
            "rmse",
            False,
        ),
        (
            XGBoostVariant.NATIVE_SLE,
            "reg:squaredlogerror",
            "rmsle",
            False,
        ),
        (
            XGBoostVariant.LOG_TARGET,
            "reg:squarederror",
            "rmse",
            True,
        ),
    ],
)
def test_variant_properties(
    variant: XGBoostVariant,
    objective: str,
    eval_metric: str,
    log_target: bool,
) -> None:
    config = XGBoostConfig(variant=variant)

    assert config.objective == objective
    assert config.eval_metric == eval_metric
    assert config.log_target is log_target


@pytest.mark.parametrize(
    "value",
    ["standard", "log_target", "invalid", 1, None],
)
def test_invalid_variant(value: object) -> None:
    with pytest.raises(TypeError, match="variant"):
        _replace_unchecked(XGBoostConfig(), variant=value)


# ============================================================
# Validacion de parametros enteros
# ============================================================


@pytest.mark.parametrize(
    "parameter",
    [
        "n_estimators",
        "max_depth",
        "n_jobs",
        "random_state",
        "verbosity",
    ],
)
@pytest.mark.parametrize(
    "value",
    [True, False, 1.5, "10", None],
)
def test_invalid_integer_types(
    parameter: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match=parameter):
        _replace_unchecked(
            XGBoostConfig(),
            **{parameter: value},
        )


@pytest.mark.parametrize(
    "parameter",
    ["n_estimators", "max_depth", "n_jobs"],
)
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_positive_integers(
    parameter: str,
    value: int,
) -> None:
    with pytest.raises(ValueError, match=parameter):
        _replace_unchecked(
            XGBoostConfig(),
            **{parameter: value},
        )


def test_invalid_random_state() -> None:
    with pytest.raises(ValueError, match="random_state"):
        XGBoostConfig(random_state=-1)


@pytest.mark.parametrize("value", [-1, 4])
def test_invalid_verbosity(value: int) -> None:
    with pytest.raises(ValueError, match="verbosity"):
        XGBoostConfig(verbosity=value)


# ============================================================
# Validacion de parametros numericos
# ============================================================


@pytest.mark.parametrize(
    "parameter",
    [
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "gamma",
    ],
)
@pytest.mark.parametrize(
    "value",
    [True, False, "0.5", None],
)
def test_invalid_numeric_types(
    parameter: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match=parameter):
        _replace_unchecked(
            XGBoostConfig(),
            **{parameter: value},
        )


@pytest.mark.parametrize(
    "parameter",
    [
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "gamma",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_parameters(
    parameter: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match=parameter):
        _replace_unchecked(
            XGBoostConfig(),
            **{parameter: value},
        )


# ============================================================
# Validacion de rangos
# ============================================================


@pytest.mark.parametrize(
    "parameter",
    [
        "learning_rate",
        "subsample",
        "colsample_bytree",
    ],
)
@pytest.mark.parametrize("value", [-0.1, 0.0, 1.1])
def test_invalid_proportions(
    parameter: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match=parameter):
        _replace_unchecked(
            XGBoostConfig(),
            **{parameter: value},
        )


@pytest.mark.parametrize(
    "parameter",
    [
        "min_child_weight",
        "reg_lambda",
        "reg_alpha",
        "gamma",
    ],
)
def test_invalid_non_negative_parameters(
    parameter: str,
) -> None:
    with pytest.raises(ValueError, match=parameter):
        _replace_unchecked(
            XGBoostConfig(),
            **{parameter: -0.1},
        )


def test_valid_boundary_values() -> None:
    config = XGBoostConfig(
        n_estimators=1,
        max_depth=1,
        n_jobs=1,
        random_state=0,
        verbosity=3,
        learning_rate=1.0,
        subsample=1.0,
        colsample_bytree=1.0,
        min_child_weight=0.0,
        reg_lambda=0.0,
        reg_alpha=0.0,
        gamma=0.0,
    )

    assert config.n_estimators == 1
    assert config.learning_rate == 1.0
    assert config.reg_lambda == 0.0
    assert config.verbosity == 3


# ============================================================
# Metodo de entrenamiento y dispositivo
# ============================================================


@pytest.mark.parametrize(
    "value",
    ["exact", "approx", "invalid"],
)
def test_invalid_tree_method(value: str) -> None:
    with pytest.raises(ValueError, match="tree_method"):
        XGBoostConfig(tree_method=value)


@pytest.mark.parametrize(
    "value",
    ["gpu", "invalid", ""],
)
def test_invalid_device(value: str) -> None:
    with pytest.raises(ValueError, match="device"):
        XGBoostConfig(device=value)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_valid_device(device: str) -> None:
    config = XGBoostConfig(device=device)

    assert config.device == device


# ============================================================
# Inmutabilidad
# ============================================================


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("n_estimators", 100),
        ("learning_rate", 0.1),
        ("variant", XGBoostVariant.STANDARD),
    ],
)
def test_config_is_immutable(
    parameter: str,
    value: object,
) -> None:
    config = XGBoostConfig()

    with pytest.raises(FrozenInstanceError):
        setattr(config, parameter, value)


def test_replace_creates_new_config() -> None:
    original = XGBoostConfig()

    modified = replace(
        original,
        n_estimators=500,
        learning_rate=0.1,
    )

    assert original.n_estimators == 300
    assert original.learning_rate == 0.05

    assert modified.n_estimators == 500
    assert modified.learning_rate == 0.1

    assert original is not modified


# ============================================================
# Conversion a parametros XGBoost
# ============================================================


def test_to_params_default() -> None:
    config = XGBoostConfig()

    expected = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
        "tree_method": "hist",
        "device": "cpu",
        "n_jobs": 4,
        "random_state": 42,
        "verbosity": 0,
    }

    assert config.to_params() == expected


@pytest.mark.parametrize(
    "variant",
    list(XGBoostVariant),
)
def test_to_params_variants(
    variant: XGBoostVariant,
) -> None:
    config = XGBoostConfig(variant=variant)

    params = config.to_params()

    assert params["objective"] == config.objective
    assert params["eval_metric"] == config.eval_metric

    assert "variant" not in params
    assert "log_target" not in params


def test_to_params_custom_values() -> None:
    config = XGBoostConfig(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=4,
    )

    params = config.to_params()

    assert params["n_estimators"] == 500
    assert params["learning_rate"] == 0.1
    assert params["max_depth"] == 4


def test_to_params_returns_independent_dict() -> None:
    config = XGBoostConfig()

    first_params = config.to_params()
    second_params = config.to_params()

    first_params["n_estimators"] = 999

    assert second_params["n_estimators"] == 300
    assert config.n_estimators == 300
    assert first_params is not second_params