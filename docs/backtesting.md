# Motor de backtesting temporal

## 1. Objetivo

Implementar un motor reutilizable de evaluación temporal para
modelos de forecasting de demanda retail.

El motor permite comparar diferentes modelos predictivos bajo
las mismas condiciones experimentales, utilizando ventanas
expansivas, horizontes definidos y métricas consistentes.

## 2. Alcance

- Granularidad: ventas diarias por tienda y familia.
- Tiendas seleccionadas: 5.
- Familias seleccionadas: 10.
- Series temporales: 50.
- Horizonte de predicción: 16 días.
- Ventanas de validación: 5.
- Periodo estacional del baseline: 7 días.
- Observaciones de validación: 4,000.
- Observaciones reservadas para test final: 800.

## 3. Arquitectura

```mermaid
flowchart TD
    A[Gold Parquet] --> B[Carga y validacion con Polars]
    B --> C[Preparacion de datos]
    C --> D[Generacion de ventanas temporales]
    D --> E[Motor de backtesting]
    E --> F[Particionamiento temporal]
    F --> G[Datos de entrenamiento]
    F --> H[Caracteristicas futuras]
    G --> I[ForecastModel]
    H --> I
    I --> J[Predicciones]
    F --> K[Valores reales]
    J --> L[Alineacion de predicciones]
    K --> L
    L --> M[Calculo de metricas]
    M --> N[FoldResult]
    N --> O[BacktestResult]
    O --> P[Metricas por fold]
    O --> Q[Predicciones consolidadas]
    O --> R[Metricas globales]
```

## 4. Organización de módulos

| Módulo | Responsabilidad |
|---|---|
| forecasting/data_loader.py | Carga diferida de datos Gold |
| forecasting/data_validation.py | Validación de datos y esquema |
| forecasting/data_preparation.py | Preparación del dataset de modelado |
| forecasting/temporal_split.py | Generación de ventanas temporales |
| forecasting/partitioning.py | Extracción de entrenamiento y evaluación |
| forecasting/contracts.py | Contrato común de modelos |
| forecasting/adapters.py | Adaptadores de modelos predictivos |
| forecasting/seasonal_naive.py | Implementación del baseline |
| evaluation/alignment.py | Alineación de valores reales y predicciones |
| evaluation/metrics.py | Cálculo de métricas |
| evaluation/results.py | Estructuras y consolidación de resultados |
| evaluation/backtesting.py | Orquestación del proceso de evaluación |

## 5. Estrategia de validación temporal

Se utiliza una estrategia de ventana expansiva
(expanding window backtesting).

El inicio del entrenamiento permanece fijo mientras su fecha
final avanza conforme se incorporan nuevas observaciones.

| Fold | Fin entrenamiento | Inicio validación | Fin validación | Registros train | Registros validación |
|---|---|---|---|---:|---:|
| 1 | 2017-05-11 | 2017-05-12 | 2017-05-27 | 79400 | 800 |
| 2 | 2017-05-27 | 2017-05-28 | 2017-06-12 | 80200 | 800 |
| 3 | 2017-06-12 | 2017-06-13 | 2017-06-28 | 81000 | 800 |
| 4 | 2017-06-28 | 2017-06-29 | 2017-07-14 | 81800 | 800 |
| 5 | 2017-07-14 | 2017-07-15 | 2017-07-30 | 82600 | 800 |

El entrenamiento comienza el 2013-01-01 en todos los folds.

### Test final independiente

- Inicio: 2017-07-31.
- Fin: 2017-08-15.
- Observaciones: 800.

Este periodo permanece reservado y no participa en la
selección ni comparación de modelos mediante backtesting.

El periodo futuro de Kaggle, del 2017-08-16 al 2017-08-31,
es independiente del test final interno y no contiene
ventas reales disponibles en el archivo test.csv.

## 6. Contrato de modelos predictivos

Se utiliza typing.Protocol para establecer una interfaz
común entre el motor y los modelos predictivos.

```python
class ForecastModel(Protocol):
    def __call__(
        self,
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        ...
```

### Entradas

- train: datos históricos disponibles para entrenamiento.
- future: fechas, identificadores y características predictivas.
- forecast_origin: última fecha conocida del entrenamiento.

### Salida

El modelo debe devolver un DataFrame con las columnas:

- date
- store_nbr
- family
- prediction

El motor utiliza inyección de dependencias para ejecutar
diferentes modelos sin depender de una implementación concreta.

Cada modelo debe ajustar sus parámetros y transformaciones
utilizando exclusivamente la información permitida para el fold.

## 7. Modelo baseline: Seasonal Naive

Seasonal Naive utiliza la última observación histórica
disponible correspondiente a la misma posición estacional.

Se utiliza un periodo semanal de siete días.

Para horizontes superiores al periodo estacional se
reutilizan observaciones anteriores o iguales al origen
del pronóstico, sin utilizar ventas reales futuras.

SeasonalNaiveAdapter adapta la implementación del baseline
al contrato ForecastModel.

## 8. Prevención de fuga de información

Los mecanismos implementados incluyen:

- Separación cronológica de entrenamiento y validación.
- Exclusión del target de las entradas futuras.
- Selección explícita de características predictivas.
- Lags de ventas compatibles con el horizonte de 16 días.
- Ventanas móviles desplazadas al menos 16 días.
- Exclusión del test final durante el backtesting.
- Validación de la continuidad entre entrenamiento y evaluación.
- Rechazo de ventanas de validación solapadas.
- Verificación del inicio fijo del entrenamiento.
- Rechazo de horizontes superiores al horizonte seguro.

Estos mecanismos reducen el riesgo de fuga de información,
pero no sustituyen la revisión de cada modelo y de sus
transformaciones particulares.

## 9. Alineación de predicciones

Las predicciones se alinean mediante una clave compuesta:

    date + store_nbr + family

No se utiliza la posición física de las filas para
relacionar valores reales con predicciones.

El módulo de alineación valida:

- Columnas requeridas.
- Compatibilidad de tipos de las claves.
- Ausencia de claves nulas.
- Ausencia de duplicados.
- Correspondencia exacta entre observaciones y predicciones.
- Valores numéricos finitos y no negativos.

Las inconsistencias generan excepciones explícitas.

## 10. Métricas de evaluación

### RMSLE

Root Mean Squared Logarithmic Error.

Es la métrica principal para la comparación y selección
de modelos.

### WAPE

Weighted Absolute Percentage Error.

Mide el error absoluto acumulado respecto al volumen
total de ventas reales.

Se expresa como porcentaje.

### MAE

Mean Absolute Error.

Mide el error absoluto promedio en unidades de venta.

### Consolidación

Se calculan métricas individuales por fold, promedios,
desviaciones estándar poblacionales y métricas globales.

Las métricas globales se calculan utilizando todas las
predicciones consolidadas.

El promedio de las métricas individuales no necesariamente
coincide con la métrica global, particularmente para
RMSLE y WAPE.

## 11. Estructuras de resultados

### FoldResult

Contiene:

- Ventana temporal.
- Número de observaciones de entrenamiento.
- Métricas de evaluación.
- Predicciones alineadas con valores reales.

### BacktestResult

Contiene:

- Nombre del modelo.
- Colección de resultados individuales.

Métodos públicos:

| Método | Resultado |
|---|---|
| to_metrics_frame() | Métricas por fold |
| to_predictions_frame() | Predicciones consolidadas |
| global_metrics() | Métricas globales |
| summary() | Resumen estadístico |

Se utilizan dataclasses con frozen=True y slots=True.

La inmutabilidad es superficial: no garantiza que los
objetos internos sean completamente inmutables.

## 12. Resultados del baseline

### Métricas por fold

| Fold | RMSLE | WAPE (%) | MAE |
|---|---:|---:|---:|
| 1 | 0.473430 | 13.289445 | 175.352277 |
| 2 | 0.436815 | 14.786515 | 212.877931 |
| 3 | 0.445417 | 15.204959 | 194.848432 |
| 4 | 0.504411 | 13.222251 | 179.119394 |
| 5 | 0.455338 | 10.340118 | 140.287386 |

### Métricas globales de validación

| Métrica | Resultado |
|---|---:|
| RMSLE | 0.463703 |
| WAPE (%) | 13.366092 |
| MAE | 180.497084 |
| Predicciones evaluadas | 4000 |

Estos resultados constituyen la referencia experimental
para evaluar modelos posteriores, incluido XGBoost.

No representan resultados del test final independiente.

## 13. Análisis de errores

Se realizaron análisis desagregados por:

- Fold.
- Tienda.
- Familia.
- Horizonte de predicción.

Las familias con mayor RMSLE fueron:

1. MAGAZINES.
2. AUTOMOTIVE.
3. CELEBRATION.
4. LIQUOR,WINE,BEER.
5. PET SUPPLIES.

Estas familias representan aproximadamente el 89.1 %
del error logarítmico cuadrático acumulado.

La demanda intermitente es una posible explicación,
pendiente de comprobar mediante análisis adicionales.

No se identificó un deterioro progresivo claro de las
métricas conforme aumenta el horizonte de predicción.

Los experimentos y visualizaciones se encuentran en:

    notebooks/02_exploracion_gold_polars.ipynb

## 14. Ejemplo de utilización

```python
from retail_forecasting.config import settings
from retail_forecasting.evaluation.backtesting import run_backtest
from retail_forecasting.forecasting.adapters import SeasonalNaiveAdapter
from retail_forecasting.forecasting.data_loader import scan_gold_data
from retail_forecasting.forecasting.data_preparation import (
    prepare_modeling_data,
)
from retail_forecasting.forecasting.data_validation import (
    validate_modeling_data,
)
from retail_forecasting.forecasting.temporal_split import (
    generate_temporal_splits,
)

lf_gold = scan_gold_data("data/gold/train")

validate_modeling_data(lf_gold)

lf_prepared = prepare_modeling_data(lf_gold)

temporal_split = generate_temporal_splits(
    history_start=settings.HISTORY_START_DATE,
    history_end=settings.HISTORY_END_DATE,
    forecast_horizon=settings.FORECAST_HORIZON,
    n_folds=settings.N_BACKTEST_FOLDS,
    step=settings.BACKTEST_STEP,
    test_horizon=settings.TEST_HORIZON,
)

result = run_backtest(
    lf=lf_prepared,
    model=SeasonalNaiveAdapter(),
    model_name="Seasonal Naive",
    temporal_split=temporal_split,
    stores=settings.SELECTED_STORES,
    families=settings.SELECTED_FAMILIES,
)

print(result.to_metrics_frame())
print(result.summary())
```

## 15. Estrategia de pruebas

Se implementaron pruebas unitarias y de integración.

| Archivo | Casos de prueba |
|---|---:|
| tests/test_adapters.py | 28 |
| tests/test_alignment.py | 42 |
| tests/test_results.py | 15 |
| tests/test_backtesting.py | 18 |
| tests/integration/test_backtesting_integration.py | 8 |
| Total | 111 |

Las pruebas incluyen:

- Contratos de entrada y salida.
- Validaciones de datos.
- Exactitud de predicciones.
- Exactitud de métricas.
- Manejo de excepciones.
- Programación defensiva.
- Independencia del orden físico de los datos.
- Exclusión del test final.
- Integración de componentes reales.

Se realizaron pruebas de invariancia modificando las
ventas del test final y comprobando que los resultados
del backtesting permanecieran sin cambios.

## 16. Verificaciones globales

Resultados al cierre de la implementación:

| Herramienta | Resultado |
|---|---|
| Ruff | Sin errores |
| mypy | 59 archivos sin errores |
| pytest | 540 pruebas aprobadas |
| pip check | Sin dependencias incompatibles |

Tiempo de ejecución de pytest: 98.15 segundos.

Entorno de ejecución: Python 3.12, Ubuntu y Conda.

## 17. Decisiones de ingeniería

- Arquitectura modular.
- Separación de responsabilidades.
- Inyección de dependencias.
- Contratos mediante Protocol.
- Tipado estático.
- Programación defensiva.
- Procesamiento tabular mediante Polars.
- Validación temprana de errores.
- Pruebas automatizadas.
- Consolidación reproducible de resultados.

## 18. Limitaciones actuales

- Ejecución secuencial de folds.
- No existe persistencia automática de experimentos.
- No existe seguimiento mediante MLflow.
- No existe optimización automática de hiperparámetros.
- El motor está especializado en ventanas expansivas.
- La disponibilidad futura de promociones debe garantizarse
  en un escenario productivo.
- Las pruebas de integración utilizan características
  predictivas sintéticas de relleno para Seasonal Naive.
- El test final permanece pendiente de evaluación.
- Las validaciones no garantizan por sí solas la ausencia
  de fuga de información en nuevos modelos.

## 19. Próximos pasos

1. Implementar un modelo global XGBoost.
2. Incorporar su adaptador al contrato ForecastModel.
3. Evaluar XGBoost utilizando las mismas ventanas.
4. Comparar resultados contra Seasonal Naive.
5. Registrar experimentos mediante MLflow.
6. Seleccionar el modelo final.
7. Evaluar el modelo seleccionado en el test independiente.
8. Integrar el proceso en los pipelines productivos.