# Arquitectura Medallion

## 1. Objetivo

Implementar un pipeline modular de procesamiento de datos históricos de ventas para la plataforma Retail Demand Forecasting, utilizando PySpark y almacenamiento Parquet.

La arquitectura separa la ingestión, transformación, validación e ingeniería de características en tres capas: Bronze, Silver y Gold.

## 2. Arquitectura general

```mermaid
flowchart TD
    A[Dataset Kaggle - train.csv] --> B[Ingestión PySpark]
    B --> C[Bronze - Parquet]
    C --> D[Tipificación de datos]
    D --> E[Validaciones de calidad Silver]
    E --> F[Selección de series]
    F --> G[Silver - Parquet]
    G --> H[Completar calendario diario]
    H --> I[Características temporales]
    I --> J[Lags de ventas]
    J --> K[Estadísticas móviles]
    K --> L[Validaciones de calidad Gold]
    L --> M[Gold - Parquet]
    M --> N[Modelado y backtesting - pendiente]
```

## 3. Tecnologías

| Tecnología | Responsabilidad |
|---|---|
| Python 3.12 | Desarrollo de componentes |
| PySpark 4.0.1 | Procesamiento de datos |
| Java 17 | Entorno de ejecución de Spark |
| Apache Parquet | Almacenamiento columnar |
| Snappy | Compresión de archivos |
| Pytest | Pruebas automatizadas |
| Ruff | Calidad estática del código |
| mypy | Verificación de tipos |
| Git | Control de versiones |

## 4. Capa Bronze

### Objetivo

Preservar los datos originales del archivo CSV en un formato columnar eficiente.

### Procesamiento

- Lectura del CSV con encabezados.
- Conservación inicial de las columnas como string.
- Escritura en formato Parquet.
- Protección contra sobrescrituras mediante errorifexists.

### Resultado

| Indicador | Valor |
|---|---:|
| Registros | 3,000,888 |
| Columnas | 6 |
| Tamaño CSV original | 117 MB |
| Tamaño Parquet | 24 MB |
| Reducción aproximada | 79.5% |

## 5. Capa Silver

### Objetivo

Generar un histórico tipificado, validado y limitado a las series seleccionadas para forecasting.

### Procesamiento

- Conversión explícita de tipos.
- Validación de columnas obligatorias.
- Detección de valores nulos.
- Detección de ventas negativas o NaN.
- Detección de promociones negativas.
- Detección de duplicados por fecha, tienda y familia.
- Selección de cinco tiendas y diez familias.

### Cobertura

| Indicador | Valor |
|---|---:|
| Tiendas | 5 |
| Familias | 10 |
| Series | 50 |
| Registros | 84,200 |
| Columnas | 6 |
| Fecha inicial | 2013-01-01 |
| Fecha final | 2017-08-15 |
| Tamaño aproximado | 696 KB |

La selección de series se realizó utilizando información disponible hasta el 31 de diciembre de 2016.

Este corte temporal corresponde exclusivamente al proceso de selección inicial. El pipeline Silver conserva el histórico completo de las series seleccionadas para permitir el backtesting y la evaluación posterior.

## 6. Capa Gold

### Objetivo

Construir un dataset histórico enriquecido con características temporales y estadísticas de ventas para el entrenamiento de modelos de forecasting.

### Calendario diario

Se completa el calendario de cada combinación tienda-familia.

Se identificaron cuatro fechas ausentes por serie, correspondientes al 25 de diciembre de los años 2013 a 2016.

Se generaron 200 registros adicionales.

Los registros generados:

- Se identifican mediante is_missing_date.
- Conservan valores nulos en id, sales y onpromotion.
- No imputan ventas artificialmente.

### Características temporales

| Característica | Descripción |
|---|---|
| year | Año |
| month | Mes |
| day_of_month | Día del mes |
| day_of_week | Día de la semana, lunes igual a cero |
| day_of_year | Día del año |
| week_of_year | Semana del año |
| quarter | Trimestre |
| is_weekend | Indicador de fin de semana |

### Rezagos de ventas

Se implementaron los siguientes lags:

16, 21, 28, 35, 56 y 364 días.

Los rezagos se calculan de manera independiente para cada combinación tienda-familia, ordenando cronológicamente las observaciones.

### Estadísticas móviles

Se implementaron medias móviles y desviaciones estándar muestrales para ventanas de 7, 14 y 28 días.

Todas las ventanas utilizan un desplazamiento de 16 días.

Las observaciones nulas se excluyen del cálculo de las estadísticas. Se permiten ventanas parciales cuando existe suficiente información para calcular la estadística correspondiente.

### Prevención de fuga de información

El horizonte de predicción establecido es de 16 días.

Para evitar utilizar ventas posteriores al origen de predicción:

- Los lags deben ser mayores o iguales al horizonte.
- El desplazamiento de las ventanas móviles debe ser mayor o igual al horizonte.
- Las características se calculan sobre calendarios diarios completos.
- La configuración temporal se valida antes de ejecutar las transformaciones.

Estas restricciones protegen las características derivadas de ventas. La prevención integral de fuga de información deberá verificarse también durante el modelado y backtesting.

### Validaciones de calidad Gold

Las validaciones se organizan en tres componentes:

**Integridad estructural**

- Columnas obligatorias.
- Identificadores no nulos.
- Ausencia de duplicados.
- Continuidad del calendario.
- Integridad de registros originales y generados.
- Rangos válidos de características temporales.

**Características de ventas**

- Existencia de las columnas configuradas.
- Ausencia de valores negativos.
- Ausencia de valores infinitos y NaN.
- Permisión de valores nulos cuando no existe suficiente información histórica.

**Cobertura temporal**

- Existencia de las 50 combinaciones seleccionadas.
- Ausencia de series inesperadas.
- Fechas iniciales y finales correctas.
- 1,688 fechas únicas por serie.
- Ausencia de registros adicionales.

### Resultado

| Indicador | Valor |
|---|---:|
| Series | 50 |
| Días por serie | 1,688 |
| Registros originales | 84,200 |
| Registros generados | 200 |
| Registros totales | 84,400 |
| Columnas | 27 |
| Tamaño aproximado | 5.1 MB |

Se verificó mediante comparaciones bidireccionales que los registros originales de Silver permanecen intactos en Gold.

## 7. Estructura de componentes

```text
src/retail_forecasting/
├── config/
│   ├── settings.py
│   └── spark_session.py
└── medallion/
    ├── bronze/
    │   ├── ingestion.py
    │   └── pipeline.py
    ├── silver/
    │   ├── transformations.py
    │   ├── quality.py
    │   └── pipeline.py
    └── gold/
        ├── calendar.py
        ├── features.py
        ├── quality.py
        └── pipeline.py
```

## 8. Ejecución de los pipelines

Ejecutar desde la raíz del repositorio con el entorno retail-forecasting activo.

### Bronze

```bash
python -m retail_forecasting.medallion.bronze.pipeline \
    --source data/raw/train.csv \
    --destination data/bronze/train
```

### Silver

```bash
python -m retail_forecasting.medallion.silver.pipeline \
    --source data/bronze/train \
    --destination data/silver/train
```

### Gold

```bash
python -m retail_forecasting.medallion.gold.pipeline \
    --source data/silver/train \
    --destination data/gold/train
```

Los directorios de destino deben estar disponibles para una nueva escritura. Los pipelines protegen los datos existentes contra sobrescrituras accidentales.

## 9. Calidad de software

Se implementaron funciones modulares, anotaciones de tipos, configuración centralizada, validaciones explícitas y pruebas automatizadas.

El pipeline Gold utiliza almacenamiento temporal en caché para reducir recálculos durante las validaciones y la escritura.

La caché y la sesión Spark se liberan mediante bloques try/finally.

### Verificaciones

```bash
ruff check src tests
python -m mypy src tests
python -m pytest tests -v
```

Resultado al cierre de la implementación:

- Ruff: aprobado.
- mypy: aprobado.
- Pytest: 153 pruebas aprobadas.

Las pruebas incluyen validaciones unitarias, integración de transformaciones y persistencia en Parquet.

## 10. Limitaciones y trabajo futuro

- El alcance actual utiliza únicamente train.csv.
- La cobertura temporal está configurada para un dataset histórico cerrado.
- Los pipelines todavía no cuentan con una estrategia completa de idempotencia.
- La ejecución utiliza mensajes de consola; se incorporará logging estructurado.
- La orquestación mediante Airflow está pendiente.
- La generación de características para fechas futuras está pendiente.
- La selección definitiva de variables para entrenamiento está pendiente.
- El entrenamiento, backtesting y evaluación de modelos se implementarán en etapas posteriores.
- La integración automatizada del punto de entrada completo del pipeline Gold está pendiente.

## 11. Estado

Implementación local de la arquitectura Medallion completada y validada con datos reales.

Fecha de verificación: 1 de diciembre de 2026.