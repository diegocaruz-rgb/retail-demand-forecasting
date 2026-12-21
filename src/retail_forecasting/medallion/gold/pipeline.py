
"""Pipeline de procesamiento de la capa Gold."""

import argparse
from pathlib import Path

from pyspark.sql import DataFrame

from retail_forecasting.config.settings import (
    FORECAST_HORIZON,
    HISTORY_END_DATE,
    HISTORY_START_DATE,
    ROLLING_SHIFT,
    ROLLING_WINDOWS,
    SALES_LAGS,
    SELECTED_FAMILIES,
    SELECTED_STORES,
    validate_feature_config,
)
from retail_forecasting.config.spark_session import (
    create_spark_session,
)
from retail_forecasting.medallion.gold.calendar import (
    complete_daily_calendar,
)
from retail_forecasting.medallion.gold.features import (
    add_calendar_features,
    add_sales_lags,
    add_sales_rolling_features,
)
from retail_forecasting.medallion.gold.quality import (
    validate_gold_data,
    validate_sales_features,
    validate_series_coverage,
)
from retail_forecasting.medallion.storage import write_parquet_safely


def build_gold_dataframe(df: DataFrame) -> DataFrame:
    """Construir las características de la capa Gold."""

    validate_feature_config(
        forecast_horizon=FORECAST_HORIZON,
        lags=SALES_LAGS,
        rolling_windows=ROLLING_WINDOWS,
        rolling_shift=ROLLING_SHIFT,
    )

    df = complete_daily_calendar(df)

    df = add_calendar_features(df)

    df = add_sales_lags(
        df=df,
        lags=SALES_LAGS,
    )

    df = add_sales_rolling_features(
        df=df,
        windows=ROLLING_WINDOWS,
        shift=ROLLING_SHIFT,
    )

    return df


def run_gold_pipeline(
    source_path: Path,
    destination_path: Path,
) -> None:
    """Ejecutar el pipeline completo de la capa Gold."""

    spark = create_spark_session(
        app_name="RetailForecastingGold",
    )

    try:
        print("Leyendo datos de la capa Silver...")

        df_silver = spark.read.parquet(
            str(source_path.resolve())
        )

        print("Construyendo características Gold...")

        df_gold = build_gold_dataframe(df_silver).cache()

        try:
            total_records = df_gold.count()

            print("Validando integridad estructural...")

            validate_gold_data(df_gold)

            print("Validando características de ventas...")

            validate_sales_features(
                df=df_gold,
                lags=SALES_LAGS,
                rolling_windows=ROLLING_WINDOWS,
            )

            print("Validando cobertura temporal...")

            validate_series_coverage(
                df=df_gold,
                stores=SELECTED_STORES,
                families=SELECTED_FAMILIES,
                start_date=HISTORY_START_DATE,
                end_date=HISTORY_END_DATE,
            )

            print("Escribiendo datos Gold...")

            write_parquet_safely(
                df=df_gold,
                destination_path=destination_path,
            )

            print("\nPipeline Gold completado correctamente")
            print(f"Registros: {total_records:,}")
            print(f"Columnas: {len(df_gold.columns)}")
            print(f"Destino: {destination_path.resolve()}")

        finally:
            df_gold.unpersist()

    finally:
        spark.stop()


def main() -> None:
    """Procesar los argumentos de la línea de comandos."""

    parser = argparse.ArgumentParser(
        description="Ejecutar el pipeline Gold",
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Ruta de los datos Silver",
    )

    parser.add_argument(
        "--destination",
        type=Path,
        required=True,
        help="Ruta de salida Gold",
    )

    args = parser.parse_args()

    run_gold_pipeline(
        source_path=args.source,
        destination_path=args.destination,
    )


if __name__ == "__main__":
    main()
