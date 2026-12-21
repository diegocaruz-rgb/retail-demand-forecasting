
"""Orquestación del pipeline Medallion mediante Apache Airflow."""

from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import dag


@dag(
    dag_id="retail_medallion",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["retail", "medallion", "pyspark"],
)
def retail_medallion() -> None:
    """Orquestar las capas Bronze, Silver y Gold."""

    run_directory = "{{ run_id | replace(':', '_') | replace('+', '_') }}"
    base_path = f"/opt/retail/output/{run_directory}"

    bronze_path = f"{base_path}/bronze/train"
    silver_path = f"{base_path}/silver/train"
    gold_path = f"{base_path}/gold/train"    

    bronze = BashOperator(
        task_id="bronze",
        bash_command=(
            "python -m retail_forecasting.medallion.bronze.pipeline "
            "--source /opt/retail/data/raw/train.csv "
            f"--destination {bronze_path}"
        ),
    )

    silver = BashOperator(
        task_id="silver",
        bash_command=(
            "python -m retail_forecasting.medallion.silver.pipeline "
            f"--source {bronze_path} "
            f"--destination {silver_path}"
        ),
    )


    gold = BashOperator(
        task_id="gold",
        bash_command=(
            "python -m retail_forecasting.medallion.gold.pipeline "
            f"--source {silver_path} "
            f"--destination {gold_path}"
        ),
    )


    bronze >> silver >> gold

retail_medallion()
