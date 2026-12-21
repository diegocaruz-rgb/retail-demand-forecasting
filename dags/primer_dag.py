
"""Primer DAG de aprendizaje de Apache Airflow 3."""

from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="primer_dag",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    tags=["aprendizaje", "retail"],
)
def primer_dag() -> None:
    """Demostrar tareas y dependencias con TaskFlow."""

    @task
    def inicio() -> None:
        print("Iniciando nuestro primer DAG")

    @task
    def procesamiento() -> None:
        resultado = 10 + 20
        print(f"Resultado del procesamiento: {resultado}")

    @task
    def fin() -> None:
        print("DAG finalizado correctamente")

    tarea_inicio = inicio()
    tarea_procesamiento = procesamiento()
    tarea_fin = fin()

    tarea_inicio >> tarea_procesamiento >> tarea_fin


primer_dag()
