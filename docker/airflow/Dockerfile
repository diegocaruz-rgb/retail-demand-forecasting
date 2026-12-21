
FROM apache/airflow:3.1.5-python3.12

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    SPARK_LOCAL_IP=127.0.0.1

USER airflow

RUN pip install --no-cache-dir "pyspark==4.0.1"

COPY --chown=airflow:root pyproject.toml /opt/retail/pyproject.toml
COPY --chown=airflow:root src/ /opt/retail/src/

WORKDIR /opt/retail

RUN pip install --no-cache-dir --no-deps .
