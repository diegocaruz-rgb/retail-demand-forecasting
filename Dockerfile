
# Imagen base con Python 3.12
FROM python:3.12-slim-bookworm

# Instalar Java para ejecutar Apache Spark
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Variables de entorno
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    SPARK_LOCAL_IP=127.0.0.1

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# Copiar primero la configuración de dependencias
COPY pyproject.toml ./

# Copiar el código fuente del proyecto
COPY src/ ./src/

# Instalar el proyecto y sus dependencias
RUN python -m pip install --no-cache-dir .

# Comando predeterminado
ENTRYPOINT ["python", "-m", "retail_forecasting.medallion.runner"]
