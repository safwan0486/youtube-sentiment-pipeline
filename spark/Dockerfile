# One image for the Spark master, workers, streaming driver AND model trainer,
# so the scikit-learn/numpy versions that pickle the model are exactly the ones
# that unpickle it at inference time. (The official apache/spark:3.5.3 image
# ships Python 3.8, too old for current pandas/scikit-learn, so Spark comes
# from the PySpark wheel, which bundles the full Spark 3.5.3 runtime.)
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl procps tini \
 && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

COPY spark/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir pyspark==3.5.3 -r /tmp/requirements.txt

ENV SPARK_HOME=/usr/local/lib/python3.11/site-packages/pyspark
# Kafka connector baked in (no Ivy download at runtime).
ARG MAVEN=https://repo1.maven.org/maven2
RUN cd ${SPARK_HOME}/jars \
 && curl -fsSLO ${MAVEN}/org/apache/spark/spark-sql-kafka-0-10_2.12/3.5.3/spark-sql-kafka-0-10_2.12-3.5.3.jar \
 && curl -fsSLO ${MAVEN}/org/apache/spark/spark-token-provider-kafka-0-10_2.12/3.5.3/spark-token-provider-kafka-0-10_2.12-3.5.3.jar \
 && curl -fsSLO ${MAVEN}/org/apache/kafka/kafka-clients/3.4.1/kafka-clients-3.4.1.jar \
 && curl -fsSLO ${MAVEN}/org/apache/commons/commons-pool2/2.11.1/commons-pool2-2.11.1.jar

RUN useradd -m -u 1001 spark
COPY ytsent /app/ytsent
COPY spark/spark_stream.py /app/spark_stream.py
COPY scripts/train_model.py /app/scripts/train_model.py
RUN mkdir -p /checkpoints /models /data \
 && chown -R spark:spark /checkpoints /models /data /app

ENV PYTHONPATH=/app \
    PYSPARK_PYTHON=python3 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg
WORKDIR /app
USER spark
ENTRYPOINT ["/usr/bin/tini", "--"]
