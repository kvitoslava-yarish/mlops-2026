FROM apache/airflow:3.3.1-python3.12

# pandas, pyarrow, boto3, psycopg2 and requests already ship with the image;
# the pipeline code is mounted at /opt/airflow/src (PYTHONPATH), not installed.

# DAG ingest_telegram embeds new posts: the same encoder stack and versions as uv.lock, so the
# vectors in pgvector match the ones the host-side evaluation was run with. CPU-only torch;
# apache-airflow is pinned in the same call so pip cannot move Airflow's own dependencies.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
 && pip install --no-cache-dir "apache-airflow==3.3.1" "sentence-transformers==6.2.0" \
      "transformers==5.22.2" "pgvector==0.5.1"
# DAG forecast_6h pushes issue-time features to the Feast online store. Airflow's own
# constraints are kept except the three pins Feast 0.68 cannot share: pandas (-> 2.3.3, the
# project's version in uv.lock), prometheus-client (<0.25) and tenacity (<9).
RUN curl -fsSL https://raw.githubusercontent.com/apache/airflow/constraints-3.3.1/constraints-3.12.txt \
      | grep -viE '^(pandas|prometheus[-_]client|tenacity)==' > /tmp/constraints.txt \
 && pip install --no-cache-dir -c /tmp/constraints.txt "apache-airflow==3.3.1" "feast[postgres]==0.68.0" \
 && rm /tmp/constraints.txt
# owned by the airflow user, so the named volume mounted here is writable
RUN mkdir -p /opt/airflow/hf-cache

# Apple Silicon + old Docker Desktop: if containers exit with code 132, update
# Docker Desktop first; if that is not possible, uncomment the next line.
# RUN pip install --no-cache-dir "cryptography==46.0.5"
