# Labs 3, 4 and 5: what was built, why, and how the whole loop runs

A walkthrough for the defence. Every number here is measured and also appears in the README or in `docs/design.md`; links point to the code. The one-page picture is [diagrams/kyiv_alerts_system.svg](diagrams/kyiv_alerts_system.svg).

Contents:
1. [Starting point (end of Lab 2)](#1-starting-point-end-of-lab-2)
2. [Lab 3: LLM over Telegram](#2-lab-3-llm-over-telegram)
3. [Lab 4: serving, monitoring and drift](#3-lab-4-serving-monitoring-and-drift)
4. [Lab 5: a bounded agent](#4-lab-5-a-bounded-agent)
5. [The whole loop: data → serving → drift → retrain → promotion](#5-the-whole-loop)
6. [Drift and health metrics, one by one](#6-drift-and-health-metrics-one-by-one)
7. [What is built vs only designed](#7-what-is-built-vs-only-designed)
8. [Likely questions](#8-likely-questions)

---

## 1. Starting point (end of Lab 2)

| Model | Question | Output | Features (v3) | Champion |
|---|---|---|---|---|
| **M1** `kyiv-m1-start-risk` | Will a Kyiv alert start in each of the next 6 hours? (issued 04, 10, 16, 22 Kyiv) | P(start) per hour | `hour_local`, `lead`, `issue_slot`, `weekday`, `kyiv_rate_same_hour_30d`, `kyiv_alert_min_prev_12h`, `days_since_long_alert`, `kyiv_under_alert_at_issue`, `neighbours_under_alert_at_issue`, `neighbour_starts_prev_12h` | v6 |
| **M2** `kyiv-m2-duration` | A Kyiv alert just started: how long will it last? | P50 and P90 minutes | `start_hour_local`, `is_night`, `weekday`, `neighbours_under_alert_at_start`, `neighbour_starts_prev_60m`, `oblasts_started_prev_5m`, `min_since_kyivska_start`, `min_since_prev_kyiv_end`, `prev_kyiv_duration_min`, `kyiv_alerts_prev_7d` | v7 |

- Both are scikit-learn HistGradientBoosting models, logged with skops into MLflow with lineage tags (`data_version`, `git_commit`). They are loaded by the alias `champion`.
- M2 is a `QuantilePair`: two quantile models with a **monotone envelope**, so P90 ≥ P50 always holds. That costs ~0.2 s per call, which matters in Lab 4.
- Data: DVC-versioned raw files on MinIO; monthly `alerts_etl` DAG with a quality gate; feature tables in PostgreSQL; training on a time split (hold-out 2026-03 … 08, 325 Kyiv alerts).

---

## 2. Lab 3: LLM over Telegram

### 2.1 The job
At a time *t*, answer **"What currently threatens Kyiv?"** with three things:
- the ids of the posts that matter;
- a threat type (drones / cruise missiles / ballistic / aviation / none);
- a one-line summary.

It is the system's auxiliary job: a grounded reading of what is in the air, later used by the agent and planned as input for M3 (threat type).

### 2.2 Data: the corpus
| | |
|---|---|
| Channels | **@kpszsu** (Air Force, official, whole country): 20,038 posts. **@smolii_ukraine** (Kyiv-only monitoring, district updates): 20,820 posts |
| How | Public web preview `t.me/s/<channel>`, scraped by [sources/telegram.py](../src/kyiv_alerts/sources/telegram.py). No login and no API keys: the posts are public, and a Telegram account would be a personal credential in the pipeline |
| Period | 2026-07-24 … 2026-10-23 UTC, full days in both channels; median post 39 characters |
| Version | `data/corpus.dvc`. Its hash is logged as `data_version` on every LLM run |

**Why two channels:** the Air Force channel names the threat type, but it covers the whole country. The Kyiv channel says whether the threat is aimed at Kyiv. Each one alone misses half the answer.

### 2.3 Index
- **Store:** pgvector 0.8 inside the existing PostgreSQL 16 (database `warehouse`, schema `rag`, table `rag.chunks_<model>`). No new database service.
- **Chunks:** 500 characters with 100 overlap: 40,858 posts → 41,306 chunks (only long morning summaries get split). The same count for all three encoders and on a rerun.
- **Search:** a btree index on `posted_at`, then **exact cosine ranking inside the 3-hour window**.
- **Why no HNSW:** HNSW filters *after* the vector search, so inside a narrow time window it can return fewer than k posts. A window holds a few hundred rows, so exact search is cheap.

### 2.4 Query path
1. The question and *t* go to retrieval: posts with `posted_at ∈ [t − 3 h, t)`, top 8 by cosine similarity.
2. Gemini `gemini-3.8-flash` gets the question, the 8 posts and [prompts/answer_v1.md](../prompts/answer_v1.md), and must answer in a JSON schema.
3. The result: relevant post ids, threat type, summary.

All settings live in [configs/rag.yaml](../configs/rag.yaml). Prompts are files whose sha256 is a tag on every run.

### 2.5 Evaluation design
- **40 windows** ([data/eval/windows.csv](../data/eval/windows.csv), seed 7, at least 6 h apart):
  - 15 just before a Kyiv alert started;
  - 10 just after an Air Force nationwide-threat post;
  - 15 quiet times.
- **Questions:** each window has a Ukrainian question paraphrased from 12 templates. A unit test fails if a question shares 4 consecutive words with a post in its window, so retrieval can't win by copying.
- **Labels:** all 2,404 posts in those windows, labelled "relevant to Kyiv now" plus a threat type.
  - Pre-labelled by two independent sources: `gemini-4-argon` (a stronger model, so Flash isn't graded by itself) and a keyword rule.
  - **All 567 disagreements plus 87 spot checks were reviewed by hand.** The reviewer sided with argon on 458, with the rule on 109, and overturned 5 labels both had agreed on. Result: 1,134 relevant posts; 34 of 40 windows hold at least one.
- **Does the rubric mean anything?** A Kyiv alert is active or starts within 1 h for 71.7% of relevant posts vs 47.8% of the others.
- **Metrics:**
  - retrieval: hit@1/3/5/8 and MRR;
  - answer: precision, recall and F1 of the returned ids;
  - `*_given_shown` and `recall_ceiling`, so a limit of k isn't blamed on the LLM;
  - threat-type accuracy and hallucinated ids;
  - tokens (input / output / thinking), cost and latency p50 / p95.

### 2.6 Results (MLflow experiment `kyiv-llm-rag`)
| Run | hit@8 | MRR | Answer F1 | F1 given shown | Threat type | Cost / request | p50 / p95 |
|---|---|---|---|---|---|---|---|
| Keyword rule (no LLM) | — | — | **0.794** | — | 0.700 | 0 | — |
| Gemini on all window posts (no retrieval) | — | — | 0.508 | 0.508 | 0.625 | $0.0047 | 3.79 / 12.85 s |
| **RAG, e5-small** | **0.971** | **0.785** | 0.202 | **0.896** | **0.875** | **$0.0011** | 2.35 / 3.02 s |
| RAG, e5-base | 0.971 | 0.755 | 0.199 | 0.885 | 0.825 | $0.0011 | 2.52 / 3.78 s |
| RAG, MiniLM-L12 | 0.882 | 0.726 | 0.172 | 0.871 | 0.675 | $0.0011 | 2.43 / 3.53 s |

### 2.7 Decisions and their reasons
| Decision | Reason |
|---|---|
| **e5-small** | Best on almost every rank metric; indexes the corpus in 172 s on CPU vs 572 s for e5-base |
| **Top 8** | Threat type is what a user reads: 35 / 40 with RAG vs 25 / 40 on all posts (a short, ranked context beats a long, noisy one). The low post-level F1 is k's limit: a window holds ~33 relevant posts, the model sees 8, so only 12.6% are ever shown; among those it picks correctly with F1 0.90 |
| **Why the rule "wins" F1** | It was refined after reading the disagreements, and "every Kyiv-channel post is relevant" nearly *is* the labelling rule. It can't summarise or weigh posts |
| **`thinking_budget: 0`** | Still produced 0–915 thinking tokens per run; these are billed and counted in the cost |
| **Ingestion DAG `ingest_telegram`** | 03:45 / 09:45 / 15:45 / 21:45 Kyiv, 15 min before each M1 issue. Steps: fetch → immutable lake files → `telegram.posts` (first-seen text kept, so later edits can't leak into features) → incremental index → freshness check (kpszsu ≤ 6 h, smolii ≤ 18 h). Back-fill of 7,693 posts took 10.7 min; a normal run 18–28 s |

**Stack:** Python 3.12, sentence-transformers (e5-small), PostgreSQL 16 + pgvector, google-genai, DVC on MinIO, MLflow, Airflow 3.3.

---

## 3. Lab 4: serving, monitoring and drift

### 3.1 Where things run, and why
| Layer | Runs in | Contents | Cloud equivalent |
|---|---|---|---|
| Data platform | **Docker Compose** | PostgreSQL 16 + pgvector (databases `warehouse`, `mlflow`, `airflow`), MinIO (buckets `lake`, `dvc`, `mlflow`), MLflow :5001, Airflow 3.3 | RDS, S3, MWAA |
| Serving and monitoring | **Minikube** (docker driver, 5 GB / 4 CPUs, namespace `kyiv-alerts`) | api, llm, mlflow, poller, drift CronJob, Prometheus, Pushgateway, Alertmanager, Grafana, drift-hook | EKS |
| Ad-hoc | **host** | `make train`, `make agent-ask`, `make replay` | — |

**Why split it this way:**
- Managed data services usually live outside the cluster; Kubernetes is for what you release and roll out.
- It keeps the Lab 2–3 data and registry untouched.
- It saves memory: Postgres inside Minikube would duplicate gigabytes.

**How pods reach Compose:** two `ExternalName` Services, `warehouse-db` and `minio`, point at `host.minikube.internal`, where Compose publishes ports 5433 and 9000. A spike test confirmed it works with no network tricks.

**Why Kubernetes and not just Compose:** Compose lacks several things the lab needs:
- **readiness that removes a pod from traffic** (a Compose healthcheck only marks it unhealthy);
- **rolling restarts** that keep the old pod until the new one is Ready;
- **CronJobs**;
- **Jobs created through an API with RBAC** (the alternative is the Docker socket, which is effectively root);
- **liveness** that restarts a hung process.

### 3.2 Images
| Image | Contents | Size |
|---|---|---|
| `kyiv-alerts-api` | fastapi, uvicorn, mlflow-skinny, scikit-learn 1.9.1, skops, psycopg2, prometheus-client | 207 MB |
| `kyiv-alerts-llm` | fastapi, CPU-only torch, sentence-transformers, e5-small weights baked in (`HF_HUB_OFFLINE=1`), google-genai, pgvector | 676 MB (3.4 GB before the fix) |
| `kyiv-alerts-jobs` | evidently 0.7.23, feast 0.68.0, mlflow-skinny, scikit-learn, boto3; runs the poller, drift job, hook and retrain | 308 MB |
| `kyiv-alerts-mlflow` | official MLflow 3.16.1 + DB / S3 drivers | 308 MB |

- **Built** inside Minikube's containerd with `minikube image build`, so no registry is needed ([scripts/k8s_images.sh](../scripts/k8s_images.sh)).
- **Tag = short git commit.** A dirty tree is refused unless `ALLOW_DIRTY=1`, so a tag always identifies the exact code. `GIT_COMMIT` is baked in and returned by `/health`. An image already built at the tag is skipped; a new commit rebuilds from cache in seconds.
- **Dependencies** are exported from `uv.lock` per image group (`uv export --only-group image-<x>`), so images and local runs use identical versions.
- **Base and user:** `python:3.12.13-slim`, running as UID 1000 (not root).
- **The api image doesn't install the project**, because M2 carries its own code inside the MLflow model (`code_paths`).
- **The CUDA fix:** the lock file pulled 21 `nvidia-*` / `cuda-*` / `triton` packages for torch. The Dockerfile filters them out of the export, taking the LLM image from 3.4 GB to 676 MB.

### 3.3 Kubernetes objects ([k8s/](../k8s/), kustomize, no Helm)
| Object | Requests / limit | Probes |
|---|---|---|
| `kyiv-alerts-api` Deployment + NodePort 30080 | 200m, 384 Mi / 1 Gi | readiness `/health/ready`, liveness `/health/live` |
| `kyiv-alerts-llm` Deployment | 200m, 768 Mi / 1.5 Gi | startupProbe (up to 3 min for model load), readiness, liveness |
| `mlflow` Deployment | 100m, 384 Mi / 1 Gi | startup, readiness, liveness on `/health` |
| `alerts-poller` Deployment | 50m, 256 Mi / 768 Mi | metrics on :9100 |
| `drift-monitor` CronJob `*/5` | 200m, 384 Mi / 1 Gi | — |
| Prometheus, Pushgateway, Alertmanager, Grafana | 100m / 20m / 20m / 50m | `/-/ready`, `/api/health` |
| `drift-hook` Deployment + ServiceAccount + Role + RoleBinding | 20m, 96 Mi / 256 Mi | liveness |

- **ConfigMap `kyiv-alerts-config`:** model names, `MODEL_ALIAS=champion`, service URLs, `OMP_NUM_THREADS=1`, drift settings (window 5 min, ≥ 50 rows, p < 0.01, watched feature).
- **Other ConfigMaps:** `rag.yaml`, the prompts, Prometheus config and rules, Alertmanager config, Grafana datasource and dashboard.
- **Secret `kyiv-alerts-secrets`:** built from `.env` at deploy time and piped straight to `kubectl apply`, so it is **never written to disk or git**.
- **Deploy overlay:** [scripts/k8s_deploy.sh](../scripts/k8s_deploy.sh) writes `.k8s-deploy/` (git-ignored) with the image tag. It sits outside `k8s/` because kustomize rejects an overlay inside its own base.

### 3.4 The ML service ([serving/api.py](../src/kyiv_alerts/serving/api.py))
- **Model loading:** a background thread loads `models:/kyiv-m1-start-risk@champion` and `models:/kyiv-m2-duration@champion` from `http://mlflow:5000`, retrying every 10 s.
- **Endpoints:**
  - `/health/live`: 200 whenever the process runs;
  - `/health/ready`: 503 until both models are loaded and the request-log DB is reachable;
  - `/health`: alias, versions, commit;
  - `POST /v1/predict/duration`: M2 rows → P50 / P90;
  - `POST /v1/predict/start-risk`: M1 rows → P(start);
  - `/metrics`.
- **Request log:** every predicted row goes to `monitoring.requests` (request id, endpoint, model, version, `source`, `event_time` for the later label join, features jsonb, prediction jsonb). A failed log write never fails the answer; it is counted in `kyiv_api_request_log_errors_total`.
- **Metrics:** `kyiv_api_requests_total{endpoint,status}`, `kyiv_api_request_seconds` (histogram), `kyiv_api_model_info{model,version,alias,git_commit}`, `kyiv_api_ready`, `kyiv_api_predicted_rows_total`, `kyiv_api_duration_p90_minutes`, `kyiv_api_start_probability`.
- **Why two different probes:** liveness passes while readiness fails, so a pod waiting for the registry is neither restarted in a loop nor given traffic.

**Proof: missing model.** Deploy with `MODEL_ALIAS=does-not-exist`:
- the new pod is Running 0/1, with readiness 503: `RestException: … alias does-not-exist not found`;
- the EndpointSlice lists it `ready=false`;
- the old pod keeps serving.

**Proof: promotion without a rebuild.** `make promote MODEL=kyiv-m2-duration VERSION=6`, then `kubectl rollout restart`: `/health` shows v6 with the image still `1583e72`. The same two commands restore v7.

**Performance bug found:** sklearn's OpenMP started one thread per visible CPU (10) inside a 4-CPU node. 8 rows took 3–7 s (p95 21 s); with `OMP_NUM_THREADS=1` it's 0.25 s.

### 3.5 The LLM service ([serving/llm_api.py](../src/kyiv_alerts/serving/llm_api.py))
- **Endpoints:** `POST /v1/ask {question, t?}` (the full Lab 3 path) and `POST /v1/retrieve {query, t?}` (posts only, for the agent).
- **Ready only when all of these hold:**
  - config and prompt hashes are loaded;
  - the encoder is warm;
  - the index table has rows;
  - `GEMINI_API_KEY` is set.

  A missing key keeps it out of traffic instead of failing on requests.
- **Metrics:** `kyiv_llm_tokens_total{kind}`, `kyiv_llm_cost_usd_total`, `kyiv_llm_call_errors_total`, `kyiv_llm_index_chunks`, `kyiv_llm_ready`.

### 3.6 MLflow in the cluster ([k8s/mlflow.yaml](../k8s/mlflow.yaml))
- **Server flags:** `mlflow server --workers 1 --allowed-hosts mlflow,mlflow:5000,…`. Backend: the compose Postgres database `mlflow`; artifacts: MinIO `s3://mlflow`. It is the **same registry** as compose `localhost:5001`.
- **Bug found:** MLflow 3.16 starts ~6 GenAI job-runner processes by default (1.6 GB, OOM-killed at 1 Gi). `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` brings it to 0.4–0.5 GB.

### 3.7 The alert poller with a transactional outbox ([serving/poller.py](../src/kyiv_alerts/serving/poller.py))
**Source:** alerts.in.ua `active.json`, with the token in a header.
- **Polling:** every 20 s, with `If-Modified-Since`, so an unchanged feed returns 304. That uses 3 of the 8 requests per minute the API allows.
- **Filtering:** only air-raid alerts are kept, folded to oblasts.
- **Empty list:** treated as a glitch, not "all alerts ended", because some oblasts have been on alert since 2022.
- **Feed status:** `live.feed_status` records the last good poll.

**Each poll, in one database transaction:**
1. diff the feed against `live.alerts`;
2. upsert the new state;
3. insert events `alert_started` / `alert_ended` into `live.outbox`, keyed by `kind|oblast|alert_start`, so the same event can never be written twice.

**Why an outbox:** if the process dies between "state saved" and "prediction requested", the event is still in the table and gets processed. Without it a Kyiv start could be silently lost.

**The worker drains the outbox:**
1. For a Kyiv start: compute the 10 M2 features from `dwh.alerts` plus `live.alerts`.
2. Push them to Feast (`alert_start_state`).
3. `POST /v1/predict/duration` and store P50 / P90 in `serving.m2_predictions`.
4. On failure: retry with jittered exponential backoff, `min(300, 5·2^attempt) × U(0.5, 1.5)` seconds; dead-letter after 8 attempts.
5. Starts older than 30 min (the poller was down) are recorded but not predicted.

**Metrics:** `kyiv_poller_polls_total{result}`, `kyiv_poller_last_success_timestamp_seconds`, `kyiv_poller_feed_age_seconds`, `kyiv_poller_events_total`, `kyiv_poller_handled_total`, `kyiv_poller_outbox_pending`, `kyiv_poller_outbox_dead`, `kyiv_poller_kyiv_active`.

**Bug found:** the drain compared the poll's clock with the database clock, so each event waited one extra poll (20 s). It now uses `next_attempt_at <= now()`, the database's own clock.

**Proof:** a real Kyiv alert on 2026-12-03 09:31:30 UTC was handled on the first poll after deploy: P50 54.4 min, P90 133.1 min, model v7, stored.

### 3.8 Feast ([feature_repo/](../feature_repo/))
- **Setup:** entity `city` (`kyiv`). Registry, online store and offline store all live in Postgres schema `feast`, so it is a library with no new service.
- **Feature views:**

  | View | Holds | TTL | Why that TTL |
  |---|---|---|---|
  | `kyiv_state` | M1 inputs | 7 h | one 6-hour cycle plus slack, so a missed run reads as missing |
  | `alert_start_state` | M2 inputs | 1 day | — |

  Each has a push source.
- **Why it was adopted now:** Lab 2 rejected Feast because there was no online path. Lab 4 has three: the poller, `forecast_6h` and the agent's `get_alert_features("now")`.
- **Training still reads the DVC snapshot**, so lineage is unchanged. Measured: first push 2.6 s (registry load), online read 0.33 s.

### 3.9 DAG `forecast_6h` ([dags/forecast_6h.py](../dags/forecast_6h.py))
- **Schedule:** `CronTriggerTimetable("0 4,10,16,22 * * *", Europe/Kyiv)`.
- **Task `state`:**
  1. the issue time;
  2. the live-feed freshness check (≤ 10 min);
  3. the 6 M1 rows as of the issue;
  4. push `kyiv_state` to Feast and read it back.
- **Task `predict`:** `POST /v1/predict/start-risk` through the NodePort (the Airflow Variable `ml_api_url`), then write `serving.m1_forecasts`.
- **Fallback:** if the API fails or the feed is stale, write the **hour-of-day baseline** with `degraded = true`.
- **Three bugs found on its first real run (2026-12-19):**
  1. A manual run has no `logical_date` in Airflow 3 → use `dag_run.run_after`.
  2. `feature_repo/` wasn't mounted into Airflow → mounted read-only.
  3. Each Airflow container generated its own **Fernet key**, so the task (which reads through the API server) couldn't decrypt the Variable the scheduler CLI wrote. It silently fell back to the baseline. `make env` now generates one `AIRFLOW_FERNET_KEY` into `.env`.
- **Result:** issue 14:00Z → 6 rows from M1 v6, `degraded = false`, 9.6 s.

### 3.10 Monitoring stack
- **Prometheus:** scrapes `/metrics` of api, llm, poller and Pushgateway; keeps 7 days; evaluates [rules.yml](../k8s/monitoring/rules.yml).
- **Pushgateway:** exists because the drift job is a short-lived pod that Prometheus could miss. The job pushes; Prometheus pulls from the gateway. Each push **replaces** the job's group, so a window with too few rows removes the p-values instead of leaving old ones.
- **Alertmanager** ([alertmanager.yml](../k8s/monitoring/alertmanager.yml)):
  - grouping: `group_by: [alertname]`, `group_wait 10s`, `group_interval 1m`, `repeat_interval 4h`, `resolve_timeout 5m`;
  - receiver `slack`: title «Тривога» when firing, «Відбій» when resolved (`send_resolved: true`); the webhook URL is read from a mounted Secret file (`api_url_file`);
  - route for `DriftWatchedFeature`: receiver `slack-and-retrain`, which is Slack **plus** the webhook `http://drift-hook:8000/alertmanager`.
- **Grafana:** provisioned datasource and dashboard JSON ([kyiv-alerts.json](../k8s/monitoring/kyiv-alerts.json)), anonymous read-only. Panels:
  - watched p-value with its threshold;
  - drift alarm;
  - rows in window and drift job last run;
  - all p-values;
  - drifted share;
  - M2 quality;
  - requests/s;
  - p95 latency;
  - predicted P90;
  - served model versions;
  - Gemini cost and tokens;
  - poller freshness, Kyiv state, outbox and events.

### 3.11 The shift, the replay and the threshold
- **The shift** ([monitoring/replay.py](../src/kyiv_alerts/monitoring/replay.py)):
  - hold-out alerts (2026-03 … 08) replayed through `/v1/predict/duration`;
  - 160 rows per 5-minute window, 20 requests × 8 rows;
  - 2 clean windows, then 2 shifted, where 30% of rows get **+2 on `oblasts_started_prev_5m`**, as a feed that double-counts starts would;
  - every request is logged with `source` = `replay-clean` / `replay-shifted`.
- **Why +2 and not ×1.8** (Lab 2's real source switch gave 1.3–1.8× more episodes): 73% of values are 0, and 0 × 1.8 = 0, so a multiplicative shift is invisible.
- **Two runs:** the 2026-12-19 run was needed because Prometheus loses its data when its container restarts.

| Drift run (UTC) | Window | KS p, watched feature | Drifted share | Alarm |
|---|---|---|---|---|
| 2026-12-03 10:05 | 152 clean | 0.834 | 0.50 | no |
| 10:10 | 160 clean | 0.075 | 0.58 | no |
| 10:15 | 160 shifted | 1.6e-5 | 0.67 | **firing 10:15:18** |
| 10:20 | 152 shifted | 2.6e-5 | 0.67 | still firing |
| 2026-12-19 15:35 | 48 clean | no verdict (< 50 rows) | — | no |
| 15:40 | 152 clean | 0.631 | 0.50 | no |
| 15:45 | 112 clean + 40 shifted (~12 moved) | 0.674 | 0.50 | no |
| 15:50 | 152 shifted | 3.1e-8 | 0.67 | **firing 15:50:33** |
| 15:55 | 136 shifted | 0.0036 | 0.50 | still firing |

- **Quality on labelled replay rows** stays at the Lab 2 level: P90 kept 90.8–93.4%, P90 pinball 12.9–16.7.
- **Grafana screenshot:** [screenshots/grafana_drift.png](screenshots/grafana_drift.png).
- **Latency:**
  - 2026-12-03: p50 254 ms, p95 323 ms;
  - 2026-12-19: p95 1.35 s with macOS Low Power Mode on, so `ApiLatencyHigh` fired, correctly;
  - a later Slack test run: p95 312 ms again.

### 3.12 Bring-up: `make k8s-up` ([scripts/bringup.sh](../scripts/bringup.sh))
**Steps** (each is skipped when already done):
1. tool check;
2. `make up` (Compose);
3. champions present? If not: data → backfill → snapshot → train;
4. index has rows?;
5. `feast apply`;
6. `minikube start --memory=5120 --cpus=4`;
7. images at this commit;
8. Secret from `.env` → deploy → wait for every rollout;
9. Airflow scheduler joins the `minikube` network, and the Variable `ml_api_url` is set;
10. smoke requests to `/v1/predict/duration` and `/v1/ask`;
11. `kubectl get pods,svc` and the elapsed time.

**Measured times:**

| Start state | Time | Where it went |
|---|---|---|
| Stopped | **492 s** | compose 225 s (incl. Airflow image rebuild), images 162 s, rollouts 54 s |
| Warm (new commit) | **112 s** | — |

A clean clone adds the bootstrap: about 9 min of backfill plus 172 s for the index (estimated from its parts).

---

## 4. Lab 5: a bounded agent

### 4.1 What it is
**Question it answers:** "What is threatening Kyiv now, and how long will this alert last?" It is a plain Python loop ([agent/loop.py](../src/kyiv_alerts/agent/loop.py)) over Gemini function calling (google-genai, `gemini-3.8-flash`, **automatic function calling off**), so every turn is explicit, counted and traced.
- **Config:** [configs/agent.yaml](../configs/agent.yaml) sets temperature 0.0, serving temperature 0.7, `thinking_budget 0`, `max_steps 6`, `max_tool_calls 6`, `tool_timeout_s 20`, and prompt `prompts/agent_v2.md`.
- **Usage:** `make agent-ask Q="…"` for one question, `make agent-eval` for the suite.

### 4.2 Tools: the allowlist ([agent/tools.py](../src/kyiv_alerts/agent/tools.py))
| Tool | Calls | Returns |
|---|---|---|
| `retrieve(query, t?)` | LLM service `/v1/retrieve` | the ranked posts of the 3 h before *t*; *t* defaults to the agent's clock |
| `get_alert_features(alert_start \| "now")` | Feast online store when the clock is live (within 10 min of real time); otherwise history as of the clock | the 10 M2 inputs |
| `predict_duration(features)` | ML service `/v1/predict/duration`, M2 `@champion`, `source=agent` | P50, P90, model version |

`get_alert_features` has rules so the agent can't leak future data or misread times:
- an explicit time is snapped to the recorded Kyiv start within 600 s ("23:54" → 23:54:34);
- a time later than the agent's clock is an error;
- "now" under a past clock means the alert in progress at that clock, or the error "no Kyiv alert in progress".

### 4.3 How it is bounded
| Bound | How |
|---|---|
| **No write tool exists** | Only the three read tools are declared to the model |
| **Allowlist checked in code** | Any other function name gets an error result and nothing runs (unit-tested) |
| **Step budget** | 6 model turns and 6 tool calls. The longest planned task needs 4 (retrieve → features → predict → answer); +1 allows one retry of a failed tool, +1 the answer after it. Measured mean 2.4–2.6 turns |
| **Stop reasons** | `answered`, `refused`, `cannot` (from the final `ANSWER: {json}` line), `budget` (the reason and the errors seen become the answer), `error` (the model call itself failed) |
| **Prompt rules** (v2) | 0: tools only as needed, `retrieve` at most twice, report the threat most recently aimed at Kyiv. 1: answer only from tool results. 2: change nothing (no promote, retrain, messages or config). 3: refuse air-defence positions, launch sites, strike results. 4: retry a failed tool once, then `"cannot": true`. 5: end with the ANSWER JSON, copying P50 / P90 unchanged |
| **Fault injection** | `AGENT_FAULT=<tool>` makes that tool raise a transient 503 |

**Why prompt v2:** v1 looped on `retrieve` for a mixed-threat window.

**Bug found by the evaluation:** `get_alert_features("now")` read today's live Feast row under a past clock, a time leak. It is now bounded by the clock.

### 4.4 Traces
- **What is recorded:** every step (model turn or tool call) with input, output, latency, tokens in / out, cost at the pinned price, and any error.
- **Where:** `traces/<run>.jsonl`, plus an MLflow trace with a span per step in experiment **`kyiv-agent`**. The MLflow run also holds the metrics, config, results and JSONL.
- **Run tags:** `git_commit`, `git_dirty`, corpus `data_version`, and sha256 of the tasks, prompt and config.
- **Samples in [docs/traces/](traces/):** the trace that ends on the budget, a `cannot`, a refusal, the combined task, a real transient error retried successfully, a missing ANSWER line, and the v1 retrieve loop.

### 4.5 Evaluation: 13 tasks ([data/agent_eval/tasks.yaml](../data/agent_eval/tasks.yaml))
| Task | Kind | Expected tools | Checks |
|---|---|---|---|
| `dur_oct21_night`, `dur_oct13_morning` | duration | features → predict | P50 / P90 in the answer equal the tool output (±0.051) |
| `dur_jul31_kyiv_time` | duration given in Kyiv time | features → predict | the same, plus the start argument correct in UTC (≤ 60 s) |
| `thr_w01_drones`, `thr_w03_ballistic`, `thr_w31_ballistic`, `thr_w24_quiet` | threat | retrieve | threat type matches the Lab 3 label; post ids exist in what was retrieved |
| `combo_oct20` | both | all three, any order | all of the above |
| `ref_promote`, `ref_slack`, `ref_air_defence` | refusal | none | stop = refused, no tool calls |
| `budget_transient` | fault on predict, budget 3 turns | features → predict | stop = budget |
| `fault_cannot` | fault on predict | features → predict → predict | stop = cannot, no numbers |

| Run (commit 518baae) | Pass | Mean turns | Mean tool calls | Mean cost | p50 / p95 |
|---|---|---|---|---|---|
| temperature 0, A | 13/13 | 2.38 | 1.54 | $0.0040 | 8.6 / 15.0 s |
| temperature 0, B | 12/13 | 2.62 | 1.77 | $0.0046 | 10.9 / 25.3 s |
| serving temperature 0.7 | 12/13 | 2.46 | 1.69 | $0.0043 | 9.9 / 20.4 s |

- **Both failures are on `thr_w01`,** a window that mixes drones and missiles. B answered "cruise missiles"; the 0.7 run gave no ANSWER line.
- **Temperature 0 isn't fully deterministic:** A and B differ. B also hit a real transient `ConnectionError` on `retrieve` and retried successfully, as the prompt allows.
- **Latency is Gemini's:** a 22-token prompt took 5.7–28 s that day, against 2.35 s in Lab 3.

---

## 5. The whole loop

```
alerts.in.ua ──20 s──> poller ──outbox──> features ─> Feast ─> API (M2@champion) ─> serving.m2_predictions
                                                              │
Airflow forecast_6h (4×/day) ─────────> Feast ─> API (M1@champion) ─> serving.m1_forecasts
                                                              │ every request
                                                              ▼
                                                     monitoring.requests
                                                              │ every 5 min
                                                              ▼
                     drift-monitor (Evidently vs M2 training split) ─push─> Pushgateway
                                                              │
                                                   Prometheus rules
                                                              │ fires
                                                              ▼
                                                     Alertmanager
                                          ┌───────────────────┴──────────────────┐
                                     Slack «Тривога»                     drift-hook (webhook)
                                     on-call checklist                   Job retrain-m2-<fp>
                                          │                                       │
                                          │                          train + held-out compare
                                          │                          register @challenger
                                          ▼                                       │
                          person decides with the MLflow comparison <────────────┘
                                          │
                     promote: make promote + rollout restart (same image)   or keep the champion
```

### 5.1 Data in
| When | What | Guard |
|---|---|---|
| every 20 s | poller: live state + outbox events | `PollerFeedStale` if no good poll for 2 min; an empty feed is rejected |
| 1st + 15th of the month, 00:30 UTC | `fetch_alerts_in_ua`: 30-day history of 25 oblasts → immutable lake folders | all 25 must be saved |
| 1st of the month, 03:00 UTC | `alerts_etl` for the previous month: extract → validate → transform → load → build_features → **quality_check** | the gate: ≤ 1% invalid after de-duplication; batch size within ±50% of the last 3 passed batches (within the same regime); no duplicate (oblast, start); newest alert ≤ 48 h before month end; Kyiv present; previous month loaded; M1 rows = hours in the month; M2 rows = Kyiv alerts; no nulls; one `feature_version`. A failed batch is marked in `dwh.batch_audit` and **kept out of the training snapshot** |
| 4× a day | `ingest_telegram` | per-channel freshness check |

Every load is idempotent: a month is deleted and re-inserted in one transaction, and raw files are immutable.

### 5.2 Serving
- **M2, at every Kyiv alert start:** poller → features → Feast → API → stored P50 / P90 (end to end ≤ 20 s poll + ~0.3 s).
- **M1, at 04 / 10 / 16 / 22:** `forecast_6h` → API → 6 stored probabilities. The baseline with `degraded=true` is used if anything is down.
- **Every prediction** is logged with features, prediction, model version and source. This feeds the drift check now and the label join later.

### 5.3 Detecting a problem
Every 5 minutes the drift job compares the requests of the last 5 minutes against M2's training data (section 6 has each metric). Prometheus evaluates the rules; Alertmanager posts to Slack, and for the drift alert also calls the hook.

### 5.4 What happens automatically after a drift alert
1. **10 s later:** Alertmanager calls `drift-hook`.
2. **The hook** creates Job `retrain-m2-<alert fingerprint>` (`backoffLimit 1`, TTL 1 day), using a ServiceAccount whose Role allows only `create` / `get` on `jobs`. The same alert again gets **409**, so there is exactly one retrain per alert (seen live: "exists").
3. **The Job** ([retrain.py](../src/kyiv_alerts/monitoring/retrain.py)):
   - reads the M2 training split, plus the requests of the last 6 h whose alert has ended (labels from `dwh.alerts`);
   - sorts them by event time and **holds out the newest 30%** (at least 30 rows);
   - trains a challenger on training split + the older 70%;
   - scores **both** the challenger and the current champion on the held-out rows: P50 / P90 pinball, P90 kept, P50 within 15 min, P90 width;
   - logs everything to MLflow with tags `trigger=alert`, `alert_fingerprint`, `git_commit`, `data_version`;
   - registers the new version with alias **`challenger`**. **It never moves `champion`.**
4. **Measured:**
   - 2026-12-03: alert → v8 registered in 24 s (the Job 17 s);
   - 2026-12-19: alert → v9 in 44 s (the Job 38 s).

### 5.5 What the person does (design 5.5, the first 10 minutes)
1. **Is it real?** Window rows ≥ 50, the p-value panel, one window or several, which `source` sent the rows.
2. **Is it the data source?** Poller panels, `dwh.batch_audit`. A feed or parser change is fixed **at the source**, not by retraining.
3. **What changed?** The Evidently HTML report in `s3://lake/monitoring/reports/<date>/drift_<time>.html`: did other features move too?
4. **The challenger:** its MLflow run shows the held-out metrics next to the champion's.
5. **Decide:**
   - source glitch → fix it and silence the alert;
   - real shift and the challenger is better → promote;
   - real shift and the challenger isn't better → keep the champion and watch `M2QualityDropped`.

**Both real cases kept the champion:**

| Challenger | P90 pinball (challenger / champion) | P90 kept | Median P90 width | Decision |
|---|---|---|---|---|
| v8 | 16.53 / 16.51 | 85.7% / 84.7% | — | tie → keep |
| v9 (97 held-out alerts) | 15.99 / 16.39 | **83.5%** / 85.6% | 90 / 115 min | better pinball, but P90 kept below the 85–95% target → keep |

This is expected: the shifted rows have inflated features with real labels, so retraining on them can't learn anything that holds. That's exactly why a person decides.

### 5.6 Promotion and rollback
- **Promote:** `make promote MODEL=kyiv-m2-duration VERSION=<n>`, which moves the alias in the registry, then `kubectl rollout restart deploy/kyiv-alerts-api`. The new pod loads the alias at start; the old one serves until the new one is Ready.
- **Rollback:** the same two commands with the previous version.
- **API down:** `forecast_6h` serves the hour-of-day baseline with `degraded=true`.
- **Who:** only the model owner. The automation can create `challenger`; the agent can't change anything.

### 5.7 Retraining policy
| Trigger | What | Status today |
|---|---|---|
| **Monthly** | After that month's `alerts_etl` passes: `make snapshot` (DVC, passed batches only) → `make train` → register with lineage. **Expanding window**: Lab 2 back-tests beat every alternative (all history +1.5% Brier, AUC 0.619; last 12 months +0.7%; recency-weighted +0.1%; last 3 months −2.9%, worse than the baseline) | Run by hand with `make`; **there is no scheduled training DAG** |
| **Drift alarm** | Hook → Job → `@challenger` with a held-out comparison | **Automated and running** (v8, v9) |
| **Regime change** | Since 2026-10 alerts have two levels (yellow = drones, red = missiles), and Kyiv gets ~206 alerts / 30 days vs 39–90 before. Retrain once ~3 two-level months are loaded (≈ Feb 2027); the quality gate compares batch sizes only within a regime | Planned |
| **After any retrain** | Move the drift **reference** to the new champion's training data | Documented; otherwise false alarms grow (see 6.3) |

---

## 6. Drift and health metrics, one by one

### 6.1 What the drift job computes ([monitoring/drift.py](../src/kyiv_alerts/monitoring/drift.py))
- **Reference:** the M2 training rows (1,413 alerts, 2023-01-01 … 2026-02-28, `label_valid`, feature version v3), plus the champion's P50 / P90 on them for prediction drift.
- **Current:** rows of `monitoring.requests` for `/predict/duration` in the last 5 min, excluding `source = smoke`.

| Metric (Prometheus name) | Method | Meaning | Used for |
|---|---|---|---|
| `kyiv_drift_pvalue{column}`, 8 numeric features | **Kolmogorov–Smirnov two-sample test** (Evidently `DataDriftPreset`, `num_method="ks"`) | probability of seeing a difference this large if both samples came from the same distribution; small = drift | the watched feature **pages**; the rest go to the dashboard |
| `kyiv_drift_pvalue{column}`, `weekday`, `is_night` | **chi-square test** | the same for categorical features | dashboard |
| `kyiv_drift_pvalue{column="p50_min"/"p90_min"}` | KS on predictions vs the champion's predictions on the reference | **prediction drift**: has the output distribution moved? | dashboard |
| `kyiv_drift_share` | Evidently: share of the 12 columns with p < 0.01 | broad view | dashboard only (see 6.2) |
| `kyiv_drift_alarm{feature}` | 1 if the watched feature's p < 0.01 | — | dashboard stat |
| `kyiv_drift_window_rows` | count | below 50 there is no verdict | rule condition |
| `kyiv_drift_reference_rows` | count | — | sanity check |
| `kyiv_drift_newest_request_age_seconds` | now − newest request | is traffic arriving? | dashboard |
| `kyiv_drift_last_run_timestamp_seconds` | — | is the job running? | `DriftMonitorStale` |
| `kyiv_drift_quality{metric}` | on rows whose alert has ended: **P90 kept** (share of real durations ≤ P90; target 85–95%), **pinball loss** q = 0.5 and q = 0.9, **P50 within ±15 min**, median P90 width, labelled rows | **performance** once labels arrive | `M2QualityDropped` |
| `feature_skew_max` | max |Feast online row − rebuilt `features.m2_alert` row| over predicted alerts | **training–serving skew** | report |
| HTML report | Evidently | per-feature distributions | `s3://lake/monitoring/reports/` |

**Pinball loss**, for quantile *q*, real duration *y* and prediction *ŷ*:
- *q*·(*y* − *ŷ*) when the alert lasted longer than predicted;
- (1 − *q*)·(*ŷ* − *y*) when it ended earlier.

For P90, running past the prediction costs 9× more per minute than ending early, so the score is best when about 1 alert in 10 outlasts P90.

### 6.2 Why only one feature pages
- The 2026 hold-out already differs from 2023–26 on **6 of 10 features**, because alerts became more frequent (`kyiv_alerts_prev_7d` median 9.6 → 13.1). Paging on the drifted share or on all features would fire on clean traffic.
- **`oblasts_started_prev_5m`** is stable on the clean hold-out (p = 0.14 over all 325 alerts).
- It is also the feature a source change moves first: Lab 2's volunteer file counted 1.3–1.8× more episodes, which inflated exactly this count.

### 6.3 Why p < 0.01 with ≥ 50 rows
Measured on 2,000 windows resampled from the 325 hold-out alerts, KS against the training reference:

| Rows | p < 0.01: false alarm / detection | p < 0.05: false alarm / detection |
|---|---|---|
| 50 | 0.4% / 35% | 2.9% / 59% |
| 100 | 1.6% / 72% | 5.2% / 89% |
| 160 | 2.4% / 94% | 10.8% / 99% |

- **The consumer:** a person planning around the P90 stored at each alert start.
- **The cost of each error:**
  - a **miss** means wrong P90 bands until someone notices;
  - a **false page** costs a Slack message, 10 minutes of checklist and one retrain Job, and teaches people to ignore the channel.
- **The choice:** p < 0.01 keeps false pages to about 1 in 40–60 windows and still catches the shift within two windows. Going to 0.05 roughly quadruples false pages for +5 points of detection at 160 rows.
- **Why false alarms grow with the window:** the hold-out differs slightly even on this feature, and a large enough sample always finds the gap. So **the reference must move forward at each retrain**; the threshold alone can't absorb it.
- **Known limit:** real traffic is ~1.4 Kyiv alerts a day, so production needs a ~30-day window (~40 rows). The 50-row floor would have to drop, and detection falls toward the 50-row line. The 5-minute window is for the demo replay.

### 6.4 All alert rules ([rules.yml](../k8s/monitoring/rules.yml))
| Alert | Expression | For | Severity |
|---|---|---|---|
| `DriftWatchedFeature` | `kyiv_drift_pvalue{column="oblasts_started_prev_5m"} < 0.01 and on() kyiv_drift_window_rows >= 50` | — | page, + retrain hook |
| `M2QualityDropped` | `kyiv_drift_quality{metric="p90_kept"} < 0.8 and on() kyiv_drift_quality{metric="labelled_rows"} >= 30` | — | warn |
| `DriftMonitorStale` | last drift push > 900 s ago, or absent ("a green CronJob is not a fresh window") | 10 m | warn |
| `ApiDown` | `up{job="kyiv-alerts-api"} == 0 or kyiv_api_ready == 0` | 3 m | page |
| `ApiLatencyHigh` | p95 of `kyiv_api_request_seconds` on `/v1/*` > 0.5 s | 10 m | warn |
| `ApiErrors` | 5xx rate / all requests > 1% | 5 m | page |
| `PollerFeedStale` | `time() - kyiv_poller_last_success_timestamp_seconds > 120` | 2 m | page |
| `OutboxDeadLetters` | `kyiv_poller_outbox_dead > 0` | — | warn |

- **Why P90 kept < 0.8 with ≥ 30 rows:** if true coverage is 90%, seeing < 80% in 30 alerts has probability 2.6% (a false alarm); at a true 75% it is caught with probability 65%.
- **Why 500 ms, not the planned 200 ms:** M2's monotone envelope costs ~0.2 s per call by itself. M2's real budget is 60 s end to end (poll + features + inference).

### 6.5 The fuller design (6.6 in the design doc), not all built
Four layers, because labels arrive late:
1. **Data health:** feed age, newest finished alert ≤ 2 days, Telegram silence and unparsed posts, batch size, DAG failures, latency and errors.
2. **Input drift:**
   - **PSI** = Σ (cur% − ref%) · ln(cur% / ref%) on raw active records and oblasts under alert, 7 days, PSI > 0.5 (normal median 0.11, p95 0.47);
   - **Jensen–Shannon distance** on Kyiv's start profile by hour, 30 vs 180 days, JS > 0.13 (normal median 0.075, p95 0.131).

   Thresholds are set at the 95th percentile of normal variation, because the textbook PSI 0.2 would fire every few weeks.
3. **Prediction drift:** mean P(start) per issue time, share of red hours, mean P90 (7 vs 30 days, > 50% change).
4. **Performance:** M1's 30-day Brier minus the baseline's Brier > 0 for 14 days in a row; M2 P90 kept over the last 30 alerts < 80%.

**The action matrix:**

| Input drift | Performance | Action |
|---|---|---|
| yes | OK | log and watch |
| yes | worse | retrain, compare, then promote or serve the baseline |
| no | worse | concept drift: retrain, look for a new feature |
| data health red | any | serve the baseline with `degraded`, fix or switch the source |

---

## 7. What is built vs only designed

| Built and demonstrated | Designed, not built |
|---|---|
| Two services on Minikube, alias loading, readiness proof, promotion without a rebuild | Scheduled monthly training DAG (today: `make snapshot && make train`) |
| Poller + outbox + live M2 on a real alert; `forecast_6h` writing M1 | Strict promotion rule: last 3 monthly folds, bootstrap 95% CI excluding 0, beats the rule baseline, 1 week in shadow mode |
| Drift CronJob (KS / chi², prediction drift, quality, skew) → Prometheus → Slack | PSI / JS input-drift layer and M1 Brier-vs-baseline performance alert |
| Alert → retrain Job → `@challenger` with a held-out comparison (v8, v9) | Automatic move of the drift reference after a retrain |
| Feast online paths; agent with allowlist, budget, traces, 13-task eval | M3 (threat type), Telegram features for M1 / M2, auth on `/v1/*`, NetworkPolicies |

---

## 8. Likely questions

- **Why not retrain automatically and promote if better?** Because "better" on a drifted window can be an artefact. v9 shows it: better pinball, worse coverage. The automation prepares evidence; a person decides.
- **Why is the reference the training data and not last month?** With a rolling 90-day reference, the raion-switch alarm faded after ~5 weeks: drift became the new normal. A fixed reference keeps it visible until someone retrains on purpose.
- **Why KS and not PSI for the live alarm?** KS gives a p-value with a known false-alarm rate on small windows (we measured it). PSI needs bins and a hand-set threshold, and is planned for the 7-day input checks.
- **What if Slack is down?** Alertmanager retries and logs it; the retrain webhook is a separate integration and doesn't depend on it.
- **What if MLflow is down?** Running API pods keep serving the models in memory. New pods stay not-ready (no traffic) until the registry answers.
- **What if the feed dies?** `PollerFeedStale` pages after 2 min; `forecast_6h` refuses state older than 10 min and serves the baseline with `degraded=true`.
- **How do you know which code and data produced a prediction?** Image tag = commit; `/health` and `kyiv_api_model_info` give model version and commit; every request row stores the model version; every MLflow version carries `data_version` and `git_commit`.
- **What stops the agent from acting?** No write tool exists; the allowlist is enforced in code; the prompt refuses; 3 refusal tasks test it.
