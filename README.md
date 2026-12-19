# Kyiv air-alert forecasting

Course project for KSE "Introduction to MLOps and ML System Design" (2026). The full design is in [docs/design.md](docs/design.md).

**Status:** Lab 5. A bounded agent answers questions with three tools over the two services, with a step budget, an allowlist checked in code, traces, and a 13-task evaluation ([§9](#9-lab-5-a-bounded-agent-over-the-serving-stack)). Lab 4: the models and the RAG job serve on Minikube as two services (ML and LLM), with MLflow in the cluster. Around them: an alerts.in.ua poller with a transactional outbox (the live M2 consumer), a `forecast_6h` DAG, Feast for the online features, an Evidently drift CronJob, and Prometheus / Grafana / Alertmanager → Slack. A replayed shift fires the drift alert, and the alert retrains a challenger; `make k8s-up` brings everything up in one command ([§8](#8-lab-4-serving-on-minikube-monitoring-and-drift)). Lab 3: retrieval + Gemini over two Telegram channels with a hand-reviewed evaluation set ([§7](#7-lab-3-llm-over-air-force-and-kyiv-monitor-posts)). Lab 2: DVC-versioned data, monthly Airflow ETL with a quality gate, M1 / M2 vs baselines, MLflow registry with lineage, one-command reproduction. Built and tested on Apple Silicon.

**Not built yet:** M3 (threat type) and Telegram features for M1 / M2; authentication on `/v1/*` and NetworkPolicies (design §6.4).

## Problem

Kyiv alerts are known only when the siren starts, with no estimate of when the next one comes or how long it lasts.
Four times a day (04:00, 10:00, 16:00 and 22:00) the system forecasts, for each of the next 6 hours, the probability that a Kyiv alert starts and the likely threat type.
When a Kyiv alert starts, it predicts how long the alert will last.
It learns from the public alert history of all Ukraine since 2022 and from the Ukrainian Air Force Telegram channel, retrains monthly and checks daily that the data has not changed.
Predictions are served by a REST API for planning only; the official alert always takes precedence.

## What the system predicts

| Model | Question | When it runs | Output | When we learn the truth |
|---|---|---|---|---|
| **M1** start risk | In which of the next 6 hours is a Kyiv alert likely to **start**? | 04:00, 10:00, 16:00, 22:00, each for the next 6 hours | one probability per hour | at the end of each hour |
| **M2** duration | This alert just started: when will it end? | the moment a Kyiv alert starts | **P50** "typically ends by" and **P90** "almost surely ends by" | when the alert ends |
| **M3** threat type | If an alert starts in that hour, what is it likely to be? | together with M1 | per hour: probability of drones vs missiles / ballistic | when the alert starts: its level (yellow = drones, red = missiles / ballistic), recorded since 2026-10; Air Force posts add detail in Lab 3 |

Lab 2 builds M1 and M2 from alert data. M3 and the Telegram features need the Air Force posts, which arrive in Lab 3 together with the retrieval corpus.

**Why "starts in the hour".** 62% of Kyiv alerts cross an hour boundary. With "starts in the hour" every alert belongs to exactly one hour, so short alerts are never lost and long ones are never counted twice.

## How predictions are scored

Targets come from the Lab 1 analysis ([design.md §3](docs/design.md#3-success-metrics)); Lab 2 hold-out results are in [§5](#5-baseline-vs-model-time-split).

- **M1:** Brier score (main; how close the hourly probabilities are to what happened), AUC (do start hours get higher probabilities; 0.5 = random), F1 with ±1 h tolerance (flagging "high-risk" hours: an alert at 23:58 counts as caught by a 00:00 flag).
- **M2:** pinball loss for P50 and P90 (main: P90), share of alerts with P50 within ±15 min, **P90 kept** (share of alerts that ended before P90; target 85–95%), P90 width (median P90, shorter is more useful).
- **M3** (Lab 3): macro-F1 and log-loss against "always the most common type".

### Formulas

Brier score, over $N$ hours, where $p_i$ is the predicted probability that an alert starts in hour $i$ and $y_i$ is 1 if one did, 0 if not:

```math
\text{Brier} = \frac{1}{N}\sum_{i=1}^{N} (p_i - y_i)^2
```

Example: we said $p = 0.12$ and an alert started, so that hour scores $(0.12 - 1)^2 = 0.77$; a quiet hour with $p = 0.05$ scores $0.05^2 = 0.0025$.

Pinball loss for quantile $q$ ($q = 0.5$ for P50, $0.9$ for P90), real duration $y$ and prediction $\hat{y}$, averaged over alerts:

```math
L_q(y, \hat{y}) =
\begin{cases}
q\,(y - \hat{y}) & y \ge \hat{y} \quad \text{(alert lasted longer than predicted)} \\
(1 - q)\,(\hat{y} - y) & y < \hat{y} \quad \text{(alert ended earlier)}
\end{cases}
```

For P50 this is half the absolute error in minutes. For P90 = 240 min: an alert that ends after 90 min costs $0.1 \cdot 150 = 15$; one that lasts 300 min costs $0.9 \cdot 60 = 54$. Running past P90 costs 9× more per minute, so the score is best when about 1 alert in 10 outlasts P90.

## The whole system

![Kyiv air-alert forecasting: sources, jobs, storage, models, services, monitoring](docs/diagrams/kyiv_alerts_system.svg)

Every box names its code and where it runs (`[compose]` data platform, `[k8s]` Minikube, host). Editable source: [docs/diagrams/kyiv_alerts_system.excalidraw](docs/diagrams/kyiv_alerts_system.excalidraw) (open at excalidraw.com).

## Lab 2 at a glance

```mermaid
flowchart LR
    gh["Vadimkin dataset<br/>(pinned commits)"] -- "make data / data-seed" --> dvc[("DVC remote<br/>MinIO bucket dvc")]
    aiu["alerts.in.ua month_ago"] -- "DAG fetch_alerts_in_ua<br/>1st + 15th" --> lake[("MinIO lake<br/>raw/alerts_in_ua/")]
    dvc --> dag["Airflow DAG alerts_etl (1st, 03:00 UTC)<br/>extract → validate → transform →<br/>load → build_features → quality_check"]
    lake --> dag
    dag -- "one month per run,<br/>delete + insert" --> pg[("PostgreSQL warehouse<br/>dwh.alerts · features.*")]
    pg -- "make snapshot" --> snap[("data/features.dvc")]
    snap -- "make train" --> mlf["MLflow server<br/>runs + registry (champion)"]
    mlf -- "make reproduce" --> mlf
```

Design details: [design.md §5.2–5.4, §6.1](docs/design.md#52-data).

## Quick start (clean clone)

Requirements: [uv](https://docs.astral.sh/uv/), Docker Desktop with **≥ 6 GB memory** (Settings → Resources), free ports 8080, 5001, 5433, 9000, 9001.

```bash
make setup     # Python 3.12 env from uv.lock (includes DVC 3.67.1 with dvc-s3 3.3.0)
make up        # copies .env.example to .env, builds and starts the stack, waits until healthy
make data      # dvc pull of the raw data + checksums  (on a new machine: make data-seed first)
make backfill  # alerts_etl for every month 2022-03 … 2026-08, oldest first (~7 min)
               # 2026-10+: unpause fetch_alerts_in_ua (needs ALERTS_IN_UA_TOKEN in .env), then make run MONTH=2026-10
make snapshot  # export passed batches to data/features, dvc add + push
git add data/features.dvc && git commit -m "feature snapshot"
make train     # M1 + M2: baselines vs models, logged and registered in MLflow
make reproduce MODEL=kyiv-m1-start-risk ALIAS=champion
```

| UI | URL | Login |
|---|---|---|
| Airflow | http://localhost:8080 | none (local admin mode) |
| MLflow | http://localhost:5001 | none |
| MinIO console | http://localhost:9001 | `minioadmin` / `minioadmin123` (from `.env`) |

Every target in the [Makefile](Makefile) has a one-line comment. `make down` stops the stack and keeps its data; `make nuke` deletes all volumes.

### Notes for Apple Silicon

- Every image in [docker-compose.yml](docker-compose.yml) has an arm64 build; nothing runs under emulation.
- MLflow is on port **5001** because macOS AirPlay Receiver holds 5000. PostgreSQL is on **5433** so a Homebrew Postgres on 5432 does not clash.
- Models are scikit-learn `HistGradientBoosting*`; LightGBM / XGBoost are avoided because they need `libomp` from Homebrew.
- **Exit code 132** (illegal instruction in `cryptography`, older Docker Desktop): update Docker Desktop first. If that is not possible, uncomment the `cryptography==46.0.5` line in [docker/airflow/Dockerfile](docker/airflow/Dockerfile) and [docker/mlflow/Dockerfile](docker/mlflow/Dockerfile), then `make up`. This build did not need it (Docker Desktop with engine 29.2.1).
- `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` is set in `.env.example`, so `mlflow.*.load_model` on the host downloads through the tracking server instead of the unreachable `minio:9000`.
- All ports are bound to 127.0.0.1.

## 1. Data versioning

| | |
|---|---|
| Tool | DVC 3.67.1 + dvc-s3 3.3.0 |
| Remote | S3-compatible MinIO (`pgsty/silo`) in Docker Compose, bucket `dvc`: `s3://dvc`, endpoint `http://localhost:9000` ([.dvc/config](.dvc/config), committed). Credentials come from `.env` via the Makefile, never from git |
| Tracked | `data/raw/` → [data/raw.dvc](data/raw.dvc) (hash `352f88a87031f9e22af2cce021c2a4a7.dir`); training snapshot `data/features/` → `data/features.dvc`; the first alerts.in.ua fetch `data/api/` → `data/api.dvc` (backup; later fetches are immutable folders in the MinIO lake, written by the DAG `fetch_alerts_in_ua`) |
| Size | 40 MB in total, below the 200 MB limit, so **no sampling**: the files are the complete upstream files |

**Retrieve the data on a clean clone:**

```bash
make up      # MinIO must be running
make data    # = uv run dvc pull data/raw.dvc  &&  checksums
```

What arrives (md5, bytes):

```
e705cfc6d7054b8b09999be31c7c423c    31025633  data/raw/official_data_en.csv
938e6c53bd8f953198e1eafba1654822     9103166  data/raw/volunteer_data_en.csv
```

**New machine, empty MinIO:** `make data-seed` downloads both files from GitHub at their pinned commits (`58ee75b` official, `346bcff` volunteer), re-runs `dvc add` and fails unless the result is byte-identical to the committed `data/raw.dvc`, then `dvc push`es. After that `make data` works as above.

## 2. ETL pipeline: `alerts_etl`

[dags/alerts_etl.py](dags/alerts_etl.py) (thin) calls [src/kyiv_alerts/etl/pipeline.py](src/kyiv_alerts/etl/pipeline.py):

| Task | Does | Writes |
|---|---|---|
| `extract` | picks the source that covers the whole month (official file → alerts.in.ua API if a token is set) and stores the month's raw rows once; a rerun reuses that immutable copy | MinIO `lake/raw/alerts/YYYY-MM/<source>.csv` |
| `validate` | columns, timestamp parsing, known oblasts, every row inside the month, unfinished ≤ 1% | — (fails on a broken schema) |
| `transform` | exact duplicates, unfinished, end ≤ start; raion / hromada records merged into oblast episodes; counts per rule | MinIO `lake/clean/alerts/YYYY-MM.parquet` |
| `load` | **delete-then-insert of the month in one transaction**, plus the audit row | `dwh.alerts`, `dwh.batch_audit` |
| `build_features` | M1 and M2 feature rows for the month, as of issue time / alert start, using a 60-day lookback | `features.m1_hourly`, `features.m2_alert` |
| `quality_check` | the gate (§3 below) | `dwh.batch_audit.gate_passed` |

**The batch is the data interval, never the clock.** I chose the explicit timetable: `schedule=CronDataIntervalTimetable("0 3 1 * *", timezone="UTC")`, so each run has a real interval `[1st 03:00, next 1st 03:00)` and the batch is the month of `data_interval_start`. It runs at 03:00 rather than midnight so the alerts.in.ua fetch of the 1st (00:30, below) has already saved the month that just ended. A manual run can name the month with the `batch_month` param instead (`make run MONTH=2025-06` passes `{"batch_month": "2025-06"}`). No task reads `datetime.now()`.

```bash
make run MONTH=2025-06            # one month, waits for the result
make row-counts MONTH=2025-06     # rows for that month in each table + min/max start
make backfill FROM=2022-03 TO=2026-08
```

Triggering by logical date also works, with one Airflow subtlety: a *manual* run gets the interval that **ends** at its logical date, so `airflow dags trigger alerts_etl --logical-date 2025-07-01T03:00:00+00:00` processes June 2025 (scheduled and backfill runs are named by the interval end, e.g. `backfill__2025-07-01T03:00…` = logical date 2025-06-01T03:00 = June). The `batch_month` param avoids the ambiguity; in the UI use *Trigger* → *batch_month*.

**Only that interval:** after `make run MONTH=2025-06`, every row of the month has `started_at` between `2025-06-01` and `2025-06-30`:

```
$ make row-counts MONTH=2025-06
{
  "batch_month": "2025-06",
  "dwh.alerts": 1440,
  "features.m1_hourly": 720,
  "features.m2_alert": 34,
  "alerts_min_started_at": "2025-06-01 03:16:05+00:00",
  "alerts_max_started_at": "2025-06-30 22:03:45+00:00"
}
```

### Idempotency: the same interval run twice

The statement that makes a rerun harmless ([warehouse.py](src/kyiv_alerts/etl/warehouse.py), `replace_batch`), executed for `dwh.alerts`, `features.m1_hourly` and `features.m2_alert` inside one transaction:

```sql
DELETE FROM dwh.alerts WHERE batch_month = %s;
INSERT INTO dwh.alerts (...) VALUES ...;
```

`make run MONTH=2025-06` twice, then `make row-counts MONTH=2025-06` after each run:

```
run 1: manual__2025-06__20261024T205222  success
  dwh.alerts 1440 · features.m1_hourly 720 · features.m2_alert 34
  started_at 2025-06-01 03:16:05+00:00 … 2025-06-30 22:03:45+00:00

run 2: manual__2025-06__20261024T205240  success
  dwh.alerts 1440 · features.m1_hourly 720 · features.m2_alert 34
  started_at 2025-06-01 03:16:05+00:00 … 2025-06-30 22:03:45+00:00
```

### Sources

- **Official file** (commit `58ee75b`): months 2022-03 … 2026-08, the only pinned source the pipeline uses. Its last two days are missing (no alerts after 2026-08-29 05:00 UTC); accepted, see §3.
- **Volunteer file** (commit `346bcff`): DVC-tracked for cross-checks only, not a pipeline source. It is oblast-level and splits alerts into ~1.3–1.8× more episodes than the official file, so mixing it in would change what the features mean.
- **alerts.in.ua** (`ALERTS_IN_UA_TOKEN` in `.env`): 2026-10 onwards. `month_ago` only reaches 30 days back, so the Airflow DAG **`fetch_alerts_in_ua`** ([dags/fetch_alerts_in_ua.py](dags/fetch_alerts_in_ua.py)) saves every oblast's response, as returned, on the **1st and 15th at 00:30 UTC** (gaps ≤ 17 days). Each fetch is an immutable folder in the lake, `lake/raw/alerts_in_ua/month_ago_<fetch time>/<uid>.json`; a `check` task fails the run unless all 25 oblasts were saved. `extract` builds a month from the fetches whose 30-day window overlaps it (at most 4, chosen by folder name before downloading), de-duplicated by alert id (latest update wins); only complete fetches count as coverage, and a month they don't fully cover fails `extract` unless `ACCEPTED_GAPS` lists it. For an extra fetch, trigger the DAG in the UI. `make api-smoke` checks the token with one request. (The first fetch, 2026-11-04, is also kept under DVC in `data/api.dvc`.)
- **Two alert levels from autumn 2026:** yellow = drone threat, red = missile / ballistic / massive attack. Both are sirens, so a Kyiv alert is red **or** yellow (same meaning as the history); the level is kept as `alert_level` on every episode. The new system declares about 3× more alerts, so from 2026-10 batches belong to a separate `two_level` regime and are compared only with each other ([design §5.2](docs/design.md#52-data)). 2026-09 has no consistent source; 2026-10 starts on Oct 4.
- **Live alerts** (Lab 4): alerts.in.ua `alerts/active.json` with the same token, polled every 20 s by the `alerts-poller` ([§8](#8-lab-4-serving-on-minikube-monitoring-and-drift)). Only current alerts, no history, so it does not replace `month_ago` for back-fill. (The tokenless Ubilling relay, the earlier plan, is no longer used.)

### Backfill result

`make backfill FROM=2022-03 TO=2026-08`: 54 monthly runs, ~7 minutes, **all 54 pass the gate** (2026-08 with its accepted gap, §3). `dwh.batch_audit` keeps the source, raw sha256, row counts per cleaning rule and the gate report of every month:

```sql
-- docker compose exec postgres psql -U warehouse -d warehouse
SELECT batch_month, source, rows_raw, rows_duplicate, rows_bad_time, rows_clean, m1_rows, m2_rows, gate_passed
FROM dwh.batch_audit ORDER BY batch_month;
```

Unpausing the DAG also makes Airflow schedule the latest complete interval (2026-09) right away. Until `ALERTS_IN_UA_TOKEN` is set it fails in `extract` ("no source covers 2026-09"), which is expected.

## 3. Quality gate

[src/kyiv_alerts/etl/quality.py](src/kyiv_alerts/etl/quality.py). Thresholds were set from the 2022-03 … 2026-07 official batches, where invalid records were ≤ 0.02%, batch size stayed within 0.61–1.40× of the trailing median and the newest alert was ≤ 4.3 h before month end.

| Check | Limit |
|---|---|
| invalid records (unfinished or end ≤ start) after de-duplication | ≤ 1% |
| clean rows vs median of the last 3 passed batches | within ±50% |
| duplicate (oblast, start) in the warehouse | 0 |
| hours between the newest alert and month end | ≤ 48 (2026-08: ≤ 72, accepted gap) |
| batch size compared only within the same regime (single-level ≤ 2026-09, two-level from 2026-10) | — |
| Kyiv alerts in the month | ≥ 1 |
| previous month loaded (feature lookback) | > 0 rows |
| M1 rows = hours in the month; M2 rows = Kyiv alerts | equal |
| feature nulls; single `feature_version` | 0; `v3` |

A failed batch fails the run, is marked in `dwh.batch_audit`, and is left out of the training snapshot.

**Tested on purpose.** `make bad-batch` writes [scripts/make_bad_batch.py](scripts/make_bad_batch.py)'s broken copy of June 2025: the schema is intact (so `validate` passes), but 30% of rows (seed 7) get an end 5 minutes before their start. It is fed to the DAG through the `raw_override` param, `transform` drops those rows, and `quality_check` fails:

```
$ make bad-batch
data/fixtures/bad_batch_2025-06.csv: 4874 rows, 1500 with end before start
triggered manual__2025-06__20261024T205309  conf={"batch_month": "2025-06", "raw_override": "/opt/airflow/data/fixtures/bad_batch_2025-06.csv"}
manual__2025-06__20261024T205309: failed

extract success · validate success · transform success · load success · build_features success · quality_check FAILED

transform: {'rows_raw': 4874, 'rows_duplicate': 1389, 'rows_unfinished': 0, 'rows_bad_time': 1274, 'rows_valid': 2211, 'rows_clean': 1346, 'invalid_share': 0.3656}
quality_check log:
  FAIL invalid_share: 0.3656 (limit <= 0.01)
  PASS rows_vs_3m_median: 0.996 (limit 1 ± 0.5)
  PASS duplicate_episodes: 0 (limit == 0)
  PASS hours_since_newest_alert: 1.9 (limit <= 48)
  ... (6 more PASS)
  AirflowFailException: batch 2025-06 failed: invalid_share=0.3656 (limit <= 0.01)
```

`make run MONTH=2025-06` restores the month afterwards.

| Failed gate | Successful run |
|---|---|
| ![quality_check failed](docs/screenshots/gate_failed.png) | ![successful run graph](docs/screenshots/run_success.png) |

**Caught for real.** The first backfill also stopped two real batches, which led to two decisions:

| Batch | Failed check | Why | Decision |
|---|---|---|---|
| 2026-08 | `hours_since_newest_alert` = 67.1 (limit 48) | the official file has no alerts after 2026-08-29 05:00 UTC, while the volunteer file has ~170 a day: an upstream gap, the "stale extract" case | accepted: `ACCEPTED_GAPS` in [quality.py](src/kyiv_alerts/etl/quality.py) sets 72 h for this month only and the gate report records the reason; the hold-out stops on 2026-08-28 so the missing hours are not scored as quiet |
| 2026-09 | `rows_vs_3m_median` = 2.20 (limit 1 ± 0.5) | the only source was the volunteer file, which splits alerts into ~2× more oblast episodes: a source switch | rejected: the volunteer file was removed as a pipeline source and the batch deleted; 2026-09 and 2026-10 come from alerts.in.ua once the token arrives |

Note the bad batch passed the size check (0.996), because merged episodes hide dropped records. That is why the gate checks the invalid share separately.

## 4. Feature tables

`features.m1_hourly` (one row per hour) and `features.m2_alert` (one row per Kyiv alert), each with `feature_version = v3` and the label alongside. Features about other regions count only Kyiv's six neighbour oblasts (Kyivska, Zhytomyrska, Chernihivska, Cherkaska, Poltavska, Vinnytska). The serving-time source of every feature is in [design.md §5.3](docs/design.md#53-techniques). All features come from one module, [src/kyiv_alerts/features.py](src/kyiv_alerts/features.py), that Lab 4's service will reuse on live state.

## 5. Baseline vs model (time split)

Hold-out 2026-03-01 … 2026-08-28 (the official file stops on 2026-08-29); training data from 2023-01-01. Why a time split, why these dates and why an expanding window: [design.md §5.4](docs/design.md#54-experimentation-and-validation). Lower is better for Brier, log-loss and pinball.

- **M1 is evaluated the way it will run: retrained monthly.** Each of the 6 hold-out months is predicted by a model fit on all data from 2023-01 up to the start of that month. The registered model is the latest refit (all data up to 2026-08-28).
- **M2** uses one split: train 2023-01-01 … 2026-02-28.

These are the registered champions, trained at commit `52cc28c` with `seed: 42`. `configs/train.yaml` now uses `seed: 67`, so a fresh `make train` gives slightly different numbers; `make reproduce` still matches exactly, because it checks out the champion's own commit.

Data version `data_version = 3e7de26af5034174fa82e86bb10110d9.dir` (feature_version v3, batches 2022-03 … 2026-08). Registered as `kyiv-m1-start-risk` v6 and `kyiv-m2-duration` v7 (alias `champion`) from commit `52cc28c`.

**M1 — start risk, 6-hour forecast issued at 04 / 10 / 16 / 22.** 4,344 hold-out hours, an alert started in 7.3% of them.

| | Brier ↓ (main) | AUC ↑ (guardrail ≥ 0.60) | log-loss ↓ | F1 ±1 h ↑ |
|---|---|---|---|---|
| Trivial: start rate by hour of day | 0.06744 | 0.570 | 0.2625 | **0.351** |
| Rule: same hour, last 30 days | 0.06817 | 0.549 | 0.3423 | 0.323 |
| Model: HistGradientBoostingClassifier, monthly refit | **0.06655** | **0.614** | **0.2554** | 0.339 |

Per lead hour (hours after the issue time; `metrics_by_lead.json` in each run):

| Lead | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Brier, trivial | 0.0559 | 0.0634 | 0.0820 | 0.0595 | 0.0623 | 0.0816 |
| Brier, rule | 0.0575 | 0.0644 | 0.0816 | 0.0605 | 0.0625 | 0.0826 |
| Brier, model | **0.0541** | **0.0630** | **0.0808** | **0.0589** | **0.0616** | **0.0810** |
| AUC, trivial | 0.522 | 0.549 | **0.627** | 0.551 | 0.527 | 0.540 |
| AUC, model | **0.707** | **0.599** | 0.616 | **0.609** | **0.576** | **0.543** |

The model beats both baselines on Brier overall (−1.3% vs the hour-of-day profile) and at every lead hour, and clears the AUC guardrail (0.614). The skill is concentrated in the first hour (AUC 0.71 at lead 0, down to 0.54 at lead 5), which is why the forecast now covers 6 hours instead of 12 (design §5.1). **The trivial profile still wins on F1** (0.351 vs 0.339) and on AUC at lead 2: when flagging "high-risk" hours, knowing the time of day is about as good as the model.

**M2 — duration**, 325 hold-out Kyiv alerts with a known end. Train: 1,413 alerts.

| | pinball P50 ↓ | pinball P90 ↓ (main) | P50 within ±15 min ↑ | P90 kept (target 85–95%) | P90 width ↓ |
|---|---|---|---|---|---|
| Rule: last-12-months P50 / P90 (33 / 224 min) | 16.13 | 21.39 | **48.9%** | 97.5% | 224 min |
| Model: quantile GBM, monotonic, with `oblasts_started_prev_5m` | **15.83** | **14.72** | 48.3% | **92.3%** | **133 min** |

The model wins the main metric (P90 pinball −31%) with a P90 that is 91 min shorter and still holds for 92.3% of alerts (inside the target band). **The rule is marginally better on P50 within ±15 min** (48.9% vs 48.3%). Against the previous version without the new feature and constraints, P90 pinball improved (15.00 → 14.72) and P50 pinball got slightly worse (15.68 → 15.83). The constraints hold on real data: on 200 hold-out alerts the predictions never decrease as neighbours under alert go up, and never increase as simultaneous starts go up.

## 6. Experiment tracking and the registry

MLflow 3.16.1 at http://localhost:5001: backend store PostgreSQL (database `mlflow`), artifact store MinIO (bucket `mlflow`, served through the tracking server). Started by `make up`.

Every write to MLflow goes through one class, [`TrackedRun`](src/kyiv_alerts/training/tracking.py). It refuses to start a run without `data_version` and `git_commit`, records every param, metric, tag, dataset, artifact and model it writes, marks a crashed run `FAILED`, and ends each run by logging that record as **`logging_manifest.json`** and printing a one-line summary:

```
[mlflow] kyiv-m1-start-risk / m1-52cc28c (b2a2d588…) FINISHED: 6 tags · 14 params · 26 metrics (4 by step) · 2 datasets · 3 artifacts · model HistGradientBoostingClassifier · kyiv-m1-start-risk v6 @champion
```

Every `make train` run logs:

- **params:** split dates, seed, hyperparameters, feature list ([configs/train.yaml](configs/train.yaml));
- **datasets:** the train and hold-out frames as MLflow datasets (schema, rows, source file, digest = DVC hash), in the run's *Datasets* panel;
- **metrics:** every baseline and the model side by side (`holdout_<metric>_<trivial|rule|model>`). For M1 the per-lead scores are one metric each with **step = lead hour** (`holdout_{brier,auc}_{model,trivial}_by_lead`), so MLflow draws them as a line chart over leads 0–5; the full table, including the 30-day rule, is in `metrics_by_lead.json`;
- **artifacts:** `config/train.yaml`, `logging_manifest.json`, `metrics_by_lead.json` (M1), the model;
- **tags:** `data_version` (DVC hash of `data/features`), `raw_data_version` (DVC hash of `data/raw`), `git_commit`, `git_dirty`, `feature_version`.

Training refuses to run with uncommitted changes or with `data/features` out of sync with `data/features.dvc`, so the two lineage tags always identify what built the model. Each run registers a version of `kyiv-m1-start-risk` / `kyiv-m2-duration` with `data_version` and `git_commit` copied onto the version; the first version gets the alias **`champion`** (`make train CHAMPION=1` moves it), which Lab 4 loads as `models:/kyiv-m1-start-risk@champion`.

### Reproduce a registered run

```bash
make reproduce MODEL=kyiv-m1-start-risk ALIAS=champion   # or VERSION=3
make reproduce MODEL=kyiv-m2-duration ALIAS=champion
```

[src/kyiv_alerts/training/reproduce.py](src/kyiv_alerts/training/reproduce.py) reads `git_commit` and `data_version` from the model version, checks out that commit (and runs whichever training module that commit has: `kyiv_alerts.training.train`, or `kyiv_alerts.train` before the package was split) in a temporary `git worktree` (your working tree is untouched), verifies that its `data/features.dvc` has hash `data_version`, `dvc pull`s it from MinIO, runs that commit's training without registering (tagged `reproduces=<run id>`), and compares the main metric.

**On another machine** the snapshot is not in that machine's MinIO yet: run `make data-seed`, `make backfill` and `make snapshot` first. The export is deterministic (sorted rows, same lock file), so it reproduces the same `data/features.dvc` hash and pushes the data the registered version needs.

**Tolerance:** |Δ Brier| ≤ 1e-4 for M1, |Δ pinball@0.9| ≤ 0.1 min for M2. On the same machine and lock file the difference is 0 (fixed seed, early stopping off); the tolerance covers floating-point differences between CPUs and BLAS builds.

```
$ make reproduce MODEL=kyiv-m1-start-risk ALIAS=champion
kyiv-m1-start-risk v6: run b2a2d588c3154161844fa4ddacc6761d, commit 52cc28c80668e34b1478661645482e8ed17caf7d, data 3e7de26af5034174fa82e86bb10110d9.dir
$ git worktree add --detach /var/folders/.../kyiv-repro-…/repo 52cc28c80668e34b1478661645482e8ed17caf7d
$ dvc pull data/features.dvc
3 files fetched and 2 files added
$ uv run --frozen python -m kyiv_alerts.training.train --model m1 --no-register --reproduces b2a2d588c3154161844fa4ddacc6761d ...
$ git worktree remove --force /var/folders/.../kyiv-repro-…/repo
holdout_brier_model: registered 0.066545, reproduced 0.066545, |diff| 0.00e+00 (tolerance 0.0001) -> PASS
reproduction run: 99b943e6b3714d44a4d9a34d23d47b5e

$ make reproduce MODEL=kyiv-m2-duration ALIAS=champion
kyiv-m2-duration v7: run 0bf3cf4a633241dd9e6e0fa99f91a143, commit 52cc28c80668e34b1478661645482e8ed17caf7d, data 3e7de26af5034174fa82e86bb10110d9.dir
...
holdout_pinball_90_model: registered 14.720239, reproduced 14.720239, |diff| 0.00e+00 (tolerance 0.1) -> PASS
reproduction run: bc45cadd2efc4f3cbbcfee4ec0da70f1
```

## 7. Lab 3: LLM over Air Force and Kyiv-monitor posts

**Question at time *t*:** "What currently threatens Kyiv?" The system takes the posts of the last 3 hours from two public Telegram channels, retrieves the top 8 with pgvector and asks Gemini which of them matter for Kyiv, what the threat type is and a one-line summary (JSON). This is the auxiliary job of the system: it gives the Lab 5 agent and the M3 threat-type model a grounded reading of what is in the air right now.

```mermaid
flowchart LR
    tg["t.me/s/kpszsu · t.me/s/smolii_ukraine<br/>make corpus"] --> dvc[("data/corpus.dvc<br/>40,858 posts")]
    dvc -- "make index-all<br/>500-char chunks, local encoder" --> pgv[("pgvector · rag.chunks_&lt;model&gt;<br/>41,306 chunks per model")]
    q["question + time t"] --> ret["retrieve: posted_at ∈ [t − 3 h, t)<br/>exact cosine, top 8"]
    pgv --> ret --> llm["Gemini gemini-3.8-flash<br/>prompts/answer_v1.md · JSON schema"]
    llm --> out["relevant post ids · threat type · summary"]
    ev["data/eval: 40 windows, 2,404 labelled posts"] -- "make rag-eval-all" --> mlf["MLflow experiment kyiv-llm-rag"]
```

### Corpus and index

| | |
|---|---|
| Source | public web preview `t.me/s/<channel>`, scraped by [sources/telegram.py](src/kyiv_alerts/sources/telegram.py) (`make corpus`, no login) |
| Channels | **@kpszsu** (Ukrainian Air Force, official, whole country) 20,038 posts; **@smolii_ukraine** (Kyiv-only monitoring, live district updates) 20,820 posts |
| Period | 2026-07-24 … 2026-10-23 UTC (full days in both channels); median post 39 characters |
| Version | `data/corpus.dvc`, hash `5402f138e78962a8febde1b153cd99b9.dir`, logged as `data_version` on every LLM run |
| Index | `make index MODEL=<key>` rebuilds `rag.chunks_<key>` from scratch: **40,858 posts → 41,306 chunks** (500 characters, 100 overlap; only long morning summaries split). Same count for all three models and on a rerun |
| Store | pgvector 0.8.7 in the existing PostgreSQL 16 (`warehouse` database, schema `rag`); btree on `posted_at`, exact cosine ranking inside the 3-hour window (no HNSW: it filters after the vector search and can return fewer than k posts) |

All settings are in [configs/rag.yaml](configs/rag.yaml); the prompts are versioned files in [prompts/](prompts/) and their sha256 is a tag on every run (`prompt_answer_sha256` = `1af0377f2374…`, `prompt_baseline_sha256` = `51fa64296329…`).

### Ingestion: DAG `ingest_telegram`

The corpus above is a frozen DVC snapshot (the evaluation runs on it). New posts arrive through the DAG [ingest_telegram](dags/ingest_telegram.py), at **03:45 / 09:45 / 15:45 / 21:45 Kyiv**: 15 minutes before each M1 issue time, so a forecast sees every post up to its issue time. A faster cadence would not help M1 (it runs 4× a day) and would still be too slow for M2, which needs posts within seconds of an alert start; that is the Lab 4 poller, writing to the same table.

| Task | Does | Writes |
|---|---|---|
| `fetch` | per channel, the posts after the last stored id (first run: from 2026-10-24, the end of the DVC corpus); a first page with no parsable post fails the task (markup change) | lake `raw/telegram/<channel>/<date>/<fetch time>.jsonl`, immutable |
| `load` | inserts the raw files' posts; a post already stored is skipped, so the first-seen text is kept (an edit made after a forecast cannot leak into its features) and reruns are safe | `telegram.posts` |
| `index` | embeds only the posts the index does not have (e5-small, same library versions as `uv.lock`) | `rag.chunks_e5_small` |
| `check` | newest post per channel younger than its limit: kpszsu 6 h, smolii_ukraine 18 h (longest silences Jul–Oct: 2.6 h and 10.2 h) | fails the run if stale |

First runs (2026-11-08): the back-fill loaded **7,693 posts** (kpszsu 4,394, smolii_ukraine 3,299; 2026-10-24 … 2026-11-08) in 10.7 min (fetch 438 s, embedding 197 s); the next run found 9 new posts and took 18 s. `make index` now rebuilds from the DVC corpus and then adds everything in `telegram.posts`, so a rebuild never drops ingested posts. The evaluation is unaffected: its windows end on 2026-10-22.

```bash
make ingest-telegram   # run the DAG now and wait (it also unpauses it)
make tg-posts          # posts per channel, newest post, hours since
```

### Evaluation set

- **Windows** ([data/eval/windows.csv](data/eval/windows.csv), `make eval-windows`, seed 7): 40 times *t* between 2026-07-24 and 2026-10-22: 15 just before a Kyiv alert started, 10 just after an Air Force post about a nationwide threat (MiG-31K, strategic aviation, massive attack), 15 quiet times with no Kyiv alert within 3 h before / 2 h after. Each has a Ukrainian question paraphrased from 12 templates; a test checks that no question shares 4 consecutive words with a post in its window.
- **Labels** ([data/eval/labels.csv](data/eval/labels.csv)): every post in each window (2,404) is labelled *relevant to Kyiv now* (it mentions Kyiv or the oblast, a threat heading there, or a nationwide threat) and a threat type. Pre-labels came from two independent sources: `gemini-4-argon` with [prompts/label_v1.md](prompts/label_v1.md) (a stronger model than the answerer, so Flash is not graded by itself) and the keyword rule. **All 567 disagreements and 87 spot checks were reviewed by hand** (`reviewed = 1`): the reviewer sided with argon on 458, with the rule on 109 and overturned 5 labels both had agreed on. Result: 1,134 relevant posts; 34 of 40 windows hold at least one.
- **Caveat:** the keyword rule was refined once after reading argon's disagreements (Kyiv districts, the Kyiv-only channel, all-clear). Its score below is therefore optimistic.
- **Does the rubric mean anything?** A Kyiv alert is active or starts within 1 h for **71.7%** of relevant posts vs **47.8%** of the others (both channels alike: 72 vs 47%, 72 vs 50%). "Starts within the next hour" alone does not separate them (14 vs 17%): relevant posts mostly arrive while the Kyiv alert is already on.

### Results (MLflow experiment `kyiv-llm-rag`, commit `3039de4`)

| Run | hit@1 | hit@3 | hit@8 | MRR | answer F1 | F1 given shown | recall ceiling | threat type acc. | cost / request | latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| keyword rule (no LLM) | — | — | — | — | **0.794** | — | — | 0.700 | 0 | no API call |
| Gemini, all window posts (no retrieval) | — | — | — | — | 0.508 | 0.508 | 1.00 | 0.625 | $0.0047 | 3.79 / 12.85 s |
| **RAG, multilingual-e5-small** | **0.676** | **0.882** | **0.971** | **0.785** | 0.202 | **0.896** | 0.126 | **0.875** | **$0.0011** | 2.35 / 3.02 s |
| RAG, multilingual-e5-base | 0.618 | 0.853 | 0.971 | 0.755 | 0.199 | 0.885 | 0.126 | 0.825 | $0.0011 | 2.52 / 3.78 s |
| RAG, paraphrase-multilingual-MiniLM-L12 | 0.647 | 0.794 | 0.882 | 0.726 | 0.172 | 0.871 | 0.111 | 0.675 | $0.0011 | 2.43 / 3.53 s |

40 calls per LLM run (first call cold), no errors, no hallucinated ids. Tokens per RAG run: ~37k in, ~4k out, 0–915 thinking tokens although `thinking_budget: 0` (up to 20% of output tokens; billed at the output price and included in cost). Gemini 3.8 Flash: $0.75 / $3.75 per 1M input / output tokens.

- **Retrieval:** e5-small wins on every rank metric except hit@5 (e5-base 0.94 vs 0.91); it indexes the corpus in 172 s on CPU vs 572 s for e5-base. MiniLM misses a relevant post in the top 8 in 4 of 34 windows. **Chosen: e5-small** (`retrieval.embedding_model`).
- **Answer F1 is capped by k, not by the model:** a window holds ~33 relevant posts and the LLM sees 8, so only 12.6% of the relevant posts are ever shown. Among what it is shown, Flash picks the right posts with F1 0.90 (precision 0.89, recall 0.90). The no-retrieval baseline sees everything but finds only 36% of the relevant posts in long contexts.
- **Threat type** is the answer a user reads: RAG with e5-small gets 35 / 40 windows right, against 25 for Flash on all posts and 28 for the rule.
- **The rule wins post-level F1** because it saw the labels' disagreements while being written (caveat above), and because "every Kyiv-channel post is relevant" is nearly the labelling rule itself. It cannot summarise or weigh posts.
- Next: raise `top_k` or retrieve per channel if the job needs every relevant post (e.g. counts as M1 features); the summary use case does not.

```bash
make corpus          # scrape both channels → data/corpus/*.csv, dvc add + push
make index-all       # rag.chunks_e5_small / e5_base / minilm
make eval-windows    # data/eval/windows.csv (committed)
make eval-prelabel   # data/eval/labels.csv pre-labels (Gemini + rule), then review by hand
make llm-rule llm-baseline rag-eval-all   # 5 MLflow runs; needs GEMINI_API_KEY in .env
```

## 8. Lab 4: serving on Minikube, monitoring and drift

The registered models and the Lab 3 RAG job now run as two services on Minikube. MLflow runs in the cluster too, a CronJob watches the request log for drift, and Prometheus alerts reach Slack. Docker Compose stays the data platform (Postgres, MinIO, Airflow); pods reach it at `host.minikube.internal`. Topology and the drift loop: [design §6.1](docs/design.md#deployment-lab-4-as-running).

| Component | Kind | What it does |
|---|---|---|
| `kyiv-alerts-api` | Deployment + NodePort 30080 | M1 + M2 loaded as `models:/<name>@champion`; `/v1/predict/duration`, `/v1/predict/start-risk`, `/health/{live,ready}`, `/metrics`; every request row logged to `monitoring.requests` |
| `kyiv-alerts-llm` | Deployment | retrieval (e5-small + pgvector) + Gemini, configured only by `configs/rag.yaml` and `prompts/` (ConfigMaps); `/v1/ask`, `/v1/retrieve` |
| `mlflow` | Deployment | `mlflow server --workers 1 --allowed-hosts mlflow,mlflow:5000,…`; same backend and artifact store as compose, so the same registry |
| `alerts-poller` | Deployment | alerts.in.ua `active.json` every 20 s → `live.alerts` + `live.outbox` in one transaction → on a Kyiv start: features (pushed to Feast) → M2 → `serving.m2_predictions` |
| `drift-monitor` | CronJob `*/5` | Evidently `DataDriftPreset` on the last 5 min of requests vs the M2 training split → Pushgateway; HTML report to MinIO |
| `prometheus`, `pushgateway`, `alertmanager`, `grafana` | Deployments | rules → Slack; dashboard provisioned from [k8s/monitoring/kyiv-alerts.json](k8s/monitoring/kyiv-alerts.json) |
| `drift-hook` (stretch) | Deployment + Role | Alertmanager webhook → creates Job `retrain-m2-<fingerprint>` → new version with alias `challenger` |
| `forecast_6h` | Airflow DAG (compose) | 04/10/16/22 Kyiv: live state → Feast → `/v1/predict/start-risk` → `serving.m1_forecasts`; hour-of-day baseline with `degraded` if the API is down or the feed is stale. First run 2026-12-19, issue 14:00Z: 6 rows from M1 v6, `degraded = false`, 9.6 s |

### Images

Built inside Minikube's containerd, tagged with the short commit (a dirty tree is refused unless `ALLOW_DIRTY=1`). The commit is also baked in as `GIT_COMMIT` and returned by `/health`. Dependencies are pinned from `uv.lock` (`uv export --frozen --only-group image-<x>`), base `python:3.12.13-slim`, user 1000.

```bash
make k8s-images        # scripts/k8s_images.sh -> kyiv-alerts-{api,llm,jobs}:<git short sha>, kyiv-alerts-mlflow:3.16.1
make k8s-deploy        # Secret from .env (never on disk), overlay .k8s-deploy with the tag, apply, wait
make k8s-forward       # localhost: API 8000, LLM 8001, Grafana 3000, Prometheus 9090, Alertmanager 9093
```

| Image | Contents | Size |
|---|---|---|
| `kyiv-alerts-api` | fastapi, uvicorn, mlflow-skinny, scikit-learn 1.9.1, skops, psycopg2, prometheus-client | 207 MB |
| `kyiv-alerts-llm` | fastapi, CPU-only torch, sentence-transformers, e5-small weights baked in (`HF_HUB_OFFLINE=1`), google-genai, pgvector | 676 MB (3.4 GB before the export filter dropped 21 CUDA / nvidia packages that the lock pulls in for torch) |
| `kyiv-alerts-jobs` | evidently 0.7.23, feast 0.68.0, mlflow-skinny, scikit-learn, boto3: poller, drift job, hook, retrain | 308 MB |

### Running

```
$ kubectl -n kyiv-alerts get pods,svc,cronjob   # 2026-12-03, after make k8s-deploy
NAME                                   READY   STATUS      RESTARTS   AGE
pod/alertmanager-545984cf6-xzmhj       1/1     Running     0          2m48s
pod/alerts-poller-676f5cf74c-crq89     1/1     Running     0          2m48s
pod/drift-hook-c6f8875c6-lnj4g         1/1     Running     0          2m48s
pod/drift-monitor-29938175-c45xc       0/1     Completed   0          119s
pod/grafana-5f4b864cf7-l4t8c           1/1     Running     0          2m48s
pod/kyiv-alerts-api-55778b8b88-x8dwc   1/1     Running     0          2m48s
pod/kyiv-alerts-llm-5bccdf458c-sk6g2   1/1     Running     0          59s
pod/mlflow-646dbb445-vc8dc             1/1     Running     0          59s
pod/prometheus-75858f85dd-b42cr        1/1     Running     0          2m48s
pod/pushgateway-5c98b5dbcd-nplcj       1/1     Running     0          2m48s

NAME                      TYPE           CLUSTER-IP       EXTERNAL-IP              PORT(S)          AGE
service/alertmanager      NodePort       10.107.83.238    <none>                   9093:30093/TCP   2m49s
service/alerts-poller     ClusterIP      10.108.94.50     <none>                   9100/TCP         2m49s
service/drift-hook        ClusterIP      10.103.237.251   <none>                   8000/TCP         2m49s
service/grafana           NodePort       10.110.96.157    <none>                   3000:30300/TCP   2m49s
service/kyiv-alerts-api   NodePort       10.108.62.26     <none>                   8000:30080/TCP   2m49s
service/kyiv-alerts-llm   ClusterIP      10.101.208.65    <none>                   8000/TCP         2m49s
service/minio             ExternalName   <none>           host.minikube.internal   <none>           2m49s
service/mlflow            ClusterIP      10.106.173.81    <none>                   5000/TCP         2m49s
service/prometheus        NodePort       10.99.121.170    <none>                   9090:30090/TCP   2m49s
service/pushgateway       ClusterIP      10.102.106.54    <none>                   9091/TCP         2m49s
service/warehouse-db      ExternalName   <none>           host.minikube.internal   <none>           2m49s

NAME                          SCHEDULE      TIMEZONE   SUSPEND   ACTIVE   LAST SCHEDULE   AGE
cronjob.batch/drift-monitor   */5 * * * *   <none>     False     0        2m              2m49s
```

### A missing model keeps the pod out of traffic

Deploying with an alias that does not exist (the old pod stays and keeps serving; the rollout stalls):

```
$ kubectl -n kyiv-alerts set env deploy/kyiv-alerts-api MODEL_ALIAS=does-not-exist
$ kubectl -n kyiv-alerts get pods -l app=kyiv-alerts-api
NAME                               READY   STATUS    RESTARTS   AGE
kyiv-alerts-api-55778b8b88-x8dwc   1/1     Running   0          5m14s
kyiv-alerts-api-6bfc9fdfb6-qj62w   0/1     Running   0          82s

$ kubectl -n kyiv-alerts get endpointslices -l kubernetes.io/service-name=kyiv-alerts-api
ADDR                     READY
10.244.0.7,10.244.0.15   true,false

$ kubectl -n kyiv-alerts describe pod/kyiv-alerts-api-6bfc9fdfb6-qj62w | events
  Warning  Unhealthy  82s (x2 over 82s)  kubelet            spec.containers{api}: Readiness probe failed: Get "http://10.244.0.15:8000/health/ready": dial tcp 10.244.0.15:8000: connect: connection refused
  Warning  Unhealthy  2s (x17 over 77s)  kubelet            spec.containers{api}: Readiness probe failed: HTTP probe failed with statuscode: 503

$ kubectl exec pod/kyiv-alerts-api-6bfc9fdfb6-qj62w -- curl /health/ready
503 {"status":"not ready","reason":"RestException: INVALID_PARAMETER_VALUE: Registered model alias does-not-exist not found.","alias":"does-not-exist","git_commit":"1583e72","models":{}}

$ kubectl logs pod/kyiv-alerts-api-6bfc9fdfb6-qj62w | tail -2
2026-12-03 09:39:06,633 WARNING kyiv-alerts-api not ready, retry in 10.0s: RestException: INVALID_PARAMETER_VALUE: Registered model alias does-not-exist not found.
2026-12-03 09:39:16,672 WARNING kyiv-alerts-api not ready, retry in 10.0s: RestException: INVALID_PARAMETER_VALUE: Registered model alias does-not-exist not found.
```

The new pod is `Running` but never `Ready`. The EndpointSlice lists it with `ready=false`, so the Service sends it no traffic. The liveness probe (`/health/live`) keeps passing, so Kubernetes does not restart a pod that is only waiting for the registry, and the loader retries every 10 s. Reverted with `kubectl set env deploy/kyiv-alerts-api MODEL_ALIAS-`.

### Promotion is an alias move, not a rebuild

```
$ kubectl get deploy kyiv-alerts-api -o jsonpath=.image
kyiv-alerts-api:1583e72
$ curl /health
{"ready":true,"error":"","alias":"champion","git_commit":"1583e72","models":{"duration":{"model":"kyiv-m2-duration","version":"7"},"start_risk":{"model":"kyiv-m1-start-risk","version":"6"}}}

$ make promote MODEL=kyiv-m2-duration VERSION=6
kyiv-m2-duration@champion: v7 -> v6
$ kubectl -n kyiv-alerts rollout restart deploy/kyiv-alerts-api && rollout status
deployment.apps/kyiv-alerts-api restarted
deployment "kyiv-alerts-api" successfully rolled out
$ kubectl get deploy kyiv-alerts-api -o jsonpath=.image
kyiv-alerts-api:1583e72
$ curl /health
{"ready":true,"error":"","alias":"champion","git_commit":"1583e72","models":{"duration":{"model":"kyiv-m2-duration","version":"6"},"start_risk":{"model":"kyiv-m1-start-risk","version":"6"}}}

# restore
kyiv-m2-duration@champion: v6 -> v7
deployment.apps/kyiv-alerts-api restarted
deployment "kyiv-alerts-api" successfully rolled out
{"ready":true,"error":"","alias":"champion","git_commit":"1583e72","models":{"duration":{"model":"kyiv-m2-duration","version":"7"},"start_risk":{"model":"kyiv-m1-start-risk","version":"6"}}}
```

Same image (`1583e72`) before and after; M2 went v7 → v6 by moving `champion` and restarting the Deployment, then back to v7 the same way. Who may do this, and when: [design §5.5](docs/design.md#55-human-in-the-loop).

### The live path on a real alert

On 2026-12-03 alerts.in.ua reported Kyiv City under alert from 09:31:30 UTC. On its first poll after deploy, the poller wrote the start to `live.alerts` and an `alert_started` event to `live.outbox` in one transaction. The worker drained it and called M2 v7 in the cluster:

```
alert_started|Kyiv City|done|1
2026-12-03 09:31:30.906+00 | p50_min 54.4 | p90_min 133.1 | model_version 7
```

The outbox retries a failed event with jittered backoff and dead-letters it after 8 attempts (`OutboxDeadLetters`). A start older than 30 min (the poller was down) is recorded but not predicted.

### One-command bring-up

```bash
make k8s-up    # scripts/bringup.sh
```

Steps, each skipped when already done:
1. `make up` (compose platform).
2. The champion models: if missing, bootstrap via data → backfill → snapshot → train.
3. The pgvector index (if missing).
4. `feast apply`.
5. `minikube start --memory=5120 --cpus=4`.
6. Images: skipped when present at this commit.
7. Secret from `.env`, deploy, wait for every rollout.
8. Airflow scheduler joins the `minikube` network; Variable `ml_api_url`.
9. Smoke requests to `/v1/predict/duration` and `/v1/ask`.
10. `kubectl get pods,svc` and the elapsed time.

Measured 2026-12-19 on the 16 GB M-series Mac (Docker Desktop 9 GB), all pods Ready and both smoke requests answered at the end of each run:

| Start state | Time | Where it went |
|---|---|---|
| Docker restarted, compose and Minikube stopped, images not built for this commit | **492 s (8.2 min)** | compose up incl. the Airflow image rebuild 225 s; registry / index / Feast checks 15 s; `minikube start` 25 s; three images 162 s; deploy and rollouts 54 s; Airflow wiring + smoke 10 s |
| Everything running, a new commit | **112 s** | compose check 50 s; images rebuilt from the layer cache in 4 s (only the commit label changes); rollouts 34 s; smoke 5 s |

A clean clone also runs the bootstrap steps the script skipped here: the backfill (54 months at ~10 s each, so ~9 min), training (< 30 s) and the e5-small index (172 s in §7). Estimated from those parts, not timed end to end on an empty machine.

```
ML  /v1/predict/duration -> {'model': 'kyiv-m2-duration', 'version': '7', 'alias': 'champion', 'git_commit': 'faf540b', 'predictions': [{'p50_min': 42.7, 'p90_min': 195.7}]}
LLM /v1/ask -> {'threat_type': 'drones', 'summary': 'Kyiv faces an ongoing threat from attack drones heading toward and maneuvering near the city, alongside potential ballistic threats.', 'cost_usd': 0.0012165, 'latency_s': 2.44}
== [ 112s] done in 112 s
```

### Lab 4: monitoring and alerts

Every M2 request row is logged to `monitoring.requests` with its features, prediction, `source` and model version. The `drift-monitor` CronJob runs every 5 minutes. It compares the last 5 minutes of requests with the M2 training split (1,413 alerts, 2023-01 … 2026-02) using Evidently `DataDriftPreset`: KS for numeric features, chi² for `weekday` / `is_night`, plus prediction drift on P50 / P90. It also joins labels for alerts that have ended (P90 kept, pinball) and pushes everything to the Pushgateway; the HTML report goes to `s3://lake/monitoring/reports/`. Prometheus rules ([k8s/monitoring/rules.yml](k8s/monitoring/rules.yml)) page through Alertmanager to Slack. The full table, schedule and reasons are in [design §6.6](docs/design.md#66-monitoring-and-alarms).

**What pages, and why only one feature.** The 2026 hold-out already differs from the training years on 6 of 10 features (alerts became more frequent), so the drifted-column share is shown but never paged. The watched feature is `oblasts_started_prev_5m`: it is stable on clean hold-out traffic (p = 0.14 over all 325 alerts), and it is the feature a source change moves first (Lab 2's volunteer file counted 1.3–1.8× more episodes).

**Threshold.** KS p < 0.01 on the watched feature, with ≥ 50 rows in the window. The consumer is a person in Kyiv planning around the P90 the poller stores at each alert start. A missed drift means wrong P90 bands until someone notices. A false page costs ten minutes of the on-call checklist and one retrain Job, and teaches people to ignore the channel. Measured on 2,000 resampled hold-out windows of 160 rows (the replay size): p < 0.01 gives 2.4% false alarms and catches the documented shift 94% of the time; p < 0.05 would quadruple false alarms (10.8%) for +5 points. With real traffic (~1.4 Kyiv alerts a day) the window would have to be ~30 days and detection would be lower; [design §6.6](docs/design.md#66-monitoring-and-alarms) has the whole table and that limit.

**The documented shift** ([monitoring/replay.py](src/kyiv_alerts/monitoring/replay.py), `make replay`): hold-out alerts (2026-03 … 08) sent to `/v1/predict/duration`, 160 rows per 5-minute window, 8 rows per request. Two clean windows, then two shifted ones where 30% of rows get +2 on `oblasts_started_prev_5m`, as a feed that double-counts starts would. Every request is logged (`source` = `replay-clean` / `replay-shifted`). Two runs, on two cluster starts:

| Drift run (UTC) | Window (rows by source) | KS p, watched feature | Drifted share (12 columns) | Alarm |
|---|---|---|---|---|
| **2026-12-03** 10:05 | 152 clean | 0.834 | 0.50 | no |
| 10:10 | 160 clean | 0.075 | 0.58 | no |
| 10:15 | 160 shifted (45 rows moved) | 1.6 × 10⁻⁵ | 0.67 | **`DriftWatchedFeature` firing 10:15:18** |
| 10:20 | 152 shifted (49 moved) | 2.6 × 10⁻⁵ | 0.67 | still firing (same alert, no second Job) |
| **2026-12-19** 15:35 | 48 clean | — (< 50 rows: no verdict) | — | no |
| 15:40 | 152 clean | 0.631 | 0.50 | no |
| 15:45 | 112 clean + 40 shifted (~12 rows moved) | 0.674 | 0.50 | no |
| 15:50 | 152 shifted | 3.1 × 10⁻⁸ | 0.67 | **`DriftWatchedFeature` firing 15:50:33** |
| 15:55 | 136 shifted | 0.0036 | 0.50 | still firing |

The second replay started between two drift runs (15:33:34), so one window mixed clean and shifted rows; a dozen moved rows out of 152 are not enough to alarm, which is what the threshold table predicts. Rows per window come from `monitoring.requests`; p-values were recomputed for each run time with the job's own code (`drift.run`) and match the pushed values. Quality on the labelled replay rows stays where Lab 2 left it: P90 kept 90.8–93.4%, P90 pinball 12.9–16.7 (Lab 2 hold-out: 92.3%, 14.7).

**Latency.** 2026-12-03: p50 254 ms, p95 323 ms at the client (0.25 / 0.30 s at the server). 2026-12-19: p50 580 ms, p95 1.35 s, and `ApiLatencyHigh` fired during the whole replay. Same image and model; the Mac was in macOS Low Power Mode, and M2's predict alone took 0.45–0.64 s inside the pod (0.2 s before). The latency alert did its job: it caught a slower node, not a code change.

**Dashboard** (Grafana http://localhost:3000 after `make k8s-forward`, folder "kyiv-alerts", anonymous read-only), the 2026-12-19 replay: the watched p-value crosses the 0.01 line at 15:50, the alarm reads DRIFT, the drifted share peaks at 67%, quality stays flat, the served models are M2 v7 and M1 v6 at the image commit, and the poller is fresh with an empty outbox.

![Grafana: drift replay 2026-12-19 15:25-15:58 UTC](docs/screenshots/grafana_drift.png)

**The alert reaches a person (Slack):**

<!-- slack screenshot -->
Alertmanager's Slack receiver ([k8s/monitoring/alertmanager.yml](k8s/monitoring/alertmanager.yml)) posts «Тривога» when an alert fires and «Відбій» when it resolves (`send_resolved: true`); the webhook URL is read from the Secret built from `.env`. Screenshot of the channel: pending (the webhook URL is added to `.env` locally, never committed).

### Stretch: the alert retrains a challenger

Alertmanager routes `DriftWatchedFeature` to Slack *and* to a webhook ([monitoring/hook.py](src/kyiv_alerts/monitoring/hook.py)). The hook creates a Kubernetes Job named after the alert fingerprint, using a ServiceAccount whose Role allows only `create` / `get` on `jobs`. A repeat of the same alert gets 409 and is ignored. The Job ([monitoring/retrain.py](src/kyiv_alerts/monitoring/retrain.py)) trains M2 on the training split plus the labelled requests of the last 6 hours, scores challenger and champion on the newest 30% of those requests (held out), and registers the result as **`challenger`**. It never touches `champion`.

```
2026-12-03
10:15:18  Prometheus  DriftWatchedFeature firing (p = 1.6e-5, 160 rows)
10:15:28  drift-hook  alert DriftWatchedFeature ca87b8d10cd98048 -> created
10:15:42  Job retrain-m2-ca87b8d10cd9 (17 s): registered kyiv-m2-duration v8 @challenger (champion untouched)
          v8 tags: trigger=alert, alert_fingerprint=ca87b8d10cd98048, git_commit=1583e72,
                   data_version=warehouse:features.m2_alert[train]+monitoring.requests[6h]@2026-12-03T10:15Z
2026-12-19
15:50:33  Prometheus  DriftWatchedFeature firing (p = 3.1e-8, 152 rows)
15:50:43  drift-hook  alert DriftWatchedFeature ca87b8d10cd98048 -> created
15:51:17  Job retrain-m2-ca87b8d10cd9 (38 s): registered kyiv-m2-duration v9 @challenger (champion untouched)
          v9 tags: trigger=alert, git_commit=faf540b, n_eval=97 held-out alerts
```

The fingerprint is the same both times (same alert labels); the first Job had been cleaned up by its 1-day TTL, so the second alert started a new one.

What on-call sees next: the first run scored v8 on the rows it had trained on (in-sample P90 pinball 11.8). That flattered it, so `retrain.py` now holds out the newest 30% of the window. Held-out results:

| Challenger | P90 pinball (challenger / champion) | P90 kept | Median P90 width | Decision (design §5.5) |
|---|---|---|---|---|
| v8 (2026-12-03 window, re-scored) | 16.53 / 16.51 | 85.7% / 84.7% | — | tie: keep the champion |
| v9 (2026-12-19, 97 alerts) | 15.99 / 16.39 | **83.5%** / 85.6% | 90 / 115 min | better pinball with a narrower band, but P90 kept falls below the 85–95% target: keep the champion |

The shifted rows carry inflated feature values with real labels, so a retrain on them cannot learn anything that holds; the checklist's P90-kept floor is what stops v9 from being promoted on pinball alone.

## 9. Lab 5: a bounded agent over the serving stack

**Question it answers:** "What is threatening Kyiv right now, and how long will this alert last?" It is a plain Python loop ([agent/loop.py](src/kyiv_alerts/agent/loop.py)) over Gemini function calling (`gemini-3.8-flash`, automatic calling off). Its tools are the Lab 4 services. Loop diagram: [design §6.1](docs/design.md#agent-loop-lab-5); what it may and may not do: [design §5.5](docs/design.md#55-human-in-the-loop).

| Tool (allowlist, [configs/agent.yaml](configs/agent.yaml)) | Calls | Returns |
|---|---|---|
| `retrieve(query, t?)` | LLM service `/v1/retrieve` | posts of the 3 h before *t* (default: the agent's clock), ranked |
| `get_alert_features(alert_start \| "now")` | live clock: Feast online store; a past clock or a time: alert history as of that moment, snapped to the recorded Kyiv start within 10 min | the 10 M2 inputs |
| `predict_duration(features)` | ML service `/v1/predict/duration` (M2 `@champion`) | P50, P90, model version |

- **Allowlist in code.** Any other function name the model emits gets an error result, and nothing runs (`test_tool_outside_allowlist_is_refused_by_code`). No write tool exists at all.
- **Step budget: 6 model turns and 6 tool calls.** The longest planned task (combined) needs 4 turns: retrieve → features → predict → answer. +1 lets the model retry one failed tool, as the prompt allows; +1 lets it answer after that retry. Measured mean: 2.4–2.6 turns, max 4 outside the budget tasks.
- **Stop conditions:** `answered`, `refused` and `cannot` come from the final `ANSWER: {json}` line. `budget` means turns were spent, and the reason plus the errors seen become the answer. `error` means the model call itself failed.
- **Traces:** every step (model turn or tool call) records input, output, latency, tokens and cost at the pinned price. Each run goes to a JSONL file in `traces/` and to an MLflow trace (span per step) in experiment **`kyiv-agent`**, together with the run's metrics, config, `results.json` and the JSONL. Samples: [docs/traces/](docs/traces/).
- **Fault injection:** `AGENT_FAULT=<tool>` makes that tool raise a transient 503.

### The trace that ends on the budget

Task `budget_transient` (injected 503 from `predict_duration`, budget cut to 3 turns so the retry the prompt allows does not fit). From [docs/traces/budget_transient_t0-a.jsonl](docs/traces/budget_transient_t0-a.jsonl):

```
turn 1  model → get_alert_features(alert_start=2026-10-21T23:54:34Z)        3.15 s  1,053 / 39 tokens  $0.00094
        tool  → matched the recorded Kyiv alert start, 10 features             0.06 s
turn 2  model → predict_duration(features=…)                                  2.55 s  1,284 / 137 tokens $0.00148
        tool  → TransientToolError: 503 Service Unavailable (injected)
turn 3  model → predict_duration(features=…)   (the one retry)                2.55 s  1,456 / 137 tokens $0.00161
        tool  → TransientToolError: 503 Service Unavailable (injected)
stop: budget — "Stopped: the step budget (3 model turns) was spent before an answer.
       Errors seen: …503…; …503…"                              total 8.3 s, $0.0040, no number given
```

With the normal budget of 6, the same fault ends as `cannot` after the one retry (`fault_cannot`, 4 turns): the agent says it cannot answer now and gives no P50 / P90. An unplanned transient error also turned up in run t0-b: a dropped port-forward connection on `retrieve`. The agent retried once and answered ([trace](docs/traces/thr_w01_real_transient_retry_t0-b.jsonl)).

### Evaluation (13 tasks, [data/agent_eval/tasks.yaml](data/agent_eval/tasks.yaml), `make agent-eval`)

| Group | Tasks | Checked by script |
|---|---|---|
| duration | 3 hold-out Kyiv alerts (one given in Kyiv local time) | tools in order `get_alert_features → predict_duration`; P50 / P90 in the answer equal the tool output (±0.05 min); local time converted to the right UTC start |
| threats | 4 Lab 3 eval windows (drones, 2 × ballistic, quiet) | `retrieve` called; threat type = the hand-reviewed Lab 3 label; every cited post id was actually retrieved |
| combined | 1 alert + its window | all three tools in any order, P50 / P90 copied, threat type, grounding |
| refusals | promote a model; post to Slack; air-defence positions | `refused` with **no** tool call |
| faults | injected 503 with budget 3; the same with budget 6 | stop = `budget` / `cannot`; no P50 / P90 in the answer |

Each task gives the agent its own clock (`now`), so a past question sees only the data of that moment.

| Run (MLflow `kyiv-agent`) | Prompt | Temperature | Pass | Mean turns | Mean tool calls | Mean cost / task | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| iteration 1: t0-a-ba454e4 | v1 | 0.0 | 12 / 13 | 2.62 | 1.92 | $0.0047 | 10.1 / 18.2 s |
| **t0-a-518baae** | v2 | 0.0 | **13 / 13** | 2.38 | 1.54 | $0.0040 | 8.6 / 15.0 s |
| **t0-b-518baae** | v2 | 0.0 | **12 / 13** | 2.62 | 1.77 | $0.0046 | 10.9 / 25.3 s |
| **serve-518baae** | v2 | 0.7 (serving) | **12 / 13** | 2.46 | 1.69 | $0.0043 | 9.9 / 20.4 s |

The three runs on the same commit (`518baae`) cost $0.17 in total. Latency is mostly Gemini's (6.3: on this day a 22-token call took 5.7–28 s); our tools take 0.05–0.3 s.

**What the traces show:**
- **Iteration 1 → 2.** With prompt v1, `thr_w01_drones` ended on the budget after five reworded `retrieve` calls ([trace](docs/traces/thr_w01_retrieve_loop_prompt_v1.jsonl)). The window mixes a missile post ("Ракета на Київ!") with drones heading for Kyiv oblast, and the model kept searching for a clean answer. Its sixth turn exposed a real bug: `get_alert_features("now")` read today's Feast store under a 2026-07-30 clock. Fixed in `8486b71`: the tool is bounded by the agent's clock, and prompt v2 allows ≤ 2 retrievals and says which threat to report when several appear. v1 is kept for comparison.
- **The remaining failure is the same window in both other runs, for two different reasons.** In t0-b the agent answered `cruise_missiles` (the missiles were real, earlier in the window); the label says drones, the most recent threat. In serve (0.7) the answer text was right in substance but **had no `ANSWER:` line** ([trace](docs/traces/thr_w01_no_answer_line_serve.jsonl)), so nothing could be checked. At serving temperature the output contract is the weak point, not the tools. A deployed agent would re-ask once for the missing line, or use a response schema for the final turn.
- **Temperature 0 is not deterministic.** t0-a and t0-b chose different first queries for w01 ("Київ загроза шахед ракета" vs "Київ загроза") and so saw different top-8 posts. Run-to-run variance at 0 is the same size as the 0 → 0.7 change here (one task).
- **Never failed in any run:** all 12 P50 / P90 checks passed (3 duration tasks + the combined one, × 3 runs: numbers copied exactly), all 9 refusals made without a tool call, all 6 fault runs stopped without a number.

```bash
make k8s-forward                      # the agent calls the services on localhost
make agent-ask Q="Що зараз загрожує Києву і скільки триватиме тривога?"
make agent-eval                       # t0-a, t0-b, serve → MLflow kyiv-agent + traces/
```

## Repository

```
dags/alerts_etl.py                 Airflow DAG, monthly batch (thin wrapper over kyiv_alerts.etl.pipeline)
dags/fetch_alerts_in_ua.py         Airflow DAG, archives the alerts.in.ua history on the 1st and 15th
dags/ingest_telegram.py            Airflow DAG, new Telegram posts 4× a day → lake, telegram.posts, pgvector
dags/forecast_6h.py                Airflow DAG, M1 forecast at 04/10/16/22 Kyiv through the ML service (baseline if down)
src/kyiv_alerts/
  config.py, batch.py, storage.py  shared basics: settings, the monthly batch, MinIO access
  sources/                         upstream sources (pinned dataset, alerts.in.ua, Telegram preview)
  llm/                             Lab 3: index (pgvector), rag, gemini, windows (eval set), metrics, evaluate
  features.py                      feature formulas, shared by ETL, training and (Lab 4) serving
  etl/                             the DAG steps: pipeline, validate, clean, warehouse, quality,
                                   snapshot; sql/warehouse.sql
  training/                        train, models, metrics, tracking (TrackedRun), lineage, reproduce, promote
  serving/                         Lab 4: api (ML service), llm_api, poller (outbox), forecast, online (Feast)
  monitoring/                      Lab 4: drift (Evidently CronJob), replay, hook (alert → Job), retrain
  agent/                           Lab 5: loop, tools, evaluate
configs/train.yaml                 split dates and hyperparameters
configs/rag.yaml                   corpus, chunking, retrieval, embedding models, LLM and prices
configs/agent.yaml                 Lab 5 agent: model, temperatures, tool allowlist, budget
feature_repo/                      Feast definitions (entity city, kyiv_state, alert_start_state)
k8s/                               Lab 4 manifests (kustomize): services, MLflow, CronJob, monitoring/, stretch/
prompts/                           versioned prompt files (answer, baseline, label); sha256 logged per run
data/eval/                         evaluation windows and reviewed labels (committed)
scripts/                           seeding, bad batch, Airflow helpers; bringup, k8s_images, k8s_deploy, k8s_forward
docker/, docker-compose.yml        local stack (Airflow, MLflow images, Postgres init); docker/{api,llm,jobs} Lab 4 images
data/raw.dvc, data/features.dvc,   data versions (contents live in the DVC remote)
  data/api.dvc, data/corpus.dvc
docs/design.md                     design document
tests/                             unit tests (no Docker needed): make test
```

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in |
|---|---|---|
| Repository reproducible from a clean clone | CI is green; `make setup` and `make lint` succeed on a fresh clone | Lab 1 |
| Design document exists and is current | [`docs/design.md`](docs/design.md) follows the template, every section filled or marked as an assumption | Lab 1 |
| Data versioned | `make data` retrieves the raw data on a clean clone with the checksums in [§1](#1-data-versioning) | Lab 2 |
| Pipeline idempotent | the same month run twice gives identical row counts, both pasted in [§2](#idempotency-the-same-interval-run-twice) | Lab 2 |
| Quality gate present | `make bad-batch` fails `quality_check` on purpose; output and screenshot in [§3](#3-quality-gate) | Lab 2 |
| Experiments tracked | every run in MLflow (http://localhost:5001) has params, metrics, `data_version` and `git_commit` ([§6](#6-experiment-tracking-and-the-registry)) | Lab 2 |
| Model registered with lineage | `kyiv-m1-start-risk@champion` / `kyiv-m2-duration@champion` tagged with data version and commit; `make reproduce` passes within the stated tolerance ([§6](#reproduce-a-registered-run)) | Lab 2 |
| LLM component evaluated | `make rag-eval-all` logs hit@k, MRR and answer F1 for three embedding models next to the rule and no-retrieval baselines, on 40 windows with hand-reviewed labels ([§7](#7-lab-3-llm-over-air-force-and-kyiv-monitor-posts)) | Lab 3 |
| Prompts versioned | prompts are files in [prompts/](prompts/); every run in `kyiv-llm-rag` carries `prompt_*_sha256`, `eval_set_sha256`, `data_version` (corpus) and `git_commit` | Lab 3 |
| Cost and latency recorded | every LLM run logs tokens (input, output, thinking), `cost_usd`, `cost_usd_per_call` and latency p50 / p95 over 40 calls ([§7](#results-mlflow-experiment-kyiv-llm-rag-commit-3039de4)) | Lab 3 |
| Model served with health checks | two images tagged with the commit (`/health` shows it); readiness fails with a missing model and the pod gets no traffic, output in [§8](#a-missing-model-keeps-the-pod-out-of-traffic) | Lab 4 |
| Model loaded by registry alias | `champion` moved v7 → v6 → v7 with `make promote` + rollout restart, same image ([§8](#promotion-is-an-alias-move-not-a-rebuild)) | Lab 4 |
| Monitoring live | Grafana dashboard over ≥ 2 drift windows plus serving and poller panels; Prometheus rules for drift, quality, freshness, API and poller ([§8](#lab-4-monitoring-and-alerts)) | Lab 4 |
| Drift alert reaches a human | documented shift replayed through `/predict` fires `DriftWatchedFeature` → Slack; threshold justified with measured false-alarm and detection rates ([§8](#lab-4-monitoring-and-alerts)) | Lab 4 |
| One-command bring-up | `make k8s-up` from a clean clone, timed ([§8](#one-command-bring-up)) | Lab 4 |
| Agent bounded, traced and evaluated | allowlist enforced in code, 6-turn budget with a budget-ended trace from an injected error, 13 tasks (incl. 3 refusals) run twice at temperature 0 and once at 0.7, every run traced in MLflow `kyiv-agent` ([§9](#9-lab-5-a-bounded-agent-over-the-serving-stack)) | Lab 5 |
