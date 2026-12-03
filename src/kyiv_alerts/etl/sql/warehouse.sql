-- Warehouse layout (database "warehouse"). Applied idempotently by every load.
CREATE SCHEMA IF NOT EXISTS dwh;
CREATE SCHEMA IF NOT EXISTS features;

-- Clean layer: one row per oblast alert episode (raion / hromada records merged).
CREATE TABLE IF NOT EXISTS dwh.alerts (
    batch_month   text             NOT NULL,
    oblast        text             NOT NULL,
    started_at    timestamptz      NOT NULL,
    finished_at   timestamptz      NOT NULL,
    duration_min  double precision NOT NULL,
    n_records     integer          NOT NULL,
    end_is_guess  boolean          NOT NULL,
    alert_level   text             NOT NULL DEFAULT '',  -- '', yellow (drones), red (missiles)
    source        text             NOT NULL,
    PRIMARY KEY (oblast, started_at)
);
ALTER TABLE dwh.alerts ADD COLUMN IF NOT EXISTS alert_level text NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS alerts_batch_month_idx ON dwh.alerts (batch_month);
CREATE INDEX IF NOT EXISTS alerts_started_at_idx ON dwh.alerts (started_at);

-- One row per batch: where it came from, what each cleaning rule did, gate result.
CREATE TABLE IF NOT EXISTS dwh.batch_audit (
    batch_month     text PRIMARY KEY,
    source          text,
    raw_key         text,
    raw_sha256      text,
    rows_raw        integer,
    rows_duplicate  integer,
    rows_unfinished integer,
    rows_bad_time   integer,
    rows_valid      integer,
    rows_merged     integer,
    rows_clean      integer,
    invalid_share   double precision,
    m1_rows         integer,
    m2_rows         integer,
    gate_passed     boolean,
    gate_report     jsonb,
    dag_run_id      text,
    regime          text,
    updated_at      timestamptz NOT NULL DEFAULT now()  -- audit metadata only, never a batch key
);
ALTER TABLE dwh.batch_audit ADD COLUMN IF NOT EXISTS regime text;

-- Feature layer. Labels sit next to features for training; serving ignores them.
CREATE TABLE IF NOT EXISTS features.m1_hourly (
    batch_month                  text             NOT NULL,
    hour_start                   timestamptz      NOT NULL,
    issue_time                   timestamptz      NOT NULL,
    hour_local                   integer          NOT NULL,
    lead                         integer          NOT NULL,
    issue_slot                   integer          NOT NULL,
    weekday                      integer          NOT NULL,
    kyiv_rate_same_hour_30d      double precision NOT NULL,
    kyiv_alert_min_prev_12h      double precision NOT NULL,
    days_since_long_alert        double precision NOT NULL,
    kyiv_under_alert_at_issue    integer          NOT NULL,
    neighbours_under_alert_at_issue integer          NOT NULL,
    neighbour_starts_prev_12h       integer          NOT NULL,
    label_start                  integer          NOT NULL,
    feature_version              text             NOT NULL,
    PRIMARY KEY (hour_start, feature_version)
);
CREATE INDEX IF NOT EXISTS m1_batch_month_idx ON features.m1_hourly (batch_month);

CREATE TABLE IF NOT EXISTS features.m2_alert (
    batch_month                  text             NOT NULL,
    alert_start                  timestamptz      NOT NULL,
    alert_end                    timestamptz      NOT NULL,
    start_hour_local             integer          NOT NULL,
    is_night                     integer          NOT NULL,
    weekday                      integer          NOT NULL,
    neighbours_under_alert_at_start integer          NOT NULL,
    neighbour_starts_prev_60m       integer          NOT NULL,
    oblasts_started_prev_5m         integer          NOT NULL,
    min_since_kyivska_start      double precision NOT NULL,
    min_since_prev_kyiv_end      double precision NOT NULL,
    prev_kyiv_duration_min       double precision NOT NULL,
    kyiv_alerts_prev_7d          integer          NOT NULL,
    duration_min                 double precision NOT NULL,
    label_valid                  boolean          NOT NULL,
    feature_version              text             NOT NULL,
    PRIMARY KEY (alert_start, feature_version)
);
CREATE INDEX IF NOT EXISTS m2_batch_month_idx ON features.m2_alert (batch_month);

-- Telegram posts from the DAG ingest_telegram. First-seen text is kept (an edit made after a
-- forecast must not leak into its features); raw_key points at the immutable lake file.
CREATE SCHEMA IF NOT EXISTS telegram;

CREATE TABLE IF NOT EXISTS telegram.posts (
    post_id     text        PRIMARY KEY,
    channel     text        NOT NULL,
    id          bigint      NOT NULL,
    posted_at   timestamptz NOT NULL,
    text        text        NOT NULL,
    views       text        NOT NULL,
    raw_key     text        NOT NULL,
    loaded_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS posts_channel_id_idx ON telegram.posts (channel, id);
CREATE INDEX IF NOT EXISTS posts_posted_at_idx ON telegram.posts (posted_at);

-- Lab 4 serving. Every /v1/predict request row, for drift and quality monitoring:
-- event_time is the alert start (M2) or forecast hour (M1) that labels are joined on later.
CREATE SCHEMA IF NOT EXISTS monitoring;

CREATE TABLE IF NOT EXISTS monitoring.requests (
    request_id    uuid        NOT NULL,
    row_n         integer     NOT NULL,
    ts            timestamptz NOT NULL DEFAULT now(),
    endpoint      text        NOT NULL,
    model         text        NOT NULL,
    model_version text        NOT NULL,
    source        text        NOT NULL,
    event_time    timestamptz,
    features      jsonb       NOT NULL,
    prediction    jsonb       NOT NULL,
    PRIMARY KEY (request_id, row_n)
);
CREATE INDEX IF NOT EXISTS requests_endpoint_ts_idx ON monitoring.requests (endpoint, ts);

-- Alert poller: oblast state from alerts.in.ua active.json and the transactional outbox.
-- The state change and its event are written in one transaction, so no start is lost or
-- doubled; the worker handles each event once (event_id is the idempotency key).
CREATE SCHEMA IF NOT EXISTS live;

CREATE TABLE IF NOT EXISTS live.alerts (
    oblast      text        NOT NULL,
    started_at  timestamptz NOT NULL,
    finished_at timestamptz,
    seen_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (oblast, started_at)
);
CREATE UNIQUE INDEX IF NOT EXISTS live_alerts_open_idx ON live.alerts (oblast)
    WHERE finished_at IS NULL;

CREATE TABLE IF NOT EXISTS live.outbox (
    event_id        text        PRIMARY KEY,
    kind            text        NOT NULL,   -- alert_started / alert_ended
    oblast          text        NOT NULL,
    alert_start     timestamptz NOT NULL,   -- the episode the event belongs to
    event_time      timestamptz NOT NULL,   -- start or end time
    created_at      timestamptz NOT NULL DEFAULT now(),
    attempts        integer     NOT NULL DEFAULT 0,
    next_attempt_at timestamptz NOT NULL DEFAULT now(),
    processed_at    timestamptz,
    status          text        NOT NULL DEFAULT 'pending',  -- pending / done / dead
    last_error      text
);
CREATE INDEX IF NOT EXISTS outbox_pending_idx ON live.outbox (next_attempt_at)
    WHERE status = 'pending';

-- Last successful poll per feed: forecast_6h refuses stale state (a green poller is not a fresh feed).
CREATE TABLE IF NOT EXISTS live.feed_status (
    feed         text        PRIMARY KEY,
    last_success timestamptz NOT NULL
);

CREATE SCHEMA IF NOT EXISTS serving;
CREATE SCHEMA IF NOT EXISTS feast;  -- Feast registry, online and offline store tables

-- M2 prediction made by the poller at each Kyiv start; ended_at arrives with the end event.
CREATE TABLE IF NOT EXISTS serving.m2_predictions (
    alert_start   timestamptz      PRIMARY KEY,
    p50_min       double precision NOT NULL,
    p90_min       double precision NOT NULL,
    model_version text             NOT NULL,
    features      jsonb            NOT NULL,
    predicted_at  timestamptz      NOT NULL DEFAULT now(),
    ended_at      timestamptz
);

-- forecast_6h: P(Kyiv alert starts) for the 6 hours after each issue time.
CREATE TABLE IF NOT EXISTS serving.m1_forecasts (
    issue_time    timestamptz      NOT NULL,
    hour_start    timestamptz      NOT NULL,
    lead          integer          NOT NULL,
    p_start       double precision NOT NULL,
    model_version text             NOT NULL,
    degraded      boolean          NOT NULL,
    created_at    timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (issue_time, hour_start)
);
