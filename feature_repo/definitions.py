# Feature serving for the online paths (alert poller, forecast_6h, the Lab 5 agent).
# Offline = the warehouse feature tables built by alerts_etl (training reads their DVC snapshot);
# online = rows pushed by the serving paths, computed with the same kyiv_alerts.features code.
from datetime import timedelta

from feast import Entity, FeatureView, Field, PushSource, ValueType
from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import (
    PostgreSQLSource,
)
from feast.types import Float64

from kyiv_alerts.serving.online import ALERT_START_STATE, KYIV_STATE

city = Entity(name="city", join_keys=["city"], value_type=ValueType.STRING,
              description="the forecast target; one row: kyiv")  # fmt: skip

kyiv_state_batch = PostgreSQLSource(
    name="kyiv_state_batch",
    query="SELECT 'kyiv' AS city, issue_time AS event_timestamp, "
    + ", ".join(f"{f}::float8 AS {f}" for f in KYIV_STATE)
    + " FROM features.m1_hourly WHERE lead = 0 AND feature_version = 'v3'",
    timestamp_field="event_timestamp",
)
alert_start_batch = PostgreSQLSource(
    name="alert_start_batch",
    query="SELECT 'kyiv' AS city, alert_start AS event_timestamp, "
    + ", ".join(f"{f}::float8 AS {f}" for f in ALERT_START_STATE)
    + " FROM features.m2_alert WHERE feature_version = 'v3'",
    timestamp_field="event_timestamp",
)
kyiv_state_push = PushSource(name="kyiv_state_push", batch_source=kyiv_state_batch)
alert_start_push = PushSource(name="alert_start_push", batch_source=alert_start_batch)

kyiv_state = FeatureView(
    name="kyiv_state",
    entities=[city],
    ttl=timedelta(hours=7),  # one 6-hour issue cycle + slack: a missed run reads as missing
    schema=[Field(name=f, dtype=Float64) for f in KYIV_STATE],
    source=kyiv_state_push,
    tags={"model": "kyiv-m1-start-risk", "as_of": "issue time"},
)
alert_start_state = FeatureView(
    name="alert_start_state",
    entities=[city],
    ttl=timedelta(days=1),
    schema=[Field(name=f, dtype=Float64) for f in ALERT_START_STATE],
    source=alert_start_push,
    tags={"model": "kyiv-m2-duration", "as_of": "Kyiv alert start"},
)
