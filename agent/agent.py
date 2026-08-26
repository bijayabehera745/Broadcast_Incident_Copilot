"""
Broadcast Incident Copilot - Agent Tools

Tool 1 of 4: fetch_grafana_metrics
Responsibility: ONLY talks to Grafana's API. No detection logic here.
"""

import os
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()  # must run before any os.environ[...] reads below

GRAFANA_URL = os.environ["GRAFANA_URL"]
GRAFANA_API_TOKEN = os.environ["GRAFANA_API_TOKEN"]
PROMETHEUS_DATASOURCE_UID = "ffv98xm32fzlsf"


def fetch_grafana_metrics(metric_name: str, time_range_minutes: int = 5) -> list[tuple[datetime, float]]:
    """
    Fetch a time series for a given metric from Grafana (backed by Prometheus).

    Args:
        metric_name: The Prometheus metric name to query (e.g. "stream_bitrate_kbps").
        time_range_minutes: How many minutes of history to fetch, ending now.

    Returns:
        A list of (timestamp, value) tuples, ordered oldest to newest.
        Returns an empty list if no data is found for this metric/range.
    """
    headers = {
        "Authorization": f"Bearer {GRAFANA_API_TOKEN}",
        "Content-Type": "application/json",
    }

    body = {
        "queries": [
            {
                "refId": "A",
                "datasource": {"uid": PROMETHEUS_DATASOURCE_UID},
                "expr": metric_name,
                "range": True,
                "intervalMs": 5000,
                "maxDataPoints": 500,
            }
        ],
        "from": f"now-{time_range_minutes}m",
        "to": "now",
    }

    response = requests.post(
        f"{GRAFANA_URL}/api/ds/query",
        headers=headers,
        json=body,
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()

    frames = payload["results"]["A"].get("frames", [])
    if not frames:
        # Metric doesn't exist yet, or no data in this time range.
        return []

    values = frames[0]["data"]["values"]
    timestamps_ms = values[0]
    metric_values = values[1]

    # Zip the two parallel arrays together and convert ms -> datetime.
    series = [
        (datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc), val)
        for ts_ms, val in zip(timestamps_ms, metric_values)
    ]

    return series


# ---------------------------------------------------------------------------
# Tool 2: detect_anomalies
# ---------------------------------------------------------------------------
# Per-metric config: which checks apply, and SLA bounds where relevant.
# This is the single visible place encoding our Day 2 spec — flip a flag
# here to run the later ablation study, no logic changes needed.
METRIC_CHECK_CONFIG = {
    "stream_bitrate_kbps": {
        "sustained": True,
        "rate_of_change": False,
        "contextual_baseline": True,
        "sla": {"min": 2000},
    },
    "cdn_latency_ms": {
        "sustained": True,
        "rate_of_change": True,
        "contextual_baseline": True,
        "sla": None,
    },
    "encoder_health_pct": {
        "sustained": True,
        "rate_of_change": True,
        "contextual_baseline": False,
        "sla": {"min": 50},
    },
    "frame_drop_rate": {
        "sustained": True,
        "rate_of_change": False,
        "contextual_baseline": False,
        "sla": None,
    },
    "audio_sync_offset_ms": {
        "sustained": True,
        "rate_of_change": True,
        "contextual_baseline": False,
        "sla": {"min": -100, "max": 100},
    },
}

SUSTAINED_MIN_CONSECUTIVE = 3      # 3 samples @ 5s scrape = 15s
SUSTAINED_THRESHOLD_STD = 3.0
RATE_OF_CHANGE_WINDOW = 5          # 5 samples = 25s
RATE_OF_CHANGE_THRESHOLD_STD = 2.5


def _sustained_deviation(values: list[float]) -> bool:
    """
    Flags True if the last SUSTAINED_MIN_CONSECUTIVE samples are all
    statistical outliers relative to a BASELINE computed only from the
    samples BEFORE the test window - not the whole series. Comparing
    against a baseline that already includes the incident lets the
    anomaly contaminate its own yardstick (mean/std get dragged toward
    it), masking exactly the thing we're trying to catch.
    """
    if len(values) < SUSTAINED_MIN_CONSECUTIVE + 1:
        return False  # not enough data to judge a "run" yet

    baseline = values[:-SUSTAINED_MIN_CONSECUTIVE]
    recent = values[-SUSTAINED_MIN_CONSECUTIVE:]

    mean = sum(baseline) / len(baseline)
    variance = sum((v - mean) ** 2 for v in baseline) / len(baseline)
    std = variance ** 0.5

    if std == 0:
        # Flat baseline (no variance) - any real move away from it counts.
        # Guard against float noise with a small relative epsilon.
        epsilon = max(1e-9, 0.01 * abs(mean))
        return all(abs(v - mean) > epsilon for v in recent)

    return all(abs(v - mean) > SUSTAINED_THRESHOLD_STD * std for v in recent)


def _rate_of_change(values: list[float]) -> bool:
    """
    Flags True if the slope over the last RATE_OF_CHANGE_WINDOW samples
    is much steeper than the BASELINE's typical sample-to-sample change -
    computed from the portion before the test window, for the same
    contamination reason as _sustained_deviation above.
    """
    if len(values) < RATE_OF_CHANGE_WINDOW + 2:
        return False

    slope = (values[-1] - values[-RATE_OF_CHANGE_WINDOW]) / RATE_OF_CHANGE_WINDOW

    baseline = values[:-RATE_OF_CHANGE_WINDOW]
    if len(baseline) < 2:
        return False

    diffs = [baseline[i] - baseline[i - 1] for i in range(1, len(baseline))]
    diff_mean = sum(diffs) / len(diffs)
    diff_variance = sum((d - diff_mean) ** 2 for d in diffs) / len(diffs)
    diff_std = diff_variance ** 0.5

    if diff_std == 0:
        epsilon = max(1e-9, 0.01 * abs(diff_mean)) if diff_mean != 0 else 1e-9
        return abs(slope) > epsilon

    return abs(slope) > RATE_OF_CHANGE_THRESHOLD_STD * diff_std


def _sla_violation(latest_value: float, sla_config: dict | None) -> bool:
    """Flags True if the latest value breaches a hard, history-independent SLA bound."""
    if sla_config is None:
        return False
    if "min" in sla_config and latest_value < sla_config["min"]:
        return True
    if "max" in sla_config and latest_value > sla_config["max"]:
        return True
    return False


def detect_anomalies(metric_name: str, series: list[tuple[datetime, float]]) -> dict:
    """
    Run the applicable analyst-grade checks for a single metric's series.

    Args:
        metric_name: Which metric this series belongs to (looked up in METRIC_CHECK_CONFIG).
        series: Output of fetch_grafana_metrics - list of (timestamp, value) tuples.

    Returns:
        A dict of flags for this metric. Does NOT decide severity or
        correlate across metrics - that's correlate_anomalies' job.
        contextual_anomaly is None when there isn't enough historical
        data yet to evaluate it (a known current limitation, see README).
    """
    config = METRIC_CHECK_CONFIG[metric_name]
    values = [v for _, v in series]

    if not values:
        return {
            "metric_name": metric_name,
            "sustained_anomaly": False,
            "rate_of_change_anomaly": False,
            "contextual_anomaly": None,
            "sla_violation": False,
            "latest_value": None,
            "latest_timestamp": None,
        }

    latest_value = values[-1]
    latest_timestamp = series[-1][0]

    return {
        "metric_name": metric_name,
        "sustained_anomaly": _sustained_deviation(values) if config["sustained"] else False,
        "rate_of_change_anomaly": _rate_of_change(values) if config["rate_of_change"] else False,
        # Not yet computed - needs seeded historical data per hour-of-day bucket.
        "contextual_anomaly": None if config["contextual_baseline"] else False,
        "sla_violation": _sla_violation(latest_value, config["sla"]),
        "latest_value": latest_value,
        "latest_timestamp": latest_timestamp,
    }


# ---------------------------------------------------------------------------
# Tool 3: correlate_anomalies
# ---------------------------------------------------------------------------
def correlate_anomalies(anomaly_results: list[dict]) -> dict:
    """
    Take detect_anomalies() outputs for all 5 metrics (same time window)
    and produce a single incident-level severity, per our Day 2 rules:

      CRITICAL: any SLA violation, OR 3+ metrics flagged
      WARNING:  2 metrics flagged, no SLA violation
      INFO:     1 metric flagged, no SLA violation
      OK:       0 metrics flagged

    A metric counts as "flagged" if any of its non-SLA checks fired
    (sustained_anomaly OR rate_of_change_anomaly OR contextual_anomaly).
    SLA violations are tracked separately and always force CRITICAL,
    regardless of how many other metrics are flagged.

    Args:
        anomaly_results: list of dicts, each the output of detect_anomalies()
                          for one metric, all covering the same time window.

    Returns:
        {
            "severity": "CRITICAL" | "WARNING" | "INFO" | "OK",
            "flagged_metrics": [metric_name, ...],
            "sla_violations": [metric_name, ...],
            "details": anomaly_results,  # pass-through for the report generator
        }
    """
    flagged_metrics = []
    sla_violations = []

    for result in anomaly_results:
        is_flagged = (
            result["sustained_anomaly"]
            or result["rate_of_change_anomaly"]
            or bool(result["contextual_anomaly"])  # None -> False safely
        )
        if is_flagged:
            flagged_metrics.append(result["metric_name"])
        if result["sla_violation"]:
            sla_violations.append(result["metric_name"])

    if sla_violations or len(flagged_metrics) >= 3:
        severity = "CRITICAL"
    elif len(flagged_metrics) == 2:
        severity = "WARNING"
    elif len(flagged_metrics) == 1:
        severity = "INFO"
    else:
        severity = "OK"

    return {
        "severity": severity,
        "flagged_metrics": flagged_metrics,
        "sla_violations": sla_violations,
        "details": anomaly_results,
    }


# ---------------------------------------------------------------------------
# Tool 4: generate_incident_report
# ---------------------------------------------------------------------------
# This is the ONLY tool that calls Gemini. Everything it needs to reason
# about has already been computed deterministically by tools 1-3 - its job
# is turning structured data into clear, actionable prose, not doing math.
from google import genai

_genai_client = genai.Client(
    vertexai=True,
    project=os.environ["GOOGLE_CLOUD_PROJECT"],
    location=os.environ["GOOGLE_CLOUD_LOCATION"],
)

REPORT_PROMPT_TEMPLATE = """You are a broadcast engineering assistant paging an on-call engineer during a live stream.

Given this correlated anomaly data, respond with exactly these four sections:
TITLE: a one-line incident title
SEVERITY: {severity}
LIKELY ROOT CAUSE: your best diagnosis, referencing the specific metrics involved
RECOMMENDED ACTION: a specific, immediate action the engineer should take

Be concise and specific, as if every second of explanation delays the fix.

Correlated anomaly data:
{data}
"""


def generate_incident_report(correlation_result: dict) -> str:
    """
    Turn a correlate_anomalies() result into a human-readable incident report.

    Args:
        correlation_result: Output of correlate_anomalies().

    Returns:
        A formatted incident report string, or a fixed "no incident" message
        when severity is OK (no Gemini call is made in that case, to avoid
        spending API credits on a non-event).
    """
    if correlation_result["severity"] == "OK":
        return "No incident. All monitored metrics within normal range."

    prompt = REPORT_PROMPT_TEMPLATE.format(
        severity=correlation_result["severity"],
        data=correlation_result,
    )

    response = _genai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text




if __name__ == "__main__":
    result = fetch_grafana_metrics("up", time_range_minutes=5)
    print(f"Got {len(result)} points")
    for ts, val in result[:3]:
        print(ts, val)

    # detect_anomalies can't be tested against live data yet - our real 5
    # metrics don't exist until the simulator is built. Testing here with
    # a hand-built fake series for encoder_health_pct: healthy, then a
    # sharp sustained crash in the last 3 samples (mimics our "encoder
    # crash" scenario).
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    fake_series = [(now - timedelta(seconds=5 * i), 98.0) for i in range(10, 3, -1)]
    fake_series += [(now - timedelta(seconds=5 * i), 15.0) for i in range(3, 0, -1)]

    print("\ndetect_anomalies test (encoder_health_pct, simulated crash):")
    encoder_result = detect_anomalies("encoder_health_pct", fake_series)
    print(encoder_result)

    # correlate_anomalies test: one CRITICAL metric (SLA violation) alongside
    # healthy metrics that never trigger any check -> should force CRITICAL
    # even though only 1 metric is actually flagged.
    healthy_series = [(now - timedelta(seconds=5 * i), 5000.0) for i in range(10, 0, -1)]
    bitrate_result = detect_anomalies("stream_bitrate_kbps", healthy_series)

    print("\ncorrelate_anomalies test (1 SLA violation + 1 healthy metric):")
    print(correlate_anomalies([encoder_result, bitrate_result]))

    print("\ncorrelate_anomalies test (all healthy -> OK):")
    print(correlate_anomalies([bitrate_result, bitrate_result]))