import mozdetect

from mozdetect.telemetry_query import get_event_metric_tables

PROBE = "smart_window.time_to_first_character"
# The extra keys of the event that are of type quantity
EXTRA_KEYS = ["turn_index", "context_message_count", "context_length", "latency"]
OS = "Windows"
FROM_BUILD_DATE = "2026-10-20"

ts_detectors = mozdetect.get_timeseries_detectors()
cdf_ts_detector = ts_detectors["cdf_squared"]

print("Querying for data...")
tables = get_event_metric_tables(PROBE, EXTRA_KEYS, OS, from_build_date=FROM_BUILD_DATE)

for extra_key, data in tables.items():
    print(f"\nRunning detections for extra key: {extra_key}")
    timeseries = mozdetect.TelemetryTimeSeries(data)
    ts_detector = cdf_ts_detector(timeseries)
    for detection in ts_detector.detect_changes():
        print(f"  {detection.location}")
