# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

import json

import pandas
import pytest
from unittest import mock

from mozdetect.data import TelemetryTimeSeries
from mozdetect.telemetry_query import get_event_metric_tables, get_metric_table


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_fog(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Windows", use_fog=True)

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "os = 'Windows'" in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_fog_all_platforms(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "All", use_fog=True)

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "AND os" not in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_non_fog(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Windows", process="content", use_fog=False)

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "os = 'Windows'" in query
    assert "glam_desktop_nightly_aggregates" in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient", new=mock.MagicMock())
def test_telemetry_query_non_fog_missing_process():
    with pytest.raises(ValueError):
        get_metric_table("fake_probe", "Windows", use_fog=False)


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_android(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Android", android=True)

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "os = 'Android'" in query
    assert "glam_fenix_nightly_aggregates" in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_android_missing_flag(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Android")

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "os = 'Android'" in query
    assert "glam_fenix_nightly_aggregates" in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_fog_from_build_date(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Windows", use_fog=True, from_build_date="2025-01-01 00:00:00")

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "2025-01-01 00:00:00" in query
    assert "build_date >=" in query
    assert "build_id like" not in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_fog_no_from_build_date_uses_year_filter(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Windows", use_fog=True)

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "build_id like" in query
    assert "PARSE_DATETIME" not in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_telemetry_query_android_from_build_date(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client

    get_metric_table("fake_probe", "Android", from_build_date="2025-06-15 00:00:00")

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "fake_probe" in query
    assert "glam_fenix_nightly_aggregates" in query
    assert "2025-06-15 00:00:00" in query
    assert "build_date >=" in query
    assert "build_id like" not in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient", new=mock.MagicMock())
def test_telemetry_query_non_fog_from_build_date_raises():
    with pytest.raises(ValueError):
        get_metric_table(
            "fake_probe",
            "Windows",
            process="content",
            use_fog=False,
            from_build_date="2025-01-01 00:00:00",
        )


def _mock_event_counts(mocked_client):
    """Sets the bucketed counts the event query returns: (build, extra key, bin, count)."""
    mocked_client.query.return_value.to_dataframe.return_value = pandas.DataFrame(
        [
            ("20250101095000", "latency", 1024, 3),
            ("20250101095000", "latency", 2048, 1),
            ("20250102095000", "latency", 2048, 2),
            ("20250102095000", "latency", 4096, 5),
            ("20250101095000", "turn_index", 0, 4),
        ],
        columns=["build_id", "extra_key", "bin", "count"],
    )


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_event_metric_tables_query(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client
    _mock_event_counts(mocked_client)

    get_event_metric_tables(
        "fake.category.fake_event",
        ["latency", "turn_index"],
        "Windows",
        from_build_date="2025-01-01",
    )

    assert len(mocked_client.query.call_args_list) == 1

    query = mocked_client.query.call_args_list[0][0][0]
    assert "firefox_desktop.events_stream" in query
    assert "event_category = 'fake.category'" in query
    assert "event_name = 'fake_event'" in query
    assert "event_extra.latency" in query
    assert "event_extra.turn_index" in query
    assert "normalized_os = 'Windows'" in query
    assert "submission_timestamp >= TIMESTAMP('2025-01-01')" in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_event_metric_tables_query_defaults(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client
    _mock_event_counts(mocked_client)

    get_event_metric_tables("fake_category.fake_event", ["latency"], "All")

    query = mocked_client.query.call_args_list[0][0][0]
    assert "AND normalized_os" not in query
    assert "INTERVAL 90 DAY" in query


@mock.patch("mozdetect.telemetry_query.BigQueryClient")
def test_event_metric_tables_histograms(mocked_bq_client):
    mocked_client = mock.MagicMock()
    mocked_bq_client.client = mocked_client
    _mock_event_counts(mocked_client)

    tables = get_event_metric_tables(
        "fake_category.fake_event", ["latency", "turn_index", "no_data"], "Windows"
    )

    # Only the extra keys with data get a table
    assert sorted(tables) == ["latency", "turn_index"]

    # One row per build, with all the bins of the extra key in each of them
    latency = tables["latency"]
    assert list(latency["build_id"]) == ["20250101095000", "20250102095000"]
    assert [json.loads(histogram) for histogram in latency["non_norm_histogram"]] == [
        {"1024": 3, "2048": 1, "4096": 0},
        {"1024": 0, "2048": 2, "4096": 5},
    ]
    assert json.loads(tables["turn_index"]["non_norm_histogram"].iloc[0]) == {"0": 4}

    # The tables can be used as telemetry timeseries
    timeseries = TelemetryTimeSeries(latency)
    by_day = timeseries.get_cumulative_by_day()
    assert by_day.groupby("date")["count"].sum().tolist() == [4, 7]
