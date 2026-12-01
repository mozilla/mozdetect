# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
import logging
import pandas

from datetime import datetime
from google.cloud import bigquery


LABELED_METRIC_TYPES = {"labeled_timing_distribution", "labeled_memory_distribution"}

logger = logging.getLogger("TelemetryQuery")


class BigQueryClient:
    client = None

    def __init__(self, project="moz-fx-data-bq-performance"):
        if BigQueryClient.client is None:
            BigQueryClient.initialize_bq_client(project)

    @classmethod
    def initialize_bq_client(cls, project="moz-fx-data-bq-performance"):
        BigQueryClient.client = bigquery.Client(project)


def get_years_to_query():
    current_year = datetime.now().year
    next_year = current_year + 1
    previous_year = current_year - 1
    return previous_year, current_year, next_year


def _get_android_metric_table(probe, from_build_date=None, label=None):
    previous_year, current_year, next_year = get_years_to_query()

    job = BigQueryClient.client.query(
        f"""
        SELECT *
        FROM
            moz-fx-data-shared-prod.glam_etl.glam_fenix_nightly_aggregates
        WHERE
            metric = '{probe}'
            AND ping_type = 'metrics'
            AND os = 'Android'
            AND build_id != '*'
            {_get_time_filter(from_build_date)}
            {_get_label_filter(label)}
        ORDER BY build_id
    """
    )
    return job.to_dataframe()


def _get_os_filter(os, column="os"):
    return "" if os.lower() == "all" else f"AND {column} = '{os}'"


def _get_label_filter(label):
    return "" if label is None else f"AND metric_key = '{label}'"


def _get_time_filter(from_build_date):
    if from_build_date:
        return f"""
            AND build_date >= '{from_build_date}'
        """

    previous_year, current_year, next_year = get_years_to_query()
    return f"""
            AND (
                build_id like '{previous_year}%'
                OR build_id like '{current_year}%'
                OR build_id like '{next_year}%'
            )
    """


def _get_non_fog_desktop_metric_table(probe, process, os, label=None):
    job = BigQueryClient.client.query(
        f"""
        SELECT *
        FROM
            moz-fx-data-shared-prod.glam_etl.glam_desktop_nightly_aggregates
        WHERE
            metric = '{probe}'
            AND process = "{process}"
            {_get_os_filter(os)}
            AND build_id != "*"
            {_get_time_filter(None)}
            {_get_label_filter(label)}
        ORDER BY build_id
    """
    )

    return job.to_dataframe()


def _get_fog_desktop_metric_table(probe, os, from_build_date=None, label=None):
    previous_year, current_year, next_year = get_years_to_query()
    job = BigQueryClient.client.query(
        f"""
        SELECT *
        FROM
            moz-fx-data-shared-prod.glam_etl.glam_fog_nightly_aggregates
        WHERE
            metric = '{probe}'
            AND ping_type = "*"
            AND build_id != "*"
            {_get_os_filter(os)}
            {_get_time_filter(from_build_date)}
            {_get_label_filter(label)}
        ORDER BY build_id
    """
    )
    return job.to_dataframe()


def get_metric_labels(probe, os, project="mozdata"):
    """Returns the list of labels for a labeled FOG metric probe.

    :param str probe: The probe name to query labels for.
    :param str os: The OS to filter by, or "all" for no filter.
    :param str project: The BigQuery project to use.

    :return list: A sorted list of label strings for the probe.
    """
    BigQueryClient(project=project)

    job = BigQueryClient.client.query(
        f"""
        SELECT DISTINCT metric_key
        FROM moz-fx-data-shared-prod.glam_etl.glam_fog_nightly_aggregates
        WHERE
            metric = '{probe}'
            AND build_id != '*'
            AND metric_key != ''
            AND build_date >= FORMAT_DATE('%Y-%m-%d', DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY))
            AND ping_type = '*'
            {_get_os_filter(os)}
        ORDER BY metric_key
    """
    )
    return [row.metric_key for row in job.result()]


def get_event_metric_tables(probe, extra_keys, os, project="mozdata", from_build_date=None):
    """Returns the per-build histograms of the quantity extra keys of an event probe.

    Events aren't aggregated in GLAM, so the values of each extra key are bucketed
    here instead (8 buckets per power of 2, like Glean's timing distributions). The
    tables have the same shape as the ones from `get_metric_table` so that they can
    be used with a `TelemetryTimeSeries`, and the telemetry detectors. Only Firefox
    desktop nightly data is available.

    :param str probe: The Glean name of the event, e.g. "smart_window.time_to_first_character".
    :param list extra_keys: The extra keys of type quantity to get the data of.
    :param str os: The OS to filter by, or "all" for no filter.
    :param str project: The BigQuery project to use.
    :param str from_build_date: The date to get data from. Defaults to the last 90 days.

    :return dict: A table for each of the extra keys that have data.
    """
    BigQueryClient(project=project)

    category, _, name = probe.rpartition(".")
    since = "TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 90 DAY)"
    if from_build_date:
        since = f"TIMESTAMP('{from_build_date}')"
    values = ", ".join(
        f"STRUCT('{key}' AS extra_key, LAX_INT64(event_extra.{key}) AS value)" for key in extra_keys
    )

    logger.debug("Running query...")
    job = BigQueryClient.client.query(
        f"""
        SELECT
            client_info.app_build AS build_id,
            extra_key,
            IF(
                value < 1, 0, CAST(ROUND(POW(2, FLOOR(LOG(value, 2) * 8) / 8)) AS INT64)
            ) AS bin,
            COUNT(*) AS count
        FROM
            moz-fx-data-shared-prod.firefox_desktop.events_stream,
            UNNEST([{values}])
        WHERE
            submission_timestamp >= {since}
            AND client_info.app_build >= FORMAT_TIMESTAMP('%Y%m%d', {since})
            AND event_category = '{category}'
            AND event_name = '{name}'
            AND normalized_channel = 'nightly'
            {_get_os_filter(os, column="normalized_os")}
            AND value IS NOT NULL
        GROUP BY build_id, extra_key, bin
    """
    )

    tables = {}
    for extra_key, counts in job.to_dataframe().groupby("extra_key"):
        # Every build needs to have all the bins, like the GLAM histograms do
        histograms = (
            counts.pivot(index="build_id", columns="bin", values="count").fillna(0).astype(int)
        )
        tables[extra_key] = pandas.DataFrame(
            {
                "build_id": histograms.index,
                "non_norm_histogram": [row.to_json() for _, row in histograms.iterrows()],
            }
        )
    return tables


def get_metric_table(
    probe,
    os,
    process=None,
    android=False,
    use_fog=True,
    project="mozdata",
    from_build_date=None,
    label=None,
):
    BigQueryClient(project=project)

    if os.lower() == "android" and not android:
        android = True

    logger.debug("Running query...")
    if android:
        result = _get_android_metric_table(probe, from_build_date=from_build_date, label=label)
    elif not use_fog:
        if process is None:
            raise ValueError("Missing process argument for non-fog telemetry probes.")
        if from_build_date:
            raise ValueError("Cannot use from_build_date with non-FOG data.")
        result = _get_non_fog_desktop_metric_table(probe, process, os, label=label)
    else:
        result = _get_fog_desktop_metric_table(
            probe, os, from_build_date=from_build_date, label=label
        )

    if label is None and not result.empty:
        metric_types = set(result["metric_type"].unique())
        if metric_types & LABELED_METRIC_TYPES:
            raise ValueError(
                f"'{probe}' is a labeled metric (type: {metric_types & LABELED_METRIC_TYPES}). "
                "Please provide a label using the `label` parameter."
            )

    return result
