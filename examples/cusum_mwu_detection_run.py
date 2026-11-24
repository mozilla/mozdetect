# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
"""Runs the cusum-mwu change detection over a Perfherder series from production.

Find a signature to analyze:

    python examples/treeherder_query_run.py --project autoland --list --suite speedometer3

Then detect the changes in it:

    python examples/cusum_mwu_detection_run.py --project autoland --signature <hash or id>
"""
import argparse

import mozdetect

from mozdetect.treeherder_query import DEFAULT_SERVER, get_signature_table

# The technique looks up to 24 pushes either side of a change, so it wants a
# longer stretch of history than a couple of weeks.
DEFAULT_DAYS = 60


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        required=True,
        help="Repository the series belongs to, e.g. autoland",
    )
    parser.add_argument(
        "--signature",
        required=True,
        help="Signature hash (or signature ID) of the series to analyze",
    )
    parser.add_argument(
        "--framework",
        type=int,
        help="Framework ID, to pick between signatures sharing a hash",
    )
    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER,
        help=f"Treeherder server to read from (default: {DEFAULT_SERVER})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"How many days of data to analyze (default: {DEFAULT_DAYS})",
    )
    parser.add_argument(
        "--use-replicates",
        action="store_true",
        help="Compare the replicates of the pushes, rather than one value per push",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # One row per data point rather than per push, so the detector can tell
    # which replicates belong to which run of a push.
    series = get_signature_table(
        args.project,
        args.signature,
        framework=args.framework,
        days=args.days,
        server=args.server,
        per_push=False,
    )

    timeseries = mozdetect.TreeherderTimeSeries(series)
    metadata = timeseries.metadata
    print(
        f"{metadata.get('name') or metadata['signature_hash']} on {metadata['platform']} "
        f"({metadata['repository_name']}, framework {metadata['framework_id']}): "
        f"{series['push_id'].nunique()} pushes over {args.days} days"
    )

    detector = mozdetect.get_timeseries_detectors("ci")["cusum-mwu"](timeseries)
    detections = detector.detect_changes(use_replicates=args.use_replicates)

    print(f"{len(detections)} change(s) detected")
    for detection in detections:
        info = detection.optional_detection_info
        print(
            f"  {info['timestamp']} {detection.location} {info['change']}: "
            f"{detection.previous_value:.2f} -> {detection.new_value:.2f} "
            f"({info['delta_percentage']:+.2f}%), p={detection.confidence:.2g}, "
            f"{info['base_count']} vs {info['new_count']} values"
        )


if __name__ == "__main__":
    main()
