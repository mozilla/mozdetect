# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
"""Change detection by segmentation, confirmed with a Mann-Whitney U test.

A port of the change detection behind perfherder2's graphs
(https://github.com/mstange/perfherder2, `src/lib/graphs/changes.ts`).

Three stages:

    * **Propose** (`candidate_boundaries`). Binary segmentation: split the
      series at its sharpest CUSUM contrast, then do the same to both halves,
      until a stretch is too short or its sharpest split isn't sharp enough.
      Each stretch is scored against its own noise, so a small step next to a
      big one is still proposed.
    * **Confirm** (`find_changes`). Test every candidate with a rank test on
      the pushes either side of it, accept the strongest, make its index a
      wall that no later window may cross, and go round again.
    * **Locate** (`relocate_boundary`). Move the accepted index to the split
      with the cleanest rank separation, because a proposed cut comes from a
      difference of means and one bad push pulls it.

By default every push contributes one value to a comparison: the mean of its
runs' means when the table has one row per data point, and the mean of its
pooled replicates when it has one row per push (see `gather_pushes`). With
`use_replicates`, the replicates of the pushes either side of a candidate are
compared instead. Either way the windows are counted in pushes, and a change
is located on a push.

A change also has to reach `THRESHOLD_FRACTION` of the signature's own
`alert_threshold`, in percent or in the metric's own units depending on its
`alert_change_type`. A signature that sets no threshold is held to
Perfherder's default of 2%.

It's registered as a `ci` detector, so it's reached with::

    detector = mozdetect.get_timeseries_detectors("ci")["cusum-mwu"](timeseries)
    detections = detector.detect_changes()

where `timeseries` is a `TreeherderTimeSeries`. See
`examples/cusum_mwu_detection_run.py` for a script that runs it over a series
read from a Treeherder API server.
"""
import math

from bisect import bisect_left, bisect_right, insort
from dataclasses import asdict, dataclass

from mozdetect.detectors.cusum_mwu import (
    CHANGE_ALPHA,
    CusumMWUDetector,
    can_reach_alpha,
    cliffs_delta,
)
from mozdetect.helpers import mwu_stats
from mozdetect.timeseries_detectors.base import BaseTimeSeriesDetector
from mozdetect.timeseries_detectors.detection import Detection
from mozdetect.timeseries_detectors.mwu import ALERT_ABS

# How many pushes either side of a candidate the test looks at. 24 is
# Perfherder's own PERFHERDER_ALERTS_MAX_BACK_WINDOW.
WINDOW_PUSHES = 24

# Fewest pushes either side of a cut for it to be proposed, or tested. Smaller
# balanced pools can't reach CHANGE_ALPHA however cleanly they separate.
MIN_WINDOW_PUSHES = 6

# How sharp a split has to look, in units of the local noise, before it's
# worth testing. The largest CUSUM over n points of pure noise grows like
# sqrt(2 log n), which is 3.5 at n = 500.
CUSUM_THRESHOLD = 3.5

# The fraction of the signature's alerting threshold a change has to reach.
# Well below the bar Perfherder alerts at, so sub-threshold changes are still
# reported.
THRESHOLD_FRACTION = 0.25

# The threshold, in percent, of a signature that sets none
# (Treeherder's PERFHERDER_REGRESSION_THRESHOLD).
DEFAULT_ALERT_THRESHOLD = 2.0

# Scales a median absolute deviation to a standard deviation.
MAD_TO_SIGMA = 1.4826


@dataclass
class Push:
    """What the series recorded at one push: the replicates of each run."""

    location: object
    timestamp: object
    runs: list

    @property
    def value(self):
        """The push as one value: the mean of its runs' means."""
        return mwu_stats.mean([mwu_stats.mean(run) for run in self.runs])

    @property
    def trials(self):
        """Every replicate the push recorded."""
        return [trial for run in self.runs for trial in run]


@dataclass(frozen=True)
class Settings:
    """The settings of one detection run."""

    alpha: float = CHANGE_ALPHA
    window_pushes: int = WINDOW_PUSHES
    min_window_pushes: int = MIN_WINDOW_PUSHES
    cusum_threshold: float = CUSUM_THRESHOLD
    # The size a change has to reach: a percentage, or an amount in the
    # metric's own units.
    floor: float = DEFAULT_ALERT_THRESHOLD * THRESHOLD_FRACTION
    floor_is_absolute: bool = False


@dataclass(frozen=True)
class Candidate:
    """A proposed cut, and the stretch it was found in."""

    cut: int
    stretch_start: int
    stretch_end: int


@dataclass
class Change:
    """A step in the series: the index of the first push after it, and the
    comparison of [window_start, index) against [index, window_end).
    """

    index: int
    window_start: int
    window_end: int
    comparison: object


def local_scale(values, lo, hi):
    """A robust spread for the stretch [lo, hi), from successive differences.

    Unlike a standard deviation, it isn't inflated by a step in the stretch,
    or by a handful of bad pushes. The sqrt(2) is because a difference of two
    draws has twice the variance of one.
    """
    diffs = [abs(values[i] - values[i - 1]) for i in range(lo + 1, hi)]
    return mwu_stats.median(diffs) * MAD_TO_SIGMA / math.sqrt(2)


def strongest_cut(values, sums, lo, hi, min_window_pushes):
    """The cut that splits [lo, hi) most sharply, and how sharply.

    The statistic is the CUSUM contrast for a change in mean: the difference
    of the means either side, weighted so a split with more data on both sides
    counts for more, in units of the stretch's own noise.

    :param list values: The per-push values of the series.
    :param list sums: The prefix sums of `values`.

    :return tuple: The cut, and its statistic. The cut is None for a flat
        stretch, where every split weighs nothing.
    """
    best_cut = None
    best_weighted = 0.0
    for cut in range(lo + min_window_pushes, hi - min_window_pushes + 1):
        n_before = cut - lo
        n_after = hi - cut
        mean_before = (sums[cut] - sums[lo]) / n_before
        mean_after = (sums[hi] - sums[cut]) / n_after
        weighted = abs(mean_after - mean_before) * math.sqrt(
            (n_before * n_after) / (n_before + n_after)
        )
        if weighted > best_weighted:
            best_weighted = weighted
            best_cut = cut

    if best_cut is None:
        return None, 0.0
    # A stretch can step between two flat levels, which leaves it no scale to
    # measure the step against.
    scale = local_scale(values, lo, hi)
    return best_cut, best_weighted / scale if scale > 0 else math.inf


def candidate_boundaries(values, min_window_pushes, cusum_threshold):
    """Every cut worth testing, in ascending order.

    The series is split at its sharpest cut, then both halves are, until a
    stretch is too short to test or its sharpest cut isn't sharp enough.

    :param list values: The per-push values of the series.
    :param int min_window_pushes: Fewest pushes either side of a cut.
    :param float cusum_threshold: How sharp a split has to be to be proposed.

    :return list: The `Candidate` cuts.
    """
    sums = [0.0]
    for value in values:
        sums.append(sums[-1] + value)

    candidates = []
    stretches = [(0, len(values))]
    while stretches:
        lo, hi = stretches.pop()
        if hi - lo < min_window_pushes * 2:
            continue
        cut, statistic = strongest_cut(values, sums, lo, hi, min_window_pushes)
        if cut is None or statistic < cusum_threshold:
            continue
        candidates.append(Candidate(cut=cut, stretch_start=lo, stretch_end=hi))
        stretches += [(lo, cut), (cut, hi)]

    return sorted(candidates, key=lambda candidate: candidate.cut)


def pool(samples, start, end):
    """The values the pushes [start, end) contribute to a comparison."""
    return [value for sample in samples[start:end] for value in sample]


def split_score(samples, window_start, cut, window_end):
    """How cleanly a cut separates a window: |Cliff's delta|, less one
    standard error of it under the null.

    Bare delta is highest for the smallest pool, where three luckily-low
    values at one end separate perfectly, so each split is charged for the
    imprecision of its own pool sizes. Those are counted in pushes even when
    replicates are compared: the replicates of a push share its noise, so one
    odd push would otherwise pass for many values that agree.
    """
    before = pool(samples, window_start, cut)
    after = pool(samples, cut, window_end)
    mann_whitney_stat, _ = mwu_stats.mann_whitney_u(before, after)
    delta = cliffs_delta(mann_whitney_stat, len(before), len(after))

    n_before = cut - window_start
    n_after = window_end - cut
    return abs(delta) - math.sqrt((n_before + n_after + 1) / (3 * n_before * n_after))


def relocate_boundary(samples, window_start, window_end, candidate, alpha):
    """The cut that separates a window best: the step's index, re-estimated.

    Any split the rank test could reach `alpha` at with one value per push can
    be picked, which is looser than `MIN_WINDOW_PUSHES` a side: a step is
    sometimes closer than that to the start of the series, or to another
    change. On a tie the cut nearest the candidate wins.

    :param list samples: The values each push contributes to a comparison.
    :param int window_start: The first push of the window.
    :param int window_end: One past the last push of the window.
    :param int candidate: The proposed cut.
    :param float alpha: The p-value a split has to be able to get below.

    :return int: The index of the first push after the step.
    """
    best_cut = candidate
    best = split_score(samples, window_start, candidate, window_end)
    for cut in range(window_start + 1, window_end):
        if not can_reach_alpha(cut - window_start, window_end - cut, alpha):
            continue
        score = split_score(samples, window_start, cut, window_end)
        if score > best or (score == best and abs(cut - candidate) < abs(best_cut - candidate)):
            best = score
            best_cut = cut
    return best_cut


class CusumMWUTimeSeriesDetector(
    BaseTimeSeriesDetector, timeseries_detector_name="cusum-mwu", detector_type="ci"
):
    """Finds the steps in a series of per-push values by segmenting it, and
    confirming each proposed step with a Mann-Whitney U test.
    """

    def __init__(self, timeseries, **kwargs):
        super().__init__(timeseries, **kwargs)
        self.detector = CusumMWUDetector()

    def gather_pushes(self):
        """Collects what each push of the series recorded, oldest first.

        Every row of the table is taken as one run: its replicates, or the
        value it recorded when it has none. Only a table with one row per data
        point (`per_push=False`) says which replicates belong to which run. A
        table with one row per push has them pooled already, which gives a
        push the same value whenever its runs recorded equally many.

        :return list: The `Push` objects the series is made of.
        """
        # The raw data, since that's where the measurements behind each point
        # are.
        data = getattr(self.timeseries, "raw_data", None)
        if data is None:
            data = self.timeseries.data

        pushes = {}
        for position, row in enumerate(data.to_dict("records")):
            trials = row.get("trials")
            if hasattr(trials, "__len__") and len(trials):
                run = list(trials)
            else:
                run = [row.get("value")]
            if any(value is None or not math.isfinite(value) for value in run):
                continue

            push_id = row.get("push_id", position)
            if push_id not in pushes:
                pushes[push_id] = Push(
                    location=row.get("revision", push_id),
                    timestamp=row.get("push_timestamp", row.get("date")),
                    runs=[],
                )
            pushes[push_id].runs.append(run)

        pushes = list(pushes.values())
        if pushes and pushes[0].timestamp is not None:
            pushes.sort(key=lambda push: push.timestamp)
        return pushes

    def get_floor(self, alert_threshold=None, alert_change_type=None, fraction=THRESHOLD_FRACTION):
        """Returns the size a change has to reach to be reported.

        `fraction` of the series' alerting threshold, or of Perfherder's
        default of 2% when there's none above zero. A subtest rarely sets its
        own where its parent often does, so a caller that has the parent's can
        pass it.

        :param float alert_threshold: Overrides the series' `alert_threshold`.
        :param alert_change_type: Overrides the series' `alert_change_type`:
            whether the threshold is an absolute amount (1, or "absolute")
            rather than a percentage.
        :param float fraction: The fraction of the threshold to reach.

        :return tuple: The floor, and whether it's an absolute amount rather
            than a percentage.
        """
        metadata = getattr(self.timeseries, "metadata", None) or {}
        if alert_threshold is None:
            alert_threshold = metadata.get("alert_threshold")
        if alert_change_type is None:
            alert_change_type = metadata.get("alert_change_type")

        # The kind means nothing without a threshold to go with it.
        if alert_threshold is None or not alert_threshold > 0:
            return DEFAULT_ALERT_THRESHOLD * fraction, False
        return alert_threshold * fraction, alert_change_type in (ALERT_ABS, "absolute")

    def gate_change(self, samples, candidate, walls, settings):
        """Tests a candidate on the pushes either side of it.

        The window is up to `window_pushes` a side, clipped to the stretch the
        candidate was found in, and to the nearest accepted change either
        side: a window crossing a step would average two levels.

        :param list samples: The values each push contributes to a comparison.
        :param Candidate candidate: The proposed cut.
        :param list walls: The accepted changes and the two ends of the
            series, in ascending order.
        :param Settings settings: The settings of the run.

        :return Change: The change at the candidate's own cut, or None when it
            can't be tested or doesn't pass.
        """
        at = candidate.cut
        wall = bisect_right(walls, at)
        window_start = max(walls[wall - 1], candidate.stretch_start, at - settings.window_pushes)
        window_end = min(walls[wall], candidate.stretch_end, at + settings.window_pushes)
        if min(at - window_start, window_end - at) < settings.min_window_pushes:
            return None

        comparison = self.detector.detect_changes(
            [pool(samples, window_start, at), pool(samples, at, window_end)], alpha=settings.alpha
        )
        if comparison is None or not comparison.is_significant:
            return None
        return Change(at, window_start, window_end, comparison)

    def describe_change(self, samples, index, window_start, window_end, settings):
        """Compares the pushes of a window either side of `index`.

        :return Change: The change at `index`, or None when the two sides
            don't pass the rank test, or differ by less than the floor.
        """
        comparison = self.detector.detect_changes(
            [pool(samples, window_start, index), pool(samples, index, window_end)],
            alpha=settings.alpha,
        )
        if comparison is None or not comparison.is_significant:
            return None

        if settings.floor_is_absolute:
            size = comparison.delta_value
        elif comparison.delta_percentage is None:
            # A step off zero has no percentage to hold to the floor.
            return None
        else:
            size = comparison.delta_percentage
        if abs(size) < settings.floor:
            return None
        return Change(index, window_start, window_end, comparison)

    def locate_change(self, samples, gated, settings):
        """Moves a gated candidate onto the push its step belongs to.

        The gate decides there's a step in the window, this decides where. The
        size floor is applied to the relocated split rather than at the gate,
        since a cut sitting on an outlier understates its own step.

        :param list samples: The values each push contributes to a comparison.
        :param Change gated: What `gate_change` returned for the candidate.
        :param Settings settings: The settings of the run.

        :return Change: The located change, or None when it doesn't hold up or
            is too small to report.
        """
        index = relocate_boundary(
            samples, gated.window_start, gated.window_end, gated.index, settings.alpha
        )
        return self.describe_change(samples, index, gated.window_start, gated.window_end, settings)

    def accept_strongest(self, samples, pending, walls, settings):
        """Picks the candidate with the strongest evidence that holds up.

        :return tuple: The `Candidate`, and its located `Change`, or None when
            no candidate holds up.
        """
        gated = []
        for candidate in pending:
            change = self.gate_change(samples, candidate, walls, settings)
            if change is not None:
                gated.append((candidate, change))

        # Replicates make for p-values too small to tell apart, so the effect
        # size breaks the tie.
        def evidence(entry):
            comparison = entry[1].comparison
            return comparison.pvalue, -abs(comparison.cliffs_delta)

        for candidate, change in sorted(gated, key=evidence):
            change = self.locate_change(samples, change, settings)
            if change is not None:
                return candidate, change
        return None

    def find_changes(self, samples, settings):
        """Finds every step in a series.

        Cuts are proposed on the mean of what each push contributes, and
        tested on the values themselves.

        Every round gates the candidates against the walls as they stand,
        accepts the strongest, and makes its index a wall. A candidate that
        fails against a wide window is retried against a narrower one that
        way, which is how a regression and its backout confirm each other, and
        one step can't be reported twice.

        :param list samples: The values each push contributes to a comparison,
            oldest push first.
        :param Settings settings: The settings of the run.

        :return list: The `Change` objects, one per step, oldest first.
        """
        values = [mwu_stats.mean(sample) for sample in samples]
        pending = candidate_boundaries(values, settings.min_window_pushes, settings.cusum_threshold)
        walls = [0, len(samples)]
        confirmed = []

        # A candidate that isn't accepted stays pending, since a wall accepted
        # later can change the answer.
        while accepted := self.accept_strongest(samples, pending, walls, settings):
            candidate, change = accepted
            confirmed.append(change)
            insort(walls, change.index)
            pending.remove(candidate)

        # A change accepted early was described before the later ones became
        # walls, so its window could reach across one of them and its numbers
        # would mix two levels. Describe each again where it is, over what the
        # final walls leave of its window, keeping the original description
        # when the narrower window no longer passes.
        changes = []
        for change in sorted(confirmed, key=lambda change: change.index):
            wall = bisect_left(walls, change.index)
            window_start = max(change.window_start, walls[wall - 1])
            window_end = min(change.window_end, walls[wall + 1])
            refined = self.describe_change(
                samples, change.index, window_start, window_end, settings
            )
            changes.append(refined or change)
        return changes

    def detect_changes(
        self,
        alpha=CHANGE_ALPHA,
        window_pushes=WINDOW_PUSHES,
        min_window_pushes=MIN_WINDOW_PUSHES,
        cusum_threshold=CUSUM_THRESHOLD,
        threshold_fraction=THRESHOLD_FRACTION,
        alert_threshold=None,
        alert_change_type=None,
        lower_is_better=None,
        use_replicates=False,
        **kwargs,
    ):
        """Detects the steps in the series.

        :param float alpha: The p-value below which the pushes either side of
            a candidate are taken to sit at different levels.
        :param int window_pushes: How many pushes either side of a candidate
            the test looks at.
        :param int min_window_pushes: Fewest pushes either side of a candidate
            for it to be proposed, or tested. At least 1.
        :param float cusum_threshold: How sharp a split has to look, in units
            of the local noise, before it's worth testing.
        :param float threshold_fraction: The fraction of the alerting
            threshold a change has to reach to be reported.
        :param float alert_threshold: The alerting threshold to hold the
            series to, instead of its own.
        :param alert_change_type: Whether the threshold is an absolute amount
            (1, or "absolute") rather than a percentage, instead of the
            series' own.
        :param bool lower_is_better: Whether a drop in the values is an
            improvement. Read from the series' own metadata when not given.
        :param bool use_replicates: Compare the replicates of the pushes
            either side of a candidate, rather than one value per push.

        :return list: A list of Detection objects representing where a change
            was detected.
        """
        if not isinstance(min_window_pushes, int) or min_window_pushes < 1:
            raise ValueError(
                f"min_window_pushes has to be a whole number of at least 1, got: {min_window_pushes}"
            )
        if lower_is_better is None:
            lower_is_better = getattr(self.timeseries, "lower_is_better", True)

        floor, floor_is_absolute = self.get_floor(
            alert_threshold, alert_change_type, threshold_fraction
        )
        settings = Settings(
            alpha=alpha,
            window_pushes=window_pushes,
            min_window_pushes=min_window_pushes,
            cusum_threshold=cusum_threshold,
            floor=floor,
            floor_is_absolute=floor_is_absolute,
        )

        pushes = self.gather_pushes()
        detections = []
        samples = [push.trials if use_replicates else [push.value] for push in pushes]
        for change in self.find_changes(samples, settings):
            comparison = change.comparison
            push = pushes[change.index]
            went_up = comparison.delta_value > 0

            detections.append(
                Detection(
                    comparison.base_mean,
                    comparison.new_mean,
                    comparison.pvalue,
                    push.location,
                    "up" if went_up else "down",
                    index=change.index,
                    timestamp=push.timestamp,
                    previous_location=pushes[change.index - 1].location,
                    change="regression" if went_up == bool(lower_is_better) else "improvement",
                    is_high_confidence_better=False,
                    **asdict(comparison),
                )
            )

        return detections
