# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
"""Checks on the segmentation change detection, and the comparison under it.

Most of these are the checks perfherder2 runs on the implementation this was
ported from (`src/lib/graphs/changes.test.ts`), on the same data, so the two
agree on where the changes are.
"""
import json

from pathlib import Path

import pandas
import pytest

from mozdetect import (
    QUERY_FIELDS,
    TreeherderTimeSeries,
    get_detectors,
    get_signature_table_from_query,
    get_timeseries_detectors,
)
from mozdetect.detectors.cusum_mwu import CHANGE_ALPHA, CusumMWUDetector, can_reach_alpha
from mozdetect.timeseries_detectors.cusum_mwu import (
    CUSUM_THRESHOLD,
    MIN_WINDOW_PUSHES,
    CusumMWUTimeSeriesDetector,
    Settings,
    candidate_boundaries,
    relocate_boundary,
)

from tests.support import SAMPLE_SIGNATURE_METADATA, make_treeherder_timeseries

WANDERING = json.loads((Path(__file__).parent / "data" / "push_means_wandering.json").read_text())


def noisy(level, count, amplitude):
    """`count` values scattered `amplitude` around `level`, the same ones
    every run.

    perfherder2's own generator, down to the precision the multiplication
    loses in JavaScript, so the series here are the ones its tests run on.
    """
    seed = 12345
    values = []
    for _ in range(count):
        seed = int(float(seed) * 1103515245 + 12345) & 0x7FFFFFFF
        values.append(level + ((seed / 0x7FFFFFFF) * 2 - 1) * amplitude)
    return values


def step(before, after, each=20, amplitude=1):
    return noisy(before, each, amplitude) + noisy(after, each, amplitude)


def cuts(values):
    candidates = candidate_boundaries(values, MIN_WINDOW_PUSHES, CUSUM_THRESHOLD)
    return [candidate.cut for candidate in candidates]


def relocate(values, candidate):
    """Where a candidate cut in a window of 48 pushes is moved to."""
    return relocate_boundary([[value] for value in values], 0, 48, candidate, CHANGE_ALPHA)


def make_series(values, **metadata):
    """A series with one run per push, whose single measurement is the value."""
    metadata = {**SAMPLE_SIGNATURE_METADATA, **metadata}
    return make_treeherder_timeseries([[value] for value in values], metadata=metadata)


def find_changes(values, **settings):
    """The changes in a series whose pushes each contribute one value."""
    detector = CusumMWUTimeSeriesDetector(make_series([]))
    return detector.find_changes([[value] for value in values], Settings(**settings))


def test_detector_is_registered_as_a_ci_detector():
    assert get_detectors("ci")["cusum-mwu"] is CusumMWUDetector
    assert get_timeseries_detectors("ci")["cusum-mwu"] is CusumMWUTimeSeriesDetector
    assert "cusum-mwu" not in get_detectors()
    assert "cusum-mwu" not in get_timeseries_detectors()


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def test_compare_describes_the_two_sides():
    comparison = CusumMWUDetector().detect_changes([noisy(100, 20, 1), noisy(110, 20, 1)])

    assert comparison.base_count == 20
    assert comparison.new_count == 20
    assert comparison.base_mean == pytest.approx(100, abs=0.5)
    assert comparison.new_mean == pytest.approx(110, abs=0.5)
    assert comparison.delta_value == pytest.approx(10, abs=0.01)
    assert comparison.delta_percentage == pytest.approx(10, abs=0.5)
    assert comparison.is_significant
    assert comparison.confidence_level == "high"
    # Every value after is above every value before.
    assert comparison.cliffs_delta == -1
    assert comparison.cliffs_interpretation == "large"


def test_compare_reports_no_change_on_the_same_level():
    comparison = CusumMWUDetector().detect_changes([noisy(100, 20, 1), noisy(100, 20, 1)])

    assert not comparison.is_significant
    assert comparison.pvalue == pytest.approx(1.0)


def test_compare_without_data():
    assert CusumMWUDetector().detect_changes([[], [1.0, 2.0]]) is None
    assert CusumMWUDetector().detect_changes([[1.0, 2.0], []]) is None


def test_compare_has_no_percentage_off_a_zero_baseline():
    comparison = CusumMWUDetector().detect_changes([[0.0] * 10, [1.0] * 10])

    assert comparison.delta_percentage is None
    assert comparison.delta_value == 1.0


def test_alpha_is_configurable():
    # Five against five can't get below 0.01 however cleanly it separates.
    groups = [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]]

    assert not CusumMWUDetector().detect_changes(groups).is_significant
    assert CusumMWUDetector().detect_changes(groups, alpha=0.05).is_significant


def test_can_reach_alpha_follows_the_pool_sizes():
    assert CHANGE_ALPHA == 0.01
    assert not can_reach_alpha(4, 4)
    assert not can_reach_alpha(5, 5)
    assert can_reach_alpha(6, 6)
    assert can_reach_alpha(4, 10)
    assert can_reach_alpha(3, 45)
    assert not can_reach_alpha(2, 46)


# ---------------------------------------------------------------------------
# Proposal
# ---------------------------------------------------------------------------


def test_proposes_nothing_in_a_series_with_no_step():
    assert cuts(noisy(100, 40, 2)) == []


def test_proposes_a_clean_step():
    assert cuts(step(100, 110)) == [20]


def test_proposes_both_of_two_steps():
    values = noisy(100, 20, 1) + noisy(115, 20, 1) + noisy(103, 20, 1)
    assert cuts(values) == [20, 40]


def test_proposes_a_small_step_standing_next_to_a_large_one():
    # The 30% step sets the scale for the series, and beside it the 0.8% step
    # is nothing. Scored inside its own half, once the big move has been split
    # off, it's obvious.
    values = noisy(100, 40, 0.3) + noisy(130, 40, 0.3) + noisy(131, 40, 0.3)
    assert cuts(values) == [40, 80]


def test_scores_each_stretch_against_its_own_noise():
    # The same 2% step twice, once in a quiet stretch and once in a loud one.
    values = noisy(100, 30, 0.2) + noisy(102, 30, 0.2) + noisy(102, 30, 2) + noisy(104, 30, 2)
    found = cuts(values)
    assert 30 in found
    assert any(abs(cut - 90) <= 2 for cut in found)


def test_proposal_is_stable_against_a_large_offset():
    assert cuts(step(1_000_000, 1_000_100)) == [20]


def test_proposes_nothing_for_a_series_too_short_to_test():
    assert cuts([]) == []
    assert cuts([1, 2, 3]) == []
    # Eleven is one short of two testable pools.
    assert cuts(noisy(100, 5, 0.1) + noisy(130, 6, 0.1)) == []


def test_proposes_ascending_unique_cuts_none_within_six_of_an_end():
    values = noisy(100, 300, 3) + noisy(120, 300, 3)
    found = cuts(values)
    assert found == sorted(found)
    assert len(set(found)) == len(found)
    assert all(6 <= cut <= len(values) - 6 for cut in found)


def test_proposes_nothing_on_a_flat_series():
    assert cuts([7] * 100) == []


def test_proposes_a_step_between_two_flat_levels():
    # Nothing but the step moves, so the stretch has no noise to score it
    # against.
    assert cuts([5.0] * 20 + [7.0] * 20) == [20]


def test_candidates_carry_the_stretch_they_were_found_in():
    values = noisy(100, 20, 1) + noisy(115, 20, 1) + noisy(103, 20, 1)
    first, second = candidate_boundaries(values, MIN_WINDOW_PUSHES, CUSUM_THRESHOLD)
    # Whichever was split off first was found in the whole series, and the
    # other in what was left on its side of it.
    assert {
        (first.stretch_start, first.stretch_end),
        (second.stretch_start, second.stretch_end),
    } in (
        {(0, 60), (20, 60)},
        {(0, 40), (0, 60)},
    )


# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------


def outlier_before_step():
    """A flat level, one push a bad job dragged below both levels, seven more
    pushes still at the old level, then the real step.
    """
    values = noisy(100, 32, 0.5) + noisy(96, 16, 0.5)
    values[24] = 92.5
    return values


def low_run_before_step():
    """A step at 24 that doesn't quite separate, and three unremarkable low
    pushes at the start of the window.
    """
    values = noisy(100, 24, 4) + noisy(105, 24, 4)
    values[0] = 92
    values[1] = 91
    values[2] = 92.5
    return values


def test_relocation_moves_a_boundary_sitting_on_an_outlier_onto_the_step():
    assert relocate(outlier_before_step(), 24) == 32


def test_relocation_leaves_the_best_split_alone():
    assert relocate(step(100, 110, 24), 24) == 24


def test_relocation_lands_only_where_the_rank_test_could_clear_alpha():
    # 3 against 45 can reach alpha and 2 against 46 can't, so a step at 45 is
    # found exactly and one at 47 is reported as far out as the test supports.
    assert relocate(noisy(100, 45, 0.5) + noisy(130, 3, 0.5), 24) == 45
    assert relocate(noisy(100, 47, 0.5) + noisy(130, 1, 0.5), 24) == 45
    assert relocate(noisy(100, 3, 0.5) + noisy(130, 45, 0.5), 24) == 3


def test_relocation_does_not_fence_off_a_run_of_low_values_into_a_tiny_pool():
    # Bare Cliff's delta scores the 3-vs-45 split 1.0 against the step's 0.9,
    # and would report the change 21 pushes early.
    assert relocate(low_run_before_step(), 24) == 24


def test_relocation_counts_its_pools_in_pushes_when_given_replicates():
    # Five replicates a push. Counted as fifteen values, the three low pushes
    # at the start would look like a pool worth trusting, and win.
    samples = [
        [value + offset for offset in (-1, -0.5, 0, 0.5, 1)] for value in low_run_before_step()
    ]

    assert relocate_boundary(samples, 0, 48, 24, CHANGE_ALPHA) == 24


def test_relocation_breaks_a_tie_towards_the_candidate():
    # Splitting at 20 and at 28 separates this window equally well.
    values = [1.0] * 20 + [2.0] * 8 + [3.0] * 20

    assert relocate(values, 22) == 20
    assert relocate(values, 26) == 28


# ---------------------------------------------------------------------------
# Confirmation
# ---------------------------------------------------------------------------


def test_finds_a_clean_step_and_describes_it():
    found = find_changes(step(100, 110))

    assert len(found) == 1
    change = found[0]
    assert change.index == 20
    assert change.comparison.base_mean == pytest.approx(100, abs=0.5)
    assert change.comparison.new_mean == pytest.approx(110, abs=0.5)
    assert change.comparison.delta_percentage == pytest.approx(10, abs=0.5)
    assert change.comparison.pvalue < CHANGE_ALPHA
    assert change.comparison.cliffs_interpretation == "large"
    # It spans the pushes it compared.
    assert (change.window_start, change.window_end) == (0, 40)
    assert (change.comparison.base_count, change.comparison.new_count) == (20, 20)


def test_caps_the_window_at_24_pushes_a_side():
    found = find_changes(step(100, 110, 60))

    assert len(found) == 1
    assert (found[0].comparison.base_count, found[0].comparison.new_count) == (24, 24)
    assert (found[0].window_start, found[0].window_end) == (36, 84)


def test_is_not_silenced_by_an_outlier_next_to_the_step():
    values = noisy(100, 45, 0.5) + noisy(96, 30, 0.5)
    values[40] = 92.5
    assert 45 in cuts(values)

    found = find_changes(values)
    assert len(found) == 1
    assert found[0].index == 45
    assert found[0].comparison.delta_percentage == pytest.approx(-4, abs=0.5)


def test_finds_a_regression_and_its_backout_as_two_changes():
    values = noisy(100, 24, 0.5) + noisy(104, 6, 0.5) + noisy(100, 24, 0.5)
    found = find_changes(values)

    assert [change.index for change in found] == [24, 30]
    assert [change.comparison.delta_value > 0 for change in found] == [True, False]


def test_finds_nothing_in_noise():
    assert find_changes(noisy(100, 60, 4)) == []


def test_finds_nothing_around_a_single_outlier():
    values = noisy(100, 41, 1)
    values[20] = 260
    assert find_changes(values) == []


def test_drops_a_step_too_small_to_be_worth_reporting():
    # 0.2%, well under the 0.5% floor Perfherder's default 2% sets. With this
    # little noise the test can see it perfectly well.
    assert find_changes(step(100, 100.2, 20, 0.01)) == []


def test_holds_a_series_to_a_quarter_of_its_own_percentage_threshold():
    # awsy declares 0.25%, so a step of 0.2% is over its floor of 0.0625%.
    values = step(100, 100.2, 20, 0.01)

    assert len(find_changes(values, floor=0.0625)) == 1
    assert find_changes(values) == []


def test_measures_an_absolute_threshold_in_the_metrics_own_units():
    # Installer size: 100 KB, so a floor of 25600 bytes. Both steps are far
    # below any percentage floor worth having, and one is a real 340 KB
    # regression.
    installer = {"floor": 25600, "floor_is_absolute": True}
    real = step(185_000_000, 185_340_000, 20, 2000)
    drift = step(185_000_000, 185_008_000, 20, 2000)

    found = find_changes(real, **installer)
    assert len(found) == 1
    assert found[0].comparison.delta_value > 25600
    # Statistically just as clean, and 8 KB isn't a step worth reporting.
    assert find_changes(drift, **installer) == []
    # The percentage default drops both: 0.18% doesn't reach 0.5%.
    assert find_changes(real) == []


def test_keeps_a_step_perfherder_would_not_have_alerted_on():
    found = find_changes(step(100, 102, 20, 0.5))

    assert len(found) == 1
    assert found[0].comparison.delta_percentage == pytest.approx(2, abs=0.05)


def test_says_nothing_when_no_split_could_clear_alpha():
    # Perfectly separated, so only the pool sizes decide: three pushes before
    # the step isn't enough for any split of them, and neither is three after.
    assert find_changes(noisy(100, 3, 0.5) + noisy(130, 20, 0.5)) == []
    assert find_changes(noisy(100, 30, 0.5) + noisy(130, 3, 0.5)) == []


def test_puts_a_step_near_the_start_of_the_series_on_the_right_push():
    # The proposal can't offer a cut closer than six pushes to the start, so
    # the gate runs on pools that straddle this step, and the estimate then
    # slides onto it.
    found = find_changes(noisy(100, 5, 0.5) + noisy(130, 10, 0.5))

    assert len(found) == 1
    assert found[0].index == 5
    assert found[0].comparison.delta_percentage == pytest.approx(30, abs=0.5)
    assert found[0].comparison.pvalue < 0.01


def test_needs_five_pushes_after_a_change_before_it_says_anything():
    def values(after):
        return noisy(100, 30, 0.5) + noisy(104, after, 0.5)

    assert find_changes(values(4)) == []
    found = find_changes(values(5))
    assert len(found) == 1
    assert found[0].index == 30
    assert found[0].comparison.new_count == 5


def test_finds_every_step_in_a_long_series_and_invents_none_between_them():
    # Four levels 5% apart over 900 pushes.
    level = 100
    values = []
    for _ in range(4):
        values += noisy(level, 225, 3)
        level *= 1.05

    assert [change.index for change in find_changes(values)] == [225, 450, 675]


def test_finds_both_of_two_steps():
    values = noisy(100, 20, 1) + noisy(115, 20, 1) + noisy(103, 20, 1)
    found = find_changes(values)

    assert [change.index for change in found] == [20, 40]
    # Neither window crosses the other change.
    assert found[0].window_end <= 40
    assert found[1].window_start >= 20


def test_finds_the_step_in_a_series_whose_level_wanders_around_it():
    # Real data (autoland signature 5352791): the step is 6 sigma against its
    # own neighbourhood and nothing at all against the spread of the whole
    # series. Perfherder alerted on it, at +2.6%.
    found = find_changes(WANDERING["means"])

    near = [change for change in found if abs(change.index - WANDERING["alertedStepIndex"]) <= 2]
    assert len(near) == 1
    assert near[0].comparison.delta_percentage > 1.5
    assert near[0].comparison.pvalue < 0.001


def test_reports_a_change_where_it_was_confirmed():
    # Steps at 10, 17 and 30. The cut proposed at 10 is located at 30, and the
    # one at 17 is confirmed after it: describing the first again must not
    # move it off 30, which is the wall the second was tested against.
    values = (
        [100.3, 100.2, 100.4, 100.1, 100.2, 99.3, 100.3, 100.4, 100.2, 100.0]
        + [92.0] * 7
        + [100.7, 99.7, 96.1, 91.3, 91.4]
        + [98.7] * 8
        + [90.8] * 7
    )
    found = find_changes(values)

    assert [change.index for change in found] == [17, 30]
    # ...and neither is described with pushes from across the other.
    assert found[0].window_end == 30
    assert found[1].window_start == 17


def test_reports_a_step_off_zero_only_under_an_absolute_floor():
    values = [0.0] * 20 + [1.0] * 20

    # There's no percentage to hold to a percentage floor.
    assert find_changes(values) == []
    found = find_changes(values, floor=0.1, floor_is_absolute=True)
    assert [change.index for change in found] == [20]
    assert found[0].comparison.delta_value == 1.0
    assert found[0].comparison.delta_percentage is None
    assert find_changes(values, floor=2, floor_is_absolute=True) == []


def test_says_nothing_about_a_series_with_almost_no_pushes():
    assert find_changes([]) == []
    assert find_changes([1, 2, 3, 4, 5]) == []


def test_settings_can_be_passed_to_a_run():
    def detect(values, **settings):
        return CusumMWUTimeSeriesDetector(make_series(values)).detect_changes(**settings)

    small = step(100, 100.2, 20, 0.01)
    assert detect(small) == []
    assert len(detect(small, threshold_fraction=0.05)) == 1
    assert len(detect(small, alert_threshold=0.25)) == 1

    clean = step(100, 110)
    assert len(detect(clean)) == 1
    assert detect(clean, alpha=1e-12) == []
    assert detect(clean, cusum_threshold=1e9) == []
    # A window too short to hold six pushes a side can't test anything.
    assert detect(clean, window_pushes=5) == []

    # Four pushes after a step aren't enough, unless fewer are asked for.
    recent = noisy(100, 30, 0.5) + noisy(104, 4, 0.5)
    assert detect(recent) == []
    assert len(detect(recent, min_window_pushes=4)) == 1


@pytest.mark.parametrize("min_window_pushes", [0, -1, 6.0])
def test_min_window_pushes_has_to_be_a_whole_number_of_pushes(min_window_pushes):
    detector = CusumMWUTimeSeriesDetector(make_series(step(100, 110)))

    with pytest.raises(ValueError, match="min_window_pushes"):
        detector.detect_changes(min_window_pushes=min_window_pushes)


# ---------------------------------------------------------------------------
# Over a series
# ---------------------------------------------------------------------------


def test_detects_a_step_in_a_series():
    detector = CusumMWUTimeSeriesDetector(make_series(step(100, 110)))

    detections = detector.detect_changes()

    assert len(detections) == 1
    detection = detections[0]
    # The first push after the step, which is the one a sheriff bisects around.
    assert detection.location == "revision1020"
    assert detection.direction == "up"
    assert detection.previous_value == pytest.approx(100, abs=0.5)
    assert detection.new_value == pytest.approx(110, abs=0.5)
    assert detection.confidence < CHANGE_ALPHA

    info = detection.optional_detection_info
    assert info["change"] == "regression"
    assert info["index"] == 20
    assert info["previous_location"] == "revision1019"
    assert info["timestamp"] == pandas.Timestamp("2026-09-01T20:00:00")
    assert info["delta_percentage"] == pytest.approx(10, abs=0.5)
    assert info["cliffs_interpretation"] == "large"
    assert info["confidence_level"] == "high"
    assert info["is_high_confidence_better"] is False
    assert (info["base_count"], info["new_count"]) == (20, 20)


def make_replicated_series(values, spread=0.5):
    """A series whose pushes each ran once, and recorded five replicates."""
    offsets = [-2 * spread, -spread, 0, spread, 2 * spread]
    return make_treeherder_timeseries([[value + offset for offset in offsets] for value in values])


def test_use_replicates_compares_the_replicates_of_the_pushes():
    detector = CusumMWUTimeSeriesDetector(make_replicated_series(step(100, 110)))

    by_push = detector.detect_changes()[0]
    by_replicate = detector.detect_changes(use_replicates=True)[0]

    # The same push either way, since a change is still located on a push...
    assert by_push.location == by_replicate.location == "revision1020"
    assert by_replicate.optional_detection_info["index"] == 20
    assert by_replicate.new_value == pytest.approx(by_push.new_value)
    # ...but found by comparing everything the pushes either side recorded.
    assert by_push.optional_detection_info["base_count"] == 20
    assert by_replicate.optional_detection_info["base_count"] == 100
    assert by_replicate.optional_detection_info["new_count"] == 100
    assert by_replicate.confidence < by_push.confidence


def test_use_replicates_can_call_a_step_a_few_pushes_cannot():
    # Four pushes either side can't reach the alpha as four values against
    # four, however cleanly they separate. Their replicates can.
    series = make_replicated_series([100.0] * 4 + [110.0] * 4)
    detector = CusumMWUTimeSeriesDetector(series)

    assert detector.detect_changes(min_window_pushes=4) == []
    detections = detector.detect_changes(min_window_pushes=4, use_replicates=True)
    assert [detection.location for detection in detections] == ["revision1004"]
    # The windows are still counted in pushes.
    assert detector.detect_changes(use_replicates=True) == []


def test_direction_of_a_change_follows_lower_is_better():
    # Half of Perfherder's metrics are higher-is-better, so the same step is a
    # regression on one series and an improvement on the next.
    def change(values, lower_is_better):
        series = make_series(values, lower_is_better=lower_is_better)
        detection = CusumMWUTimeSeriesDetector(series).detect_changes()[0]
        return detection.direction, detection.optional_detection_info["change"]

    assert change(step(100, 110), True) == ("up", "regression")
    assert change(step(100, 110), False) == ("up", "improvement")
    assert change(step(110, 100), True) == ("down", "improvement")
    assert change(step(110, 100), False) == ("down", "regression")

    # ...unless the run says otherwise.
    detector = CusumMWUTimeSeriesDetector(make_series(step(100, 110)))
    detection = detector.detect_changes(lower_is_better=False)[0]
    assert detection.optional_detection_info["change"] == "improvement"


def test_no_detections_on_noise_or_too_few_pushes():
    assert CusumMWUTimeSeriesDetector(make_series(noisy(100, 60, 4))).detect_changes() == []
    assert CusumMWUTimeSeriesDetector(make_series([1.0, 2.0, 3.0])).detect_changes() == []
    assert CusumMWUTimeSeriesDetector(make_series([])).detect_changes() == []


def test_floor_comes_from_the_series_threshold():
    def floor(**metadata):
        return CusumMWUTimeSeriesDetector(make_series([], **metadata)).get_floor()

    # A quarter of the threshold, in the unit the series states it in.
    assert floor(alert_threshold=5.0) == (1.25, False)
    assert floor(alert_threshold=5.0, alert_change_type=0) == (1.25, False)
    assert floor(alert_threshold=102400, alert_change_type=1) == (25600, True)
    # A series that sets none is held to Perfherder's default of 2%, and the
    # kind means nothing without a threshold to go with it.
    assert floor(alert_threshold=None) == (0.5, False)
    assert floor(alert_threshold=None, alert_change_type=1) == (0.5, False)
    assert floor(alert_threshold=0) == (0.5, False)
    assert floor(alert_threshold=float("nan")) == (0.5, False)

    # What's handed to the run wins over the series' own, each on its own.
    series = make_series([], alert_threshold=1024, alert_change_type=1)
    detector = CusumMWUTimeSeriesDetector(series)
    assert detector.get_floor(alert_threshold=2048) == (512, True)
    assert detector.get_floor(alert_change_type=0) == (256, False)
    assert detector.get_floor(alert_threshold=4.0, alert_change_type="percentage") == (1.0, False)
    assert detector.get_floor(fraction=1) == (1024, True)


def test_series_threshold_decides_what_is_reported():
    values = step(185_000_000, 185_340_000, 20, 2000)

    series = make_series(values, alert_threshold=102400, alert_change_type=1)
    assert len(CusumMWUTimeSeriesDetector(series).detect_changes()) == 1
    assert CusumMWUTimeSeriesDetector(make_series(values)).detect_changes() == []
    # The kind of threshold can be handed to the run as well.
    series = make_series(values, alert_threshold=102400)
    assert CusumMWUTimeSeriesDetector(series).detect_changes() == []
    assert len(CusumMWUTimeSeriesDetector(series).detect_changes(alert_change_type=1)) == 1


def test_a_push_is_the_mean_of_its_runs_means():
    # One row per data point: push 1 ran twice, and its second run recorded
    # more replicates than its first.
    table = pandas.DataFrame(
        [
            {"push_id": 1, "revision": "a", "value": 1.0, "trials": [1.0, 3.0]},
            {"push_id": 1, "revision": "a", "value": 5.0, "trials": [4.0, 5.0, 6.0, 9.0]},
            {"push_id": 2, "revision": "b", "value": 7.0, "trials": [7.0]},
        ]
    )
    table["push_timestamp"] = pandas.to_datetime(
        ["2026-09-01T02:00:00", "2026-09-01T02:00:00", "2026-09-01T01:00:00"]
    )

    pushes = CusumMWUTimeSeriesDetector(TreeherderTimeSeries(table)).gather_pushes()

    # Oldest first, and each run counted once: (2 + 6) / 2 rather than the 28 / 6
    # of the replicates pooled.
    assert [push.location for push in pushes] == ["b", "a"]
    assert [push.value for push in pushes] == [7.0, 4.0]
    assert pushes[1].runs == [[1.0, 3.0], [4.0, 5.0, 6.0, 9.0]]
    assert pushes[1].trials == [1.0, 3.0, 4.0, 5.0, 6.0, 9.0]


def test_a_push_falls_back_to_the_value_it_recorded():
    table = pandas.DataFrame(
        [
            {"push_id": 1, "revision": "a", "value": 3.0, "trials": []},
            {"push_id": 1, "revision": "a", "value": 5.0, "trials": []},
            {"push_id": 2, "revision": "b", "value": 7.0, "trials": [6.0, 7.0]},
            {"push_id": 3, "revision": "c", "value": None, "trials": []},
            {"push_id": 4, "revision": "d", "value": float("inf"), "trials": []},
        ]
    )

    pushes = CusumMWUTimeSeriesDetector(TreeherderTimeSeries(table)).gather_pushes()

    # The pushes that recorded nothing usable aren't part of the series.
    assert [(push.location, push.value) for push in pushes] == [("a", 4.0), ("b", 6.5)]


def query_rows(values_per_push):
    """The rows a Treeherder query yields: one per replicate, with the fields
    of the data point it belongs to repeated across them.
    """
    rows = []
    start = pandas.Timestamp("2026-09-01T00:00:00")
    for push, runs in enumerate(values_per_push):
        for run, replicates in enumerate(runs):
            for replicate in replicates:
                row = {
                    "id": push * 10 + run,
                    "job_id": push * 10 + run,
                    "push_id": push,
                    "push_timestamp": start + pandas.Timedelta(hours=push),
                    "push__revision": f"revision{push}",
                    "value": replicate,
                    "performancedatumreplicate__value": replicate,
                }
                assert set(row) == set(QUERY_FIELDS)
                rows.append(row)
    return rows


@pytest.mark.parametrize("per_push", [True, False])
def test_detects_a_step_in_a_table_built_from_a_query(per_push):
    # Every push ran twice, and recorded two replicates each time.
    values = step(100, 110)
    rows = query_rows([[[value - 1, value + 1], [value - 2, value + 2]] for value in values])
    table = get_signature_table_from_query(rows, SAMPLE_SIGNATURE_METADATA, per_push=per_push)

    detector = CusumMWUTimeSeriesDetector(TreeherderTimeSeries(table))
    assert [push.value for push in detector.gather_pushes()] == pytest.approx(values)

    detections = detector.detect_changes()
    assert [detection.location for detection in detections] == ["revision20"]
    assert detections[0].optional_detection_info["base_count"] == 20


def test_only_a_table_per_data_point_weighs_the_runs_of_a_push_equally():
    # One push whose second run recorded more replicates than its first.
    rows = query_rows([[[1.0, 3.0], [4.0, 5.0, 6.0, 9.0]]])

    def push_value(per_push):
        table = get_signature_table_from_query(rows, SAMPLE_SIGNATURE_METADATA, per_push=per_push)
        return CusumMWUTimeSeriesDetector(TreeherderTimeSeries(table)).gather_pushes()[0].value

    assert push_value(per_push=False) == 4.0
    assert push_value(per_push=True) == pytest.approx(28 / 6)
