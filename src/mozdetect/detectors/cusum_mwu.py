# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
"""Comparison of the pushes either side of a possible step in a CI series.

The test half of the `cusum-mwu` change detection: a two-sided Mann-Whitney U
test over the values of the pushes before a point, and of the pushes after
it. What those values are is up to the caller: one per push, or the replicates
the pushes recorded.

Registered as the `ci` detector `cusum-mwu`. The technique that walks a whole
series with it is `CusumMWUTimeSeriesDetector`, in
`mozdetect.timeseries_detectors.cusum_mwu`.
"""
from dataclasses import dataclass
from functools import lru_cache

from mozdetect.detectors.base import BaseDetector
from mozdetect.helpers import mwu_stats

# Stricter than the usual 0.05 because the test is asked once per candidate,
# on every series: at 0.05 that's about one manufactured change per series.
CHANGE_ALPHA = 0.01


# Bounded rather than `functools.cache`, which Python 3.8 doesn't have.
@lru_cache(maxsize=4096)
def can_reach_alpha(n_before, n_after, alpha=CHANGE_ALPHA):
    """Whether the rank test could clear `alpha` at these pool sizes at all.

    Mann-Whitney U is a rank statistic, so pool sizes put a floor on its
    p-value however cleanly the pools separate: 0.012 at 5 against 5, 0.005 at
    6 against 6. The test itself is asked, with two perfectly separated pools.
    """
    _, pvalue = mwu_stats.mann_whitney_u(
        list(range(n_before)), list(range(n_before, n_before + n_after))
    )
    return pvalue is not None and pvalue < alpha


def cliffs_delta(mann_whitney_stat, n_before, n_after):
    """Cliff's delta from the U statistic: the share of (before, after) pairs
    the before value wins, less the share it loses.
    """
    return 2 * (mann_whitney_stat / (n_before * n_after)) - 1


@dataclass
class PoolComparison:
    """The pushes before a point compared against the pushes after it."""

    # How many values are on each side, and their means.
    base_count: int
    new_count: int
    base_mean: float
    new_mean: float
    delta_value: float
    # None when the base mean is zero.
    delta_percentage: float
    pvalue: float
    is_significant: bool
    # "high", "medium", "low" or "very low", depending on the p-value.
    confidence_level: str
    # Positive when the base values tend to be the larger ones.
    cliffs_delta: float
    cliffs_interpretation: str


class CusumMWUDetector(BaseDetector, detector_name="cusum-mwu", detector_type="ci"):
    """Compares the pushes before a possible step against the pushes after it."""

    def detect_changes(self, groups=None, alpha=CHANGE_ALPHA, **kwargs):
        """Runs the rank test over the pushes either side of a point.

        :param list groups: The values before the point, and the values after
            it.
        :param float alpha: The p-value below which the two sides are taken to
            sit at different levels.

        :return PoolComparison: The comparison, or None when a side is empty.
        """
        before, after = (list(group) for group in self._coalesce_groups(groups))
        if not before or not after:
            return None

        mann_whitney_stat, pvalue = mwu_stats.mann_whitney_u(before, after)
        delta = cliffs_delta(mann_whitney_stat, len(before), len(after))

        base_mean = mwu_stats.mean(before)
        new_mean = mwu_stats.mean(after)
        delta_value = new_mean - base_mean

        return PoolComparison(
            base_count=len(before),
            new_count=len(after),
            base_mean=base_mean,
            new_mean=new_mean,
            delta_value=delta_value,
            delta_percentage=delta_value / base_mean * 100 if base_mean else None,
            pvalue=pvalue,
            is_significant=pvalue < alpha,
            confidence_level=mwu_stats.interpret_confidence(pvalue),
            cliffs_delta=delta,
            cliffs_interpretation=mwu_stats.interpret_effect_size(delta)[0],
        )
