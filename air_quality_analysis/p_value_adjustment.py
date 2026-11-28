# benjamini-hochberg p-value adjustment.
# three sensor/reference pairs get tested at once, so the p-values need
# a multiple-comparison correction

import numpy


def benjamini_hochberg_adjust(p_values):
    # step-up procedure: sort the p-values, scale each by m / rank, then
    # force monotonicity by walking down from the largest and keeping the
    # running minimum. results come back in the original order, clipped to 1
    values = numpy.asarray(list(p_values), dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("p_values must be a non-empty one-dimensional sequence")
    for value in values:
        if not numpy.isfinite(value):
            raise ValueError("p_values must be finite")
        if value < 0.0 or value > 1.0:
            raise ValueError("p_values must be between zero and one")

    value_count = len(values)
    order = numpy.argsort(values)  # indices that would sort the p-values
    ranked = values[order]

    # the raw step-up values: p_(i) * m / i
    adjusted_ranked = numpy.empty(value_count, dtype=float)
    for rank_index in range(value_count):
        adjusted_ranked[rank_index] = (
            ranked[rank_index] * value_count / (rank_index + 1)
        )

    # monotonicity fix: cumulative minimum from the largest p downward.
    # without this the adjusted values can come out non-monotone
    for rank_index in range(value_count - 2, -1, -1):
        if adjusted_ranked[rank_index] > adjusted_ranked[rank_index + 1]:
            adjusted_ranked[rank_index] = adjusted_ranked[rank_index + 1]

    # back to the original input order
    adjusted = numpy.empty(value_count, dtype=float)
    for rank_index in range(value_count):
        adjusted[order[rank_index]] = min(adjusted_ranked[rank_index], 1.0)
    return adjusted
