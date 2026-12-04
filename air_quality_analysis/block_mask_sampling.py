# helpers for building artificial missingness masks out of the real ones

import numpy
import pandas


def roll_missing_mask(source_mask, target_length, random_generator):
    # takes the real missing/observed pattern, shifts it by a random offset
    # and tiles it until it covers target_length
    # returns a boolean mask of exactly that length
    source_array = numpy.asarray(source_mask, dtype=bool)
    if len(source_array) == 0:
        return numpy.zeros(target_length, dtype=bool)
    shift = int(random_generator.integers(0, len(source_array)))
    rolled = numpy.roll(source_array, shift)
    repeat_count = (target_length + len(rolled) - 1) // len(rolled)
    tiled = numpy.tile(rolled, repeat_count)
    return tiled[:target_length]


def find_consecutive_hour_starts(timestamp_series, block_length):
    # row positions where a run of block_length truly consecutive hours
    # starts. real calendar gaps in the timestamps break a run.
    # block_length 1 means every row qualifies. raises on block_length < 1
    if block_length < 1:
        raise ValueError("block_length must be at least one")
    if not isinstance(timestamp_series, pandas.Series):
        timestamp_series = pandas.Series(timestamp_series)
    row_count = len(timestamp_series)
    if block_length == 1:
        return numpy.arange(row_count, dtype=int)

    is_hourly_step = timestamp_series.diff() == pandas.Timedelta(hours=1)
    is_hourly_step = is_hourly_step.to_numpy()
    starts = []
    last_start = row_count - block_length
    for start in range(0, last_start + 1):
        block_is_consecutive = True
        for offset in range(1, block_length):
            if not bool(is_hourly_step[start + offset]):
                block_is_consecutive = False
                break
        if block_is_consecutive:
            starts.append(start)
    return numpy.asarray(starts, dtype=int)


def sample_non_overlapping_blocks(
    start_positions, block_length, target_point_count, random_generator
):
    # walks candidate starts in random order and takes a block only when
    # it does not overlap one already taken. stops once about
    # target_point_count points are masked. raises when it cannot mask
    # anything useful, or when block_length is below one
    if block_length < 1:
        raise ValueError("block_length must be at least one")
    starts = numpy.asarray(start_positions, dtype=int)
    if len(starts) == 0:
        raise ValueError("No complete consecutive blocks available")

    output_length = int(starts.max()) + block_length
    mask = numpy.zeros(output_length, dtype=bool)
    selected_point_count = 0
    permutation = random_generator.permutation(starts)
    for start in permutation:
        start = int(start)
        stop = start + block_length
        if bool(mask[start:stop].any()):
            continue
        mask[start:stop] = True
        selected_point_count = selected_point_count + block_length
        if selected_point_count >= target_point_count:
            break

    minimum_needed = min(target_point_count, block_length)
    if selected_point_count < minimum_needed:
        raise ValueError("Could not select enough non-overlapping complete blocks")
    return mask
