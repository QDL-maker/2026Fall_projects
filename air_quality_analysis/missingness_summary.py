# counting missing values in the measurement columns

import pandas


def summarize_missingness(data_frame, column_names):
    # one row per column: how many are missing, what percent, and the
    # longest streak of missing values in a row (that one matters for
    # the gap experiments later)
    # raises valueerror if someone asks for a column that does not exist
    for column_name in column_names:
        if column_name not in data_frame.columns:
            raise ValueError("Column not found in data frame: {}".format(column_name))

    rows = []
    for column_name in column_names:
        is_missing = data_frame[column_name].isna()
        missing_count = int(is_missing.sum())
        total_count = int(len(data_frame))
        if total_count == 0:
            missing_percent = 0.0
        else:
            missing_percent = 100.0 * missing_count / total_count

        # walk the column and track the current run of missing values
        longest_run = 0
        current_run = 0
        for row_position in range(total_count):
            if bool(is_missing.iloc[row_position]):
                current_run = current_run + 1
                if current_run > longest_run:
                    longest_run = current_run
            else:
                current_run = 0

        row = {
            "variable": column_name,
            "missing_count": missing_count,
            "missing_percent": missing_percent,
            "longest_missing_run_rows": longest_run,
        }
        rows.append(row)

    return pandas.DataFrame(rows)
