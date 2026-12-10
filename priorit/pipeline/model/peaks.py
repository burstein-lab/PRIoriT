"""
Inference: from a scored feature table to a set of predicted oriT peaks.

The chain is score every locus, smooth along each strand, keep strict local maxima, then suppress
near-duplicates greedily from the highest score down. `predict_peaks` runs the whole chain, but the
four stages stay separately public because the evaluation code drives them itself in order to sweep
thresholds, and relies on the intermediate frames.
"""

import pandas as pd

from priorit.pipeline.model import columns
from priorit.util import logger as util_logger

logger = util_logger.get_logger()


def calculate_scores(
    classifier,
    df: pd.DataFrame,
    smoothing_window: int = 5,
    validate_features: bool = True,
) -> pd.DataFrame:
    """
    Calculates raw and smoothed probability scores for each plasmid in the dataframe.
    Returns a DataFrame with 'score' and 'raw_score' columns added.

    The frame is modified in place: it is sorted by ``(seq_id, strand, start)`` and gains
    ``raw_score`` and ``score``. The same object is returned.
    """
    logger.debug(
        f"Starting score calculation for {len(df)} rows, {df['seq_id'].nunique()} plasmids"
    )

    if validate_features:
        X = columns.verify_and_drop_columns(df, inplace=False)
    else:
        X = columns.drop_columns(df, inplace=False)

    # Handle case where target column might be present
    if "is_orit" in X.columns:
        X.drop(columns=["is_orit"], inplace=True)

    logger.debug(f"Predicting on shape {X.shape}...")
    for col in X.columns:
        if X[col].dtype == "float64" and X[col].isna().all():
            # Coerce completely empty float columns back to generic objects
            logger.debug(
                f"Column {col} contain only None value, manually changing its type to object"
            )
            X[col] = X[col].astype(object)
    probs = classifier.predict_proba(X)[:, 1]
    df["raw_score"] = probs

    logger.debug("Smoothing scores...")

    group_cols = ["seq_id", "strand"]
    sort_cols = group_cols + ["start"]
    df.sort_values(sort_cols, inplace=True)
    df["score"] = df.groupby(group_cols)["raw_score"].transform(
        lambda x: x.rolling(window=smoothing_window, center=True, min_periods=1).mean()
    )

    logger.debug(f"Score calculation complete. Result shape: {df.shape}")
    return df


def get_candidate_peaks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies local maxima in the scored dataframe.
    Returns a dataframe of candidate peaks with an added '_rank' column
    representing the position index within the group.

    The neighbour comparison uses whole-frame shifts rather than per-group ones, which is correct
    only because ``calculate_scores`` has already sorted the frame. Group edges are given a
    sentinel neighbour of ``-1.0`` so that no boundary suppresses a peak, and the test is strict on
    both sides, so a plateau of two equal adjacent scores yields no peak at all.
    """
    if df.empty:
        return pd.DataFrame()

    group_cols = ["seq_id", "strand"]

    df["_rank"] = df.groupby(group_cols).cumcount()
    s = df["score"]

    # Shift scores to compare with neighbors
    prev_s = s.shift(1).fillna(0)
    next_s = s.shift(-1).fillna(0)

    # Detect edges
    is_start = df["_rank"] == 0
    is_end = df["_rank"].shift(-1, fill_value=0) == 0

    prev_s[is_start] = -1.0
    next_s[is_end] = -1.0

    # Identify peaks
    is_peak = (s > prev_s) & (s > next_s)

    return df[is_peak].copy()


# NMS window defaults: cross-strand suppression works in genomic coordinates (bp), while
# per-strand suppression works in locus-rank units, hence the very different magnitudes.
_CROSS_STRAND_NMS_WINDOW = 2000
_PER_STRAND_NMS_WINDOW = 10


def default_nms_window(cross_strand_suppress: bool) -> int:
    """The NMS window used when the caller does not specify one."""
    return _CROSS_STRAND_NMS_WINDOW if cross_strand_suppress else _PER_STRAND_NMS_WINDOW


def _greedy_nms_group(group: pd.DataFrame, distance_col: str, nms_window: int) -> list:
    """Greedy score-descending NMS within one group.

    Walk peaks from highest to lowest score; keep each peak that has not been suppressed, then
    suppress every lower-scoring peak within ``nms_window`` of it (distance measured on
    ``distance_col``). Returns the kept row indices.
    """
    ordered = group.sort_values("score", ascending=False)
    positions = ordered[distance_col].to_numpy()
    indices = ordered.index.to_numpy()

    kept = []
    suppressed = set()
    for i in range(len(indices)):
        if indices[i] in suppressed:
            continue
        kept.append(indices[i])
        anchor = positions[i]
        for j in range(i + 1, len(indices)):
            if indices[j] not in suppressed and abs(positions[j] - anchor) <= nms_window:
                suppressed.add(indices[j])
    return kept


def _apply_nms(
    candidates: pd.DataFrame,
    nms_window: int,
    group_cols: list,
    distance_col: str,
    score_threshold: float = None,
    log_step: int = 50,
) -> pd.DataFrame:
    """Threshold-filter candidates, then run greedy NMS per group.

    ``group_cols`` defines the suppression scope and ``distance_col`` the distance metric:
      - per-strand:   group by (seq_id, strand), distance in locus ranks (``_rank``).
      - cross-strand: group by (seq_id),         distance in genomic coordinates (``start``).
    """
    if score_threshold is not None:
        candidates = candidates[candidates["score"] >= score_threshold].copy()
    else:
        candidates = candidates.copy()

    if candidates.empty:
        return pd.DataFrame()

    grouped = candidates.groupby(group_cols)
    total_groups = grouped.ngroups
    kept_frames = []
    for count, (_, group) in enumerate(grouped, start=1):
        if log_step and count % log_step == 0:
            logger.debug(f"NMS processed {count}/{total_groups} groups")
        kept = _greedy_nms_group(group, distance_col, nms_window)
        kept_frames.append(group.loc[kept])

    if not kept_frames:
        return pd.DataFrame()

    result_df = pd.concat(kept_frames)
    if "_rank" in result_df.columns:
        result_df = result_df.drop(columns=["_rank"])
    return result_df


def suppress_peaks(
    candidates: pd.DataFrame,
    nms_window: int,
    cross_strand_suppress: bool,
    score_threshold: float = None,
    log_step: int = 50,
) -> pd.DataFrame:
    """Apply non-maximum suppression to candidate peaks (per-strand or cross-strand)."""
    if cross_strand_suppress:
        logger.debug("Applying NMS with cross-strand suppression...")
        return _apply_nms(candidates, nms_window, ["seq_id"], "start", score_threshold, log_step)
    logger.debug("Applying NMS with per-strand suppression...")
    return _apply_nms(
        candidates, nms_window, ["seq_id", "strand"], "_rank", score_threshold, log_step
    )


def predict_peaks(
    classifier,
    df: pd.DataFrame,
    smoothing_window: int = 5,
    nms_window: int = None,
    score_threshold: float = 0.5,
    log_step: int = 50,
    validate_features: bool = True,
    cross_strand_suppress: bool = False,
) -> pd.DataFrame:
    """Predict oriT peaks: score every locus, detect local maxima, then suppress duplicates.

    ``df`` is modified in place. It is sorted by ``(seq_id, strand, start)`` and gains
    ``raw_score`` and ``score``.
    """
    if nms_window is None:
        nms_window = default_nms_window(cross_strand_suppress)

    scored_df = calculate_scores(
        classifier, df, smoothing_window, validate_features=validate_features
    )

    if scored_df.empty:
        logger.warning("No windows to score")
        return pd.DataFrame()

    logger.debug(f"Detecting peaks (threshold={score_threshold}, nms_window={nms_window})...")

    candidates = get_candidate_peaks(scored_df)
    logger.debug(f"Found {len(candidates)} candidate peaks before NMS.")

    result_df = suppress_peaks(
        candidates, nms_window, cross_strand_suppress, score_threshold, log_step
    )

    logger.debug(f"NMS complete. {len(result_df)} peaks retained.")
    return result_df
