"""
Turning feature chunks into the frames a model is fitted on.

Every function here pairs a chunk's `{name}_features.parquet` with the `{name}_orit_hits.parquet`
that `dataset.split_dbs` writes beside the sequence and gene databases, labels the loci through
`dataset.orit_labels.add_orit_labels`, and keeps only the plasmids a caller asked for.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from priorit.pipeline.dataset.orit_labels import add_orit_labels
from priorit.util import logger as util_logger

logger = util_logger.get_logger()


class SampleSelector:
    """
    Draws a training frame out of the feature chunks under three independent quotas.

    Chunks are visited in a seeded random order. Within a chunk each plasmid is offered to the
    plasmid quotas first, and only a plasmid that neither quota wants is offered to the row budget.
    `keep_all_positives` additionally retains every positive locus of every plasmid seen, on top of
    whatever the quotas took.
    """

    def __init__(
        self,
        features_dir: Path,
        orit_hits_dir: Path,
        allowed_seq_ids: set,
        seed: int = 42,
    ):
        self.features_dir = features_dir
        self.orit_hits_dir = orit_hits_dir
        self.allowed_seq_ids = allowed_seq_ids
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    def select(
        self,
        n_pos_seqs: Optional[int] = None,
        n_neg_seqs: Optional[int] = None,
        n_samples: Optional[
            int
        ] = None,  # if keep_all_positives is True, this counts negative samples only
        keep_all_positives: bool = False,
        max_samples_per_seq: Optional[int] = None,
    ) -> pd.DataFrame:
        if n_samples is not None and max_samples_per_seq is None:
            raise ValueError(
                "when n_samples is provided to SampleSelector, max_samples_per_seq must be "
                "provided"
            )

        files = list(self.features_dir.glob("*_features.parquet"))
        self.rng.shuffle(files)  # type: ignore

        total_files = len(files)
        logger.info(f"Found {total_files} feature files. Starting selection...")

        collected_dfs = []
        count_pos_seqs = 0
        count_neg_seqs = 0
        count_row_samples = 0

        for i, chunk_path in enumerate(files, 1):
            if i % 10 == 0:
                logger.info(
                    f"Processed {i}/{total_files} files. "
                    f"Current counts: {count_pos_seqs} pos seqs, {count_neg_seqs} neg seqs, "
                    f"{count_row_samples} rows."
                )

            if (
                (n_pos_seqs is None or count_pos_seqs >= n_pos_seqs)
                and (n_neg_seqs is None or count_neg_seqs >= n_neg_seqs)
                and (n_samples is None or count_row_samples >= n_samples)
                and not keep_all_positives
            ):
                logger.info(
                    f"Selection criteria met after processing {i - 1} files. "
                    f"Final counts: {count_pos_seqs} pos seqs, {count_neg_seqs} neg seqs, "
                    f"{count_row_samples} rows."
                )
                break

            chunk_name = chunk_path.name.replace("_features.parquet", "")
            orit_hits_path = self.orit_hits_dir / f"{chunk_name}_orit_hits.parquet"

            if not orit_hits_path.exists():
                continue

            df = pd.read_parquet(chunk_path)
            orit_hits = pd.read_parquet(orit_hits_path)
            add_orit_labels(df, orit_hits)

            df = df[df["seq_id"].isin(self.allowed_seq_ids)]
            if df.empty:
                continue

            for seq_id, group in df.groupby("seq_id"):
                is_pos_seq = (group["is_orit"] == 1).any()

                # 1. Sequence Sampling
                if is_pos_seq:
                    if n_pos_seqs is not None and count_pos_seqs < n_pos_seqs:
                        collected_dfs.append(group.copy())
                        count_pos_seqs += 1
                        continue
                else:
                    if n_neg_seqs is not None and count_neg_seqs < n_neg_seqs:
                        collected_dfs.append(group.copy())
                        count_neg_seqs += 1
                        continue

                # 2. Row Sampling
                if n_samples is not None and count_row_samples < n_samples:
                    candidates = group[group["is_orit"] == 0] if keep_all_positives else group

                    if not candidates.empty:
                        limit = min(max_samples_per_seq, len(candidates))
                        if limit > 0:
                            n_to_collect = self.rng.integers(1, limit + 1)
                            sampled_rows = candidates.sample(
                                n=n_to_collect, random_state=self.seed
                            )
                            collected_dfs.append(sampled_rows.copy())
                            count_row_samples += len(sampled_rows)

                # 3. Keeping positives
                if keep_all_positives:
                    pos_rows = group[group["is_orit"] == 1]
                    if not pos_rows.empty:
                        collected_dfs.append(pos_rows.copy())

            # Explicitly delete large dataframes and collect garbage
            del df
            del orit_hits

        return pd.concat(collected_dfs) if collected_dfs else pd.DataFrame()
