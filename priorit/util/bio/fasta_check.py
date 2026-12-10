from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pyfaidx

from priorit.util.bio import dna

MAX_SEQUENCE_LENGTH = 500_000
# The cap the published feature extraction ran with; longer sequences were never evaluated.
EVALUATED_SEQUENCE_LENGTH = 250_000
ADVISED_SEQUENCE_COUNT = 50
# Matches the default entry_size of dataset.loci.create_loci_set, which drops shorter sequences.
MIN_SEQUENCE_LENGTH = 200

_SEQ_IDS_SHOWN = 5


@dataclass(frozen=True)
class RecordSummary:
    seq_id: str
    length: int
    ambiguous_base_count: int = 0
    non_dna_char_count: int = 0


@dataclass
class FastaReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def summarize(seq_id: str, sequence: str) -> RecordSummary:
    char_counts = Counter(sequence.upper())
    ambiguous_base_count = sum(
        count for char, count in char_counts.items() if char in dna.AMBIGUITY_CODE_TO_BASE
    )
    non_dna_char_count = sum(
        count
        for char, count in char_counts.items()
        if char not in dna.DNA_BASES and char not in dna.AMBIGUITY_CODE_TO_BASE
    )
    return RecordSummary(seq_id, len(sequence), ambiguous_base_count, non_dna_char_count)


def _truncated_seq_id_list(seq_ids: list[str]) -> str:
    shown_seq_ids = ", ".join(seq_ids[:_SEQ_IDS_SHOWN])
    hidden_count = len(seq_ids) - _SEQ_IDS_SHOWN
    return f"{shown_seq_ids} and {hidden_count} more" if hidden_count > 0 else shown_seq_ids


def evaluate(
    record_summaries: list[RecordSummary], allow_long: bool = False, skip_long: bool = False
) -> FastaReport:
    """Apply the size and alphabet checks to the summaries of one fasta."""
    fasta_report = FastaReport()

    too_long_seq_ids = [r.seq_id for r in record_summaries if r.length > MAX_SEQUENCE_LENGTH]
    if too_long_seq_ids and skip_long:
        fasta_report.warnings.append(
            f"sequences longer than {MAX_SEQUENCE_LENGTH:,} bp are skipped: "
            f"{_truncated_seq_id_list(too_long_seq_ids)}"
        )
        record_summaries = [r for r in record_summaries if r.length <= MAX_SEQUENCE_LENGTH]
    elif too_long_seq_ids and not allow_long:
        fasta_report.errors.append(
            f"has sequences longer than {MAX_SEQUENCE_LENGTH:,} bp: "
            f"{_truncated_seq_id_list(too_long_seq_ids)}. "
            f"Pass --skip-long-sequences to leave them out, or --allow-long-sequences to score "
            f"them anyway."
        )
    elif too_long_seq_ids:
        fasta_report.warnings.append(
            f"sequences longer than {MAX_SEQUENCE_LENGTH:,} bp will use a lot of memory: "
            f"{_truncated_seq_id_list(too_long_seq_ids)}"
        )

    non_dna_summaries = [r for r in record_summaries if r.non_dna_char_count]
    if non_dna_summaries:
        fasta_report.errors.append(
            f"has sequences that are not DNA ("
            f"{sum(r.non_dna_char_count for r in non_dna_summaries):,} characters other than "
            f"nucleotides and IUPAC codes): "
            f"{_truncated_seq_id_list([r.seq_id for r in non_dna_summaries])}"
        )

    unevaluated_seq_ids = [
        r.seq_id for r in record_summaries if r.length > EVALUATED_SEQUENCE_LENGTH
    ]
    if unevaluated_seq_ids:
        fasta_report.warnings.append(
            f"sequences longer than {EVALUATED_SEQUENCE_LENGTH:,} bp are outside the range the "
            f"model was evaluated on: {_truncated_seq_id_list(unevaluated_seq_ids)}"
        )

    too_short_seq_ids = [r.seq_id for r in record_summaries if r.length < MIN_SEQUENCE_LENGTH]
    if too_short_seq_ids:
        fasta_report.warnings.append(
            f"sequences shorter than {MIN_SEQUENCE_LENGTH} bp are skipped: "
            f"{_truncated_seq_id_list(too_short_seq_ids)}"
        )

    ambiguous_summaries = [r for r in record_summaries if r.ambiguous_base_count]
    if ambiguous_summaries:
        fasta_report.warnings.append(
            f"{sum(r.ambiguous_base_count for r in ambiguous_summaries):,} ambiguous positions "
            f"(IUPAC codes such as N) in "
            f"{_truncated_seq_id_list([r.seq_id for r in ambiguous_summaries])} are each "
            f"replaced by a fixed base before scoring"
        )

    if len(record_summaries) > ADVISED_SEQUENCE_COUNT:
        fasta_report.warnings.append(
            f"holds {len(record_summaries)} sequences; more than {ADVISED_SEQUENCE_COUNT} in one "
            f"fasta makes a run slow and memory heavy"
        )
    return fasta_report


def check_fasta(
    path: Path | str, allow_long: bool = False, skip_long: bool = False
) -> FastaReport:
    """Validate an input fasta before any annotation starts."""
    try:
        with pyfaidx.Fasta(str(path)) as fasta:
            record_summaries = [
                RecordSummary(seq_id, len(fasta[seq_id])) for seq_id in fasta.keys()
            ]
            refuses_long = not allow_long and not skip_long
            if refuses_long and any(r.length > MAX_SEQUENCE_LENGTH for r in record_summaries):
                return evaluate(record_summaries, allow_long, skip_long)
            record_summaries = [summarize(seq_id, str(fasta[seq_id])) for seq_id in fasta.keys()]
    except (pyfaidx.FastaIndexingError, pyfaidx.UnsupportedCompressionFormat, ValueError) as exc:
        return FastaReport(errors=[f"is not a usable fasta: {exc}"])
    except pyfaidx.FastaNotFoundError as exc:
        return FastaReport(errors=[f"cannot be read: {exc}"])
    except OSError:
        path = Path(path)
        return FastaReport(
            errors=[
                f"cannot be indexed: {path.name}.fai could not be written next to it, so "
                f"{path.parent} is probably not writable. Copy the fasta to a writable directory."
            ]
        )
    return evaluate(record_summaries, allow_long, skip_long)
