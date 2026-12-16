from dataclasses import dataclass
from typing import ClassVar, Optional


from priorit.util.df_util import DataFrameConvertible


# Represents a location (locus) in a sequence, with its DNA
@dataclass
class LocusDNA(DataFrameConvertible):
    locus_id: str
    locus_dna: str
    locus_len: int
    index_field: ClassVar[Optional[str]] = "locus_id"


# Represents the folded secondary structure of a locus
@dataclass
class LocusDNAFold(DataFrameConvertible):
    locus_id: str
    structure: str
    minimum_free_energy: str
    index_field: ClassVar[Optional[str]] = "locus_id"


# Represents the DNA fold features of a locus in a sequence
@dataclass
class LocusDNAFeatures(DataFrameConvertible):
    locus_id: str
    biggest_stem: int
    number_of_loops: int
    total_stem_length: int
    avg_loop_size: int
    h_num_loop: int
    h_max_loop_size: int
    h_total_loop_size: int
    h_avg_loop_size: int
    h_max_flanking_stem_size: int
    h_nic_to_hairpin_dist: int
    index_field: ClassVar[Optional[str]] = "locus_id"


# Represents the plasmid-wide features of a sequence
@dataclass
class SequenceFeatures(DataFrameConvertible):
    seq_id: str
    num_gene: int
    gc_content: float
    seq_entropy: float
    seq_conjugative: bool
    seq_mobilizable: bool
    coding_percentage_plus: float
    coding_percentage_minus: float
    index_field: ClassVar[Optional[str]] = "seq_id"
