import pandas as pd
from Bio.Seq import Seq

DNA_BASES = frozenset("ACGT")
# IUPAC nucleotide ambiguity codes (each stands for a set of possible bases, e.g. R = A or G),
# each replaced by one fixed base from its set. X is a common non-IUPAC synonym of N.
AMBIGUITY_CODE_TO_BASE = {
    "D": "A",
    "W": "A",
    "K": "G",
    "M": "C",
    "R": "G",
    "Y": "T",
    "S": "C",
    "N": "T",
    "H": "A",
    "V": "A",
    "B": "C",
    "X": "A",
}


def simplify(df: pd.DataFrame, dna_col_name: str = "seq_dna"):
    """
    This function resolves nucleotide ambiguity codes in the DNA sequences based on the IUPAC rules,
    replacing ambiguous codes with the most likely nucleotide at each position.

    :param df: The DataFrame containing DNA sequences.
    :param dna_col_name: The column name in the DataFrame where DNA sequences are stored. Default
                         is "seq_dna".

    :return: The modified DataFrame with simplified DNA sequences.
    """
    df[dna_col_name] = df[dna_col_name].str.upper()
    for code, base in AMBIGUITY_CODE_TO_BASE.items():
        df[dna_col_name] = df[dna_col_name].str.replace(code, base)

    return df


################################################################################################
# Note on indexing:                                                                            #
# pyfaidx uses a regular string indexing. This means the first index starts with 0, the last   #
# index is at len(seq) - 1, and when using [0,len] it actually the mathematical range [0,len)  #
# Regular bioinformatics sequencing starts with 1, the last index is at len(seq), and when     #
# using [1,len] it works the same as the mathematical range. To change between the two:        #
# Range Bioinformatics -> Range Str:  [start, end] -> [start - 1, end]                         #
# Char Bioinformatics -> Char Str: [index] -> [index - 1] (no matter where)                    #
# Last element Bioinformatics -> Last element Str: [len(seq)] -> [len(seq) - 1]                #
################################################################################################


def get_subseq_dna(seq_dna: str, start: int, end: int, strand: str):
    """
    Get a subsequence from a DNA sequence while considering the strand.
    Receive the index in bioinformatics terms, but get it from a string using CS indexing
    :param seq_dna: The input DNA sequence string.
    :param start: The starting position (1-based) of the subsequence.
    :param end: The ending position (1-based) of the subsequence.
    :param strand: The strand orientation, either "+" or "-".
    :return: The subsequence of DNA
    """
    subseq_dna = seq_dna[start - 1 : end]
    if strand == "-":
        return str(Seq(subseq_dna).reverse_complement())
    return subseq_dna


# Extract range around the mid-point of a sequence
def extract_range_around_mid(sequence, before, after):
    midpoint = len(sequence) // 2
    start = max(midpoint - before, 0)
    end = min(midpoint + after, len(sequence))
    return sequence[start:end]
