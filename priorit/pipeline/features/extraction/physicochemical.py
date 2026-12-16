import logging

import pandas as pd
from priorit._vendor.repdna.ac import DAC
from priorit._vendor.repdna.psenac import PseKNC

from priorit.util import logger as util_logger
from priorit.util.bio import dna
from priorit.util.progress_tracker import ProgressTracker

logger = util_logger.get_logger()


attributes_names = [
    "Base stacking",
    "Protein induced deformability",
    "B-DNA twist",
    "Dinucleotide GC Content",
    "A-philicity",
    "Propeller twist",
    "Duplex stability:(freeenergy)",
    "Duplex tability(disruptenergy)",
    "DNA denaturation",
    "Bending stiffness",
    "Protein DNA twist",
    "Stabilising energy of Z-DNA",
    "Aida_BA_transition",
    "Breslauer_dG",
    "Breslauer_dH",
    "Breslauer_dS",
    "Electron_interaction",
    "Hartman_trans_free_energy",
    "Helix-Coil_transition",
    "Ivanov_BA_transition",
    "Lisser_BZ_transition",
    "Polar_interaction",
    "SantaLucia_dG",
    "SantaLucia_dH",
    "SantaLucia_dS",
    "Sarai_flexibility",
    "Stability",
    "Stacking_energy",
    "Sugimoto_dG",
    "Sugimoto_dH",
    "Sugimoto_dS",
    "Watson-Crick_interaction",
    "Twist",
    "Tilt",
    "Roll",
    "Shift",
    "Slide",
    "Rise",
]


def _transform_attribute_name(attribute):
    replacements = {
        " ": "_",
        "-": "_",
        ":": "",
        "(": "_",
        ")": "",
    }

    for old_char, new_char in replacements.items():
        attribute = attribute.replace(old_char, new_char)

    return attribute.lower()


attributes_names = [_transform_attribute_name(att) for att in attributes_names]


def make_dac_vec(sequences):
    dac = DAC(2)
    physicochemical_attributes_vec = []
    tracker = ProgressTracker(
        sequences, total=len(sequences), task_name="Computing physicochemical attributes (DAC)", log_level=logging.INFO
    )
    for row in tracker:
        physicochemical_attributes_vec.extend(dac.make_dac_vec([row], all_property=True))
    return physicochemical_attributes_vec


def add_physicochemical_attr(
    df, before: int = None, after: int = None, dna_field_name="locus_dna"
):
    logger.debug(f"Start adding physicochemical attributes before={before}, after={after}")
    # Extract DNA
    if before is not None and after is not None:
        seqs = (
            df[dna_field_name]
            .apply(lambda x: dna.extract_range_around_mid(x, before, after))
            .values.tolist()
        )
    else:
        seqs = df[dna_field_name].tolist()
    # Calculate physicochemical attributes
    physicochemical_attributes_vec = make_dac_vec(seqs)
    # Rename columns to uniform names
    if before is not None and after is not None:
        new_column_names = [
            f"{before}_{after}_physicochemical_att_{att}_lag_1" for att in attributes_names
        ]
        new_column_names.extend(
            [f"{before}_{after}_physicochemical_att_{att}_lag_2" for att in attributes_names]
        )
    else:
        new_column_names = [f"physicochemical_att_{att}_lag_1" for att in attributes_names]
        new_column_names.extend([f"physicochemical_att_{att}_lag_2" for att in attributes_names])
    # Create final output
    physicochemical_attributes_df = pd.DataFrame(
        physicochemical_attributes_vec, columns=new_column_names, index=df.index
    )
    logger.debug("Done adding physicochemical attributes")
    return physicochemical_attributes_df


def make_knc_vec(sequences):
    pseknc = PseKNC(k=4, lamada=20)
    physicochemical_attributes_vec = []
    tracker = ProgressTracker(
        sequences,
        total=len(sequences),
        task_name="Computing physicochemical attributes (PseKNC)",
        log_level=logging.INFO,
    )
    for row in tracker:
        physicochemical_attributes_vec.extend(pseknc.make_pseknc_vec([row]))
    return physicochemical_attributes_vec


def add_knc_attr(df, before: int = None, after: int = None, dna_field_name="locus_dna"):
    logger.debug(f"Start adding knc attributes before={before}, after={after}")
    # Extract DNA
    if before is not None and after is not None:
        seqs = (
            df[dna_field_name]
            .apply(lambda x: dna.extract_range_around_mid(x, before, after))
            .values.tolist()
        )
    else:
        seqs = df[dna_field_name].tolist()

    # Calculate physicochemical attributes
    physicochemical_attributes_vec = make_knc_vec(seqs)

    new_column_names = []
    for i in range(len(physicochemical_attributes_vec[0])):
        if before is not None and after is not None:
            new_column_names.append(f"{before}_{after}_physicochemical_knc_{i + 1}")
        else:
            new_column_names.append(f"physicochemical_knc_{i + 1}")
    # Create final output
    physicochemical_attributes_df = pd.DataFrame(
        physicochemical_attributes_vec, columns=new_column_names, index=df.index
    )

    logger.debug("Done adding knc attributes")
    return physicochemical_attributes_df
