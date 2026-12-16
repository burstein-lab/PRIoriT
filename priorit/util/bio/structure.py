from ViennaRNA import RNA

_params_loaded = False


def extract_dna_fold_structure(dna_str):
    global _params_loaded
    if not _params_loaded:
        # RNA.params_load_DNA_Mathews2004()
        RNA.params_load_DNA_Mathews1999()
        _params_loaded = True
    structure, minimum_free_energy = RNA.fold(str(dna_str))
    return structure, minimum_free_energy
