"""
The two `ColumnTransformer` recipes.

`create_tuned_preprocessor` is the production recipe, and the one a saved `main_model.pkl` holds.
`create_base_preprocessor` is used only by sample selection. Both leave `remainder` at its
default, so a column that no group in `columns.py` claims never reaches the classifier.
"""

from pathlib import Path
from typing import Optional, List, Union

import numpy as np
import pandas as pd
from priorit.pipeline.model import columns, transformers
from priorit.util import logger as util_logger
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

logger = util_logger.get_logger()


def create_tuned_preprocessor(
    df: pd.DataFrame,
    models_dir: Union[Path, str],
    passthrough_columns: Optional[List[str]] = None,
    word2vec: bool = True,
) -> ColumnTransformer:
    """
    :param models_dir: Directory holding the two Word2Vec embeddings, read by path during `fit`.
    :param word2vec: Embed the nearby genes' ids and KOs. False drops those columns from the
        model, for a caller that has no pre-trained embeddings.
    """
    models_dir = Path(models_dir)
    knc_features = columns.find_columns(df, columns.KNC_REGEX, is_regex=True)
    physico_features = columns.find_columns(df, columns.PHYSICO_REGEX, is_regex=True)
    float_features = columns.find_columns(df, columns.FLOAT_FEATURES_LIST, is_regex=False)
    distance_features = columns.find_columns(df, columns.DISTANCE_REGEX, is_regex=True)
    small_int_features = columns.find_columns(df, columns.SMALL_INT_FEATURES_LIST, is_regex=False)
    large_int_features = columns.find_columns(df, columns.LARGE_INT_FEATURES_LIST, is_regex=False)
    boolean_features = columns.find_columns(df, columns.BOOLEAN_FEATURES_LIST, is_regex=False)
    genes_categories_features = columns.find_columns(
        df, columns.GENES_CATEGORIES_REGEX, is_regex=True
    )
    relation_features = columns.find_columns(df, columns.RELATION_REGEX, is_regex=True)
    mobility_features = columns.find_columns(df, columns.MOBILITY_FEATURES_LIST, is_regex=False)
    gene_id_features = columns.find_columns(df, columns.GENE_ID_REGEX, is_regex=True)
    gene_ko_features = columns.find_columns(df, columns.GENE_KO_REGEX, is_regex=True)
    count_features = columns.find_columns(df, columns.COUNT_FEATURES_LIST, is_regex=False)
    count_zero_inflated_features = columns.find_columns(
        df, columns.COUNT_ZERO_INFLATED_REGEX, is_regex=True
    )

    word2vec_transformers = []
    if word2vec:
        word2vec_transformers = [
            transformers.make_pretrained_word2vec_transformer_info(
                features=gene_id_features,
                imputer=None,
                step_name="gene_id_word2vec",
                model_path=str(models_dir / "word2vec_gene_id.model"),
            ),
            transformers.make_pretrained_word2vec_transformer_info(
                features=gene_ko_features,
                imputer=None,
                step_name="gene_ko_word2vec",
                model_path=str(models_dir / "word2vec_gene_ko.model"),
            ),
        ]

    preprocessor = ColumnTransformer(
        verbose_feature_names_out=False,
        transformers=[
            transformers.make_passthrough_transformer_info(
                features=knc_features, imputer=None, step_name="knc_passthrough"
            ),
            transformers.make_passthrough_transformer_info(
                features=physico_features, imputer=None, step_name="physico_passthrough"
            ),
            transformers.make_passthrough_transformer_info(
                features=float_features,
                imputer=None,
                step_name="float_passthrough",
            ),
            transformers.make_passthrough_transformer_info(
                features=distance_features,
                imputer=SimpleImputer(strategy="median", add_indicator=True),
                step_name="distance_passthrough",
            ),
            transformers.make_passthrough_transformer_info(
                features=small_int_features,
                imputer=None,
                step_name="small_int_passthrough",
            ),
            transformers.make_standard_transformer_info(
                features=large_int_features,
                imputer=None,
                step_name="large_int_standard",
            ),
            transformers.make_boolean_transformer_info(
                features=boolean_features,
                imputer=None,
                step_name="boolean",
            ),
            transformers.make_nullable_boolean_transformer_info(
                features=genes_categories_features,
                imputer=None,
                step_name="gene_categories_nullable_boolean",
            ),
            (
                "relation_onehot",
                transformers.TunableTransformer(
                    steps=[
                        (
                            "ordinal",
                            transformers.VerboseTransformer(
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value", unknown_value=-1
                                ),
                                name="ordinal",
                            ),
                        ),
                        (
                            "onehot",
                            transformers.VerboseTransformer(
                                OneHotEncoder(
                                    categories="auto", dtype=np.int32, handle_unknown="ignore"
                                ),
                                name="onehot",
                            ),
                        ),
                    ]
                ),
                relation_features,
            ),
            (
                "mobility_onehot",
                transformers.TunableTransformer(
                    steps=[
                        (
                            "ordinal",
                            transformers.VerboseTransformer(
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value", unknown_value=-1
                                ),
                                name="ordinal",
                            ),
                        ),
                        (
                            "onehot",
                            transformers.VerboseTransformer(
                                OneHotEncoder(
                                    categories="auto", dtype=np.int32, handle_unknown="ignore"
                                ),
                                name="onehot",
                            ),
                        ),
                    ]
                ),
                mobility_features,
            ),
            *word2vec_transformers,
            transformers.make_passthrough_transformer_info(
                features=count_features,
                imputer=None,
                step_name="count_passthrough",
            ),
            transformers.make_standard_transformer_info(
                features=count_zero_inflated_features,
                imputer=None,
                step_name="count_zero_inflated_standard",
            ),
        ],
    )

    if passthrough_columns is not None:
        preprocessor.transformers.append(("passthrough_cols", "passthrough", passthrough_columns))

    return preprocessor
