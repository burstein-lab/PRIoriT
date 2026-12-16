"""
Transformer wrappers and the factories that name them.

Each `make_*_transformer_info` returns the `(step_name, transformer, columns)` triple a
`ColumnTransformer` takes. The step names matter: the searches in `model_selection/` drive them
through `set_params`, and `get_feature_names_out` reports them.
"""

import time
from typing import List, Optional

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from sklearn.base import BaseEstimator, TransformerMixin, MetaEstimatorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import StandardScaler

from priorit.util import logger as util_logger

logger = util_logger.get_logger()


class VerboseTransformer(BaseEstimator, MetaEstimatorMixin, TransformerMixin):
    def __init__(self, transformer, name=None):
        self.transformer = transformer
        self.name = name

    def fit(self, X, y=None, **kwargs):
        name = self.name or self.transformer.__class__.__name__
        logger.debug(f"[{name}] Fitting... Shape: {getattr(X, 'shape', 'unknown')}")
        start = time.time()
        self.transformer.fit(X, y, **kwargs)
        logger.debug(f"[{name}] Fitted in {time.time() - start:.2f}s")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        name = self.name or self.transformer.__class__.__name__
        logger.debug(f"[{name}] Transforming... Shape: {getattr(X, 'shape', 'unknown')}")
        start = time.time()
        res = self.transformer.transform(X)
        logger.debug(f"[{name}] Transformed in {time.time() - start:.2f}s")
        return res

    def get_feature_names_out(self, input_features=None):
        return self.transformer.get_feature_names_out(input_features)

    def __getattr__(self, item):
        return getattr(self.transformer, item)


class PreTrainedWord2VecEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, model_path: str, vector_size=16):
        self.model_path = model_path
        self.vector_size = vector_size
        self.vectors = None
        self.key_to_index = None
        self.columns = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.columns = X.columns
        else:
            raise ValueError("Input must be a pandas DataFrame.")

        kv = KeyedVectors.load(self.model_path, mmap="r")
        self.vectors = kv.vectors
        self.key_to_index = kv.key_to_index

        if self.vectors.shape[1] != self.vector_size:
            logger.warning(
                f"Loaded vector size {self.vectors.shape[1]} does not match expected "
                f"{self.vector_size}"
            )
            self.vector_size = self.vectors.shape[1]

        self.is_fitted_ = True
        return self

    def transform(self, X):
        if self.vectors is None:
            raise ValueError("Transformer not fitted")

        dfs = []
        for col in self.columns:
            words = X[col].astype(str).values

            # Map words to indices, -1 for OOV
            indices = [self.key_to_index.get(w, -1) for w in words]
            indices = np.array(indices, dtype=np.int32)

            # Create embedding matrix
            embeddings = np.zeros((len(words), self.vector_size), dtype=np.float32)

            # Fill valid embeddings
            valid_mask = indices != -1
            if np.any(valid_mask):
                embeddings[valid_mask] = self.vectors[indices[valid_mask]]

            emb_cols = [f"{col}_emb_{i}" for i in range(self.vector_size)]
            df_emb = pd.DataFrame(embeddings, columns=emb_cols, index=X.index)
            dfs.append(df_emb)

        return pd.concat(dfs, axis=1)

    def get_feature_names_out(self, input_features=None):
        if self.columns is None:
            if input_features is not None:
                cols = input_features
            else:
                raise ValueError("Not fitted or input_features missing")
        else:
            cols = self.columns

        feature_names = []
        for col in cols:
            feature_names.extend([f"{col}_emb_{i}" for i in range(self.vector_size)])
        return np.array(feature_names, dtype=object)

    def set_output(self, *, transform=None):
        # We return DataFrame anyway
        return self


class TunableTransformer(Pipeline):
    def __init__(self, steps):
        super().__init__(steps)


def prepend_imputer(steps, imputer: Optional[any] = None):
    if imputer is not None:
        imputer = VerboseTransformer(imputer, name="imputer")
        steps.insert(0, ("imputer", imputer))
    return steps


def make_general_transformer_info(
    transformer, features: List[str], imputer: Optional[any] = None, step_name: str = "general"
):
    transformer = VerboseTransformer(transformer, name=step_name)
    steps = [(f"{step_name}_step", transformer)]
    steps = prepend_imputer(steps, imputer)
    transformer = Pipeline(steps=steps)

    return f"{step_name}_transformer", transformer, features


def make_passthrough_transformer_info(
    features: List[str], imputer: Optional[any] = None, step_name: str = "passthrough"
):
    if imputer is not None:
        steps = []
        steps = prepend_imputer(steps, imputer)
        return step_name, Pipeline(steps=steps), features
    return step_name, "passthrough", features


def make_standard_transformer_info(
    features: List[str], imputer: Optional[any] = None, step_name: str = "standard"
):
    return make_general_transformer_info(StandardScaler(), features, imputer, step_name)


def _safe_boolean_cast(df):
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map({"True": True, "False": False}).fillna(df[col])

    try:
        return df.astype(int)
    except Exception as e:
        logger.error(f"Failed to cast to int in boolean transformer. Dtypes:\n{df.dtypes}")
        raise e


def make_boolean_transformer_info(
    features: List[str], imputer: Optional[any] = None, step_name: str = "boolean"
):
    return make_general_transformer_info(
        FunctionTransformer(_safe_boolean_cast, feature_names_out="one-to-one"),
        features,
        imputer,
        step_name,
    )


def _nullable_bool_to_int(x):
    if isinstance(x, pd.DataFrame):
        df = x.copy()
    else:
        df = pd.DataFrame(x)

    # Map values to integers. Values not in the map become NaN.
    # Note: True == 1 and False == 0 in Python, so this handles boolean and 0/1 ints.
    mapping = {True: 1, "True": 1, False: 0, "False": 0}

    for col in df.columns:
        df[col] = df[col].map(mapping).fillna(2).astype(np.int32)

    return df


def make_nullable_boolean_transformer_info(
    features: List[str], imputer: Optional[any] = None, step_name: str = "nullable_boolean"
):
    return make_general_transformer_info(
        FunctionTransformer(_nullable_bool_to_int, feature_names_out="one-to-one"),
        features,
        imputer,
        step_name,
    )


def make_pretrained_word2vec_transformer_info(
    features: List[str],
    model_path: str,
    vector_size: int = 16,
    imputer: Optional[any] = None,
    step_name: str = "pretrained_word2vec_encoding",
):
    return make_general_transformer_info(
        PreTrainedWord2VecEmbedder(model_path=model_path, vector_size=vector_size),
        features,
        imputer,
        step_name,
    )
