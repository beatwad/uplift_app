"""Feature extraction and transformation utilities for uplift campaign models.

This module provides helper functions to register and instantiate feature
calcers, compute feature tables from a database engine, and build
scikit-learn style pipelines of feature transformers.
"""

import sklearn.base as skbase
import sklearn.pipeline as skpipe
import dask.dataframe as dd

from typing import Dict, List

from . import extract
from . import transform
from .base import FeatureCalcer
from ..connection import Engine


def register_calcer(
    calcer_class: FeatureCalcer, calcer_reference: Dict[str, FeatureCalcer]
) -> None:
    """Register a feature calcer implementation in a reference dictionary.

    Parameters
    ----------
    calcer_class : FeatureCalcer
        Class implementing the `FeatureCalcer` interface. The class must expose
        a unique ``name`` attribute used as the registration key.
    calcer_reference : dict of str to FeatureCalcer
        Mutable mapping where the calcer class will be stored under its name.
    """
    calcer_reference[calcer_class.name] = calcer_class


CALCER_REFERENCE: Dict[str, FeatureCalcer] = {}
register_calcer(extract.ReceiptsBasicFeatureCalcer, CALCER_REFERENCE)
register_calcer(extract.UniqueCategoriesCalcer, CALCER_REFERENCE)
register_calcer(extract.ProductStatCalcer, CALCER_REFERENCE)
# register_calcer(extract.ProductQuantityCalcer, CALCER_REFERENCE)
register_calcer(extract.AgeGenderTimeCalcer, CALCER_REFERENCE)
register_calcer(extract.TargetFromCampaignsCalcer, CALCER_REFERENCE)


def create_calcer(
    name: str, calcer_reference: Dict[str, FeatureCalcer] = CALCER_REFERENCE, **kwargs
) -> FeatureCalcer:
    """Instantiate a registered feature calcer by name.

    Parameters
    ----------
    name : str
        Name of the calcer to create. Must match a key in ``calcer_reference``.
    calcer_reference : dict of str to FeatureCalcer, optional
        Mapping from calcer names to their classes. By default uses the
        module-level ``CALCER_REFERENCE``.
    **kwargs
        Additional keyword arguments forwarded to the calcer constructor.

    Returns
    -------
    FeatureCalcer
        Instantiated feature calcer.

    Raises
    ------
    KeyError
        If ``name`` is not present in ``calcer_reference``.
    """
    return calcer_reference[name](**kwargs)


def join_tables(tables: List[dd.DataFrame], on: List[str], how: str) -> dd.DataFrame:
    """Join multiple Dask dataframes on the same set of key columns.

    Parameters
    ----------
    tables : list of dask.dataframe.DataFrame
        Sequence of dataframes to be merged. The first table is used as the
        left side of the joins.
    on : list of str
        Column names to use as join keys. These columns must be present in all
        tables.
    how : str
        Merge strategy passed to :meth:`dask.dataframe.DataFrame.merge`
        (e.g. ``"inner"``, ``"left"``, ``"outer"``).

    Returns
    -------
    dask.dataframe.DataFrame
        Result of iteratively merging all input tables.
    """
    result = tables[0]
    for table in tables[1:]:
        result = result.merge(table, on=on, how=how)
    return result


def extract_features(
    engine: Engine,
    config: dict,
    calcer_reference: Dict[str, FeatureCalcer] = CALCER_REFERENCE,
) -> dd.DataFrame:
    """Compute feature tables defined by a configuration using a database engine.

    The function instantiates all requested feature calcers, verifies that they
    share the same set of key columns, computes each feature table, and merges
    the results into a single dataframe.

    Parameters
    ----------
    engine : Engine
        Database connection or execution engine used by calcers to fetch raw
        data.
    config : dict
        Iterable configuration describing each feature calcer. Each element is
        expected to be a mapping with at least keys ``"name"`` and ``"args"``.
        The ``"args"`` dictionary is passed to the calcer constructor and
        augmented with the ``engine``.
    calcer_reference : dict of str to FeatureCalcer, optional
        Registry mapping calcer names to their classes. Defaults to the
        module-level ``CALCER_REFERENCE``.

    Returns
    -------
    dask.dataframe.DataFrame
        Joined feature dataframe containing all computed features keyed by the
        common key columns.

    Raises
    ------
    KeyError
        If calcers do not agree on the set of key columns.
    """
    calcers = list()
    keys = None

    for feature_config in config:
        calcer_args = feature_config["args"]
        calcer_args["engine"] = engine

        calcer = create_calcer(
            feature_config["name"], calcer_reference=calcer_reference, **calcer_args
        )
        if keys is None:
            keys = set(calcer.keys)
        elif set(calcer.keys) != keys:
            raise KeyError(f"{calcer.keys}")

        calcers.append(calcer)

    computation_results = []
    for calcer in calcers:
        computation_results.append(calcer.compute())
    result = join_tables(computation_results, on=list(keys), how="outer")

    return result


def register_transformer(
    transformer_class: skbase.BaseEstimator,
    name: str,
    transformer_reference: Dict[str, skbase.BaseEstimator],
) -> None:
    """Register a transformer implementation in a reference dictionary.

    Parameters
    ----------
    transformer_class : sklearn.base.BaseEstimator
        Transformer class conforming to the scikit-learn estimator interface.
    name : str
        Name under which the transformer will be registered.
    transformer_reference : dict of str to BaseEstimator
        Mutable mapping where the transformer class will be stored.
    """
    transformer_reference[name] = transformer_class


TRANSFORMER_REFERENCE: Dict[str, skbase.BaseEstimator] = {}
register_transformer(transform.ExpressionTransformer, "expression", TRANSFORMER_REFERENCE)
register_transformer(transform.BinningTransformer, "binning", TRANSFORMER_REFERENCE)
register_transformer(transform.OneHotEncoder, "one_hot_encode", TRANSFORMER_REFERENCE)


def create_transformer(
    name: str,
    transformer_reference: Dict[str, skbase.BaseEstimator] = TRANSFORMER_REFERENCE,
    **kwargs,
) -> skbase.BaseEstimator:
    """Instantiate a registered transformer by name.

    Parameters
    ----------
    name : str
        Name of the transformer to create. Must match a key in
        ``transformer_reference``.
    transformer_reference : dict of str to BaseEstimator, optional
        Registry mapping transformer names to their classes. By default uses
        the module-level ``TRANSFORMER_REFERENCE``.
    **kwargs
        Additional keyword arguments forwarded to the transformer constructor.

    Returns
    -------
    sklearn.base.BaseEstimator
        Instantiated transformer.

    Raises
    ------
    KeyError
        If ``name`` is not present in ``transformer_reference``.
    """
    return transformer_reference[name](**kwargs)


def create_pipeline(
    transform_config: dict,
    transformer_reference: Dict[str, skbase.BaseEstimator] = TRANSFORMER_REFERENCE,
) -> skpipe.Pipeline:
    """Build a scikit-learn pipeline from a transformation configuration.

    Parameters
    ----------
    transform_config : dict
        Iterable configuration describing each pipeline stage. Each element is
        expected to be a mapping with keys:

        - ``"name"``: transformer name registered in ``transformer_reference``.
        - ``"args"``: dictionary of keyword arguments for the transformer.
        - ``"uname"`` (optional): unique name for the pipeline step. If not
          provided, a default name ``"stage_{i}"`` is used.

    transformer_reference : dict of str to BaseEstimator, optional
        Registry mapping transformer names to their classes. Defaults to the
        module-level ``TRANSFORMER_REFERENCE``.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Configured pipeline consisting of the specified transformers.
    """
    transformers = list()

    for i, transformer_config in enumerate(transform_config):
        transformer_args = transformer_config["args"]

        transformer = create_transformer(
            transformer_config["name"],
            transformer_reference=transformer_reference,
            **transformer_args,
        )
        uname = transformer_config.get("uname", f"stage_{i}")

        transformers.append((uname, transformer))

    pipeline = skpipe.Pipeline(transformers)
    return pipeline
