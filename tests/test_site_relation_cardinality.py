"""Regression tests for compact site-relation attention cardinality."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _bond_attention_class():
    path = (
        Path(__file__).resolve().parents[1]
        / "Gamma_Honeycomb"
        / "18-site"
        / "vit_model.py"
    )
    spec = importlib.util.spec_from_file_location("_test_bond_aware_vit_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.BondAwareSelfAttention


def _site_relation_module():
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    path = site_dir / "vit_site_type_relation_model.py"
    previous_path = list(sys.path)
    previous_vit_model = sys.modules.get("vit_model")
    test_module_name = "_test_site_relation_model"
    previous_relation_model = sys.modules.get(test_module_name)
    sys.path.insert(0, str(site_dir))
    try:
        # Other NIS tests import the 8-site module under this absolute name.
        # Load the 18-site sibling explicitly so its relation model receives
        # the matching BondAwareTransformerBlock implementation.
        vit_spec = importlib.util.spec_from_file_location("vit_model", site_dir / "vit_model.py")
        vit_module = importlib.util.module_from_spec(vit_spec)
        assert vit_spec.loader is not None
        sys.modules["vit_model"] = vit_module
        vit_spec.loader.exec_module(vit_module)

        spec = importlib.util.spec_from_file_location(test_module_name, path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[test_module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = previous_path
        if previous_vit_model is None:
            sys.modules.pop("vit_model", None)
        else:
            sys.modules["vit_model"] = previous_vit_model
        if previous_relation_model is None:
            sys.modules.pop(test_module_name, None)
        else:
            sys.modules[test_module_name] = previous_relation_model


class _ColoredPathGraph:
    """Minimal bipartite graph exposing NetKet's graph edge interface."""

    n_nodes = 6

    def edges(self, return_color=False):
        assert return_color
        return ((0, 1, 0), (1, 2, 1), (2, 3, 2), (3, 4, 0), (4, 5, 1))


def test_bond_attention_infers_relation_cardinality():
    attention = _bond_attention_class()(
        embed_dim=4,
        num_heads=1,
        relation_matrix=((0, 5), (5, 0)),
        data_type=jnp.float64,
    )
    variables = attention.init(jax.random.PRNGKey(0), jnp.ones((2, 2, 4)))

    assert variables["params"]["bond_attention_bias"].shape == (1, 6)
    assert attention.apply(variables, jnp.ones((2, 2, 4))).shape == (2, 2, 4)


def test_bond_attention_rejects_too_small_explicit_relation_table():
    attention = _bond_attention_class()(
        embed_dim=4,
        num_heads=1,
        relation_matrix=((0, 5), (5, 0)),
        num_relation_types=5,
        data_type=jnp.float64,
    )

    with pytest.raises(ValueError, match="requires 6 relation types"):
        attention.init(jax.random.PRNGKey(1), jnp.ones((1, 2, 4)))


def test_generic_far_relation_uses_one_class_for_all_distant_pairs():
    relation_module = _site_relation_module()
    graph = _ColoredPathGraph()

    compact = np.asarray(relation_module.build_kitaev_relation_matrix(graph), dtype=np.int32)

    assert set(np.unique(compact)) == set(range(7))
    assert compact.max() == 6
    # Pairs at graph distances four and five both use the same far-site id.
    assert compact[0, 4] == compact[0, 5] == 6


def test_patch_expansion_preserves_compact_far_relation_cardinality():
    relation_module = _site_relation_module()
    # Each 2-site patch has only generic far-site links to the other patch.
    # This catches a regression where the historical default id 7 is emitted
    # even though the compact relation matrix has only ids 0..6.
    compact = (
        (0, 1, 6, 6),
        (1, 0, 6, 6),
        (6, 6, 0, 2),
        (6, 6, 2, 0),
    )

    patch_relations = np.asarray(
        relation_module.site_relation_to_patch_relation_expanded(compact, patch_size=2),
        dtype=np.int32,
    )

    assert patch_relations.max() == 6
    assert 7 not in patch_relations
    assert patch_relations[0, 1] == patch_relations[1, 0] == 6
