"""Regression coverage for every direct Gamma weighted-NIS target variant."""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.core import freeze, unfreeze


_NIS_DIR = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "8-site" / "nis_experiments"
if str(_NIS_DIR) not in sys.path:
    sys.path.insert(0, str(_NIS_DIR))

from run_gamma_nis import (
    NISRunConfig,
    build_hamiltonian,
    build_target_model,
    gamma_site_permutation_symmetry_group,
)
from hamiltonian import gamma_hamiltonian


@pytest.mark.parametrize("variant", ("plain", "site_relation", "inputproj", "symmproj"))
def test_every_gamma_nis_target_variant_initializes_and_evaluates(variant):
    graph, symmetry_group, _hilbert, _hamiltonian = gamma_hamiltonian(8)
    config = NISRunConfig(
        variant=variant,
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
    )
    model = build_target_model(config, graph, symmetry_group)
    sigma = jnp.ones((2, graph.n_nodes), dtype=jnp.float64)
    variables = model.init(jax.random.PRNGKey(0), sigma)
    log_psi = model.apply(variables, sigma)

    assert log_psi.shape == (2,)
    assert jnp.all(jnp.isfinite(log_psi))


def test_18site_gated_target_initializes_with_seven_relation_classes():
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    config = NISRunConfig(
        num_sites=18,
        site_dir=str(site_dir),
        variant="gated",
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
    )
    graph, symmetry_group, _hilbert, _hamiltonian = build_hamiltonian(config)
    model = build_target_model(config, graph, symmetry_group)
    sigma = jnp.ones((2, graph.n_nodes), dtype=jnp.float64)
    variables = model.init(jax.random.PRNGKey(1), sigma)
    log_psi = model.apply(variables, sigma)

    parameter_shapes = [leaf.shape for leaf in jax.tree.leaves(variables["params"])]
    assert (2, 7) in parameter_shapes
    assert (2, 7, 2) in parameter_shapes
    assert "pos_emb" not in variables["params"]
    assert log_psi.shape == (2,)
    assert jnp.all(jnp.isfinite(log_psi))


def test_gated_relation_value_modulation_is_neutral_and_trainable_at_start():
    """Zero-initialised FiLM deltas reproduce additive relation-value attention."""
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    common = dict(
        num_sites=18,
        site_dir=str(site_dir),
        variant="gated",
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
        gated_output_head_variant="real_amplitude_phase_mlp",
    )
    baseline_config = NISRunConfig(**common)
    modulated_config = NISRunConfig(
        **common, gated_relation_value_modulation=True
    )
    graph, symmetry_group, _hilbert, _hamiltonian = build_hamiltonian(baseline_config)
    sigma = jnp.where(jnp.arange(graph.n_nodes) % 2 == 0, 1.0, -1.0)[None, :]

    baseline_model = build_target_model(baseline_config, graph, symmetry_group)
    modulated_model = build_target_model(modulated_config, graph, symmetry_group)
    baseline_variables = baseline_model.init(jax.random.PRNGKey(123), sigma)
    baseline_log_psi = baseline_model.apply(baseline_variables, sigma)

    # Start the modulated model from the exact baseline parameter tree and add
    # only its two zero-valued parameter tables.
    modulated_parameters = unfreeze(baseline_variables["params"])
    attention_parameters = modulated_parameters[
        "GatedSiteTypeRelationTransformerBlock_0"
    ]["RelationAwareSelfAttention"]
    attention_parameters["relation_value_scale_delta"] = jnp.zeros((2, 7, 2))
    attention_parameters["relation_value_shift"] = jnp.zeros((2, 7, 2))
    modulated_parameters = freeze(modulated_parameters)

    neutral_log_psi = modulated_model.apply({"params": modulated_parameters}, sigma)
    assert jnp.allclose(neutral_log_psi, baseline_log_psi, rtol=1.0e-12, atol=1.0e-12)

    shifted_parameters = unfreeze(modulated_parameters)
    shifted_parameters["GatedSiteTypeRelationTransformerBlock_0"][
        "RelationAwareSelfAttention"
    ]["relation_value_shift"] = jnp.ones((2, 7, 2), dtype=jnp.float64)
    shifted_parameters = freeze(shifted_parameters)
    shifted_log_psi = modulated_model.apply({"params": shifted_parameters}, sigma)
    assert not jnp.allclose(shifted_log_psi, neutral_log_psi)

    def real_loss(parameters):
        return jnp.sum(jnp.real(modulated_model.apply({"params": parameters}, sigma)))

    gradients = jax.grad(real_loss)(shifted_parameters)
    gradient_leaves = jax.tree.leaves(gradients)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in gradient_leaves)


def test_18site_gated_jastrow_target_adds_the_expected_pair_residual():
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    config = NISRunConfig(
        num_sites=18,
        site_dir=str(site_dir),
        variant="gated_jastrow",
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
    )
    graph, symmetry_group, _hilbert, _hamiltonian = build_hamiltonian(config)
    model = build_target_model(config, graph, symmetry_group)
    sigma = jnp.ones((2, graph.n_nodes), dtype=jnp.float64)
    variables = model.init(jax.random.PRNGKey(2), sigma)
    log_psi = model.apply(variables, sigma)

    parameters = unfreeze(variables["params"])
    assert parameters["jastrow_real"].shape == (6,)
    assert parameters["jastrow_imag"].shape == (6,)
    assert np.allclose(parameters["jastrow_real"], 0.0)
    assert np.allclose(parameters["jastrow_imag"], 0.0)

    parameters["jastrow_real"] = jnp.ones((6,), dtype=jnp.float64)
    shifted_log_psi = model.apply({"params": freeze(parameters)}, sigma)
    expected_pair_count = graph.n_nodes * (graph.n_nodes - 1) / 2
    assert jnp.allclose(shifted_log_psi - log_psi, expected_pair_count)


def test_separated_gated_output_head_keeps_amplitude_and_phase_independent():
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    config = NISRunConfig(
        num_sites=18,
        site_dir=str(site_dir),
        variant="gated",
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
        gated_output_head_variant="separated_amplitude_phase",
    )
    graph, symmetry_group, _hilbert, _hamiltonian = build_hamiltonian(config)
    model = build_target_model(config, graph, symmetry_group)
    sigma = jnp.where(jnp.arange(graph.n_nodes) % 2 == 0, 1.0, -1.0)[None, :]
    variables = model.init(jax.random.PRNGKey(4), sigma)
    log_psi = model.apply(variables, sigma)

    parameters = unfreeze(variables["params"])
    head_parameters = parameters["SeparatedAmplitudePhaseAttentionPooledOutputHead"]
    assert all(
        not jnp.issubdtype(leaf.dtype, jnp.complexfloating)
        for leaf in jax.tree.leaves(parameters)
    )
    assert head_parameters["phase_output"]["kernel"].shape == (4, 1)

    phase_changed = unfreeze(variables["params"])
    phase_changed["SeparatedAmplitudePhaseAttentionPooledOutputHead"]["phase_output"][
        "kernel"
    ] = jnp.ones((4, 1), dtype=jnp.float64)
    phase_log_psi = model.apply({"params": freeze(phase_changed)}, sigma)
    assert jnp.allclose(jnp.real(phase_log_psi), jnp.real(log_psi))
    assert not jnp.allclose(jnp.imag(phase_log_psi), jnp.imag(log_psi))

    amplitude_changed = unfreeze(variables["params"])
    amplitude_changed["SeparatedAmplitudePhaseAttentionPooledOutputHead"]["amplitude_dense"][
        "kernel"
    ] = jnp.zeros((4, 4), dtype=jnp.float64)
    amplitude_log_psi = model.apply({"params": freeze(amplitude_changed)}, sigma)
    assert not jnp.allclose(jnp.real(amplitude_log_psi), jnp.real(log_psi))
    assert jnp.allclose(jnp.imag(amplitude_log_psi), jnp.imag(log_psi))


def test_real_amplitude_phase_mlp_head_keeps_amplitude_and_phase_independent():
    """The active head is two independent real scalar MLPs."""
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    config = NISRunConfig(
        num_sites=18,
        site_dir=str(site_dir),
        variant="gated",
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
        gated_output_head_variant="real_amplitude_phase_mlp",
    )
    graph, symmetry_group, _hilbert, _hamiltonian = build_hamiltonian(config)
    model = build_target_model(config, graph, symmetry_group)
    sigma = jnp.where(jnp.arange(graph.n_nodes) % 2 == 0, 1.0, -1.0)[None, :]
    variables = model.init(jax.random.PRNGKey(42), sigma)
    log_psi = model.apply(variables, sigma)

    parameters = unfreeze(variables["params"])
    head_parameters = parameters["RealAmplitudePhaseMLPOutputHead"]
    assert head_parameters["amplitude_output"]["kernel"].shape == (4, 1)
    assert head_parameters["phase_output"]["kernel"].shape == (4, 1)
    assert all(
        not jnp.issubdtype(leaf.dtype, jnp.complexfloating)
        for leaf in jax.tree.leaves(parameters)
    )

    phase_changed = unfreeze(variables["params"])
    phase_changed["RealAmplitudePhaseMLPOutputHead"]["phase_output"][
        "kernel"
    ] = jnp.ones((4, 1), dtype=jnp.float64)
    phase_log_psi = model.apply({"params": freeze(phase_changed)}, sigma)
    assert jnp.allclose(jnp.real(phase_log_psi), jnp.real(log_psi))
    assert not jnp.allclose(jnp.imag(phase_log_psi), jnp.imag(log_psi))

    amplitude_changed = unfreeze(variables["params"])
    amplitude_changed["RealAmplitudePhaseMLPOutputHead"]["amplitude_output"][
        "kernel"
    ] = jnp.ones((4, 1), dtype=jnp.float64)
    amplitude_log_psi = model.apply({"params": freeze(amplitude_changed)}, sigma)
    assert not jnp.allclose(jnp.real(amplitude_log_psi), jnp.real(log_psi))
    assert jnp.allclose(jnp.imag(amplitude_log_psi), jnp.imag(log_psi))


@pytest.mark.parametrize("variant", ("gcnn", "gated_projected"))
def test_18site_symmetry_enforced_targets_are_invariant(variant):
    site_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "18-site"
    config = NISRunConfig(
        num_sites=18,
        site_dir=str(site_dir),
        variant=variant,
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        mlp_hidden_dim=8,
        patch_size=1,
    )
    graph, symmetry_group, _hilbert, _hamiltonian = build_hamiltonian(config)
    model = build_target_model(config, graph, symmetry_group)
    sigma = jnp.where(jnp.arange(graph.n_nodes) % 2 == 0, 1.0, -1.0)[None, :]
    variables = model.init(jax.random.PRNGKey(3), sigma)
    log_psi = model.apply(variables, sigma)

    site_group = gamma_site_permutation_symmetry_group(graph, symmetry_group)
    transformed_sigma = sigma[:, np.asarray(site_group.to_array()[1], dtype=np.int32)]
    transformed_log_psi = model.apply(variables, transformed_sigma)

    assert len(site_group) == len(symmetry_group)
    assert log_psi.shape == (1,)
    assert jnp.all(jnp.isfinite(log_psi))
    assert jnp.allclose(log_psi, transformed_log_psi, rtol=1.0e-11, atol=1.0e-11)
