import jax.numpy as jnp
import numpy as np

from diagnostics.nis_metrics import (
    paired_weighted_energy_difference,
    weighted_variational_statistics,
)


def test_weighted_variational_statistics_matches_manual_expectation():
    local_energies = jnp.array([1.0, 3.0])
    weights = jnp.array([0.25, 0.75])
    stats = weighted_variational_statistics(local_energies, weights)
    assert jnp.allclose(stats["Mean"], 2.5)
    assert jnp.allclose(stats["Variance"], 0.75)
    assert jnp.allclose(stats["ErrorOfMean"], 0.75)


def test_snis_energy_error_uses_squared_weights_and_real_component():
    local_energies = jnp.array([1.0 + 10.0j, 4.0 - 7.0j, -2.0 + 2.0j])
    weights = jnp.array([0.7, 0.2, 0.1])
    stats = weighted_variational_statistics(local_energies, weights)
    mean = jnp.sum(weights * jnp.real(local_energies))
    expected = jnp.sqrt(1.5 * jnp.sum(weights**2 * (jnp.real(local_energies) - mean)**2))
    assert jnp.allclose(stats["ErrorOfMean"], expected)


def test_snis_error_calibrates_against_independent_pools():
    rng = np.random.default_rng(714)
    proposal = np.array([0.5, 0.3, 0.2])
    target = np.array([0.1, 0.2, 0.7])
    energies = np.array([0.0, 2.0, 5.0])
    draws = rng.choice(3, size=(4000, 256), p=proposal)
    raw = target[draws] / proposal[draws]
    weights = raw / raw.sum(axis=1, keepdims=True)
    samples = energies[draws]
    means = np.sum(weights * samples, axis=1)
    errors = np.sqrt((256 / 255) * np.sum(
        weights**2 * (samples - means[:, None])**2, axis=1
    ))
    # Cross-check the project function for a representative pool and verify
    # its influence estimate against the observed independent-pool scatter.
    actual = weighted_variational_statistics(samples[0], weights[0])["ErrorOfMean"]
    assert np.isclose(actual, errors[0], rtol=1e-6)
    assert 0.90 < errors.mean() / means.std(ddof=1) < 1.10


def test_paired_energy_uncertainty_uses_same_pool_covariance():
    before = jnp.array([1.0, 3.0, 5.0, 7.0])
    after = before + 0.125
    weights = jnp.full((4,), 0.25)
    delta, error = paired_weighted_energy_difference(
        before, weights, after, weights
    )
    assert jnp.allclose(delta, 0.125)
    assert jnp.allclose(error, 0.0, atol=1.0e-14)


def test_paired_energy_uncertainty_matches_manual_influence_variance():
    before = jnp.array([1.0, 2.0, 4.0, 8.0])
    after = jnp.array([0.0, 3.0, 3.0, 9.0])
    before_weights = jnp.array([0.1, 0.2, 0.3, 0.4])
    after_weights = jnp.array([0.4, 0.3, 0.2, 0.1])
    delta, error = paired_weighted_energy_difference(
        before, before_weights, after, after_weights
    )
    before_mean = jnp.sum(before_weights * before)
    after_mean = jnp.sum(after_weights * after)
    influence = (
        after_weights * (after - after_mean)
        - before_weights * (before - before_mean)
    )
    expected_error = jnp.sqrt(4.0 / 3.0 * jnp.sum(influence**2))
    assert jnp.allclose(delta, after_mean - before_mean)
    assert jnp.allclose(error, expected_error)
