"""Exact energy and gradient check for the eight-site Gamma model."""
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

_nis_dir = Path(__file__).resolve().parents[1] / "Gamma_Honeycomb" / "8-site" / "nis_experiments"
if str(_nis_dir) not in sys.path:
    sys.path.insert(0, str(_nis_dir))

from run_gamma_nis import NISRunConfig, build_hamiltonian, build_target_model
from samplers.minimal_autoregressive import MinimalAutoregressiveTransformer
from samplers.neural_importance_sampling import NeuralImportanceSampler
from samplers.proposal_wrappers import AutoregressiveProposalWrapper
from vqs import WeightedNISState
from vqs.weighted_nis_state import gradient_informed_proposal_weights


def test_gamma_8site_full_basis_weighted_energy_and_gradient():
    config = NISRunConfig(num_sites=8, variant="site_relation", embed_dim=4,
                          num_heads=2, num_layers=1, mlp_hidden_dim=8)
    graph, group, hilbert, hamiltonian = build_hamiltonian(config)
    target = build_target_model(config, graph, group)
    proposal = MinimalAutoregressiveTransformer(hilbert.size, embed_dim=4, num_layers=1)
    states = hilbert.all_states()
    variables = target.init(jax.random.PRNGKey(1), states[:1])
    proposal_variables = proposal.init(jax.random.PRNGKey(2), states[:1])
    wrapper = AutoregressiveProposalWrapper(hilbert, proposal)
    sampler = NeuralImportanceSampler(hilbert, proposal, proposal_variables, wrapper,
                                      n_proposals=states.shape[0], resample_size=32)
    state = WeightedNISState(hilbert, target, sampler, variables=variables,
                             n_samples=states.shape[0], chunk_size=64)
    logpsi = target.apply(variables, states)
    weights = jax.nn.softmax(2 * jnp.real(logpsi))
    local_energies = state.local_energy(hamiltonian, states, log_psi=logpsi)
    batch = {"sigma_prop": states, "weight_info": {"weights_normalized": weights}}
    weighted_energy = jnp.real(jnp.sum(weights * local_energies))
    weighted_gradient = state._target_gradient(batch, local_energies)
    matrix = jnp.asarray(hamiltonian.to_dense())
    ground_energy = np.linalg.eigvalsh(np.asarray(matrix))[0]
    assert np.isclose(ground_energy, -11.704518781954011, rtol=1e-9, atol=1e-9)

    def exact_energy(params):
        psi = jnp.exp(target.apply({"params": params}, states))
        return jnp.real(jnp.vdot(psi, matrix @ psi) / jnp.vdot(psi, psi))

    expected_energy = exact_energy(state.parameters)
    expected_gradient = jax.grad(exact_energy)(state.parameters)
    actual, _ = jax.flatten_util.ravel_pytree(weighted_gradient)
    expected, _ = jax.flatten_util.ravel_pytree(expected_gradient)
    assert np.isclose(weighted_energy, expected_energy, rtol=1e-9, atol=1e-9)
    assert weighted_energy >= ground_energy - 1e-9
    assert jnp.allclose(actual, expected, rtol=2e-6, atol=2e-7)

    # Enumerate a residual-informed proposal q and recover target weights p
    # using q * (p / q). The gradient estimator must remain unchanged.
    q = gradient_informed_proposal_weights(weights, local_energies, 0.25)
    assert jnp.all(q > 0) and jnp.allclose(jnp.sum(q), 1.0)
    recovered = q * (weights / q)
    recovered /= jnp.sum(recovered)
    recovered_gradient = state._target_gradient(
        {"sigma_prop": states, "weight_info": {"weights_normalized": recovered}}, local_energies
    )
    actual_informed, _ = jax.flatten_util.ravel_pytree(recovered_gradient)
    assert jnp.allclose(actual_informed, expected, rtol=2e-6, atol=2e-7)
