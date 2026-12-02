"""Three-GPU regression tests for NetKet-native weighted-NIS sharding."""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import netket as nk
import optax
import pytest
from netket.jax.sharding import gather

from diagnostics.nis_metrics import paired_weighted_energy_difference, weighted_variational_statistics
from diagnostics.sr_damping_scan import scan_weighted_minsr_damping
from diagnostics.nis_checkpoint import save_training_checkpoint, restore_training_checkpoint
from optim import WeightedSR
from optim.weighted_sr import WeightedMinSR
from optim.weighted_sr import weighted_qgt
from samplers.neural_importance_sampling import NeuralImportanceSampler
from samplers.proposal_wrappers import AutoregressiveProposalWrapper
from vqs import WeightedNISState, WeightedNISVMC


pytestmark = pytest.mark.skipif(
    jax.device_count() < 2,
    reason="requires at least two GPUs",
)


class _Target(nn.Module):
    @nn.compact
    def __call__(self, sigma):
        sigma = jnp.asarray(sigma, jnp.float64)
        real = nn.Dense(1, dtype=jnp.float64, name="real")(sigma).squeeze(-1)
        imag = nn.Dense(1, dtype=jnp.float64, name="imag")(sigma).squeeze(-1)
        return real + 1j * imag


class _AutoregressiveProposal(nn.Module):
    n_sites: int

    @nn.compact
    def __call__(self, sigma):
        bias = self.param("bias", nn.initializers.zeros, (self.n_sites, 2), jnp.float64)
        return jnp.broadcast_to(bias, (sigma.shape[0], self.n_sites, 2))


def _make_sharded_state(seed=0):
    hilbert = nk.hilbert.Spin(s=0.5, N=2)
    target, proposal = _Target(), _AutoregressiveProposal(hilbert.size)
    key = jax.random.PRNGKey(seed)
    key, target_key, proposal_key = jax.random.split(key, 3)
    sigma = jnp.ones((1, hilbert.size))
    target_variables = target.init(target_key, sigma)
    proposal_variables = proposal.init(proposal_key, sigma)
    wrapper = AutoregressiveProposalWrapper(hilbert, proposal, probability_floor=1.0e-6)
    n_proposals = 4 * jax.device_count()
    sampler = NeuralImportanceSampler(
        hilbert,
        proposal,
        proposal_variables,
        wrapper,
        n_proposals=n_proposals,
        resample_size=4,
    )
    state = WeightedNISState(
        hilbert,
        target,
        sampler,
        variables=target_variables,
        n_samples=n_proposals,
        chunk_size=2,
        seed=seed,
        use_sharding=True,
    )
    return nk.operator.spin.sigmax(hilbert, 0), state


def test_native_sharding_distributes_one_global_weighted_pool():
    operator, state = _make_sharded_state()
    batch = state.sample_proposals()
    weights = batch["weight_info"]["weights_normalized"]

    assert state.uses_native_sharding
    assert len(batch["sigma_prop"].addressable_shards) == jax.device_count()
    assert all(
        shard.data.shape == (state.n_samples_per_device, state.hilbert.size)
        for shard in batch["sigma_prop"].addressable_shards
    )
    assert jnp.isclose(state.global_sum(weights), 1.0)

    stats, gradient = state.expect_and_grad(operator)
    assert isinstance(stats, nk.stats.Stats)
    assert jnp.isfinite(stats.mean)
    assert state.last_diagnostics["ESS"] > 0
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(gradient))

    # Compare the native mesh's globally reduced force against the same
    # weighted score-function force on the gathered global pool.
    sigma_global = gather(state.last_batch["sigma_prop"])
    weights_global = gather(state.last_batch["weight_info"]["weights_normalized"])
    energies_global = gather(state._last_local_energies)
    expected_stats = weighted_variational_statistics(energies_global, weights_global)
    assert jnp.allclose(stats.mean, expected_stats["Mean"], rtol=1e-6, atol=1e-7)
    assert jnp.allclose(stats.variance, expected_stats["Variance"], rtol=1e-6, atol=1e-7)
    assert jnp.allclose(stats.error_of_mean, expected_stats["ErrorOfMean"], rtol=1e-6, atol=1e-7)
    energy_global = jnp.sum(weights_global * energies_global)
    explicit_gradient = jax.tree.map(jnp.zeros_like, state.parameters)
    for start in range(0, sigma_global.shape[0], state.chunk_size):
        stop = min(start + state.chunk_size, sigma_global.shape[0])
        coefficients = weights_global[start:stop] * jax.lax.stop_gradient(
            energies_global[start:stop] - energy_global
        )
        partial = state._chunk_force(
            state.parameters, state.model_state, sigma_global[start:stop], coefficients
        )
        explicit_gradient = jax.tree.map(
            lambda total, contribution: total + 2.0 * contribution,
            explicit_gradient,
            partial,
        )
    assert all(
        jnp.allclose(distributed, explicit, rtol=1.0e-6, atol=1.0e-7)
        for distributed, explicit in zip(
            jax.tree.leaves(gradient), jax.tree.leaves(explicit_gradient)
        )
    )


def test_native_sharding_proposal_gradient_matches_global_weighted_mle():
    operator, state = _make_sharded_state(seed=10)
    state.expect_and_grad(operator)
    sigma = state.last_batch["sigma_prop"]
    weights = state.last_batch["weight_info"]["weights_normalized"]
    loss, gradient = state._distributed_proposal_loss_and_grad(
        state.proposal_parameters, sigma, weights
    )
    sigma, weights = gather(sigma), gather(weights)
    def objective(params):
        variables = {"params": params, **state.proposal_model_state}
        return -jnp.sum(weights * state.sampler.proposal_wrapper.log_prob(variables, sigma))
    expected_loss, expected_gradient = jax.value_and_grad(objective)(state.proposal_parameters)
    assert jnp.allclose(loss, expected_loss, rtol=1e-6, atol=1e-7)
    assert all(jnp.allclose(a, b, rtol=1e-6, atol=1e-7) for a, b in zip(
        jax.tree.leaves(gradient), jax.tree.leaves(expected_gradient)
    ))


@pytest.mark.parametrize("momentum, trust_region", [(None, None), (0.35, 0.01)])
def test_native_matrix_free_minsr_matches_gathered_dense(momentum, trust_region):
    operator, state = _make_sharded_state(seed=2)
    _, gradient = state.expect_and_grad(operator)
    solver = WeightedMinSR(
        diag_shift=0.1, maxiter=128, tol=1e-7, chunk_size=2,
        trust_region=trust_region, learning_rate=0.02,
        direct_solver="matrix_free", momentum=momentum,
    )
    previous = jax.tree.map(lambda x: jnp.full_like(x, 0.03125), state.parameters)
    if momentum is not None:
        solver._last_momentum_direction = previous
    direction = solver(state, gradient)
    sigma = gather(state.last_batch["sigma_prop"])
    weights = gather(state.last_batch["weight_info"]["weights_normalized"])
    energies = gather(state._last_local_energies)
    apply = lambda params: state.model.apply({"params": params}, sigma)
    jr = jax.jacrev(lambda params: jnp.real(apply(params)))(state.parameters)
    ji = jax.jacrev(lambda params: jnp.imag(apply(params)))(state.parameters)
    jacobian = jnp.concatenate([
        (real + 1j * imag).reshape(sigma.shape[0], -1)
        for real, imag in zip(jax.tree.leaves(jr), jax.tree.leaves(ji))
    ], axis=1)
    centered = jacobian - jnp.einsum("n,np->p", weights, jacobian)
    x = (jnp.sqrt(weights)[:, None, None] * jnp.stack(
        (jnp.real(centered), jnp.imag(centered)), axis=1
    )).reshape(2 * sigma.shape[0], -1)
    e = jnp.sum(weights * energies)
    rhs_complex = 2 * jnp.sqrt(weights) * (energies - e)
    rhs = jnp.stack((jnp.real(rhs_complex), jnp.imag(rhs_complex)), axis=1).reshape(-1)
    damping, _ = jax.flatten_util.ravel_pytree(solver._last_damping_diagonal)
    previous_flat, _ = jax.flatten_util.ravel_pytree(previous)
    force = x.T @ rhs
    if momentum is not None:
        force += momentum * damping * previous_flat
    expected = jnp.linalg.solve(x.T @ x + jnp.diag(damping), force)
    if trust_region is not None:
        metric_norm = jnp.linalg.norm(x @ expected)
        expected *= jnp.minimum(1.0, trust_region / (0.02 * metric_norm))
    actual, _ = jax.flatten_util.ravel_pytree(direction)
    assert solver.last_info["CGConverged"]
    assert jnp.allclose(actual, expected, rtol=3e-5, atol=3e-6)


def test_native_sharding_paired_uncertainty_and_heldout_tangent_risk():
    operator, state = _make_sharded_state(seed=21)
    before, force = state.expect_and_grad(operator)
    retained_batch = state.last_batch
    candidate, candidate_batch, _, finite, candidate_local_energies = (
        state.evaluate_current_target_on_last_batch(
            operator, return_local_energies=True
        )
    )
    assert finite
    delta, uncertainty = paired_weighted_energy_difference(
        state.last_local_energies,
        retained_batch["weight_info"]["weights_normalized"],
        candidate_local_energies,
        candidate_batch["weight_info"]["weights_normalized"],
        global_sum=state.global_sum,
        n_samples=state.n_samples,
    )
    assert jnp.allclose(candidate.mean, before.mean)
    assert jnp.allclose(delta, 0.0, atol=1.0e-10)
    assert jnp.allclose(uncertainty, 0.0, atol=1.0e-10)

    solver = WeightedMinSR(
        diag_shift=0.1,
        maxiter=32,
        tol=1.0e-5,
        chunk_size=2,
        trust_region=None,
        direct_solver="matrix_free",
    )
    direction = solver(state, force)
    _, heldout_force, heldout_batch, _, heldout_local_energies = (
        state.evaluate_heldout_and_grad(operator, return_local_energies=True)
    )
    risk = solver.heldout_tangent_risk(
        state, heldout_batch, heldout_local_energies, direction
    )
    assert jnp.isfinite(risk["SRTangentRisk"])
    assert jnp.isfinite(risk["SRTangentRiskRatio"])
    residual = solver.heldout_relative_residual(state, heldout_force, heldout_batch)
    assert residual is None or jnp.isfinite(residual)


def test_native_sharding_scan_energy_check_restores_parameters():
    operator, state = _make_sharded_state(seed=24)
    before = jax.tree_util.tree_map(lambda x: x.copy(), state.parameters)
    results = scan_weighted_minsr_damping(
        state, operator, shifts=(0.4,), heldout_pools=1, chunk_size=2,
        energy_check_shifts=(0.4,), energy_check_steps=(0.001,),
    )
    row = results["Results"][0]
    assert row["SolverReliable"] and row["ActualDiagShift"] == 0.4
    check = row["HeldoutPools"][0]["EnergyChecks"][0]
    assert check["Finite"] and jnp.isfinite(check["EnergyChange"])
    assert all(jnp.array_equal(a, b) for a, b in zip(
        jax.tree_util.tree_leaves(before), jax.tree_util.tree_leaves(state.parameters)
    ))


def test_native_sharding_gradient_informed_proposal_keeps_target_weights():
    operator, state = _make_sharded_state(seed=32)
    state.expect_and_grad(operator)
    before = gather(state.last_batch["weight_info"]["weights_normalized"])
    optimizer = optax.adam(0.001)
    _, _, loss = state.train_proposal(optimizer, optimizer.init(state.proposal_parameters),
                                     gradient_informed_mix=0.25, ess_floor=0.05)
    assert jnp.isfinite(loss)
    assert jnp.array_equal(before, gather(state.last_batch["weight_info"]["weights_normalized"]))
    assert state.last_proposal_training_info["GradientInformedMix"] == 0.25


def test_native_sharding_full_checkpoint_resume(tmp_path):
    def build():
        operator, state = _make_sharded_state(seed=29)
        return WeightedNISVMC(operator, optax.sgd(0.001), variational_state=state,
            proposal_optimizer=optax.adam(0.001), proposal_train_steps=1,
            preconditioner=WeightedMinSR(diag_shift=0.1, chunk_size=2, momentum=0.9, direct_solver="matrix_free"))
    original = build()
    original.advance(2)
    checkpoint = tmp_path / "state.msgpack"
    save_training_checkpoint(checkpoint, original, jax.random.PRNGKey(3), "test")
    resumed = build()
    restore_training_checkpoint(checkpoint, resumed, "test")
    original.advance(1)
    resumed.advance(1)
    for a, b in zip(jax.tree_util.tree_leaves(original.state.parameters), jax.tree_util.tree_leaves(resumed.state.parameters)):
        assert jnp.allclose(a, b, rtol=1e-11, atol=1e-11)


def test_native_sharding_runs_weighted_matrix_free_sr():
    operator, state = _make_sharded_state(seed=1)
    proposal_before = jax.tree.map(lambda leaf: leaf.copy(), state.proposal_parameters)
    preconditioner = WeightedSR(
        diag_shift=0.1,
        maxiter=4,
        tol=1.0e-5,
        chunk_size=2,
        trust_region=0.01,
        learning_rate=1.0e-2,
    )
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-2),
        variational_state=state,
        preconditioner=preconditioner,
        proposal_optimizer=optax.sgd(learning_rate=1.0e-2),
        proposal_train_steps=1,
    )
    driver.advance(1)

    assert preconditioner.last_info is not None
    assert preconditioner.last_info["CGIterations"] >= 1
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(state.parameters))
    assert driver._proposal_loss is not None
    assert any(
        not jnp.allclose(before, after)
        for before, after in zip(
            jax.tree.leaves(proposal_before), jax.tree.leaves(state.proposal_parameters)
        )
    )


def test_native_sharding_runs_netket_style_weighted_minsr():
    """Native pools support either safe dense or scalable kernel MinSR solves."""
    operator, state = _make_sharded_state(seed=5)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)
    preconditioner = WeightedMinSR(
        diag_shift=0.1,
        maxiter=32,
        tol=1.0e-5,
        chunk_size=2,
        trust_region=0.01,
        learning_rate=1.0e-2,
        momentum=0.4,
        proj_reg=0.1,
    )
    # Exercise the scalable, sharded kernel where the weighted projection
    # reduction and SPRING JVP must use the global pool correctly.
    preconditioner._direct_cholesky_max_sample_dimension = 0
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-2),
        variational_state=state,
        preconditioner=preconditioner,
        proposal_optimizer=optax.sgd(learning_rate=1.0e-2),
        proposal_train_steps=1,
    )
    # The first update seeds SPRING memory; the second exercises it.
    driver.advance(2)

    assert preconditioner.last_info is not None
    assert preconditioner.last_info["SRMethod"] == "weighted_minsr"
    assert preconditioner.last_info["SRMomentumEnabled"]
    assert preconditioner.last_info["SRMomentumActive"]
    assert preconditioner.last_info["ProjectionRegularizationEnabled"]
    assert (
        preconditioner.last_info["CGOnDevice"]
        or preconditioner.last_info["SolveOnDevice"]
    )
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(state.parameters))
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.parameters))
    )


def test_native_sharding_constructs_weighted_dense_kernel_for_cholesky():
    """Jacobian rows stay distributed while the tiny kernel is factorized."""
    operator, state = _make_sharded_state(seed=7)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)
    preconditioner = WeightedMinSR(
        diag_shift=0.1,
        trust_region=0.01,
        learning_rate=1.0e-2,
        direct_solver="distributed_cholesky",
        momentum=0.4,
        proj_reg=0.1,
    )
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-2),
        variational_state=state,
        preconditioner=preconditioner,
        proposal_optimizer=optax.sgd(learning_rate=1.0e-2),
        proposal_train_steps=1,
    )
    # The second update activates the retained SPRING direction.
    driver.advance(2)

    assert preconditioner.last_info is not None
    assert preconditioner.last_info["SRMethod"] == "weighted_minsr_distributed_cholesky"
    assert preconditioner.last_info["KernelConstruction"] == "distributed_local_jacobian_ring"
    assert preconditioner.last_info["KernelConstructionDevices"] == jax.local_device_count()
    assert preconditioner.last_info["SRMomentumActive"]
    assert preconditioner.last_info["ProjectionRegularizationEnabled"]
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(state.parameters))
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.parameters))
    )


def test_distributed_weighted_dense_kernel_matches_direct_cholesky():
    """The ring-assembled weighted kernel has the direct-solver update."""
    operator, state = _make_sharded_state(seed=8)
    _, gradient = state.expect_and_grad(operator)
    kwargs = dict(
        diag_shift=0.1,
        trust_region=None,
        learning_rate=1.0,
        proj_reg=0.1,
    )
    direct = WeightedMinSR(direct_solver="cholesky", **kwargs)
    distributed = WeightedMinSR(direct_solver="distributed_cholesky", **kwargs)

    direct_direction = direct(state, gradient)
    distributed_direction = distributed(state, gradient)
    direct_flat, _ = jax.flatten_util.ravel_pytree(direct_direction)
    distributed_flat, _ = jax.flatten_util.ravel_pytree(distributed_direction)

    assert distributed.last_info is not None
    assert distributed.last_info["KernelConstructionDevices"] == jax.local_device_count()
    assert jnp.allclose(
        distributed_flat, direct_flat, rtol=2.0e-7, atol=2.0e-7
    )


def test_native_sharding_sr_matches_gathered_dense_qgt_reference():
    operator, state = _make_sharded_state(seed=2)
    _, gradient = state.expect_and_grad(operator)
    sr = WeightedSR(
        diag_shift=0.1,
        maxiter=32,
        tol=1.0e-8,
        chunk_size=2,
        trust_region=None,
    )
    distributed_direction = sr(state, gradient)

    sigma = gather(state.last_batch["sigma_prop"])
    weights = gather(state.last_batch["weight_info"]["weights_normalized"])
    apply = lambda parameters: state.model.apply({"params": parameters}, sigma)
    jacobian_real = jax.jacrev(lambda parameters: jnp.real(apply(parameters)))(state.parameters)
    jacobian_imag = jax.jacrev(lambda parameters: jnp.imag(apply(parameters)))(state.parameters)
    log_derivatives = jnp.concatenate(
        [
            (real + 1j * imag).reshape(sigma.shape[0], -1)
            for real, imag in zip(
                jax.tree.leaves(jacobian_real), jax.tree.leaves(jacobian_imag)
            )
        ],
        axis=1,
    )
    dense_qgt = jnp.real(weighted_qgt(log_derivatives, weights, diag_shift=0.1))
    flat_gradient, _ = jax.flatten_util.ravel_pytree(gradient)
    dense_direction = jnp.linalg.solve(dense_qgt, flat_gradient)
    flat_distributed, _ = jax.flatten_util.ravel_pytree(distributed_direction)

    assert sr.last_info is not None
    assert sr.last_info["CGConverged"]
    assert jnp.allclose(flat_distributed, dense_direction, rtol=1.0e-5, atol=1.0e-6)
