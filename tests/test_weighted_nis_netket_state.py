import flax.linen as nn
import json
import jax
import jax.numpy as jnp
import netket as nk
import optax
import pytest

from diagnostics.sr_damping_scan import scan_weighted_minsr_damping, make_exact_candidate_energy, heldout_update_energy_change
from diagnostics.nis_checkpoint import save_training_checkpoint, restore_training_checkpoint
from diagnostics.nis_metrics import paired_weighted_energy_difference
from optim.weighted_sr import WeightedMinSR, WeightedSR
from samplers.minimal_autoregressive import MinimalAutoregressiveTransformer
from samplers.neural_importance_sampling import NeuralImportanceSampler
from samplers.proposal_wrappers import AutoregressiveProposalWrapper
from vqs import WeightedNISState, WeightedNISVMC
from vqs.weighted_nis_state import proposal_training_weights, gradient_informed_proposal_weights


class _Target(nn.Module):
    @nn.compact
    def __call__(self, sigma):
        return nn.Dense(1, dtype=jnp.float64)(jnp.asarray(sigma, jnp.float64)).squeeze(-1)


class _AutoregressiveProposal(nn.Module):
    n_sites: int

    @nn.compact
    def __call__(self, sigma):
        bias = self.param("bias", nn.initializers.zeros, (self.n_sites, 2), jnp.float64)
        return jnp.broadcast_to(bias, (sigma.shape[0], self.n_sites, 2))


def _make_state(seed=0):
    hilbert = nk.hilbert.Spin(s=0.5, N=2)
    target = _Target()
    proposal = _AutoregressiveProposal(n_sites=hilbert.size)
    key = jax.random.PRNGKey(seed)
    key, target_key, proposal_key = jax.random.split(key, 3)
    sigma = jnp.ones((1, hilbert.size))
    target_variables = target.init(target_key, sigma)
    proposal_variables = proposal.init(proposal_key, sigma)
    wrapper = AutoregressiveProposalWrapper(hilbert, proposal, probability_floor=1e-6)
    sampler = NeuralImportanceSampler(
        hilbert,
        proposal,
        proposal_variables,
        wrapper,
        n_proposals=16,
        resample_size=8,
    )
    return nk.operator.spin.sigmax(hilbert, 0), WeightedNISState(
        hilbert,
        target,
        sampler,
        variables=target_variables,
        n_samples=16,
        chunk_size=8,
        seed=seed,
    )


def test_checkpoint_damping_scan_reuses_pools_without_parameter_updates():
    operator, state = _make_state(seed=17)
    target_before = jax.tree_util.tree_map(lambda leaf: leaf.copy(), state.parameters)
    proposal_before = jax.tree_util.tree_map(
        lambda leaf: leaf.copy(), state.proposal_parameters
    )
    result = scan_weighted_minsr_damping(
        state,
        operator,
        shifts=(0.01, 0.1, 0.4),
        heldout_pools=1,
        chunk_size=8,
        energy_check_shifts=(0.1, 0.4),
        energy_check_steps=(0.001,),
    )
    assert len(result["Results"]) == 3
    assert [row["RequestedDiagShift"] for row in result["Results"]] == [0.01, 0.1, 0.4]
    assert all(len(row["HeldoutPools"]) == 1 for row in result["Results"])
    assert result["Results"][2]["ActualDiagShift"] == 0.4
    for row in result["Results"][1:]:
        if row["SolverReliable"]:
            check = row["HeldoutPools"][0]["EnergyChecks"][0]
            assert check["Finite"] and jnp.isfinite(check["EnergyChange"])
            assert check["PairedError"] >= 0
    assert all(
        jnp.array_equal(before, after)
        for before, after in zip(
            jax.tree_util.tree_leaves(target_before),
            jax.tree_util.tree_leaves(state.parameters),
        )
    )
    assert all(
        jnp.array_equal(before, after)
        for before, after in zip(
            jax.tree_util.tree_leaves(proposal_before),
            jax.tree_util.tree_leaves(state.proposal_parameters),
        )
    )


def test_gradient_informed_proposal_weights_only_change_proposal_distribution():
    weights = jnp.array([0.25, 0.25, 0.25, 0.25])
    local = jnp.array([-2.0, 0.0, 1.0, 1.0])
    mixed = gradient_informed_proposal_weights(weights, local, 0.5)
    assert jnp.allclose(jnp.sum(mixed), 1.0)
    assert mixed[0] > mixed[2] and jnp.all(mixed > 0)
    assert jnp.allclose(gradient_informed_proposal_weights(weights, jnp.ones(4), 0.5), weights)
    assert jnp.allclose(weights, 0.25)
    # Full support preserves exact importance-reweighted expectations.
    observable = jnp.array([-1.0, 2.0, 4.0, 3.0])
    assert jnp.allclose(jnp.sum(mixed * (weights / mixed) * observable), jnp.sum(weights * observable))


def test_exact_candidate_evaluation_and_heldout_update_restore_state():
    operator, state = _make_state(seed=31)
    original = state.parameters
    exact = make_exact_candidate_energy(state, operator, batch_size=2)
    zero = jax.tree_util.tree_map(jnp.zeros_like, original)
    assert jnp.allclose(exact(zero, 0.01), exact.baseline)
    direction = jax.tree_util.tree_map(jnp.ones_like, original)
    candidate = jax.tree_util.tree_map(lambda p, d: p - 0.01 * d, original, direction)
    psi = jnp.exp(state.model.apply({"params": candidate, **state.model_state}, state.hilbert.all_states()))
    expected = jnp.vdot(psi, operator.to_dense() @ psi) / jnp.vdot(psi, psi)
    assert jnp.allclose(exact(direction, 0.01), jnp.real(expected))
    before = state.parameters
    state.parameters = jax.tree_util.tree_map(lambda p: p + 0.001, before)
    after = state.parameters
    check = heldout_update_energy_change(state, operator, before)
    assert check["Finite"] and jnp.isfinite(check["EnergyChange"])
    assert all(jnp.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(after), jax.tree_util.tree_leaves(state.parameters)))


def test_full_checkpoint_resume_matches_uninterrupted_step(tmp_path):
    def make_driver():
        operator, state = _make_state(seed=11)
        return WeightedNISVMC(operator, optax.sgd(optax.exponential_decay(0.001, 10, 0.9)), variational_state=state,
            proposal_optimizer=optax.adam(0.001), proposal_train_steps=1,
            preconditioner=WeightedMinSR(diag_shift=0.1, chunk_size=8, momentum=0.9, direct_solver="matrix_free"))
    original = make_driver()
    original.advance(2)
    path = tmp_path / "step_00000002.msgpack"
    key = jax.random.PRNGKey(23)
    save_training_checkpoint(path, original, key, "test")
    with pytest.raises(FileExistsError):
        save_training_checkpoint(path, original, key, "test")
    resumed = make_driver()
    restored_key = restore_training_checkpoint(path, resumed, "test")
    assert jnp.array_equal(restored_key, key) and resumed.step_count == 2
    original.advance(1)
    resumed.advance(1)
    for a, b in zip(jax.tree_util.tree_leaves(original.state.parameters), jax.tree_util.tree_leaves(resumed.state.parameters)):
        assert jnp.allclose(a, b, rtol=1e-12, atol=1e-12)
    for a, b in zip(jax.tree_util.tree_leaves(original.state.proposal_parameters), jax.tree_util.tree_leaves(resumed.state.proposal_parameters)):
        assert jnp.allclose(a, b, rtol=1e-12, atol=1e-12)

    old_path = tmp_path / "old-policy.msgpack"
    save_training_checkpoint(old_path, original, key, json.dumps({"setting": 1}))
    restore_training_checkpoint(old_path, make_driver(), json.dumps({
        "setting": 1, "proposal_uniform_logits_init": True,
        "post_update_uncertainty_mode": "paired",
    }))
    with pytest.raises(ValueError, match="incompatible"):
        restore_training_checkpoint(old_path, make_driver(), json.dumps({
            "setting": 1, "proposal_uniform_logits_init": False,
            "post_update_uncertainty_mode": "historical",
        }))
def test_proposal_training_weights_temper_only_low_ess_pools():
    """The proposal safeguard preserves normal pools and broadens collapsed ones."""
    collapsed = jnp.array([1.0, 0.0, 0.0, 0.0])
    tempered, mixture, tempered_ess_fraction = proposal_training_weights(
        collapsed,
        ess_fraction=0.25,
        ess_floor=0.50,
        n_proposals=4,
    )

    assert mixture == 0.5
    assert jnp.allclose(tempered, jnp.array([0.625, 0.125, 0.125, 0.125]))
    assert jnp.allclose(jnp.sum(tempered), 1.0)
    assert tempered_ess_fraction > 0.5

    unchanged, mixture, unchanged_ess_fraction = proposal_training_weights(
        jnp.full((4,), 0.25),
        ess_fraction=1.0,
        ess_floor=0.50,
        n_proposals=4,
    )
    assert mixture == 0.0
    assert jnp.allclose(unchanged, 0.25)
    assert unchanged_ess_fraction == 1.0

    # Floating-point reductions of a uniform pool can overshoot one by a few
    # ulps. This must remain a no-op proposal update rather than a crash.
    rounded, mixture, rounded_ess_fraction = proposal_training_weights(
        jnp.full((4,), 0.25),
        ess_fraction=1.0 + 1.0e-14,
        ess_floor=0.50,
        n_proposals=4,
    )
    assert mixture == 0.0
    assert jnp.allclose(rounded, 0.25)
    assert rounded_ess_fraction == 1.0


def test_weighted_nis_state_returns_netket_stats_and_parameter_tree_gradient():
    operator, state = _make_state()
    stats, gradient = state.expect_and_grad(operator)

    assert isinstance(stats, nk.stats.Stats)
    assert jnp.isfinite(stats.mean)
    assert jnp.isfinite(stats.variance)
    assert jnp.isfinite(stats.error_of_mean)
    assert state.last_diagnostics["ESS"] > 0
    assert jax.tree.structure(gradient) == jax.tree.structure(state.parameters)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(gradient))


def test_post_update_evaluation_reuses_pool_with_current_importance_weights():
    """A no-op candidate must reproduce the pre-update weighted estimate."""
    operator, state = _make_state(seed=14)
    before, _ = state.expect_and_grad(operator)
    retained_batch = state.last_batch

    candidate, candidate_batch, diagnostics, finite, candidate_local_energies = (
        state.evaluate_current_target_on_last_batch(
            operator, return_local_energies=True
        )
    )

    assert finite
    assert state.last_batch is retained_batch
    assert jnp.allclose(candidate.mean, before.mean, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(candidate.variance, before.variance, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(candidate.error_of_mean, before.error_of_mean, rtol=1.0e-12, atol=1.0e-12)
    assert diagnostics["ESS"] > 0
    assert jnp.allclose(
        candidate_batch["weight_info"]["weights_normalized"],
        retained_batch["weight_info"]["weights_normalized"],
    )
    delta, uncertainty = paired_weighted_energy_difference(
        state.last_local_energies,
        retained_batch["weight_info"]["weights_normalized"],
        candidate_local_energies,
        candidate_batch["weight_info"]["weights_normalized"],
        global_sum=state.global_sum,
        n_samples=state.n_samples,
    )
    assert jnp.allclose(delta, 0.0, atol=1.0e-12)
    assert jnp.allclose(uncertainty, 0.0, atol=1.0e-12)


def test_weighted_nis_state_runs_with_standard_netket_vmc():
    operator, state = _make_state(seed=1)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)
    driver = nk.driver.VMC(
        operator,
        optax.sgd(learning_rate=1.0e-3),
        variational_state=state,
    )
    # NetKet 3.22 replaced the old ``advance`` helper with ``run``.
    driver.run(1, out=None, show_progress=False)

    assert isinstance(driver.energy, nk.stats.Stats)
    # NetKet resets a VQS after applying parameters; the completed weighted
    # proposal pool must remain available for the driver's iteration logging.
    assert state.last_batch is not None
    assert state.last_diagnostics["ESS"] > 0
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.parameters))
    )


def test_weighted_nis_driver_updates_target_and_proposal():
    operator, state = _make_state(seed=2)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.proposal_parameters)
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-3),
        variational_state=state,
        proposal_optimizer=optax.sgd(learning_rate=1.0e-2),
        proposal_train_steps=1,
        proposal_train_batch_size=8,
        proposal_train_ess_floor=1.0,
    )
    driver.advance(1)

    assert isinstance(driver.energy, nk.stats.Stats)
    assert driver._proposal_loss is not None
    assert driver.proposal_training_info["TrainingESSFraction"] >= (
        driver.proposal_training_info["RawESSFraction"]
    )
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.proposal_parameters))
    )


def test_ess_gate_bypasses_preconditioner_and_preserves_target():
    operator, state = _make_state(seed=23)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)

    class PreconditionerThatMustBeSkipped:
        def __init__(self):
            self.called = False
            self.notified = False
            self.last_info = None

        def __call__(self, variational_state, gradient, step):
            del variational_state, step
            self.called = True
            return jax.tree.map(jnp.ones_like, gradient)

        def notify_skipped_update(self):
            self.notified = True
            self.last_info = {"UpdateSkipped": True}

    preconditioner = PreconditionerThatMustBeSkipped()
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-2),
        variational_state=state,
        preconditioner=preconditioner,
        always_update_target=False,
        ess_threshold=1.0,
    )
    driver.advance(1)

    assert not driver.target_updated
    assert not preconditioner.called
    assert preconditioner.notified
    assert preconditioner.last_info == {"UpdateSkipped": True}
    assert all(
        jnp.array_equal(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.parameters))
    )


@pytest.mark.parametrize("use_netket_run", [False, True])
def test_ess_gate_preserves_adam_parameters_and_optimizer_state(use_netket_run):
    operator, state = _make_state(seed=24)
    driver = WeightedNISVMC(
        operator,
        optax.adam(learning_rate=1.0e-2),
        variational_state=state,
        always_update_target=True,
        ess_threshold=1.0,
    )
    driver.advance(1)  # Seed nonzero Adam momentum.
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)
    optimizer_before = jax.tree.map(lambda leaf: leaf.copy(), driver._optimizer_state)
    driver.always_update_target = False
    if use_netket_run:
        driver.run(1, out=None, show_progress=False)
    else:
        driver.advance(1)
    assert not driver.target_updated
    assert all(jnp.array_equal(a, b) for a, b in zip(
        jax.tree.leaves(before), jax.tree.leaves(state.parameters)
    ))
    assert all(jnp.array_equal(a, b) for a, b in zip(
        jax.tree.leaves(optimizer_before), jax.tree.leaves(driver._optimizer_state)
    ))


def test_minimal_autoregressive_transformer_starts_uniform():
    model = MinimalAutoregressiveTransformer(n_sites=6, embed_dim=12, num_layers=2,
                                            uniform_logits_init=True)
    sigma = jnp.asarray(
        [[1, -1, 1, -1, 1, -1], [-1, -1, 1, 1, -1, 1]],
        dtype=jnp.int8,
    )
    variables = model.init(jax.random.PRNGKey(0), sigma)
    logits = model.apply(variables, sigma)

    assert jnp.array_equal(logits, jnp.zeros_like(logits))


def test_minimal_autoregressive_transformer_uses_historical_random_logits_by_default():
    model = MinimalAutoregressiveTransformer(n_sites=6, embed_dim=12, num_layers=2)
    sigma = jnp.ones((2, 6), dtype=jnp.int8)
    variables = model.init(jax.random.PRNGKey(0), sigma)
    assert jnp.any(variables["params"]["logits"]["kernel"] != 0)


def test_weighted_nis_driver_runs_matrix_free_weighted_sr_update():
    operator, state = _make_state(seed=3)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)
    preconditioner = WeightedSR(
        diag_shift=0.1,
        maxiter=16,
        tol=1.0e-6,
        chunk_size=8,
        trust_region=0.01,
        learning_rate=1.0e-2,
    )
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-2),
        variational_state=state,
        preconditioner=preconditioner,
    )
    driver.advance(1)

    assert isinstance(driver.energy, nk.stats.Stats)
    assert preconditioner.last_info is not None
    assert preconditioner.last_info["CGIterations"] >= 1
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(state.parameters))
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.parameters))
    )


def test_weighted_nis_driver_runs_netket_style_weighted_minsr_update():
    """The new backend uses the ordinary NetKet driver/preconditioner hook."""
    operator, state = _make_state(seed=4)
    before = jax.tree.map(lambda leaf: leaf.copy(), state.parameters)
    preconditioner = WeightedMinSR(
        diag_shift=0.1,
        maxiter=32,
        tol=1.0e-6,
        chunk_size=8,
        trust_region=0.01,
        learning_rate=1.0e-2,
    )
    driver = WeightedNISVMC(
        operator,
        optax.sgd(learning_rate=1.0e-2),
        variational_state=state,
        preconditioner=preconditioner,
        heldout_diagnostics_every=1,
    )
    driver.advance(1)

    assert isinstance(driver.energy, nk.stats.Stats)
    assert preconditioner.last_info is not None
    assert preconditioner.last_info["SRMethod"] in {
        "weighted_minsr",
        "weighted_minsr_cholesky",
    }
    assert (
        preconditioner.last_info["CGOnDevice"]
        or preconditioner.last_info["SolveOnDevice"]
    )
    assert "SRTangentRiskRatio" in driver.heldout_diagnostics
    assert jnp.isfinite(driver.heldout_diagnostics["SRTangentRiskRatio"])
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(state.parameters))
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(state.parameters))
    )
