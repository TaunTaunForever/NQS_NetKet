"""Single-checkpoint, no-training validation of weighted minimum-SR damping."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from optim.weighted_sr import WeightedMinSR
from diagnostics.nis_metrics import paired_weighted_energy_difference


def _candidate_energy_check(state, operator, batch, baseline_energies, direction, step_size):
    """Paired held-out energy estimate; restore the state even on failure."""
    original_parameters = state.parameters
    original_batch = state._last_batch
    try:
        state.parameters = jax.tree_util.tree_map(
            lambda parameter, update: parameter - step_size * update,
            original_parameters, direction,
        )
        state._last_batch = batch
        stats, candidate, diagnostics, finite, energies = (
            state.evaluate_current_target_on_last_batch(operator, return_local_energies=True)
        )
        delta, error = paired_weighted_energy_difference(
            baseline_energies, batch["weight_info"]["weights_normalized"],
            energies, candidate["weight_info"]["weights_normalized"],
            global_sum=state.global_sum, n_samples=state.n_samples,
        )
        return {
            "StepSize": step_size,
            "Energy": float(jax.device_get(jnp.real(stats.mean))),
            "EnergyChange": float(jax.device_get(delta)),
            "PairedError": float(jax.device_get(error)),
            "ESSFraction": float(jax.device_get(diagnostics["ESSFrac"])),
            "Finite": finite,
        }
    finally:
        state.parameters = original_parameters
        state._last_batch = original_batch


def heldout_update_energy_change(state, operator, before_parameters):
    """Compare accepted pre/post target states on a fresh independent pool."""
    after_parameters, original_batch = state.parameters, state._last_batch
    try:
        state.parameters = before_parameters
        state._heldout_key, key = jax.random.split(state._heldout_key)
        batch = state._draw_proposal_batch(key)
        _, before_energies, _ = state._evaluate_batch(operator, batch)
        state.parameters = after_parameters
        state._last_batch = batch
        _, candidate, diag, finite, after_energies = state.evaluate_current_target_on_last_batch(
            operator, return_local_energies=True
        )
        delta, error = paired_weighted_energy_difference(
            before_energies, batch["weight_info"]["weights_normalized"],
            after_energies, candidate["weight_info"]["weights_normalized"],
            global_sum=state.global_sum, n_samples=state.n_samples,
        )
        return {"EnergyChange": float(jax.device_get(delta)),
                "PairedError": float(jax.device_get(error)),
                "ESSFraction": float(jax.device_get(diag["ESSFrac"])),
                "Finite": finite}
    finally:
        state.parameters = after_parameters
        state._last_batch = original_batch


def scan_weighted_minsr_damping(
    state,
    operator,
    *,
    shifts,
    heldout_pools=2,
    chunk_size=None,
    proj_reg=None,
    energy_check_shifts=(),
    energy_check_steps=(),
    exact_candidate_energy=None,
):
    """Solve several dampings against one pool and score on independent pools.

    This leaves target and proposal parameters untouched. Momentum and the
    trust cap are disabled deliberately so the comparison isolates damping.
    The same training and validation draws are reused for every candidate.
    A lower held-out tangent risk is evidence of a better *local* direction,
    not a guarantee that a full nonlinear energy update will improve.
    """
    shifts = tuple(float(shift) for shift in shifts)
    if not shifts or any(not math.isfinite(shift) or shift <= 0.0 for shift in shifts):
        raise ValueError("provide at least one positive, finite damping shift")
    if heldout_pools < 1:
        raise ValueError("heldout_pools must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in energy_check_steps):
        raise ValueError("energy-check step sizes must be positive and finite")

    training_stats, force = state.expect_and_grad(operator)
    training_ess_fraction = float(jax.device_get(state.last_diagnostics["ESSFrac"]))
    validation_pools = [
        state.evaluate_heldout_and_grad(operator, return_local_energies=True)
        for _ in range(heldout_pools)
    ]
    solver = WeightedMinSR(
        # The base solver constructor validates against its 0.1 adaptive cap.
        # Each actual scan shift is set explicitly immediately before solving.
        diag_shift=min(shifts[0], 0.1),
        chunk_size=chunk_size,
        trust_region=None,
        momentum=None,
        proj_reg=proj_reg,
        direct_solver="matrix_free",
    )
    results = []
    for shift in shifts:
        print(f"Testing damping {shift:.6g}...", flush=True)
        solver.diag_shift = shift
        solver._active_diag_shift = shift
        # Production retry clamps to 0.1; disabling retry above that threshold
        # prevents a failed solve from silently using *less* damping.
        solver._max_recovery_attempts = 0 if shift > 0.1 else 1
        direction = solver(state, force, step=0)
        pool_results = []
        for _, heldout_force, heldout_batch, heldout_nis, local_energies in validation_pools:
            risk = solver.heldout_tangent_risk(
                state, heldout_batch, local_energies, direction
            )
            pool_result = {
                "ESSFraction": float(jax.device_get(heldout_nis["ESSFrac"])),
                "RelativeResidual": solver.heldout_relative_residual(
                    state, heldout_force, heldout_batch
                ),
                **risk,
            }
            if solver.last_info["SolverReliable"] and shift in energy_check_shifts:
                pool_result["EnergyChecks"] = [
                    _candidate_energy_check(state, operator, heldout_batch, local_energies, direction, step)
                    for step in energy_check_steps
                ]
            pool_results.append(pool_result)
        exact_checks = []
        if exact_candidate_energy is not None and solver.last_info["SolverReliable"] and shift in energy_check_shifts:
            for step in energy_check_steps:
                energy = exact_candidate_energy(direction, step)
                exact_checks.append({"StepSize": step, "Energy": energy,
                                     "EnergyChange": energy - exact_candidate_energy.baseline})
        results.append({
            "RequestedDiagShift": shift,
            "ActualDiagShift": solver.last_info["DiagShift"],
            "SolverReliable": solver.last_info["SolverReliable"],
            "CGIterations": solver.last_info["CGIterations"],
            "HeldoutTangentRiskMean": sum(
                pool["SRTangentRisk"] for pool in pool_results
            ) / heldout_pools,
            "HeldoutTangentRiskRatioMean": sum(
                pool["SRTangentRiskRatio"] for pool in pool_results
            ) / heldout_pools,
            "HeldoutPools": pool_results,
            "ExactEnergyChecks": exact_checks,
        })
        print(f"  actual damping {solver.last_info['DiagShift']:.6g}; "
              f"reliable = {solver.last_info['SolverReliable']}", flush=True)
    return {
        "TrainingEnergy": float(jax.device_get(jnp.real(training_stats.mean))),
        "TrainingESSFraction": training_ess_fraction,
        "MomentumDisabled": True,
        "TrustRegionDisabled": True,
        "ExactBaselineEnergy": (None if exact_candidate_energy is None else exact_candidate_energy.baseline),
        "Results": results,
    }


def make_exact_candidate_energy(state, operator, *, batch_size=512, max_states=2**18):
    """Enumerate only small Hilbert spaces; never modify the variational state."""
    if state.hilbert.n_states > max_states:
        raise ValueError("Exact candidate validation exceeds the small-system limit")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    states = state.hilbert.all_states()
    matrix = operator.to_sparse()
    model = state.model
    original = state.parameters
    model_state = state.model_state
    apply = jax.jit(lambda params, sigma: model.apply({"params": params, **model_state}, sigma))

    def energy(parameters):
        logs = np.concatenate([
            np.asarray(apply(parameters, states[start:start + batch_size]))
            for start in range(0, len(states), batch_size)
        ]).reshape(-1)
        if not np.all(np.isfinite(logs)):
            raise ValueError("Non-finite candidate wavefunction")
        psi = np.exp(logs - np.max(logs.real))
        psi /= np.linalg.norm(psi)
        result = np.vdot(psi, matrix @ psi)
        if abs(result.imag) > 1e-8:
            raise ValueError("Exact candidate energy has a significant imaginary part")
        return float(result.real)

    def evaluate(direction, step):
        parameters = jax.tree_util.tree_map(lambda p, d: p - step * d, original, direction)
        return energy(parameters)
    evaluate.baseline = energy(original)
    return evaluate
