"""Versioned weighted-NIS training state checkpoints for the minimum-SR driver."""
from __future__ import annotations

import os
import json
from pathlib import Path
import tempfile

import jax
from flax import serialization


_SOLVER_FIELDS = (
    "_active_diag_shift", "_trust_region_multiplier", "_metric_diagonal_step",
    "_diagonal_key", "_metric_diagonal", "_last_momentum_direction",
    "_last_solver_direction", "_last_solver_diag_shift", "_last_solver_metric_diagonal",
    "_last_damping_diagonal", "_last_solver_momentum_reference", "_last_solver_momentum",
)
_TREE_FIELDS = {"_metric_diagonal", "_last_momentum_direction", "_last_solver_direction",
                "_last_solver_metric_diagonal", "_last_damping_diagonal", "_last_solver_momentum_reference"}


def save_training_checkpoint(path, driver, logging_key, compatibility):
    """Create one complete versioned checkpoint without replacing an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite versioned checkpoint: {path}")
    solver = driver.preconditioner
    payload = {
        "version": 1, "compatibility": compatibility,
        "devices": jax.device_count(), "step": int(driver.step_count),
        "target": serialization.to_state_dict(driver.state.variables),
        "proposal": serialization.to_state_dict(driver.state.proposal_variables),
        "target_optimizer": serialization.to_state_dict(driver._optimizer_state),
        "proposal_optimizer": serialization.to_state_dict(driver._proposal_optimizer_state),
        "training_key": driver.state._key, "heldout_key": driver.state._heldout_key,
        "logging_key": logging_key,
        "solver": {name: serialization.to_state_dict(getattr(solver, name)) for name in _SOLVER_FIELDS},
    }
    data = serialization.to_bytes(payload)
    # Stage on the same filesystem, then link exclusively so interruption or
    # an existing snapshot cannot silently replace a complete checkpoint.
    fd, temporary = tempfile.mkstemp(prefix=".nis_checkpoint_", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def restore_training_checkpoint(path, driver, compatibility):
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    saved_compatibility = payload["compatibility"]
    # Checkpoints created before the historical-policy switch used uniform
    # proposal logits and the paired energy guard. Make those implicit choices
    # explicit so matching old settings can still be resumed safely.
    if saved_compatibility != compatibility:
        try:
            old_config = json.loads(saved_compatibility)
            new_config = json.loads(compatibility)
            old_config.setdefault("proposal_uniform_logits_init", True)
            old_config.setdefault("post_update_uncertainty_mode", "paired")
            compatible = old_config == new_config
        except (TypeError, ValueError, AttributeError):
            compatible = False
    else:
        compatible = True
    if payload["version"] != 1 or not compatible:
        raise ValueError("Checkpoint configuration is incompatible with this run")
    if payload["devices"] != jax.device_count():
        raise ValueError("Full-state continuation requires the same JAX device count")
    state, solver = driver.state, driver.preconditioner
    target = serialization.from_state_dict(state.variables, payload["target"])
    proposal = serialization.from_state_dict(state.proposal_variables, payload["proposal"])
    for label, expected, restored in (("target", state.variables, target), ("proposal", state.proposal_variables, proposal)):
        if (jax.tree_util.tree_structure(expected) != jax.tree_util.tree_structure(restored) or
                any(a.shape != b.shape for a, b in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(restored)))):
            raise ValueError(f"Checkpoint {label} parameter shapes are incompatible")
    # Distributed kernels capture the immutable non-parameter model state at
    # construction. Reject a checkpoint that would require replacing it.
    target_state = {k: v for k, v in target.items() if k != "params"}
    proposal_state = {k: v for k, v in proposal.items() if k != "params"}
    if (serialization.to_bytes(target_state) != serialization.to_bytes(dict(state.model_state)) or
            serialization.to_bytes(proposal_state) != serialization.to_bytes(dict(state.proposal_model_state))):
        raise ValueError("Checkpoint model state differs from the constructed immutable model state")
    state.parameters = target["params"]
    state._set_proposal_variables(proposal)
    driver._optimizer_state = serialization.from_state_dict(driver._optimizer_state, payload["target_optimizer"])
    driver._proposal_optimizer_state = serialization.from_state_dict(driver._proposal_optimizer_state, payload["proposal_optimizer"])
    state._key, state._heldout_key = payload["training_key"], payload["heldout_key"]
    driver._step_count = int(payload["step"])
    for name, value in payload["solver"].items():
        if name in _TREE_FIELDS and value is not None:
            value = serialization.from_state_dict(state.parameters, value)
        setattr(solver, name, value)
    return payload["logging_key"]
