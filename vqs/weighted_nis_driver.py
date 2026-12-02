"""NetKet driver for the target/proposal updates of weighted NIS."""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from netket.driver import AbstractVariationalDriver
from netket.jax import tree_cast
from netket.optimizer import identity_preconditioner
from netket.utils import struct


class WeightedNISVMC(AbstractVariationalDriver):
    """A NetKet driver with explicit weighted NIS target and proposal updates.

    Target updates use ``WeightedNISState.expect_and_grad``.  Proposal updates
    fit the autoregressive proposal to the weighted pool produced by that same
    estimate.  NetKet's logger/callback/optimizer APIs remain available through
    ``AbstractVariationalDriver``.
    """

    # NetKet 3.22 makes optimisation drivers ``struct.Pytree`` instances.  All
    # attributes assigned by this driver must therefore be declared up-front.
    # Most are Python configuration or logging objects, so they are static
    # Pytree fields.  The proposal optimiser state and loss may contain JAX
    # arrays and remain dynamic fields.
    _ham: Any = struct.field(pytree_node=False, serialize=False)
    _preconditioner: Any = struct.field(pytree_node=False, serialize=False)
    proposal_optimizer: Any = struct.field(pytree_node=False, serialize=False)
    proposal_train_steps: int = struct.field(pytree_node=False, serialize=False)
    proposal_train_batch_size: int | None = struct.field(
        pytree_node=False, serialize=False
    )
    proposal_train_ess_floor: float = struct.field(pytree_node=False, serialize=False)
    proposal_gradient_informed_mix: float = struct.field(pytree_node=False, serialize=False)
    always_update_target: bool = struct.field(pytree_node=False, serialize=False)
    ess_threshold: float = struct.field(pytree_node=False, serialize=False)
    proposal_update_interval: int = struct.field(pytree_node=False, serialize=False)
    proposal_freeze_after: int | None = struct.field(
        pytree_node=False, serialize=False
    )
    heldout_diagnostics_every: int = struct.field(
        pytree_node=False, serialize=False
    )
    _proposal_optimizer_state: Any = struct.field(pytree_node=True, serialize=False)
    _proposal_loss: Any = struct.field(pytree_node=True, serialize=False)
    _proposal_updated: bool = struct.field(pytree_node=False, serialize=False)
    _proposal_training_info: dict[str, float] = struct.field(
        pytree_node=False, serialize=False
    )
    _target_updated: bool = struct.field(pytree_node=False, serialize=False)
    _heldout_diagnostics: dict[str, float | None] = struct.field(
        pytree_node=False, serialize=False
    )

    def __init__(
        self,
        hamiltonian,
        optimizer,
        *,
        variational_state,
        proposal_optimizer=None,
        proposal_train_steps: int = 1,
        proposal_train_batch_size: int | None = None,
        proposal_train_ess_floor: float = 0.0,
        proposal_gradient_informed_mix: float = 0.0,
        always_update_target: bool = True,
        ess_threshold: float = 0.0,
        preconditioner=None,
        proposal_update_interval: int = 1,
        proposal_freeze_after: int | None = None,
        heldout_diagnostics_every: int = 0,
    ):
        if variational_state.hilbert != hamiltonian.hilbert:
            raise TypeError("variational_state and hamiltonian must share a Hilbert space")
        super().__init__(variational_state, optimizer, minimized_quantity_name="Energy")
        self._ham = hamiltonian.collect()
        self.preconditioner = identity_preconditioner if preconditioner is None else preconditioner
        self.proposal_optimizer = proposal_optimizer
        self.proposal_train_steps = int(proposal_train_steps)
        self.proposal_train_batch_size = proposal_train_batch_size
        self.proposal_train_ess_floor = float(proposal_train_ess_floor)
        self.proposal_gradient_informed_mix = float(proposal_gradient_informed_mix)
        if not 0.0 <= self.proposal_gradient_informed_mix <= 1.0:
            raise ValueError("proposal_gradient_informed_mix must be between zero and one")
        if not 0.0 <= self.proposal_train_ess_floor <= 1.0:
            raise ValueError("proposal_train_ess_floor must be between zero and one")
        self.always_update_target = bool(always_update_target)
        self.ess_threshold = float(ess_threshold)
        if self.ess_threshold < 0.0 or self.ess_threshold > 1.0:
            raise ValueError("ess_threshold must be between zero and one")
        self.proposal_update_interval = int(proposal_update_interval)
        if self.proposal_update_interval < 1:
            raise ValueError("proposal_update_interval must be positive")
        self.proposal_freeze_after = (
            None if proposal_freeze_after is None else int(proposal_freeze_after)
        )
        if self.proposal_freeze_after is not None and self.proposal_freeze_after < 0:
            raise ValueError("proposal_freeze_after must be non-negative or None")
        self.heldout_diagnostics_every = int(heldout_diagnostics_every)
        if self.heldout_diagnostics_every < 0:
            raise ValueError("heldout_diagnostics_every must be non-negative")
        self._proposal_optimizer_state = (
            None
            if proposal_optimizer is None
            else proposal_optimizer.init(self.state.proposal_parameters)
        )
        self._proposal_loss = None
        self._proposal_updated = False
        self._proposal_training_info: dict[str, float] = {}
        self._target_updated = False
        self._heldout_diagnostics: dict[str, float | None] = {}

    @property
    def preconditioner(self):
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, value):
        self._preconditioner = value

    @property
    def energy(self):
        return self._loss_stats

    @property
    def target_updated(self):
        """Whether the latest iteration applied a target-model update."""
        return self._target_updated

    @property
    def proposal_updated(self):
        """Whether the latest iteration fitted the proposal model."""
        return self._proposal_updated

    @property
    def proposal_training_info(self):
        """Low-cost diagnostics for the latest proposal MLE update."""
        return dict(self._proposal_training_info)

    @property
    def heldout_diagnostics(self):
        """Independent-pool diagnostics from the latest scheduled check."""
        return dict(self._heldout_diagnostics)

    @staticmethod
    def _tree_norm(tree) -> float:
        return float(
            jax.device_get(
                jnp.sqrt(
                    sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in jax.tree.leaves(tree))
                )
            )
        )

    def compute_loss_and_update(self):
        """Compute the weighted-NIS loss and target-model parameter update.

        NetKet 3.22 calls this after ``reset_step`` and expects the explicit
        ``(loss, update)`` pair.  The former ``_forward_and_backward`` hook
        only returned an update and is therefore intentionally not retained.
        """
        self._loss_stats, gradient = self.state.expect_and_grad(self._ham)
        ess_fraction = self.state.last_diagnostics["ESSFrac"]
        self._target_updated = self.always_update_target or bool(
            jax.device_get(ess_fraction) >= self.ess_threshold
        )
        current_step = int(self.step_count)
        self._proposal_updated = (
            self.proposal_optimizer is not None
            and self.proposal_train_steps > 0
            and current_step % self.proposal_update_interval == 0
            and (
                self.proposal_freeze_after is None
                or current_step < self.proposal_freeze_after
            )
        )
        self._proposal_loss = None
        self._proposal_training_info = {}
        if self._proposal_updated:
            _, self._proposal_optimizer_state, self._proposal_loss = self.state.train_proposal(
                self.proposal_optimizer,
                self._proposal_optimizer_state,
                n_steps=self.proposal_train_steps,
                batch_size=self.proposal_train_batch_size,
                ess_floor=self.proposal_train_ess_floor,
                gradient_informed_mix=self.proposal_gradient_informed_mix,
            )
            self._proposal_training_info = self.state.last_proposal_training_info
        if self._target_updated:
            gradient = self.preconditioner(self.state, gradient, self.step_count)
        else:
            # An ESS-gated proposal-recovery iteration must not enter SR at
            # all. WeightedMinSR reconstructs its right-hand side directly
            # from the retained local energies and deliberately ignores the
            # ordinary gradient argument, so merely zeroing ``gradient``
            # still produced (and subsequently applied) a target update.
            # Return an exact zero update and discard any stale SR/SPRING
            # direction before the proposal distribution changes further.
            gradient = jax.tree_util.tree_map(jnp.zeros_like, gradient)
            notify_skipped = getattr(
                self.preconditioner, "notify_skipped_update", None
            )
            if notify_skipped is not None:
                notify_skipped()
        self._heldout_diagnostics = {}
        if self.heldout_diagnostics_every and (
            (current_step + 1) % self.heldout_diagnostics_every == 0
        ):
            heldout_stats, heldout_force, heldout_batch, heldout_nis, heldout_local_energies = (
                self.state.evaluate_heldout_and_grad(
                    self._ham, return_local_energies=True
                )
            )
            heldout = {
                "Energy": float(jax.device_get(jnp.real(heldout_stats.mean))),
                "Variance": float(jax.device_get(heldout_stats.variance)),
                "ErrorOfMean": float(jax.device_get(heldout_stats.error_of_mean)),
                "ESS": float(jax.device_get(heldout_nis["ESS"])),
                "ESSFrac": float(jax.device_get(heldout_nis["ESSFrac"])),
                "ForceNorm": self._tree_norm(heldout_force),
            }
            heldout_residual = getattr(
                self.preconditioner, "heldout_relative_residual", None
            )
            if heldout_residual is not None:
                heldout["SRRelativeResidual"] = heldout_residual(
                    self.state, heldout_force, heldout_batch
                )
            heldout_tangent_risk = getattr(
                self.preconditioner, "heldout_tangent_risk", None
            )
            if heldout_tangent_risk is not None and self._target_updated:
                heldout.update(
                    heldout_tangent_risk(
                        self.state, heldout_batch, heldout_local_energies, gradient
                    )
                )
            self._heldout_diagnostics = heldout
        return self._loss_stats, tree_cast(gradient, self.state.parameters)

    def update_parameters(self, dp):
        """Apply an optimizer step only when the target update is enabled.

        This also protects NetKet's inherited ``run`` path, which invokes
        ``update_parameters`` independently of our manual ``advance`` loop.
        """
        if self._target_updated:
            super().update_parameters(dp)

    def advance(self, steps: int = 1):
        """Advance manual weighted-NIS loops by one or more optimizer steps.

        The experiment runners perform a paired post-update energy check and
        possible rollback outside the NetKet driver.  NetKet 3.22 removed its
        old ``advance`` helper, so this compact equivalent preserves that
        workflow without relying on its deprecated driver hooks.
        """
        if steps < 0:
            raise ValueError("steps must be non-negative")
        for _ in range(steps):
            self.reset_step()
            self._loss_stats, self._dp = self.compute_loss_and_update()
            # Stateful optimizers such as Adam and momentum can apply a
            # nonzero update even when their input gradient is zero. A gated
            # iteration must preserve both target parameters and optimizer
            # state; the driver step count still tracks proposal iterations.
            self.update_parameters(self._dp)
            self._step_count += 1

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        diagnostics = self.state.last_diagnostics
        if diagnostics:
            log_dict["NIS"] = {
                name: float(jax.device_get(value)) for name, value in diagnostics.items()
            }
        if self._proposal_loss is not None:
            log_dict["ProposalLoss"] = float(jax.device_get(self._proposal_loss))
        sr_info = getattr(self.preconditioner, "last_info", None)
        if sr_info is not None:
            log_dict["WeightedSR"] = sr_info
        if self._heldout_diagnostics:
            log_dict["HeldOutNIS"] = self._heldout_diagnostics
