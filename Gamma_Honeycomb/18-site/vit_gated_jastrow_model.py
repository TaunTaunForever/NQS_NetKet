"""Gated Gamma-honeycomb ViT with a relation-tied complex Jastrow residual."""
from __future__ import annotations

from typing import Optional, Tuple

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from vit_site_type_relation_gated_pool_model import KitaevSiteTypeRelationGatedPoolViT


class GatedJastrowViT(nn.Module):
    """Add a compact complex pair-correlator to the gated transformer.

    The wavefunction is

    ``log(psi) = log(psi_gated) + sum_r J_r sum_(i<j, r_ij=r) sigma_i sigma_j``.

    The compact relation matrix supplies six non-self classes: the three bond
    colours, graph distances two and three, and one generic farther-site
    class. Each complex coupling ``J_r`` is represented by two real float64
    parameters, preserving compatibility with the existing real-parameter SR
    implementation. Both parameter vectors are initialized to zero, so the
    residual starts inactive and is learned only when it reduces the energy.
    """

    embed_dim: int
    num_heads: int
    num_layers: int
    mlp_hidden_dim: int
    patch_size: int
    learn_phase: bool
    relation_matrix: Tuple[Tuple[int, ...], ...]
    site_type_ids: Tuple[int, ...]
    zero_imag_branch: bool = False

    data_type: jnp.dtype = jnp.float64
    permutation: Optional[Tuple[int, ...]] = None
    gate_init: float = 0.8
    relation_value_modulation: bool = False

    @nn.compact
    def __call__(self, sigma):
        spins = jnp.atleast_2d(sigma)
        _batch_size, n_sites = spins.shape

        if self.patch_size != 1:
            raise ValueError(
                "GatedJastrowViT currently requires patch_size=1 because its "
                "Jastrow residual is defined over physical site pairs."
            )

        relation_matrix = np.asarray(self.relation_matrix, dtype=np.int32)
        if relation_matrix.shape != (n_sites, n_sites):
            raise ValueError(
                "relation_matrix must have one row and column per physical site; "
                f"got {relation_matrix.shape} for {n_sites} sites."
            )
        if not np.array_equal(relation_matrix, relation_matrix.T):
            raise ValueError("The Jastrow relation matrix must be symmetric.")

        num_relation_types = int(relation_matrix.max()) + 1
        expected_relation_ids = np.arange(num_relation_types, dtype=np.int32)
        if not np.array_equal(np.unique(relation_matrix), expected_relation_ids):
            raise ValueError(
                "relation_matrix ids must be consecutive integers starting at zero."
            )

        # Keep the pair correlations in the same site order as the gated
        # transformer. Each undirected pair appears twice in the symmetric
        # relation masks, hence the explicit factor of one half below.
        if self.permutation is not None:
            permutation = jnp.asarray(self.permutation, dtype=jnp.int32)
            jastrow_spins = spins[:, permutation]
        else:
            jastrow_spins = spins
        jastrow_spins = jastrow_spins.astype(self.data_type)

        relation_masks = np.stack(
            [(relation_matrix == relation_id) for relation_id in range(1, num_relation_types)],
            axis=0,
        ).astype(np.float64)
        pair_correlations = 0.5 * jnp.einsum(
            "bi,rij,bj->br",
            jastrow_spins,
            jnp.asarray(relation_masks, dtype=self.data_type),
            jastrow_spins,
            optimize=True,
        )

        jastrow_real = self.param(
            "jastrow_real",
            nn.initializers.zeros,
            (num_relation_types - 1,),
            self.data_type,
        )
        jastrow_imag = self.param(
            "jastrow_imag",
            nn.initializers.zeros,
            (num_relation_types - 1,),
            self.data_type,
        )
        jastrow_couplings = jastrow_real + 1j * jastrow_imag
        jastrow_residual = jnp.einsum("br,r->b", pair_correlations, jastrow_couplings)

        gated_log_psi = KitaevSiteTypeRelationGatedPoolViT(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            mlp_hidden_dim=self.mlp_hidden_dim,
            patch_size=self.patch_size,
            # Form the complex residual before optionally discarding its phase.
            learn_phase=True,
            relation_matrix=self.relation_matrix,
            site_type_ids=self.site_type_ids,
            zero_imag_branch=self.zero_imag_branch,
            data_type=self.data_type,
            permutation=self.permutation,
            gate_init=self.gate_init,
            relation_value_modulation=self.relation_value_modulation,
            name="GatedTransformer",
        )(sigma)

        log_psi = gated_log_psi + jastrow_residual
        if self.learn_phase:
            return log_psi
        return jnp.real(log_psi)


__all__ = ["GatedJastrowViT"]
