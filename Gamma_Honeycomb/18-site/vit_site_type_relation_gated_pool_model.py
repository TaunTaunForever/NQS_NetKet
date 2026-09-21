from __future__ import annotations

from typing import Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import normal

from vit_model import MLP, log_cosh
from vit_site_type_relation_model import (
    build_bipartite_site_type_ids,
    build_kitaev_relation_matrix,
    site_relation_to_patch_relation_expanded,
    site_type_ids_to_patch_type_ids,
)


class AttentionPooling(nn.Module):
    embed_dim: int
    data_type: jnp.dtype = jnp.float64

    @nn.compact
    def __call__(self, x):
        query = self.param(
            "pool_query",
            normal(stddev=0.02),
            (self.embed_dim,),
            self.data_type,
        )
        scores = jnp.einsum("btd,d->bt", x, query)
        scores = scores / jnp.sqrt(jnp.asarray(self.embed_dim, dtype=self.data_type))
        weights = nn.softmax(scores, axis=1)
        return jnp.einsum("bt,btd->bd", weights, x)


class AttentionPooledOutputHead(nn.Module):
    d_model: int
    data_type: jnp.dtype = jnp.float64
    zero_imag_branch: bool = False

    @nn.compact
    def __call__(self, x):
        z = AttentionPooling(
            embed_dim=self.d_model,
            data_type=self.data_type,
            name="AttentionPooling",
        )(x)

        z = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="out_layer_norm",
        )(z)

        out_real = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="output_layer_real",
        )(z)
        out_real = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="norm_real",
        )(out_real)

        out_imag = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="output_layer_imag",
        )(z)
        out_imag = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="norm_imag",
        )(out_imag)

        if self.zero_imag_branch:
            out_imag = jnp.zeros_like(out_imag)

        out = out_real + 1j * out_imag
        return jnp.sum(log_cosh(out), axis=-1)


class SeparatedAmplitudePhaseAttentionPooledOutputHead(nn.Module):
    """Attention-pooled head with independently parameterised amplitude and phase.

    All trainable leaves are real. The amplitude branch only produces the real
    contribution ``sum(log_cosh(a))`` and the phase branch only produces the
    imaginary contribution. In particular, ``log_cosh`` never receives a
    complex argument in this head.
    """

    d_model: int
    data_type: jnp.dtype = jnp.float64
    zero_imag_branch: bool = False

    @nn.compact
    def __call__(self, x):
        h = AttentionPooling(
            embed_dim=self.d_model,
            data_type=self.data_type,
            name="AttentionPooling",
        )(x)
        h = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="out_layer_norm",
        )(h)

        # This branch is entirely real and therefore controls only Re(log ψ).
        amplitude = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="amplitude_dense",
        )(h)
        amplitude = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="amplitude_layer_norm",
        )(amplitude)
        amplitude = jnp.real(amplitude)
        log_amplitude = jnp.sum(log_cosh(amplitude), axis=-1)

        # This independent real branch controls only Im(log ψ). A small final
        # projection keeps the initial phase close to zero without bounding it.
        phase_features = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="phase_dense",
        )(h)
        phase_features = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="phase_layer_norm",
        )(phase_features)
        phase_features = jax.nn.gelu(phase_features)
        phase = nn.Dense(
            1,
            dtype=self.data_type,
            param_dtype=self.data_type,
            kernel_init=normal(stddev=1.0e-3),
            bias_init=nn.initializers.zeros,
            name="phase_output",
        )(phase_features)[..., 0]
        phase = jnp.real(phase)
        if self.zero_imag_branch:
            phase = jnp.zeros_like(phase)

        return log_amplitude + 1j * phase


class RealAmplitudePhaseMLPOutputHead(nn.Module):
    """Two independent real scalar MLP heads over one pooled representation.

    The amplitude head directly returns ``A_theta(sigma)`` and the phase head
    directly returns ``phi_theta(sigma)``. No complex-valued parameters or
    complex nonlinearities are used: ``log_psi = A + 1j * phi``. Small final
    projections keep the initial wavefunction broad without limiting either
    scalar head during optimisation.
    """

    d_model: int
    data_type: jnp.dtype = jnp.float64
    zero_imag_branch: bool = False
    final_kernel_stddev: float = 1.0e-3

    @nn.compact
    def __call__(self, x):
        h = AttentionPooling(
            embed_dim=self.d_model,
            data_type=self.data_type,
            name="AttentionPooling",
        )(x)
        h = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="out_layer_norm",
        )(h)

        # Real scalar amplitude MLP: this branch exclusively controls Re(log ψ).
        amplitude_features = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="amplitude_hidden",
        )(h)
        amplitude_features = jax.nn.gelu(amplitude_features)
        log_amplitude = nn.Dense(
            1,
            dtype=self.data_type,
            param_dtype=self.data_type,
            kernel_init=normal(stddev=self.final_kernel_stddev),
            bias_init=nn.initializers.zeros,
            name="amplitude_output",
        )(amplitude_features)[..., 0]

        # Independent real scalar phase MLP: this branch exclusively controls
        # Im(log ψ), with no wrapping or bounded activation at the output.
        phase_features = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="phase_hidden",
        )(h)
        phase_features = jax.nn.gelu(phase_features)
        phase = nn.Dense(
            1,
            dtype=self.data_type,
            param_dtype=self.data_type,
            kernel_init=normal(stddev=self.final_kernel_stddev),
            bias_init=nn.initializers.zeros,
            name="phase_output",
        )(phase_features)[..., 0]

        log_amplitude = jnp.real(log_amplitude)
        phase = jnp.real(phase)
        if self.zero_imag_branch:
            phase = jnp.zeros_like(phase)
        return log_amplitude + 1j * phase


class StabilizedAmplitudePhaseAttentionPooledOutputHead(nn.Module):
    """Separated head with a deliberately broad initial amplitude distribution.

    The ordinary separated head applies ``sum(log_cosh(a))`` to a layer-
    normalised vector. At larger ``d_model`` this can make a freshly
    initialised wavefunction extremely peaked before NIS has learned a useful
    proposal. A small, real, trainable gain keeps the initial amplitude broad
    while retaining the full representational range once optimisation grows
    the gain. This is a distinct head so existing output-head checkpoints and
    their behaviour remain unchanged.
    """

    d_model: int
    data_type: jnp.dtype = jnp.float64
    zero_imag_branch: bool = False
    initial_amplitude_gain: float = 0.10

    @nn.compact
    def __call__(self, x):
        h = AttentionPooling(
            embed_dim=self.d_model,
            data_type=self.data_type,
            name="AttentionPooling",
        )(x)
        h = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="out_layer_norm",
        )(h)

        amplitude = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="amplitude_dense",
        )(h)
        amplitude = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="amplitude_layer_norm",
        )(amplitude)
        amplitude_gain = self.param(
            "amplitude_gain",
            lambda _key, shape, dtype: jnp.full(
                shape, self.initial_amplitude_gain, dtype
            ),
            (),
            self.data_type,
        )
        amplitude = jnp.real(amplitude * amplitude_gain)
        log_amplitude = jnp.sum(log_cosh(amplitude), axis=-1)

        phase_features = nn.Dense(
            self.d_model,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="phase_dense",
        )(h)
        phase_features = nn.LayerNorm(
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="phase_layer_norm",
        )(phase_features)
        phase_features = jax.nn.gelu(phase_features)
        phase = nn.Dense(
            1,
            dtype=self.data_type,
            param_dtype=self.data_type,
            kernel_init=normal(stddev=1.0e-3),
            bias_init=nn.initializers.zeros,
            name="phase_output",
        )(phase_features)[..., 0]
        phase = jnp.real(phase)
        if self.zero_imag_branch:
            phase = jnp.zeros_like(phase)

        return log_amplitude + 1j * phase


class RelationAwareSelfAttention(nn.Module):
    """Relation-aware multi-head attention for the gated Gamma-honeycomb ViT.

    The checkpoint-compatible default adds a learned relation vector to each
    transmitted value.  When ``relation_value_modulation`` is enabled, two
    zero-initialised relation tables additionally apply a channel-wise affine
    correction to the content of that value.  The zero initialisation makes
    the modulated operator exactly equal to the historical additive-value
    operator at initialisation.
    """

    embed_dim: int
    num_heads: int
    relation_matrix: Tuple[Tuple[int, ...], ...]
    num_relation_types: int
    data_type: jnp.dtype = jnp.float64
    relation_value_modulation: bool = False

    @nn.compact
    def __call__(self, x):
        batch_size, n_tokens, embed_dim = x.shape
        if embed_dim != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {embed_dim}")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim={self.embed_dim} must be divisible by num_heads={self.num_heads}"
            )

        relation = jnp.asarray(self.relation_matrix, dtype=jnp.int32)
        if relation.shape != (n_tokens, n_tokens):
            raise ValueError(
                f"relation_matrix shape {relation.shape} does not match token shape {(n_tokens, n_tokens)}."
            )

        head_dim = self.embed_dim // self.num_heads
        qkv = nn.Dense(
            3 * self.embed_dim,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="qkv",
        )(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)

        q = q.reshape(batch_size, n_tokens, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, n_tokens, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, n_tokens, self.num_heads, head_dim).transpose(0, 2, 1, 3)

        logits = jnp.einsum("bhid,bhjd->bhij", q, k)
        logits = logits / jnp.sqrt(jnp.asarray(head_dim, dtype=self.data_type))

        relation_bias_table = self.param(
            "relation_attention_bias",
            nn.initializers.zeros,
            (self.num_heads, self.num_relation_types),
            self.data_type,
        )
        logits = logits + relation_bias_table[:, relation][None, :, :, :]

        attn = nn.softmax(logits, axis=-1)
        relation_value_table = self.param(
            "relation_value",
            normal(stddev=0.02),
            (self.num_heads, self.num_relation_types, head_dim),
            self.data_type,
        )
        relation_values = relation_value_table[:, relation, :]
        y = jnp.einsum("bhij,bhjd->bhid", attn, v)
        y = y + jnp.einsum("bhij,hijd->bhid", attn, relation_values)

        if self.relation_value_modulation:
            # These are deltas around the existing additive relation-value
            # attention.  Both begin at zero, so enabling this option does
            # not change the initial forward map relative to the legacy
            # operator when all other parameters are shared.
            relation_value_scale_delta_table = self.param(
                "relation_value_scale_delta",
                nn.initializers.zeros,
                (self.num_heads, self.num_relation_types, head_dim),
                self.data_type,
            )
            relation_value_shift_table = self.param(
                "relation_value_shift",
                nn.initializers.zeros,
                (self.num_heads, self.num_relation_types, head_dim),
                self.data_type,
            )
            relation_value_scale_delta = relation_value_scale_delta_table[:, relation, :]
            relation_value_shift = relation_value_shift_table[:, relation, :]

            # For a query-site i and key-site j, transmit
            #   (1 + delta_gamma[r_ij]) * v_j + e[r_ij] + delta_beta[r_ij].
            # ``relation_values`` above is the existing e[r_ij] term; this
            # correction therefore preserves legacy additive relation values.
            relation_modulation = (
                relation_value_scale_delta[None, :, :, :, :]
                * v[:, :, None, :, :]
                + relation_value_shift[None, :, :, :, :]
            )
            y = y + jnp.einsum("bhij,bhijd->bhid", attn, relation_modulation)

        y = y.transpose(0, 2, 1, 3).reshape(batch_size, n_tokens, embed_dim)

        return nn.Dense(
            self.embed_dim,
            dtype=self.data_type,
            param_dtype=self.data_type,
            name="out",
        )(y)


class GatedSiteTypeRelationTransformerBlock(nn.Module):
    embed_dim: int
    num_heads: int
    mlp_hidden_dim: int
    relation_matrix: Tuple[Tuple[int, ...], ...]
    num_relation_types: int
    data_type: jnp.dtype = jnp.float64
    gate_init: float = 0.8
    relation_value_modulation: bool = False

    @nn.compact
    def __call__(self, x):
        gate_init = float(np.log(self.gate_init / (1.0 - self.gate_init)))

        y = nn.LayerNorm(dtype=self.data_type, param_dtype=self.data_type)(x)
        y = RelationAwareSelfAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            relation_matrix=self.relation_matrix,
            num_relation_types=self.num_relation_types,
            data_type=self.data_type,
            relation_value_modulation=self.relation_value_modulation,
            name="RelationAwareSelfAttention",
        )(y)
        attn_gate = jax.nn.sigmoid(
            self.param(
                "attn_gate_logit",
                lambda rng, shape, dtype: jnp.full(shape, gate_init, dtype=dtype),
                (1,),
                self.data_type,
            )
        )[0]
        x = x + attn_gate * y

        y = nn.LayerNorm(dtype=self.data_type, param_dtype=self.data_type)(x)
        y = MLP(
            hidden_dim=self.mlp_hidden_dim,
            out_dim=self.embed_dim,
            data_type=self.data_type,
        )(y)
        mlp_gate = jax.nn.sigmoid(
            self.param(
                "mlp_gate_logit",
                lambda rng, shape, dtype: jnp.full(shape, gate_init, dtype=dtype),
                (1,),
                self.data_type,
            )
        )[0]
        x = x + mlp_gate * y
        return x


class KitaevSiteTypeRelationGatedPoolViT(nn.Module):
    embed_dim: int
    num_heads: int
    num_layers: int
    mlp_hidden_dim: int
    patch_size: int
    learn_phase: bool
    relation_matrix: Tuple[Tuple[int, ...], ...]
    site_type_ids: Tuple[int, ...]
    zero_imag_branch: bool = False
    # Keep the checkpoint-compatible complex-log-cosh head as the default.
    # The separated head is opt-in because it has a different parameter tree.
    output_head_variant: str = "legacy"

    data_type: jnp.dtype = jnp.float64
    permutation: Optional[Tuple[int, ...]] = None
    gate_init: float = 0.8
    # Opt-in because this introduces two new parameter tables in every
    # attention layer.  ``False`` preserves the historical checkpoint tree.
    relation_value_modulation: bool = False

    @nn.compact
    def __call__(self, sigma):
        x = jnp.atleast_2d(sigma)
        batch_size, n_sites = x.shape

        if self.permutation is not None:
            perm_arr = jnp.asarray(self.permutation, dtype=jnp.int32)
            x = x[:, perm_arr]

        if n_sites % self.patch_size != 0:
            raise ValueError(
                f"Number of sites N={n_sites} must be divisible by patch_size={self.patch_size}"
            )

        n_patches = n_sites // self.patch_size
        x = x.reshape(batch_size, n_patches, self.patch_size).astype(self.data_type)

        x = nn.Dense(
            self.embed_dim,
            dtype=self.data_type,
            param_dtype=self.data_type,
            kernel_init=nn.initializers.xavier_uniform(),
            name="patch_embed",
        )(x)

        site_type_ids = self.site_type_ids
        relation_matrix = self.relation_matrix
        if self.patch_size > 1:
            if len(site_type_ids) == n_sites:
                site_type_ids = site_type_ids_to_patch_type_ids(site_type_ids, self.patch_size)
            rel_arr = jnp.asarray(relation_matrix, dtype=jnp.int32)
            if rel_arr.shape == (n_sites, n_sites):
                relation_matrix = site_relation_to_patch_relation_expanded(
                    relation_matrix, self.patch_size
                )

        if len(site_type_ids) != n_patches:
            raise ValueError(
                f"site_type_ids length {len(site_type_ids)} does not match number of tokens {n_patches}."
            )

        num_site_types = max(int(v) for v in site_type_ids) + 1
        site_type_emb = nn.Embed(
            num_embeddings=num_site_types,
            features=self.embed_dim,
            dtype=self.data_type,
            param_dtype=self.data_type,
            embedding_init=normal(stddev=0.02),
            name="site_type_embedding",
        )(jnp.asarray(site_type_ids, dtype=jnp.int32))
        x = x + site_type_emb[None, :, :]

        num_relation_types = max(max(row) for row in relation_matrix) + 1
        for layer in range(self.num_layers):
            x = GatedSiteTypeRelationTransformerBlock(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_hidden_dim=self.mlp_hidden_dim,
                relation_matrix=relation_matrix,
                num_relation_types=num_relation_types,
                data_type=self.data_type,
                gate_init=self.gate_init,
                relation_value_modulation=self.relation_value_modulation,
                name=f"GatedSiteTypeRelationTransformerBlock_{layer}",
            )(x)

        if self.output_head_variant == "legacy":
            log_psi = AttentionPooledOutputHead(
                d_model=self.embed_dim,
                data_type=self.data_type,
                zero_imag_branch=self.zero_imag_branch,
                name="AttentionPooledOutputHead",
            )(x)
        elif self.output_head_variant == "separated_amplitude_phase":
            log_psi = SeparatedAmplitudePhaseAttentionPooledOutputHead(
                d_model=self.embed_dim,
                data_type=self.data_type,
                zero_imag_branch=self.zero_imag_branch,
                name="SeparatedAmplitudePhaseAttentionPooledOutputHead",
            )(x)
        elif self.output_head_variant == "real_amplitude_phase_mlp":
            log_psi = RealAmplitudePhaseMLPOutputHead(
                d_model=self.embed_dim,
                data_type=self.data_type,
                zero_imag_branch=self.zero_imag_branch,
                name="RealAmplitudePhaseMLPOutputHead",
            )(x)
        elif self.output_head_variant == "stabilized_amplitude_phase":
            log_psi = StabilizedAmplitudePhaseAttentionPooledOutputHead(
                d_model=self.embed_dim,
                data_type=self.data_type,
                zero_imag_branch=self.zero_imag_branch,
                name="StabilizedAmplitudePhaseAttentionPooledOutputHead",
            )(x)
        else:
            raise ValueError(
                "output_head_variant must be 'legacy', 'separated_amplitude_phase', "
                "'real_amplitude_phase_mlp', or 'stabilized_amplitude_phase', got "
                f"{self.output_head_variant!r}."
            )

        if self.learn_phase:
            return log_psi
        return jnp.real(log_psi)


__all__ = [
    "AttentionPooling",
    "AttentionPooledOutputHead",
    "SeparatedAmplitudePhaseAttentionPooledOutputHead",
    "RealAmplitudePhaseMLPOutputHead",
    "StabilizedAmplitudePhaseAttentionPooledOutputHead",
    "GatedSiteTypeRelationTransformerBlock",
    "KitaevSiteTypeRelationGatedPoolViT",
    "RelationAwareSelfAttention",
    "build_bipartite_site_type_ids",
    "build_kitaev_relation_matrix",
    "site_relation_to_patch_relation_expanded",
    "site_type_ids_to_patch_type_ids",
]
