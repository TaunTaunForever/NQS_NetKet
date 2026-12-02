"""Continue a completed Gamma 18-site gated weighted-NIS run."""
from pathlib import Path
import os
import sys


# Backend selection must happen before importing the JAX-based implementation.
NIS_DEVICE = None  # None = automatic; use "gpu" or "cpu" only when needed.
if NIS_DEVICE is not None:
    os.environ["JAX_PLATFORM_NAME"] = NIS_DEVICE
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

THIS_DIR = Path(__file__).resolve().parent
SITE_DIR = THIS_DIR.parent
SHARED_NIS_DIR = SITE_DIR.parent / "8-site" / "nis_experiments"
if str(SHARED_NIS_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_NIS_DIR))

from run_gamma_nis import NISRunConfig, run_experiment


# Start from the final target and proposal checkpoints of the completed
# 18-site gated run. Only model parameters are restored: optimizer state,
# stochastic-reconfiguration momentum, damping and sampler state restart.
SOURCE_RUN = THIS_DIR / "results" / "nis" / "gamma_18site_gated_value_modulation_d24_h3_uniform_proposal"
CONTINUATION_DIR = THIS_DIR / "results" / "nis" / "gamma_18site_gated_value_modulation_d24_h3_refine_3072"
# Set to a versioned full-state checkpoint to resume the same settings and
# device count. None keeps the historical parameter-only warm start.
FULL_STATE_CHECKPOINT = None


# -------------------- Experiment parameters: edit here --------------------
# Model shapes must match both source checkpoints. The sample pool, learning
# rate and run length below are deliberately adjusted for a short refinement.
CONFIG = NISRunConfig(
    # Geometry and target model
    num_sites=18,
    site_dir=str(SITE_DIR),
    variant="gated",
    execution_backend="netket",
    embed_dim=24,
    num_heads=3,
    num_layers=10,
    mlp_hidden_dim=48,
    patch_size=1,
    gated_output_head_variant="real_amplitude_phase_mlp",
    gated_relation_value_modulation=True,

    # Run length and output
    num_iterations=1000,
    seed=0,
    diagnostics_dir=str(CONTINUATION_DIR),
    resume_target_checkpoint=str(SOURCE_RUN / "target.msgpack") if FULL_STATE_CHECKPOINT is None else None,
    resume_proposal_checkpoint=str(SOURCE_RUN / "proposal.msgpack") if FULL_STATE_CHECKPOINT is None else None,
    resume_full_checkpoint=FULL_STATE_CHECKPOINT,

    # Neural importance sampling
    n_proposals=3 * 1024,
    num_samples=1024,
    ess_threshold=0.10,
    always_update_target=False,
    resample_method="systematic",
    use_multi_gpu=True,

    # Autoregressive proposal training
    proposal_embed_dim=18,
    proposal_num_layers=2,
    proposal_lr=0.5e-2,
    proposal_train_steps=1,
    proposal_train_batch_size=1024,
    proposal_train_ess_floor=0.0,

    # Weighted minimum stochastic reconfiguration
    target_update="netket_sr",
    target_lr=1.0e-2,
    target_lr_final=3.0e-3,
    target_lr_decay_steps=3000,
    sr_diag_shift=1.0e-4,
    sr_chunk_size=2048,
    sr_trust_region=5.0e-1,
    sr_momentum=0.9,
    sr_proj_reg=None,
    target_grad_batch_size=2048,
    local_energy_chunk_size=16384,

    # Protect the accepted target state
    post_update_energy_guard=True,
    post_update_energy_guard_sigmas=2.0,
    post_update_min_ess_fraction=0.10,

    # Validation and diagnostics
    compute_exact_ground_energy=True,
    compute_exact_diagnostics=False,
    heldout_diagnostics_every=250,
    heldout_update_energy_check=True,
    checkpoint_every=10,
    versioned_checkpoint_every=500,
)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    run_experiment(CONFIG)
