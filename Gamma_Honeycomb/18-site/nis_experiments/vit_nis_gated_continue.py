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


# Change SOURCE_RUN only when deliberately continuing a different completed
# gated run. Checkpoints are parameter-only restores; optimizer and sampler
# state begin afresh in this continuation.
SOURCE_RUN = THIS_DIR / "results" / "nis" / "gamma_18site_gated"
CONTINUATION_DIR = THIS_DIR / "results" / "nis" / "gamma_18site_gated_continue"


# -------------------- Experiment parameters: edit here --------------------
# These model-shape settings must match the source target and proposal
# checkpoints. Optimisation settings may be changed for a new refinement.
CONFIG = NISRunConfig(
    num_sites=18,
    site_dir=str(SITE_DIR),
    variant="gated",
    execution_backend="netket",
    embed_dim=24,
    num_heads=2,
    num_layers=10,
    mlp_hidden_dim=48,
    patch_size=1,
    num_iterations=10000,
    seed=0,
    diagnostics_dir=str(CONTINUATION_DIR),
    resume_target_checkpoint=str(SOURCE_RUN / "target.msgpack"),
    resume_proposal_checkpoint=str(SOURCE_RUN / "proposal.msgpack"),
    n_proposals=3 * 2048,
    num_samples=512,
    ess_threshold=0.05,
    always_update_target=True,
    resample_method="systematic",
    use_multi_gpu=True,
    proposal_embed_dim=24,
    proposal_num_layers=2,
    proposal_lr=1.0e-2,
    proposal_train_steps=1,
    proposal_train_batch_size=1024,
    target_update="netket_sr",
    target_lr=1.0e-2,
    target_lr_final=1.0e-3,
    target_lr_decay_steps=10000,
    sr_diag_shift=1.0e-3,
    sr_chunk_size=2048,
    sr_trust_region=5.0e-1,
    sr_momentum=0.0,
    sr_proj_reg=None,
    target_grad_batch_size=2048,
    local_energy_chunk_size=16384,
    post_update_energy_guard=True,
    post_update_energy_guard_sigmas=2.0,
    post_update_min_ess_fraction=0.10,
    compute_exact_ground_energy=True,
    compute_exact_diagnostics=False,
    heldout_diagnostics_every=50,
    checkpoint_every=10,
)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    run_experiment(CONFIG)
