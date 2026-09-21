"""Direct, editable Gamma 18-site gated weighted-NIS experiment."""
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


# -------------------- Experiment parameters: edit here --------------------
# The gated model uses seven relation classes: self, X/Y/Z bonds, distances
# two and three, and one generic farther-site relation. Attention remains
# dense across all sites. Its output head uses independent real scalar MLPs
# for log-amplitude and phase: log_psi = A + 1j * phi.
CONFIG = NISRunConfig(
    # Geometry and target model
    num_sites=18,
    site_dir=str(SITE_DIR),
    variant="gated",
    execution_backend="netket",
    embed_dim=18,
    num_heads=3,
    num_layers=6,
    mlp_hidden_dim=48,
    patch_size=1,
    gated_output_head_variant="real_amplitude_phase_mlp",
    # Channel-wise relation-conditioned value modulation. This adds new
    # attention parameters, so use a fresh target checkpoint for this model.
    gated_relation_value_modulation=True,

    # Run length and output
    num_iterations=10000,
    seed=0,
    diagnostics_dir="results/nis/gamma_18site_gated_value_modulation",
    resume_target_checkpoint=None,
    resume_proposal_checkpoint=None,

    # NIS sampling. Keep this divisible by the number of visible GPUs.
    n_proposals=3 * 256,
    num_samples=1024,
    ess_threshold=0.05,
    always_update_target=True,
    resample_method="systematic",
    use_multi_gpu=True,

    # Autoregressive proposal training
    proposal_embed_dim=24,
    proposal_num_layers=2,
    proposal_lr=1.0e-2,
    proposal_train_steps=1,
    proposal_train_batch_size=1024,
    # Low-ESS proposal updates are uniformly tempered before MLE fitting. This
    # costs no extra target/proposal evaluation and prevents early collapse.
    proposal_train_ess_floor=0.05,

    # NetKet-style weighted minimum stochastic reconfiguration
    target_update="netket_sr",
    target_lr=1.0e-2,
    target_lr_final=1.0e-3,
    target_lr_decay_steps=10000,
    sr_diag_shift=1.0e-3,
    sr_chunk_size=2048,
    sr_trust_region=5.0e-1,
    sr_momentum=0.8,
    sr_proj_reg=None,
    target_grad_batch_size=2048,
    local_energy_chunk_size=16384,

    # Protect the accepted target state
    post_update_energy_guard=True,
    post_update_energy_guard_sigmas=2.0,
    post_update_min_ess_fraction=0.10,

    # 18-site validation and diagnostics
    compute_exact_ground_energy=True,
    compute_exact_diagnostics=False,
    heldout_diagnostics_every=50,
    checkpoint_every=10,
)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    run_experiment(CONFIG)
