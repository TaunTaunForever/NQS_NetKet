"""Exact 18-site checkpoint energies and variances; no sampling or training.

Full enumeration and the sparse Hamiltonian scale exponentially: this script
is a small-system validation tool, not a production large-system method.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from vit_nis_gated_continue import CONFIG
from run_gamma_nis import build_hamiltonian, build_target_model, restore_checkpoint


THIS_DIR = Path(__file__).resolve().parent
RESULTS = THIS_DIR / "results" / "nis"

# -------------------- Validation parameters: edit here --------------------
CHECKPOINTS = {
    "starting checkpoint": RESULTS / "gamma_18site_gated_value_modulation_d24_h3_uniform_proposal" / "target.msgpack",
    "continuation checkpoint": RESULTS / "gamma_18site_gated_value_modulation_d24_h3_refine_3072" / "target.msgpack",
}
EVALUATION_BATCH_SIZE = 512
# Previously computed NetKet Lanczos ground energy for this 18-site Hamiltonian.
GROUND_ENERGY = -25.632707769644366
# -------------------------------------------------------------------------


def exact_statistics(log_psi, hamiltonian_matrix):
    """Return energy and variance in the basis ordering used by NetKet."""
    log_psi = np.asarray(log_psi)
    if not np.all(np.isfinite(log_psi)):
        raise ValueError("Non-finite wavefunction amplitudes")
    psi = np.exp(log_psi - np.max(log_psi.real))
    psi /= np.linalg.norm(psi)
    h_psi = hamiltonian_matrix @ psi
    energy = np.vdot(psi, h_psi)
    variance = np.vdot(h_psi - energy * psi, h_psi - energy * psi).real
    return energy, float(variance)


def main():
    if CONFIG.num_sites != 18:
        raise ValueError("This exact validation is restricted to the 18-site configuration")
    if EVALUATION_BATCH_SIZE <= 0:
        raise ValueError("EVALUATION_BATCH_SIZE must be positive")
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    graph, symmetries, hilbert, hamiltonian = build_hamiltonian(CONFIG)
    model = build_target_model(CONFIG, graph, symmetries)
    template = model.init(jax.random.PRNGKey(0), jnp.ones((2, hilbert.size)))
    states = hilbert.all_states()
    print(f"Constructing sparse Hamiltonian for {len(states):,} configurations", flush=True)
    matrix = hamiltonian.to_sparse()
    evaluate = jax.jit(model.apply)
    results = {}
    for label, path in CHECKPOINTS.items():
        variables = restore_checkpoint(template, str(path), label=label)
        outputs = []
        for start in range(0, len(states), EVALUATION_BATCH_SIZE):
            outputs.append(np.asarray(evaluate(variables, states[start:start + EVALUATION_BATCH_SIZE])))
        energy, variance = exact_statistics(np.concatenate(outputs), matrix)
        results[label] = energy.real
        print(f"{label}: energy = {energy.real:.15f}, variance = {variance:.12g}, "
              f"gap = {energy.real - GROUND_ENERGY:.12g}, "
              f"imaginary energy = {energy.imag:.3g}", flush=True)
    if len(results) == 2:
        values = list(results.values())
        print(f"Energy change (second minus first) = {values[1] - values[0]:+.12g}")


if __name__ == "__main__":
    main()
