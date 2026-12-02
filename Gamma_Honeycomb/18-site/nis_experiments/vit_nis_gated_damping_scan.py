"""Compare damping values at a fixed 18-site checkpoint; no training run.

Each proposal-pool size uses one training pool and independent held-out pools.
Within a size, every damping value is tested on the same draws. Momentum and
the trust-region cap are disabled to isolate the effect of damping.
"""
from dataclasses import replace
from itertools import product
from pathlib import Path

from vit_nis_gated_continue import CONFIG as CONTINUE_CONFIG, run_experiment


THIS_DIR = Path(__file__).resolve().parent

# -------------------- Scan parameters: edit here --------------------
# Both checkpoints must match the model settings in vit_nis_gated_continue.py.
SOURCE_RUN = THIS_DIR / "results" / "nis" / "gamma_18site_gated_value_modulation_d24_h3_refine_3072"
OUTPUT_ROOT = THIS_DIR / "results" / "nis" / "gamma_18site_gated_refine_damping_scan_repeated"
PROPOSAL_POOL_SIZES = (3 * 512, 3 * 1024)
DAMPING_VALUES = (0.02, 0.04, 0.08, 0.1, 0.2, 0.4)
SEEDS = (0, 1, 2)
HELDOUT_POOLS = 2
ENERGY_CHECK_DAMPING_VALUES = (0.04, 0.1, 0.4)
ENERGY_CHECK_STEP_SIZES = (0.003, 0.01)
# --------------------------------------------------------------------


def run_scan():
    target_checkpoint = SOURCE_RUN / "target.msgpack"
    proposal_checkpoint = SOURCE_RUN / "proposal.msgpack"
    for checkpoint in (target_checkpoint, proposal_checkpoint):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    for n_proposals, seed in product(PROPOSAL_POOL_SIZES, SEEDS):
        output_dir = OUTPUT_ROOT / f"proposals_{n_proposals}" / f"seed_{seed}"
        if output_dir.resolve() == SOURCE_RUN.resolve():
            raise ValueError("Scan output must not overwrite the source run")
        config = replace(
            CONTINUE_CONFIG,
            resume_target_checkpoint=str(target_checkpoint),
            resume_proposal_checkpoint=str(proposal_checkpoint),
            diagnostics_dir=str(output_dir),
            n_proposals=n_proposals,
            seed=seed,
            num_iterations=0,
            compute_exact_ground_energy=False,
            compute_exact_diagnostics=False,
            sr_damping_scan_shifts=DAMPING_VALUES,
            sr_damping_scan_heldout_pools=HELDOUT_POOLS,
            sr_damping_scan_energy_shifts=ENERGY_CHECK_DAMPING_VALUES,
            sr_damping_scan_energy_steps=ENERGY_CHECK_STEP_SIZES,
        )
        print(f"\nScanning {n_proposals} proposals, seed {seed}, from {SOURCE_RUN}", flush=True)
        results = run_experiment(config)
        print("Requested damping | Actual damping | Reliable | Held-out risk ratio")
        for result in results["Results"]:
            print(
                f"{result['RequestedDiagShift']:17.6g} | "
                f"{result['ActualDiagShift']:14.6g} | "
                f"{str(result['SolverReliable']):8s} | "
                f"{result['HeldoutTangentRiskRatioMean']:.6g}"
            )
            for index, pool in enumerate(result["HeldoutPools"], 1):
                for check in pool.get("EnergyChecks", []):
                    print(f"  pool {index}, step {check['StepSize']:.3g}: "
                          f"energy change {check['EnergyChange']:+.6g} "
                          f"± {check['PairedError']:.3g}, "
                          f"ESS fraction {check['ESSFraction']:.3f}")
        print("Results:", output_dir / "sr_damping_scan.json", flush=True)


if __name__ == "__main__":
    run_scan()
