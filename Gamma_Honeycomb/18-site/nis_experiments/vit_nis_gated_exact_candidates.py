"""Exactly evaluate a small set of fixed-checkpoint update candidates."""
from dataclasses import replace
from pathlib import Path

from vit_nis_gated_continue import CONFIG, run_experiment

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results/nis/gamma_18site_gated_value_modulation_d24_h3_refine_3072"
OUTPUT = HERE / "results/nis/gamma_18site_gated_exact_candidates"
SEEDS = (0, 1, 2)
PROPOSALS = 3 * 1024
DAMPING = (0.04, 0.4)
STEP_SIZES = (0.003, 0.01)


if __name__ == "__main__":
    for seed in SEEDS:
        config = replace(
            CONFIG, seed=seed, n_proposals=PROPOSALS, num_iterations=0,
            diagnostics_dir=str(OUTPUT / f"seed_{seed}"),
            resume_target_checkpoint=str(SOURCE / "target.msgpack"),
            resume_proposal_checkpoint=str(SOURCE / "proposal.msgpack"),
            compute_exact_ground_energy=False, compute_exact_diagnostics=False,
            sr_damping_scan_shifts=DAMPING, sr_damping_scan_heldout_pools=2,
            sr_damping_scan_energy_shifts=DAMPING,
            sr_damping_scan_energy_steps=STEP_SIZES,
            sr_damping_scan_exact_candidates=True,
        )
        result = run_experiment(config)
        print(f"seed {seed}: exact baseline = {result['ExactBaselineEnergy']:.15g}")
        for row in result["Results"]:
            for check in row["ExactEnergyChecks"]:
                print(f"  requested damping {row['RequestedDiagShift']:.3g}, "
                      f"actual {row['ActualDiagShift']:.3g}, step {check['StepSize']:.3g}: "
                      f"exact energy change {check['EnergyChange']:+.12g}", flush=True)
