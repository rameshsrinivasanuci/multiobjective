"""Example standalone runs for the inner and outer loops, plus a batch simulation.

Run from the repository root:
    python auto_aspi/example_run.py inner
    python auto_aspi/example_run.py outer
    python auto_aspi/example_run.py batch            # sub_2..sub_12, block 2, trials 1..17
    python auto_aspi/example_run.py batch --radius-agg absolute

--radius-agg picks the step-size rule in auto.choose_step: "median" (median validity
radius) or "absolute" (curvature error capped at ABS_TOL * IQR). Default: "median".

In batch mode each (subject, trial) runs the outer loop (one inner step per outer
step) starting from the subject's first submitted aspiration ("slider_values" of
"submission_number": 1). --steps is the maximum number of outer steps; the outer
loop stops earlier once even the cheapest objective costs too much to improve
(see MAX_BETA_TOL in auto.py).
"""

import argparse
import json
import traceback
from pathlib import Path
import numpy as np

from auto import (
    RADIUS_AGG,
    SALARY_CAP,
    compute_obj_weight,
    obtain_front,
    prepare_front,
    run_inner_loop,
    run_outer_loop,
    save_records,
)
import mrs
import agent

SUB_DATA_DIR = Path("nba_game/data/sub_data")
RADIUS_AGG_CHOICES = ("median", "absolute")


def make_setup(sub_id, block_id, trial_id):
    """Setup for one run, starting from the subject's first submitted aspiration."""
    _, _, obj_names = agent.get_items(block_id, trial_id)
    path = SUB_DATA_DIR / f"sub_{sub_id}" / f"sub_{sub_id}_block_{block_id}_trial_{trial_id}.json"
    with open(path) as f:
        submissions = json.load(f)["submissions"]
    first, = [s for s in submissions if s["submission_number"] == 1]  # exactly one
    if list(first["objective_names"]) != list(obj_names):
        raise ValueError(f"objective order differs: sliders {first['objective_names']} "
                         f"vs game data {obj_names}")
    return {
        "sub_id": sub_id,
        "block_id": block_id,
        "trial_id": trial_id,
        "n_selected": 10,
        "n_obj": len(obj_names),
        "obj_names": obj_names,
        "aspiration": np.asarray(first["slider_values"], dtype=float),
    }


def run_inner_example(run_dir, setup, n_inner=5, radius_agg=RADIUS_AGG):
    """Run multiple inner steps on one fixed Pareto front."""
    run_dir.mkdir(parents=True, exist_ok=True)
    items, year, _ = agent.get_items(setup["block_id"], setup["trial_id"])
    aspiration = setup["aspiration"]

    pf_raw = obtain_front(aspiration, items, SALARY_CAP[year], setup, run_dir / "eda_results.pkl")
    pf, info = prepare_front(pf_raw, run_dir, setup)
    obj_weight = compute_obj_weight(pf, aspiration)
    query_idx, query_pt = mrs.get_query_point(info["data"], aspiration, info["iqr"])
    return run_inner_loop(info, mrs.get_mrs_params(), aspiration, obj_weight, query_idx, query_pt,
                          n_inner, run_dir, 0, radius_agg)


def run_batch(output_dir, sub_ids, block_id, trial_ids, n_outer, overwrite=False,
              radius_agg=RADIUS_AGG):
    """Run the outer loop for every (subject, trial). Each run's results go to
    output_dir/sub_{s}/block_{b}_trial_{t}/; finished runs are skipped unless overwrite."""
    failures = []
    for sub_id in sub_ids:
        for trial_id in trial_ids:
            run_dir = output_dir / f"sub_{sub_id}" / f"block_{block_id}_trial_{trial_id}"
            result_path = run_dir / "run_result.pkl"
            if result_path.exists() and not overwrite:
                print(f"skip sub {sub_id} trial {trial_id}: {result_path} exists")
                continue
            print(f"\n##### sub {sub_id} block {block_id} trial {trial_id} #####")
            try:
                setup = make_setup(sub_id, block_id, trial_id)
                setup["radius_agg"] = radius_agg
                records, summary = run_outer_loop(n_outer, run_dir, setup, radius_agg)
            except Exception as exc:
                traceback.print_exc()
                failures.append((sub_id, trial_id, repr(exc)))
                continue
            save_records({"setup": setup, "records": records, "outer_summary": summary}, result_path)

    if failures:
        print(f"\n{len(failures)} run(s) failed:")
        for sub_id, trial_id, err in failures:
            print(f"  sub {sub_id} trial {trial_id}: {err}")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inner", "outer", "batch"))
    parser.add_argument("--steps", type=int, default=5,
                        help="inner: number of inner steps; outer/batch: max outer steps")
    parser.add_argument("--output", type=Path, default=Path("auto_aspi/example_results"))
    parser.add_argument("--subs", type=int, nargs=2, default=(2, 12), metavar=("FIRST", "LAST"),
                        help="batch: subject range, inclusive")
    parser.add_argument("--trials", type=int, nargs=2, default=(1, 17), metavar=("FIRST", "LAST"),
                        help="batch: trial range, inclusive")
    parser.add_argument("--block", type=int, default=2, help="batch: block id")
    parser.add_argument("--radius-agg", choices=RADIUS_AGG_CHOICES, default=RADIUS_AGG,
                        help="step-size rule: median validity radius or absolute curvature error")
    parser.add_argument("--overwrite", action="store_true",
                        help="batch: rerun (sub, trial) pairs that already have results")
    args = parser.parse_args()

    if args.mode == "batch":
        run_batch(
            args.output / f"batch_{args.radius_agg}",
            sub_ids=range(args.subs[0], args.subs[1] + 1),
            block_id=args.block,
            trial_ids=range(args.trials[0], args.trials[1] + 1),
            n_outer=args.steps,
            overwrite=args.overwrite,
            radius_agg=args.radius_agg,
        )
        return

    setup = make_setup(sub_id=2, block_id=2, trial_id=15)
    run_dir = args.output / f"{args.mode}_{args.radius_agg}"
    if args.mode == "inner":
        run_inner_example(run_dir, setup, args.steps, args.radius_agg)
    else:
        run_outer_loop(args.steps, run_dir, setup, args.radius_agg)


if __name__ == "__main__":
    main()
