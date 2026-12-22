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
loop stops earlier once no objective is clearly the cheapest to improve
(see REL_GAP_TOL in auto.py).
"""

import argparse
import json
import pickle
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
)
import mrs
import agent

SUB_DATA_DIR = Path("nba_game/data/sub_data")
RADIUS_AGG_CHOICES = ("median", "absolute")


def make_setup():
    sub_id = 2
    block_id = 2
    trial_id = 15
    _, _, obj_names = agent.get_items(block_id, trial_id)

    return {
        "sub_id": sub_id,
        "block_id": block_id,
        "trial_id": trial_id,
        "n_selected": 10,
        "n_obj": len(obj_names),
        "obj_names": obj_names,
        # "aspiration": np.array([120.8, 38.1, 21.1, 13.5, 211.4]), # trial17
        # "aspiration": np.array([109.88, 42.28, 15.98, 25.06, 186.81]), # trial16
        "aspiration": np.array([136.4, 90.2, 22.8, 31.4, 229.4]), # trial15
    }


def load_first_aspiration(sub_id, block_id, trial_id, sub_data_dir=SUB_DATA_DIR):
    """Return (slider_values, objective_names) of submission 1 for one trial."""
    path = Path(sub_data_dir) / f"sub_{sub_id}" / f"sub_{sub_id}_block_{block_id}_trial_{trial_id}.json"
    with open(path) as f:
        data = json.load(f)
    firsts = [s for s in data["submissions"] if s["submission_number"] == 1]
    if len(firsts) != 1:
        raise ValueError(f"{path}: expected one submission_number 1, found {len(firsts)}")
    return np.asarray(firsts[0]["slider_values"], dtype=float), firsts[0]["objective_names"]


def make_subject_setup(sub_id, block_id, trial_id):
    """Setup for one simulated run, with the subject's first aspiration."""
    _, _, obj_names = agent.get_items(block_id, trial_id)
    aspiration, slider_names = load_first_aspiration(sub_id, block_id, trial_id)
    if list(slider_names) != list(obj_names):
        raise ValueError(
            f"objective order differs: sliders {slider_names} vs game data {obj_names}"
        )
    return {
        "sub_id": sub_id,
        "block_id": block_id,
        "trial_id": trial_id,
        "n_selected": 10,
        "n_obj": len(obj_names),
        "obj_names": obj_names,
        "aspiration": aspiration,
    }


def run_inner_example(run_dir, setup, n_inner=5, radius_agg=RADIUS_AGG):
    """Run multiple inner steps on one fixed Pareto front."""
    run_dir.mkdir(parents=True, exist_ok=True)
    items, year, _ = agent.get_items(setup["block_id"], setup["trial_id"])
    aspiration = np.asarray(setup["aspiration"], dtype=float)

    pf_raw, _ = obtain_front(
        aspiration=aspiration,
        items=items,
        capacity=SALARY_CAP[year],
        setup=setup,
        cache_path=run_dir / "eda_results.pkl",
    )
    pf, _, info = prepare_front(pf_raw, run_dir, setup)
    mrs_params = mrs.get_mrs_params()
    obj_weight = compute_obj_weight(pf, aspiration)
    query_idx, query_pt = mrs.get_query_point(
        info["data"], aspiration, info["iqr"]
    )

    return run_inner_loop(
        info=info,
        mrs_params=mrs_params,
        aspiration=aspiration,
        obj_weight=obj_weight,
        query_idx=query_idx,
        query_pt=query_pt,
        n_inner=n_inner,
        run_dir=run_dir,
        outer_i=0,
        radius_agg=radius_agg,
    )


def run_outer_example(run_dir, setup, n_outer=5, radius_agg=RADIUS_AGG):
    """Run one inner step per outer iteration and update the aspiration."""
    return run_outer_loop(
        n_outer=n_outer,
        run_dir=run_dir,
        setup=setup,
        radius_agg=radius_agg,
    )


def run_batch(output_dir, sub_ids, block_id, trial_ids, n_outer, overwrite=False,
              radius_agg=RADIUS_AGG):
    """Run the outer loop for every (subject, trial). Each run's results go to
    output_dir/sub_{s}/block_{b}_trial_{t}/; finished runs are skipped unless overwrite."""
    output_dir = Path(output_dir)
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
                setup = make_subject_setup(sub_id, block_id, trial_id)
                setup["radius_agg"] = radius_agg
                records, summary = run_outer_example(run_dir, setup, n_outer, radius_agg)
            except Exception as exc:
                traceback.print_exc()
                failures.append((sub_id, trial_id, repr(exc)))
                continue
            with open(result_path, "wb") as f:
                pickle.dump({"setup": setup, "records": records, "outer_summary": summary}, f)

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

    setup = make_setup()
    if args.mode == "inner":
        run_inner_example(args.output / f"inner_{args.radius_agg}", setup, args.steps,
                          args.radius_agg)
    else:
        run_outer_example(args.output / f"outer_{args.radius_agg}", setup, args.steps,
                          args.radius_agg)


if __name__ == "__main__":
    main()
