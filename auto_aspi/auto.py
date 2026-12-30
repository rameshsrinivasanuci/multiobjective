import sys
from itertools import count
from pathlib import Path
import numpy as np
import pickle

from scipy.stats import percentileofscore
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR))
import mrs
import agent
import eda_distance


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
EDA_PARAMS = {
    "pop_size": 1000,
    "generations": 150, ## changed from 200 to match agent.py
    "max_no_improve_gen": 3,
    "max_row_diff": 0.1,
    # "seed" is set per run in obtain_front as sub_id + trial_id (same as agent.py)
    "if_rank": True,
    "temp": 0.1,
}

DENSITY_THRESHOLD = 0.8

# Outer-loop stopping rule: stop once even the cheapest objective costs too much to improve,
#     max_i betas_weighted_i < MAX_BETA_TOL
# betas_weighted (betas @ obj_weight) is taken at the outer step's query point. The default
# is about the 10th percentile over the runs in simu_results (stop_rule_threshold.ipynb).
MAX_BETA_TOL = -0.30

# How choose_step turns the validity radii of the chosen objective into a step size:
# "median" (median radius) or "absolute" (largest step that keeps the curvature error
# in every other objective j within ABS_TOL * IQR_j).
RADIUS_AGG = "median"
ABS_TOL = 0.1 # required if "absolute"

SALARY_CAP = {
        2000: 34.000, 2001: 35.500, 2002: 42.500, 2003: 40.271,
        2004: 43.870, 2005: 43.870, 2006: 49.500, 2007: 53.135,
        2008: 55.630, 2009: 58.680, 2010: 57.700, 2011: 58.044,
        2012: 58.044, 2013: 58.679, 2014: 58.679, 2015: 63.065,
        2016: 70.000, 2017: 94.143, 2018: 99.093, 2019: 101.869,
        2020: 109.140, 2021: 109.140, 2022: 112.414, 2023: 123.655,
        2024: 136.021, 2025: 140.588, 2026: 154.647,
    }

def save_records(records, output_path):
    """Pickle `records`, creating the parent folder if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(records, f)


# ---------------------------------------------------------------------------
# Inner-loop pieces
# ---------------------------------------------------------------------------

def analyze_point(info, mrs_params, query_idx):
    """Compute mrs and validity radii (raw units) at the query point."""
    args = (info["data"], mrs_params["k"], info["d"], info["iqr"], query_idx)
    betas_raw, betas = mrs.compute_mrs_at_query(*args)
    _, radii_raw = mrs.compute_validity_radii(*args, mrs_params["epsilon"])
    return betas_raw, betas, radii_raw


def compute_curvature(info, mrs_params, query_idx):
    """Raw quadratic coefficient c[i, j] of o_i^2 when o_j is fit on the other objectives.

    Same local fit as mrs.compute_validity_radii (k nearest neighbours, degree-2
    polynomial). Units are o_j per (o_i)^2; the diagonal is NaN.
    """
    data, k, d, iqr = info["data"], mrs_params["k"], info["d"], info["iqr"]
    poly = PolynomialFeatures(degree=2, include_bias=True)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(data / iqr)
    _, nn_idx = nn.kneighbors((data[query_idx] / iqr).reshape(1, -1))
    nbrs = data[nn_idx[0, 1:]] - data[query_idx]

    curv = np.full((d, d), np.nan)
    for j in range(d):
        input_cols = [c for c in range(d) if c != j]
        X_poly = poly.fit_transform(nbrs[:, input_cols])
        all_names = list(poly.get_feature_names_out())
        coef, _, _, _ = np.linalg.lstsq(X_poly, nbrs[:, j], rcond=None)
        for pos, i in enumerate(input_cols):
            curv[i, j] = coef[all_names.index(f"x{pos}^2")]
    return curv


def choose_step(betas, radii_raw, obj_weight, curv=None, iqr=None):
    """Return weighted mrs, the objective to change (the cheapest), and the change size.

    The change is the median validity radius of the chosen objective or, when `curv`
    (from compute_curvature) is given, the "absolute" step (see RADIUS_AGG).
    It is NaN if there is no curvature to limit the step.
    """
    betas_weighted = betas @ obj_weight
    i = int(np.argmax(betas_weighted))
    if curv is None:
        radii = radii_raw[i]
        agg = np.median
    else:
        c = np.abs(curv[i])
        c[c < 1e-10] = np.nan
        radii = np.sqrt(ABS_TOL * iqr / c)
        agg = np.min
    radii = radii[np.isfinite(radii)]  # drop the diagonal and flat directions
    change = float(agg(radii)) if radii.size else np.nan
    return betas_weighted, i, change


def move_query(info, query_pt, betas_raw, i, change):
    """Raise objective i by `change`, moving the others along betas_raw, and snap to the
    nearest front point that improves i. Return (new_query_idx, new_query_pt, target),
    or None if there is no such point."""
    if not np.isfinite(change):
        return None
    target = query_pt + betas_raw[i] * change ##CHECK
    target[i] = query_pt[i] + change

    candidates = np.flatnonzero(info["data"][:, i] > query_pt[i])
    if candidates.size == 0:
        return None
    dists = np.abs((info["data"][candidates] - target) / info["iqr"]).sum(axis=1)
    new_idx = int(candidates[np.argmin(dists)])
    return new_idx, info["data"][new_idx], target


# ---------------------------------------------------------------------------
# Run inner loop
# ---------------------------------------------------------------------------

def run_inner_loop(info, mrs_params, aspiration, obj_weight, query_idx, query_pt,
                   n_inner, run_dir, outer_i, radius_agg=RADIUS_AGG):
    """Take up to n_inner steps on one front; return one record per step."""
    records = []
    for inner_i in range(n_inner):
        betas_raw, betas, radii_raw = analyze_point(info, mrs_params, query_idx)
        curv = compute_curvature(info, mrs_params, query_idx) if radius_agg == "absolute" else None
        betas_weighted, obj_i, change = choose_step(betas, radii_raw, obj_weight, curv, info["iqr"])
        moved = move_query(info, query_pt, betas_raw, obj_i, change)
        new_idx, new_pt, target = moved or (None, None, None)

        records.append({
            "outer_step": outer_i,
            "inner_step": inner_i,
            "aspiration": aspiration.copy(),
            "obj_weight": obj_weight,
            "query_idx": query_idx,
            "query_pt": query_pt.copy(),
            "betas_weighted": betas_weighted,
            "obj_to_change_idx": obj_i,
            "obj_to_change": info["obj_names"][obj_i],
            "change": change,
            "radius_agg": radius_agg,
            "target": target,
            "new_query_idx": new_idx,
            "new_query_pt": new_pt,
        })
        print(f"[outer step {outer_i} inner step {inner_i}] query={np.round(query_pt, 1)} "
              f"improve {info['obj_names'][obj_i]} by {change:.2f}")
        if moved is None:
            print("inner loop stopped: no candidate")
            break
        query_idx, query_pt = new_idx, new_pt

    save_records(records, run_dir / "inner_records.pkl")
    return records


# ---------------------------------------------------------------------------
# Outer-loop pieces
# ---------------------------------------------------------------------------
def obtain_front(aspiration, items, capacity, setup, cache_path):
    """Return the Pareto front for `aspiration`, from `cache_path` if it can be loaded,
    otherwise from a new EDA run (which is then cached)."""
    cache_path = Path(cache_path)
    try:
        with open(cache_path, "rb") as f:
            front = pickle.load(f)["converged_pf_table"][-1]
        print(f"loaded cached front: {cache_path}")
        return front
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"could not load cached front ({exc})")

    # same seed as the game's hg_eda in agent.py; sub_id is the original subject id
    seed = int(setup["sub_id"]) + int(setup["trial_id"])
    print(f"running EDA with aspiration {np.round(aspiration, 1)} (seed {seed})")
    results = eda_distance.KnapsackEDA(
        items=items,
        capacity=capacity,
        n_selected=setup["n_selected"],
        n_obj=setup["n_obj"],
        aspi=aspiration,
        seed=seed,
        **EDA_PARAMS,
    ).run()
    save_records(results, cache_path)
    return results["converged_pf_table"][-1]


def prepare_front(pf_raw, output_dir, setup):
    """Density-filter the front, save it as pf.csv, and return (pf, info)."""
    pf, _ = mrs.density_filter(pf_raw[:, :setup["n_obj"]], DENSITY_THRESHOLD)
    df, _ = mrs.pf_to_csv(pf, output_dir, setup["obj_names"])
    return pf, mrs.get_pf_info(df)


def compute_obj_weight(pf, reference_point):
    obj_weight = np.array([
        percentileofscore(pf[:, i], reference_point[i])
        for i in range(pf.shape[1])
    ])
    return obj_weight / np.sum(obj_weight)


# ---------------------------------------------------------------------------
# Run outer loop (one inner step per outer step)
# ---------------------------------------------------------------------------
def run_outer_loop(n_outer, run_dir, setup, radius_agg=RADIUS_AGG, max_beta_tol=MAX_BETA_TOL):
    """Run outer steps until convergence, i.e. until even the cheapest objective costs too
    much to improve: max(betas_weighted) < max_beta_tol. Also stop, unconverged, if the next
    aspiration was already used: the EDA seed is fixed, so the loop would only repeat itself.
    There is no step limit: n_outer is only used by the commented-out capped version."""
    run_dir = Path(run_dir)
    items, year, _ = agent.get_items(setup["block_id"], setup["trial_id"])
    mrs_params = mrs.get_mrs_params()
    aspiration = np.asarray(setup["aspiration"], dtype=float)
    all_records, outer_summary = [], []

    # for outer_i in range(n_outer):  # capped version: run up to n_outer steps
    for outer_i in count():  # run until convergence
        print(f"=== outer step {outer_i}: aspiration {np.round(aspiration, 1)} ===")
        outer_dir = run_dir / f"outer_{outer_i:02d}"
        outer_dir.mkdir(parents=True, exist_ok=True)

        pf_raw = obtain_front(aspiration, items, SALARY_CAP[year], setup, outer_dir / "eda_results.pkl")
        pf, info = prepare_front(pf_raw, outer_dir, setup)
        obj_weight = compute_obj_weight(pf, aspiration)
        query_idx, query_pt = mrs.get_query_point(info["data"], aspiration, info["iqr"])
        record = run_inner_loop(info, mrs_params, aspiration, obj_weight, query_idx, query_pt,
                                1, outer_dir, outer_i, radius_agg)[0]
        all_records.append(record)

        # The next aspiration is the unsnapped target (the query point if there is none).
        aspiration = record["query_pt"] if record["target"] is None else record["target"]
        max_beta = float(record["betas_weighted"].max())
        converged = max_beta < max_beta_tol
        stuck = any(np.allclose(aspiration, r["aspiration"]) for r in all_records)
        outer_summary.append({
            "pf_size": len(pf),
            "next_aspiration": aspiration.copy(),
            "max_beta": max_beta,
            "converged": converged,
        })
        print(f"outer step {outer_i}: max(betas_weighted) {max_beta:.3f} (stop below {max_beta_tol})")
        if converged or stuck:
            break

    # Capped version:
    # print(f"outer loop {'converged' if converged else 'reached n_outer'} after {len(all_records)} steps")
    print(f"outer loop {'converged' if converged else 'stopped: aspiration repeats'} after {len(all_records)} steps")
    save_records(all_records, run_dir / "outer_records.pkl")
    return all_records, outer_summary
