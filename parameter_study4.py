# yet another parameter study

import numpy as np
from scipy.spatial import cKDTree, Delaunay, ConvexHull
import scipy.interpolate as spinter
from itertools import combinations, product
import subprocess
import sys
import yaml
import os
import MetricMathStreamline as mm
import MainLoopStreamline as ml
import csv
from pathlib import Path
import pandas as pd
import time
from datetime import datetime, timedelta

bounds = np.array([[0.0, 1.0],                      # Spins
                   [1.001, 20.0],                   # Radial Ratios (p / p(at separatrix w/ a,e,inc held constant))
                   [1e-3, 0.999],                   # Eccentricity
                   np.deg2rad([-90, 90]),           # Inclination
                   np.deg2rad([0, 360]),            # Radial Phase
                   np.deg2rad([0, 360])])           # Polar Phase

mu = 1e-6
n_radial = 10
tol = 1e-14
eval_budget = 5000
timeout = 5   # In minutes

init_spins = [0.5]
init_RRs = [1.1, 19]
init_es = [0.1, 0.9]
init_incs = [np.pi/4]
init_Xrs = [np.pi/4, 5*np.pi/4]
init_Xts = [np.pi/4, 5*np.pi/4]

# Pick one!
root = Path("D:\\EMRIData").resolve()
#root = Path(__file__).resolve().parent / "Testing"

# Make two different YAMLs
# - Master YAML that holds ALL evaluated points for the future
# - Working YAML that holds to-be-worked points, gets overwritten
YAML_MASTER = Path(__file__).resolve().parent / "yamls/param_study.yaml"
YAML_WORKER = Path(__file__).resolve().parent / "yamls/param_study_tmp.yaml"

# Folder where full data will be saved before deletion
DATA_FOLDER = root / "saved_sims"
# Final csv file
CSV_FILE = root / "param_study_output.csv"
# Parameter run log file
LOG_FILE = root / "param_study_log.log"

def write_log(log_file, msg):
    """Append a message to the multiprocess log immediately."""
    def write():
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp} - PARAM] - {msg.rstrip("\n")}\n")
        print(f"[{timestamp}] - {msg.rstrip("\n")}", flush=True)
    write()

def write_to_yamls(points, yamls):
    global COUNTER
    valids = 0
    lines = []
    # Write a YAML entry for each 
    for ix in range(len(points)):
        COUNTER += 1
        a, R_p, e, inc, X_r, X_t = points[ix]
        sep = mm.get_sep_inc(a, inc, max(100, int(1/(0.5 * (e + 1e-8)))))
        sep_length = len(sep["e"])//2
        mask = abs(sep["e"][:sep_length] - e) < np.clip(e, 1e-8, 0.005)
        poly = np.polyfit(sep["e"][:sep_length][mask], sep["p"][:sep_length][mask], 3)
        p_sep = np.polyval(poly, e)
        p = R_p * p_sep
        label  = f'param_study-{COUNTER} X_r-{X_r/np.pi:.3e}pi X_t-{X_t/np.pi:.3e}pi e-{e:.3e}pi R_p {R_p}'
        entry  = f'  - label: "{label}"\n'
        entry += f'    endflag: "rad_orbit > {n_radial}"\n'
        entry += f'    a: {a}\n'
        entry += f'    mu: {mu}\n'
        entry += f'    params: [{p}, {e}, {inc}]\n'
        entry += f'    phase: [{X_r}, {X_t}, 0.0]\n'
        entry += f'    pure: True\n'
        entry += f'    err_target: 1e-14\n'
        lines.append(entry)
        valids += 1

    for yaml_path in yamls:
        if yaml_path.is_file():
            pass
        else:
            lines.insert(0, "inspirals:")

        with open(yaml_path, "a") as f:
            f.write("\n".join(lines))
    return valids

def evaluate_points(multi_log, yaml_file=YAML_WORKER, data_folder=DATA_FOLDER, timeout=5):
    try:
        subprocess.run([sys.executable, 
                        "emri_worker.py", 
                        yaml_file, data_folder, 
                        "--timeout", str(timeout),
                        "--log-name", multi_log], check=True)
    except KeyboardInterrupt:
        print("")
        write_log(LOG_FILE, "Parameter study interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print("")
        write_log(LOG_FILE, f"Parameter study terminated: {exc}")
        sys.exit(1)

def write_to_csv(generation, data_folder=DATA_FOLDER, csv_data=CSV_FILE):
    index = ml.load_index(data_folder)
    filenames = [name for name, dat in index.items() if "param_study" in dat["Label"]]
    skipped = []
    with open(csv_data, "a", newline="") as f:
        writer = csv.writer(f)
        if generation == 0:
            writer.writerow(["generation", "mu", "a", "R_p", "p", "e", "inc", "X_r", "X_t", "dt", "E", "dE", "Lz", "dLz", "C", "dC"])
        for filename in filenames:
            data = ml.load_emri_data(filename, data_folder, reconstruct=False)
            if (data["stop"] or data["plunge"]) or data["unbind"]:
                skipped.append(data["name"])
                # Don't include screwed up points
                ml.delete_emri_data(filename, DATA_FOLDER, auto=True)
                continue

            radial_ratio = data["name"].split()[-1]
            p, e, inc = data["inputs"][8]
            E, Lz, C = data["energy"][0], data["phi_momentum"][0], data["carter"][0]
            a = data["spin"]
            X_r, X_t, _ = data["inputs"][10]
            dE, dLz, dC, dt = mm.peters_integrate(data["raw"], 
                                                  data["spin"], 
                                                  mu, 0, 
                                                  len(data["raw"]), 
                                                  data["raw"][-1], 
                                                  [E, Lz, C], 
                                                  data["name"], 
                                                  test=True)

            row = [generation, mu, a, radial_ratio, p, e, inc, X_r, X_t, dt, E, dE, Lz, dLz, C, dC]

            writer.writerow(row)
            del data
            ml.delete_emri_data(filename, DATA_FOLDER, auto=True)
    return skipped

def periodic_delta(points, reference):
    delta = points - reference
    delta[..., [4, 5]] = ((delta[..., [4,5]] + 0.5) % 1.0) - 0.5
    return delta

def predict_local(points, values, candidates, tree, mask, k=35):

    k = min(k, len(points))
    dim = sum(mask)

    # Find neighbors for all candidates at once
    distances, indices = tree.query(candidates, k=k)

    predictions = np.empty((3, len(candidates), values.shape[1]))

    for i, (candidate, d, idx) in enumerate(zip(candidates, distances, indices)):
        # Handle exact matches
        if d[0] < 1e-12:
            predictions[:, i] = values[idx[0]]
            continue

        # Shared local coordinates and values
        X = periodic_delta(points[idx], candidate)[:, mask]
        Y = values[idx]

        # 1. Inverse distance weighting
        w = 1 / d**2
        predictions[0, i] = (w @ Y) / w.sum()

        # 2. Local linear regression
        A = np.column_stack([np.ones(k), X])
        coefficients = np.linalg.lstsq(A, Y, rcond=None)[0]
        predictions[1, i] = coefficients[0]

        # 3. Radial basis function interpolation
        try:
            rbf = spinter.RBFInterpolator(X, Y, kernel="thin_plate_spline", smoothing=1e-8)
            predictions[2, i] = rbf(np.zeros((1, dim)))[0]
        except np.linalg.LinAlgError:
            predictions[2, i] = np.nan

        # 4. Nearest neighbor interpolation (leave this out for now)
        #predictions[3, i] = Y[0]

    return predictions

def get_candidates(bounds=bounds, csv_data=CSV_FILE, min_spacing=None, num=100, explore=0.25):
    big_data = pd.read_csv(csv_data)

    # Get normalized points
    points = np.column_stack([big_data["a"],
                              big_data["R_p"],
                              big_data["e"],
                              big_data["inc"],
                              big_data["X_r"],
                              big_data["X_t"]])
    reference = np.mean(points, axis=0)
    lower = bounds[:, 0]
    width = bounds[:, 1] - lower

    # Identify dimensions with notable variation (the ones I'm actually varying over)
    mask = np.std(points, axis=0) > 1e-12
    # Normalize the ones that are varying
    points[:, mask] = (points[:, mask] - lower[mask]) / width[mask]
    # Set the static ones to 0 and save the mean values
    points[:, ~mask] = 0.0
    points[:, [4, 5]] %= 1.0
    
    if min_spacing is None:
        N, _ = points.shape
        dim = sum(mask)
        min_spacing = max(1e-4, 0.05 * N**(-1 / dim))

    # Get values - this part will probably be edited as I allow
    #   the parameter space to get larger/decide how best to weight this
    full_L = np.sqrt(big_data["Lz"]**2 + big_data["C"])
    values = np.column_stack([big_data["dE"]/(big_data["dt"] * big_data["E"]), 
                              big_data["dLz"]/(big_data["dt"] * full_L), 
                              (big_data["Lz"]*big_data["dLz"] + 0.5*big_data["dC"])/(big_data["dt"] * full_L**2)])
    atol = np.array([4e-15, 5e-14, 7e-14])
    rtol = np.array([0.05, 0.05, 0.05])

    boxsize = np.zeros(6)
    boxsize[[4, 5]] = 1.0
    tree = cKDTree(points, boxsize=boxsize)
    # Identify neighboring points
    k_edges = min(16, len(points))
    _, neighbors = tree.query(points, k=k_edges)

    # Construct unique, undirected edges
    edges = np.column_stack([np.repeat(np.arange(len(points)), k_edges), neighbors.ravel()])
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)

    # Calculate periodic midpoints
    i, j = edges.T
    candidates = points[i] + 0.5 * periodic_delta(points[j], points[i])
    randos = np.random.random((max(1000, 10 * num), 6))
    randos[:, ~mask] = 0.0
    candidates = np.vstack((candidates, randos))
    candidates[:, [4, 5]] %= 1.0

    # Get rid of duplicate candidates
    candidates = np.unique(candidates, axis=0)

    # Get rid of candidates that are too close to existing points
    distances, _ = tree.query(candidates)
    valid = distances > min_spacing
    candidates = candidates[valid]
    distances = distances[valid]

    # Get rid of other stuff we don't want (custom)
    #   apoapse greater than 500
    test_candidates = (candidates * width + lower)
    test_candidates[:, ~mask] = reference[~mask]
    ps = np.empty((len(test_candidates)))
    es = np.empty((len(test_candidates)))
    for i in range(len(test_candidates)):
        a, R_p, e, inc, _, _ = test_candidates[i]
        sep = mm.get_sep_inc(a, inc, max(100, int(1/(0.5 * e))))
        sep_mask = abs(sep["e"] - e) < min(e, 0.005)
        poly = np.polyfit(sep["e"][sep_mask], sep["p"][sep_mask], 3)
        p_sep = np.polyval(poly, e)
        ps[i] = R_p * p_sep
        es[i] = e
    apo_mask = ps/(1 - es) <= 500
    candidates = candidates[apo_mask]
    distances = distances[apo_mask]

    write_log(LOG_FILE, f"Initial viable candidates: {len(candidates)}")
    # Now do the interpolations for each candidate
    predictions = predict_local(points, values, candidates, tree, mask, k=35)

    # Candidates where predictions disagree the most are the most interesting
    std_disagreement = np.std(predictions, axis=0)
    # deal with differing scales on the different values - these are MADE UP NUMBERS
    max_preds = np.max(np.abs(predictions), axis=0)
    scale = atol + rtol * max_preds
    normed = std_disagreement / scale
    scores = np.max(normed, axis=1)

    # Determine how many points are for refining the grid,
    #   and how many points are for exploring other spots
    num = min(num, len(candidates))
    n_explore = int(round(explore * num))
    n_refine = num - n_explore

    # Refinement: Select candidates with largest estimated errors
    ranked = np.argsort(scores)[::-1]
    selected = []
    separation = distances.copy()
    for idx in ranked:
        if len(selected) >= n_refine:
            break
        if not np.isfinite(scores[idx]):
            continue
        if separation[idx] <= min_spacing:
            continue
        selected.append(idx)
        
        separation = np.minimum(separation,
                                np.linalg.norm(periodic_delta(candidates, candidates[idx]), axis=1))
    write_log(LOG_FILE, f"Candidates selected for Refinement: {len(selected)}")
    # Transfer unused refinement slots to exploration
    n_explore = num - len(selected)

    # Exploration: select points farthest from existing samples 
    available = np.ones(len(candidates), dtype=bool)
    # Don't use the candidates we already picked
    available[selected] = False  
    # Iterate through the most isolated/distant available points and set those to 0 as we go
    count = 0
    for _ in range(n_explore):
        priority = np.where(available, separation, -np.inf)
        idx = np.argmax(priority)
        if priority[idx] <= min_spacing:
            break
        selected.append(idx)
        count += 1
        available[idx] = False
        separation = np.minimum(separation,
                                np.linalg.norm(periodic_delta(candidates, candidates[idx]), axis=1))
    write_log(LOG_FILE, f"Candidates selected for Exploration: {count}")

    candidates = candidates[selected]
    write_log(LOG_FILE, f"Total candidates selected: {len(candidates)}")
    # Convert candidates back to proper units
    candidates = (candidates * width + lower)
    candidates[:, ~mask] = reference[~mask]
    return candidates

# Make sure our files are CLEAN before we start messing with them
for file_path in [YAML_MASTER, YAML_WORKER, CSV_FILE]:
    if os.path.isfile(file_path):
        file_path.unlink()

# Log file Header
start_time = time.monotonic()
with LOG_FILE.open("w", encoding="utf-8") as f:
    f.write("========== Parameter Study ==========\n")
    f.write(f"Started: {datetime.now()}\n")
    f.write(f"Evaluation Budget: {eval_budget}\n")
    f.write(f"Timeout: {timeout} minutes\n")
    f.write("=====================================\n\n")

candidates = list(product(init_spins, init_RRs, init_es, init_incs, init_Xrs, init_Xts))
#n = len(candidates)
generation = 0
COUNTER = 0
skipnum = 0
skip_msg = " -     "
while COUNTER - skipnum < eval_budget:
    write_log(LOG_FILE, f"Beginning Generation {generation}.")
    num_added = write_to_yamls(candidates, [YAML_MASTER, YAML_WORKER])
    write_log(LOG_FILE, f"Added {num_added} points to YAMLs.")
    if num_added == 0.0:
        write_log(LOG_FILE, "No valid points added, ending parameter study.")
        break
    evaluate_points(f"param_study_g{generation + 1}", YAML_WORKER, DATA_FOLDER)#, timeout)
    YAML_WORKER.unlink()
    skipped = write_to_csv(generation, DATA_FOLDER, CSV_FILE)
    if len(skipped) > 0:
        write_log(LOG_FILE, f"Invalid points excluded from CSV: {len(skipped)}")
        skip_msg += "\n -     ".join(skipped)   
        skipnum += len(skipped)
    write_log(LOG_FILE, f"{COUNTER - skipnum} out of {eval_budget} points recorded.")
    if COUNTER - skipnum >= eval_budget:
        write_log(LOG_FILE, "Evaluation Budget reached, ending parameter study.")
        break
    candidates = get_candidates(bounds, CSV_FILE, num=min(int(np.clip((COUNTER - skipnum)*0.2, 20, 300)), eval_budget - COUNTER + skipnum))
    generation += 1

with LOG_FILE.open("a", encoding="utf-8") as f:
    f.write("\n========== Parameter Study Summary ==========\n")
    f.write(f"Ended: {datetime.now()}\n")
    f.write(f"Total runtime: {timedelta(seconds=int(time.monotonic() - start_time))}\n")
    f.write(f"Evaluation Budget:  {eval_budget}\n")
    f.write(f"Launched:   {COUNTER}\n")
    f.write(f"Successful: {COUNTER - skipnum}\n")
    f.write(f"Failed:     {skipnum}\n")
    f.write("===============================================\n")
    if skipnum > 0:
        f.write("\n========== Failed Run Report ==========\n")
        f.write(skip_msg)
        f.write("===========================================\n")