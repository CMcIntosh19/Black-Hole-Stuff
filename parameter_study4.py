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

eval_budget = 300
# l is the length of points I already have
batch_size = lambda l: int(np.clip(0.1 * l, 20, np.sqrt(eval_budget)))

# Make initial grid
n = 4

spins = [0.0] # np.linspace(0, 0.99, n)
radial_ratios = [3] #np.round(np.geomspace(1.01, 20, n), 2)
eccentricities = [0.3] #np.round(np.linspace(0.01, 0.99, n), 2)
inclinations = np.linspace(-np.pi/2, np.pi/2, n, endpoint=False)
radial_phase = np.linspace(0, 2*np.pi, n)
polar_phase = np.linspace(0, 2*np.pi, n)

bounds = np.array([[np.min(param), np.max(param)] for param in [spins,
                                                                radial_ratios,
                                                                eccentricities,
                                                                inclinations, 
                                                                radial_phase,
                                                                polar_phase]])
mu = 1e-6
n_radial = 10
tol = 1e-14

# Make two different YAMLs
# - Master YAML that holds ALL evaluated points for the future
# - Working YAML that holds to-be-worked points, gets overwritten
YAML_MASTER = Path(__file__).resolve().parent / "yamls/param_study.yaml"
YAML_WORKER = Path(__file__).resolve().parent / "yamls/param_study_tmp.yaml"

# Folder where full data will be saved before deletion
DATA_FOLDER = Path("D:\\EMRIData\\saved_sims")
DATA_FOLDER = Path(__file__).resolve().parent / "Testing/saved_sims"

# Final csv file
CSV_FILE = Path("D:\\EMRIData\\param_study_output.csv")
CSV_FILE = Path(__file__).resolve().parent / "Testing/param_study_output.csv"

COUNTER = 0

def write_to_yamls(points, yamls):
    global COUNTER
    valids = 0
    lines = []
    # Write a YAML entry for each 
    for ix in range(len(points)):
        COUNTER += 1
        a, R_p, e, inc, X_r, X_t = points[ix]
        sep = mm.get_sep_inc(a, inc, 100)
        mask = abs(sep["e"] - e) < 0.005
        poly = np.polyfit(sep["e"][mask], sep["p"][mask], 3)
        p_sep = np.polyval(poly, e)
        p = R_p * p_sep
        if p / (1 - e) > 500:
            continue
        label  = f'param_study counter {COUNTER} X_r-{X_r/np.pi:.3f}pi X_t-{X_t/np.pi:.3f}pi inc-{inc/np.pi:.3f}pi R_p {R_p}'
        entry  = f'  - label: "{label}"\n'
        entry += f'    endflag: "rad_orbit > {n_radial}"\n'
        entry += f'    a: {a}\n'
        entry += f'    mu: {mu}\n'
        entry += f'    params: [{p}, {e}, {inc}]\n'
        entry += f'    phase: [{X_r}, {X_t}, 0.0]\n'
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
    print(f"Adding {valids} points.")
    return valids

def evaluate_points(yaml=YAML_WORKER, data_folder=DATA_FOLDER):
    try:
        subprocess.run([sys.executable, "emri_worker.py", yaml, data_folder], check=True)
    except KeyboardInterrupt:
        print("\nParameter study interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nParameter study terminated: {exc}")
        sys.exit(1)

def write_to_csv(generation, data_folder=DATA_FOLDER, csv_data=CSV_FILE):
    index = ml.load_index(data_folder)
    filenames = [name for name, dat in index.items() if "param_study" in dat["Label"]]

    with open(csv_data, "a", newline="") as f:
        writer = csv.writer(f)
        if generation == 0:
            writer.writerow(["generation", "mu", "a", "R_p", "p", "e", "inc", "X_r", "X_t", "dt", "E", "dE", "Lz", "dLz", "C", "dC"])
        for filename in filenames:
            data = ml.load_emri_data(filename, data_folder)
            if data["stop"]:
                # Don't include screwed up points
                ml.delete_emri_data(filename, DATA_FOLDER, auto=True)
                continue

            radial_ratio = data["name"].split()[-1]
            p, e, inc = data["inputs"][8]
            X_r, X_t, _ = data["inputs"][10]
            dt = data["tracktime"][-1] - data["tracktime"][0]

            row = [generation, mu, data["spin"], radial_ratio, p, e, inc, X_r, X_t, dt]
            for thing in ["energy", "phi_momentum", "carter"]:
                row.append(data[thing][0])
                row.append((data[thing][-1] - data[thing][0]))

            writer.writerow(row)
            del data
            ml.delete_emri_data(filename, DATA_FOLDER, auto=True)

def get_candidates(bounds=bounds, csv_data=CSV_FILE, min_spacing=None, num=100, explore=0.25):
    big_data = pd.read_csv(csv_data)

    # Get normalized points
    points = np.column_stack([big_data["a"],
                              big_data["R_p"],
                              big_data["e"],
                              big_data["inc"],
                              big_data["X_r"],
                              big_data["X_t"]])
    lower = bounds[:, 0]
    width = bounds[:, 1] - lower
    mask = width != 0.0

    # Identify dimensions with nonzero width
    mask = (width > 0.0)
    points = ((points[:, mask] - lower[mask]) / width[mask])

    if min_spacing is None:
        N, dim = points.shape
        min_spacing = max(1e-4, 0.05 * N**(-1 / dim))

    # Get values - this part will probably be edited as I allow
    #   the parameter space to get larger
    full_L = np.sqrt(big_data["Lz"]**2 + big_data["C"])
    values = np.column_stack([big_data["dE"]/(big_data["dt"] * big_data["E"]), 
                              big_data["dLz"]/(big_data["dt"] * full_L), 
                              (big_data["Lz"]*big_data["dLz"] + 0.5*big_data["dC"])/(big_data["dt"] * full_L**2)])

    atol = np.array([4e-15, 5e-14, 7e-14])
    rtol = np.array([0.05, 0.05, 0.05])
    #values = values / (mu * np.array(big_data["dt"])[:, None])

    # Use different types of interpolation to predict values in the parameter space
    tri = Delaunay(points)
    linear = spinter.LinearNDInterpolator(tri, values)
    nearest_neighbor = spinter.NearestNDInterpolator(points, values)
    rbf = spinter.RBFInterpolator(points, values, 
                                  neighbors=35, kernel="thin_plate_spline",
                                  smoothing = 1e-8)

    # Get the edges that connect each existing point
    edges = set()
    for simplex in tri.simplices:
        for i, j in combinations(simplex, 2):
            edges.add(tuple(sorted((i, j))))
    edges =  np.array(sorted(edges))

    # Use the midpoints of those edges to get new candidates and make predictions
    i, j = edges.T
    candidates = (points[i] + points[j]) / 2
    # Add in a bunch of random points within our allowed range just in case our initial set
    #   Doesn't properly cover the space for some reason
    randos = np.random.random((max(1000, 10 * num), points.shape[1]))
    candidates = np.vstack((candidates, randos))

    predictions = np.array([linear(candidates),
                            nearest_neighbor(candidates),
                            rbf(candidates)])
    # Candidates where predictions disagree the most are the most interesting
    std_disagreement = np.std(predictions, axis=0)
    # deal with differing scales on the different values - these are MADE UP NUMBERS
    max_preds = np.max(np.abs(predictions), axis=0)
    scale = atol + rtol * max_preds
    normed = std_disagreement / scale
    scores = np.max(normed, axis=1)

    # But get rid of invalid and duplicate points
    scores[~np.isfinite(scores)] = -np.inf
    candidates, unique = np.unique(candidates,
                                   axis=0,
                                   return_index=True)
    scores = scores[unique]

    # And make sure they're not all too close together
    tree = cKDTree(points)
    distances, _ = tree.query(candidates)
    valid = distances > min_spacing
    candidates = candidates[valid]
    scores = scores[valid]
    distances = distances[valid]

    # Determine how many points are for refining the grid,
    #   and how many points are for exploring other spots
    num = min(num, len(candidates))
    n_explore = int(round(explore * num))
    n_refine = num - n_explore

    # Refinement: Select candidates with largest estimated errors
    ranked = np.argsort(scores)[::-1]
    #ranked = ranked[np.isfinite(scores[ranked])]
    #selected = list(ranked[:n_refine])
    ## Transfer unused refinement slots to exploration
    #n_explore = num - len(selected)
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
                                np.linalg.norm(candidates - candidates[idx],axis=1))
    n_explore = num - len(selected)

    # Exploration: select points farthest from existing samples 
    available = np.ones(len(candidates), dtype=bool)
    # Don't use the candidates we already picked
    available[selected] = False  
    # Find the smallest distance to another point     
    ###separation = distances.copy()
    # Set points we already have to 0
    for idx in selected:
        separation = np.minimum(separation, 
                                np.linalg.norm(candidates - candidates[idx], 
                                               axis=1))
    # Iterate through the most distant points and set those to 0 as we go
    for _ in range(n_explore):
        priority = np.where(available, separation, -np.inf)
        idx = np.argmax(priority)
        if priority[idx] <= min_spacing:
            break
        selected.append(idx)
        available[idx] = False
        separation = np.minimum(separation,
                                np.linalg.norm(candidates - candidates[idx], axis=1))

    candidates = candidates[selected]

    true_candidates = np.tile(lower, (len(candidates), 1))
    # Convert candidates back to proper units
    true_candidates[:, mask] = (candidates * width[mask] + lower[mask])
    return true_candidates


# Make sure our files are CLEAN before we start messing with them
for file_path in [YAML_MASTER, YAML_WORKER, CSV_FILE]:
    if os.path.isfile(file_path):
        file_path.unlink()

candidates = list(product(spins, radial_ratios, eccentricities, inclinations, (radial_phase[:-1] + 0.1)%(2*np.pi), (polar_phase[:-1] + 0.1)%(2*np.pi)))
counter = 0
generation = 0

while counter < eval_budget:
    num_added = write_to_yamls(candidates, [YAML_MASTER, YAML_WORKER])
    if num_added == 0.0:
        break
    counter += num_added
    evaluate_points(YAML_WORKER, DATA_FOLDER)
    print(("*"*50 + "\n")*3, flush = True)
    print(f"{counter} out of {eval_budget} completed.")
    YAML_WORKER.unlink()
    write_to_csv(generation, DATA_FOLDER, CSV_FILE)
    candidates = get_candidates(bounds, CSV_FILE, num=min(batch_size(counter), eval_budget - counter))
    generation += 1


