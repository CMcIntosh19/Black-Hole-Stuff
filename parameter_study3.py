import subprocess
import sys
import yaml
import os
import numpy as np
import MetricMathStreamline as mm
import MainLoopStreamline as ml
from itertools import product
import csv
from pathlib import Path

yaml_path = Path(__file__).resolve().parent / "yamls/param_study.yaml"
lines = []
lines.append("inspirals:")


#spins = np.array([0.0, 0.25, 0.5, 0.9, 0.99])
spins = [0.0]
radial_ratios = np.array([1.01, 1.025, 1.05, 1.075]) #,
 #                         1.10, 1.15, 1.20, 1.30,
 #                         1.40, 1.50, 1.75, 2.00,
 #                         2.50, 3.00, 4.00, 5.00,
 #                         7.50, 10.0, 15.0, 20.0])
#eccentricities = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9])
eccentricities = np.concatenate([[0.001, 0.01, 0.025],
                                 np.arange(0.05, 0.951, 0.05),
                                 [0.975, 0.99]])
inclinations = np.deg2rad([90])#, 75, 60, 45, 30, 15, 1, -1, -15, -30, -45, -60, -75, -90])
mu = 1e-6
n_radial = 10
tol = 1e-14

for a, e, inc in product(spins, eccentricities, inclinations):
    sep = mm.get_sep_inc(a, inc, 100)
    mask = abs(sep["e"] - e) < 0.005
    poly = np.polyfit(sep["e"][mask], sep["p"][mask], 3)
    p_sep = np.polyval(poly, e)
    for R_p in radial_ratios:
        p = R_p * p_sep
        if p / (1 - e) > 500:
            continue

        label  = f'param_study e {e} inc {inc} a {a} R_p {R_p}'
        entry  = f'  - label: "{label}"\n'
        entry += f'    endflag: "rad_orbit > {n_radial}"\n'
        entry += f'    a: {a}\n'
        entry += f'    mu: {mu}\n'
        entry += f'    params: [{p}, {e}, {inc}]\n'
        entry += f'    err_target: 1e-14\n'
        lines.append(entry)

with open(yaml_path, "w") as f:
    f.write("\n".join(lines))

data_path = Path("D:\\EMRIData\\saved_sims")
try:
    subprocess.run([sys.executable, "emri_worker.py", yaml_path, data_path], check=True)
except KeyboardInterrupt:
    print("\nParameter study interrupted by user.")
    sys.exit(130)
except Exception as exc:
    print(f"\nParameter study terminated: {exc}")
    sys.exit(1)

index = ml.load_index(data_path)
filenames = [name for name, dat in index.items() if "param_study" in dat["Label"]]

final_path = Path("D:\\EMRIData")  
with open(final_path / "output.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["a", "mu", "R_p", "dt", "p", "dp", "e", "de", "inc", "dinc", "E", "dE", "L", "dL", "C", "dC"])
    for filename in filenames:
        data = ml.load_emri_data(filename, data_path)
        if data["plunge"]:
            print(f"NOT saving {data["name"]} data because plunge?")
            continue

        radial_ratio = data["name"].split()[-1]
        dt = data["tracktime"][-1] - data["tracktime"][0]
        row = [data["spin"],
               mu,
               radial_ratio,
               dt]
        for thing in ["p", "e", "inc", "energy", "phi_momentum", "carter"]:
               row.append(np.real(data[thing][0]))
               row.append(np.real((data[thing][-1] - data[thing][0])/(dt * mu)))

        writer.writerow(row)
        del data
        ml.delete_emri_data(filename, data_path, auto=True)
