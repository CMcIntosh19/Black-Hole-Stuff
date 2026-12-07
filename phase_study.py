# Checking the orbital phase space

import numpy as np
import subprocess
import sys
import yaml
import os
import MetricMathStreamline as mm
import MainLoopStreamline as ml
import OrbitPlotter as op
import csv
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

p0, e0, inc0, a = 12, 0.6, np.pi/3, 0.7
mu = 1e-5
r0 = p0/(1 - e0**2)
period = 2 * np.pi / (np.sqrt(1 - 6/r0 + 8*a/(r0**1.5) + 8*(a**2)/(r0*r0)) / (r0**1.5 + a))

f_rad  = lambda q: p0/(1 + e0 * np.cos(q))
f_thet = lambda q: np.pi/2 + (inc0 - np.pi/2) * np.cos(q)

num = 16
offset = 0.5
points = (np.arange(num) + offset) % num
rads = f_rad(np.pi * points/num)

chunks = 1000

lines = []
# Write a YAML entry for each 
for i in range(num):
    label  = f'phase_study p{p0:.3f}_e{e0:.3e}_inc{inc0/np.pi:.3e}pi_a{a:3e} {points[i]}'
    entry  = f'  - label: "{label}"\n'
    entry += f'    endflag: "time > {period * 10}"\n'
    entry += f'    a: {a}\n'
    entry += f'    mu: {0.0}\n'
    entry += f'    params: [{p0}, {e0}, {inc0}]\n'
    entry += f'    pos: [0.0, {rads[i]}, np.pi/2, 0.0]\n'
    entry += f'    err_target: 1e-15\n'
    entry += f'    pure: True\n'
    lines.append(entry)

print(f"Running {len(lines)} simulations.")

YAML_PATH = Path(__file__).resolve().parent / "yamls/phase_study.yaml"
DATA_FOLDER = Path("D:\\EMRIData\\saved_sims")
CSV_FILE = Path("D:\\EMRIData\\phase_study_output.csv")

# Make sure our files are CLEAN before we start messing with them
for file_path in [YAML_PATH, CSV_FILE]:
    if os.path.isfile(file_path):
        file_path.unlink()

if YAML_PATH.is_file():
    pass
else:
    lines.insert(0, "inspirals:")

with open(YAML_PATH, "a") as f:
    f.write("\n".join(lines))

try:
    subprocess.run([sys.executable, "emri_worker.py", YAML_PATH, DATA_FOLDER], check=True)
except KeyboardInterrupt:
    print("\nParameter study interrupted by user.")
    sys.exit(130)
except Exception as exc:
    print(f"\nParameter study terminated: {exc}")
    sys.exit(1)

index = ml.load_index(DATA_FOLDER)
filenames = [name for name, dat in index.items() if "phase_study" in dat["Label"]]

with open(CSV_FILE, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["qr", "rad", "chunk", "dt", "dE", "dL", "dC"])
    for filename in filenames:
        data = ml.load_emri_data(filename, DATA_FOLDER)
        if data["stop"]:
            # Don't include screwed up points
            ml.delete_emri_data(filename, DATA_FOLDER, auto=True)
            continue

        qr = data["name"].split()[-1]
        inputs = data["inputs"]
        rad = inputs[-2][1]
        base_row = [qr, rad]
        end_time = data["time"][-1]
        constants = [data["energy"][0], data["phi_momentum"][0], data["carter"][0]]
        for i in range(chunks+1):
            dt = op.get_index(data["time"], end_time * (i/chunks))
            dE, dL, dC = mm.peters_integrate(data["raw"][:dt],
                                             a,
                                             mu,
                                             0,
                                             dt,
                                             data["raw"][dt-1],
                                             constants,
                                             "default",
                                             test=True)
            row = base_row + [i+1, dt, dE, dL, dC]
            writer.writerow(row)
        del data
        ml.delete_emri_data(filename, DATA_FOLDER, auto=True)











data = pd.read_csv(CSV_FILE)
alph = (1/num)**(1/3)
fig, ax = plt.subplots(3)
labs = ["dE", "dL", "dC"]
for i in range(3):
    color = iter(plt.cm.rainbow(np.linspace(0, 1, num)))
    for j in range(num):
        c = next(color)
        qr = points[j]
        sub_data = data[data["qr"] == qr]
        y = np.where(sub_data["dt"] != 0, sub_data[labs[i]]/sub_data["dt"], sub_data[labs[i]])
        ax[i].plot(sub_data["dt"], y, label=f"phase={qr/chunks:.3f}pi", c=c, alpha=alph)
    ax[i].set_ylabel(labs[i])
    ax[i].grid()
ax[-1].set_xlabel("Time")
ax[0].set_title(f"Period = {period}")
plt.subplots_adjust(hspace=0, wspace=0)

fig2, ax2 = plt.subplots(3)
for i in range(3):
    color = iter(plt.cm.rainbow(np.linspace(0, 1, len(points))))
    for j in range(num):
        c = next(color)
        qr = points[j]
        sub_data = data[data["qr"] == qr]
        y = np.where(sub_data["chunk"] != 0, sub_data[labs[i]]/sub_data["chunk"], sub_data[labs[i]])
        ax2[i].plot(sub_data["chunk"], y, label=f"phase={qr/chunks:.3f}pi", c=c, alpha=alph)
    
    ax2[i].set_ylabel(labs[i])
    ax2[i].grid()
ax2[-1].set_xlabel("Chunk")
plt.subplots_adjust(hspace=0, wspace=0)

plt.show()