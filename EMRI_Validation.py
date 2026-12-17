# Initilization tests
import numpy as np
import MetricMathStreamline as mm
import pandas as pd
import csv
from itertools import product
from pathlib import Path
import time
from datetime import datetime, timedelta

root = Path("D:\\EMRIData").resolve()
root = Path(__file__).resolve().parent / "Testing"

# Final csv file
CSV_FILE = root / "geo_validation.csv"
# Validation log file
LOG_FILE = root / "validation_log.log"

# When you do random stuff make sure to record the seed
# put all this stuff in a CSV I think

# Define all the representative and limiting cases (a, p, e, theta_-, random state flag)
rep_traj = np.array([[0.9, 10, 1e-3, -60, False],        # Quasi-spherical
                     [0.98, 2.6, 0.95, 90, False],       # Zoom whirl
                     [0.95, 9.831, 0.4211, 0.2, False],  # Near-Polar
                     [0.8, 12, 0.35, -30, False]])       # Generic

limit_traj = np.array([[0.6, 12, 0.0, 90, False],        # Circular
                       [0.6, 12, 0.0, 30, False],        # Spherical
                       [0.6, 12, 0.2, 0.0, False],       # Polar
                       [0.0, 12, 0.8, 45, False],        # Inclined eccentric Schwarz
                       [0.6, 120, 0.8, 45, False],       # Weak field eccentric
                       [0.6, 12, 0.2, -90, False],       # Retrograde equatorial
                       [0.6, 5, 0.3, 45, False]])        # Near-sep moderate eccentric 
                                                  # Resonant (TBD)

trajectories = np.vstack((rep_traj, limit_traj))

# Make a big grid of all the possible phase angles
X_r = np.linspace(0, 360, 60)
X_t = np.linspace(0, 360, 60)

total = len(trajectories) * len(X_r) * len(X_t)
count = 0
thresh = 1
# Orbital parameter recovery
#   calculate generate initial state
#   calculate E, L, C
#   recover p, e, theta_-
#   for each case, make a histogram for p, e, theta_-
with open(CSV_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["a", "p", "e", "inc", "Xr", "Xt",                           # Input paramaters
                     "E_i", "L_i", "C_i",                                        # Corresponding input constants
                     "r", "theta", "ut", "ur", "utheta", "uphi",                 # r-coord, theta-coord, 4-velocity
                     "E_c", "L_c", "C_c", "ms",                                  # Constants from position + 4-velocity, mass-shell check
                     "rand", "fail"])                                            # "random state" flag, failure flag (for now just 0 if pass)
    for i in range(len(trajectories)):
        count += 1
        if count/total > thresh:
            print(f"Completed ~{100 * count/total:.2f}% of run")
            thresh += 1
        a, p, e, inc, rand = trajectories[i]
        inc_rad = np.deg2rad(inc)

        for x_r, x_t in product(X_r, X_t):
            state, cons = mm.set_u_kerr(a, params=[p, e, inc_rad], phase=[x_r, x_t, 0.0])
            cons2 = mm.getCons(state, a)
            mass_shell = mm.check_interval(mm.kerr_2, state, a)
            row = [a, p, e, inc, x_r, x_t,                         
                   *cons,                                       
                   state[1], state[2], *state[4:],     
                   *cons2, mass_shell,
                   rand, np.any(np.isnan([*state, *cons, *cons2, mass_shell]))]
            writer.writerow(row)


