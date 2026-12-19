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
CSV_FILE = root / "init_validation.csv"

# When you do random stuff make sure to record the seed
np.random.seed(12345678)

# Define all the representative and limiting cases (a, p, e, theta_-)
rep_traj = np.array([[0.9, 10, 1e-3, -60],        # Quasi-spherical
                     [0.98, 2.6, 0.95, 90],       # Zoom whirl
                     [0.95, 9.831, 0.4211, 0.2],  # Near-Polar
                     [0.8, 12, 0.35, -30]])       # Generic

limit_traj = np.array([[0.6, 12, 0.0, 90],        # Circular
                       [0.6, 12, 0.0, 30],        # Spherical
                       [0.6, 12, 0.2, 0.0],       # Polar
                       [0.0, 12, 0.8, 45],        # Inclined eccentric Schwarz
                       [0.6, 120, 0.8, 45],       # Weak field eccentric
                       [0.6, 12, 0.2, -90],       # Retrograde equatorial
                       [0.6, 5, 0.3, 45]])        # Near-sep moderate eccentric 
                                                  # Resonant (TBD)

trajectories = np.vstack((rep_traj, limit_traj))
traj_names = [
    "Quasi-spherical",
    "Zoom-whirl",
    "Near-polar",
    "Generic",
    "Circular",
    "Spherical",
    "Polar",
    "Schwarzschild",
    "Weak-field",
    "Retrograde equatorial",
    "Near-separatrix"
]

# Make a big grid of all the possible phase angles
X_r = np.deg2rad(np.linspace(0, 360, 60, endpoint=False))
X_t = np.deg2rad(np.linspace(0, 360, 60, endpoint=False))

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
                     "p_c", "e_c", "inc_c",                                      # parameters from reconstructed constants
                     "rand", "fail",                                             # "random state" flag, failure flag 
                     "name"])
    for i in range(len(trajectories)):
        name = traj_names[i]
        a, p, e, inc = trajectories[i]
        inc_rad = np.deg2rad(inc)

        for x_r, x_t in product(X_r, X_t):
            try:
                state, cons = mm.set_u_kerr(a, params=[p, e, inc_rad], phase=[x_r, x_t, 0.0])
            except:
                state, cons = np.full(8, np.nan), np.array([501, np.nan, np.nan])

            try:
                cons2 = mm.getCons(state, a)
            except:
                cons2 = np.full(3, np.nan)

            try:
                mass_shell = mm.check_interval(mm.kerr_2, state, a)
            except:
                mass_shell = np.nan

            try:
                ri, ro, _, thet_ = mm.root_getter2(*cons2, a)
                denom = ro + ri
                p_c, e_c = 2 * ro * ri / denom, (ro - ri)/denom
                inc_c = np.rad2deg(thet_)
            except:
                p_c, e_c, inc_c = np.full(3, np.nan)

            if np.any(~np.isfinite(cons)):
                # Initial constants failed for some reason
                fail = cons[0]
                # 101 - (a, p, e, inc) outside defined region
                # 102 - e >= 1 (Don't currently have machinery for para/hyperbolic orbits)
                # 103 - Tried and failed to adjust constants to reasonable values (shouldn't trigger here)
                # 104 - recalculated turning points correspond to plunging orbit (no machinery)
                # 105 - complex z_ (don't actually know what this means, but it sure ain't right)
                # 106 - root_getter2 crapped out in set_u_kerr?
                # 107 - recalc_state2 failure
                # 201 - radial turning point mismatch
                # 202 - polar turning point mismatch
                # 301 - tetrad velocity exceeds c (shouldn't trigger here)
                # 401 - Insufficient info provided to initialize orbit (also shouldn't trigger here)
                # 501 - set_u_kerr failed completely
            elif np.any(~np.isfinite(state)):
                fail = 601     # Failed to construct initial state
            elif np.any(~np.isfinite(cons2)):
                fail = 701    # Failed to reconstruct constants from state
            elif ~np.isfinite(mass_shell):
                fail = 801    # Failed to get spacetime interval from state
            elif np.any(~np.isfinite([p_c, e_c])):
                fail = 901    # Failed to reconstruct radial parameters from reconstructed constants
            elif not np.isfinite(inc_c):
                fail = 902    # Failed to reconstruct inclination from reconstructed constants
            elif np.iscomplexobj([p_c, e_c, inc_c]):
                fail = 903    # Reconstructed orbital parameters are complex
            elif not np.all([p_c > 0.0, e_c >= 0, e_c < 1.0, abs(inc_c) <= 90]):
                fail = 904    # Reconstructed orbital parameters are outside the physical domain
            else:
                fail = 0      # Pass!

            row = [a, p, e, inc, x_r, x_t,                         
                   *cons,                                       
                   state[1], state[2], *state[4:],     
                   *cons2, mass_shell,
                   p_c, e_c, inc_c,
                   False, fail, name]
            writer.writerow(row)
            del state, cons, cons2, mass_shell, p_c, e_c, inc_c

N = 36000
monte_trajectories = np.empty((N, 6))
monte_trajectories[:, 0] = np.random.random(N)                                   # Spin
monte_trajectories[:, 1] = np.random.uniform(0, 100, N)                          # Semilatus Rectum
monte_trajectories[:, 2] = np.random.random(N)                                   # Eccentricity
monte_trajectories[:, 3] = np.random.uniform(-np.pi/2, np.pi/2, N)               # Inclination
monte_trajectories[:, 4] = np.random.uniform(0, 2*np.pi, N)                      # Radial Phase
monte_trajectories[:, 5] = np.random.uniform(0, 2*np.pi, N)                      # Polar phase


with open(CSV_FILE, "a", newline="") as f:
    writer = csv.writer(f)
    for i in range(len(monte_trajectories)):
        name = "Monte Carlo"
        a, p, e, inc, x_r, x_t = monte_trajectories[i]

        try:
            state, cons = mm.set_u_kerr(a, params=[p, e, inc], phase=[x_r, x_t, 0.0])
        except:
            state, cons = np.full(8, np.nan), np.array([501, np.nan, np.nan])

        try:
            cons2 = mm.getCons(state, a)
        except:
            cons2 = np.full(3, np.nan)

        try:
            mass_shell = mm.check_interval(mm.kerr_2, state, a)
        except:
            mass_shell = np.nan

        try:
            ri, ro, _, thet_ = mm.root_getter2(*cons2, a)
            denom = ro + ri
            p_c, e_c = 2 * ro * ri / denom, (ro - ri)/denom
            inc_c = np.rad2deg(thet_)
        except:
            p_c, e_c, inc_c = np.full(3, np.nan)

        if np.any(~np.isfinite(cons)):
            # Initial constants failed for some reason
            fail = cons[0]
            # 101 - (a, p, e, inc) outside defined region
            # 102 - e >= 1 (Don't currently have machinery for para/hyperbolic orbits)
            # 103 - Tried and failed to adjust constants to reasonable values (shouldn't trigger here)
            # 104 - recalculated turning points correspond to plunging orbit (no machinery)
            # 105 - complex z_ (don't actually know what this means, but it sure ain't right)
            # 106 - root_getter2 crapped out in set_u_kerr?
            # 107 - recalc_state2 failure
            # 201 - radial turning point mismatch
            # 202 - polar turning point mismatch
            # 301 - tetrad velocity exceeds c (shouldn't trigger here)
            # 401 - Insufficient info provided to initialize orbit (also shouldn't trigger here)
            # 501 - set_u_kerr failed completely
        elif np.any(~np.isfinite(state)):
            fail = 601     # Failed to construct initial state
        elif np.any(~np.isfinite(cons2)):
            fail = 701    # Failed to reconstruct constants from state
        elif ~np.isfinite(mass_shell):
            fail = 801    # Failed to get spacetime interval from state
        elif np.any(~np.isfinite([p_c, e_c])):
            fail = 901    # Failed to reconstruct radial parameters from reconstructed constants
        elif not np.isfinite(inc_c):
            fail = 902    # Failed to reconstruct inclination from reconstructed constants
        elif np.iscomplexobj([p_c, e_c, inc_c]):
            fail = 903    # Reconstructed orbital parameters are complex
        elif not np.all([p_c > 0.0, e_c >= 0, e_c < 1.0, abs(inc_c) <= 90]):
            fail = 904    # Reconstructed orbital parameters are outside the physical domain
        else:
            fail = 0      # Pass!

        row = [a, p, e, np.rad2deg(inc), x_r, x_t,                         
                *cons,                                       
                state[1], state[2], *state[4:],     
                *cons2, mass_shell,
                p_c, e_c, inc_c,
                True, fail, name]
        writer.writerow(row)
        del state, cons, cons2, mass_shell, p_c, e_c, inc_c