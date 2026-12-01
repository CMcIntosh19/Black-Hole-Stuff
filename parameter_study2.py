# parameter study

import numpy as np
import MetricMathStreamline as mm
import MainLoopStreamline as ml
from itertools import product
import csv
from pathlib import Path

spins = np.array([0.0, 0.25, 0.5, 0.9, 0.99])
radial_ratios = np.array([1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0])
eccentricities = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9])
inclinations = np.linspace(-np.pi/2, np.pi/2, 10)

mu = 1e-6
n_radial = 10
tol = 1e-14

path = Path("D:\\EMRIData")  

with open(path / "output.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["p", "R_p", "e", "inc", "a", "mu", "dt", "E0", "L0", "C0", "Ef", "Lf", "Cf"])

    for a, e, inc in product(spins, eccentricities, inclinations):
        sep = mm.get_sep_inc(a, inc, 100)
        mask = abs(sep["e"] - e) < 0.005
        poly = np.polyfit(sep["e"][mask], sep["p"][mask], 3)
        p_sep = np.polyval(poly, e)
        for R_p in radial_ratios:
            p = R_p * p_sep
            try:
                run = ml.EMRIGenerator(a, mu, f"rad_orbit > {n_radial}", err_target=tol, params=[p, e, inc])
                row = [p, R_p, e, inc, a, mu,
                    run["tracktime"][-1] - run["tracktime"][0], 
                    run["energy"][0], run["phi_momentum"][0], run["carter"][0], 
                    run["energy"][-1], run["phi_momentum"][-1], run["carter"][-1]]
            except:
                row = [p, R_p, e, inc, a, mu, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]

            writer.writerow(row)

