# parameter study

import numpy as np
import matplotlib.pyplot as plt
import MetricMathStreamline as mm
import MainLoopStreamline as ml

num = 10
a_s = np.random.rand(num)
incs = np.random.uniform(-np.pi/2, np.pi/2, num)
es = np.random.rand(num)
modRs = np.abs(np.random.normal(0, 1, num)) + 1
ps = np.zeros_like(modRs)

orb_num = 10
mus = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
data = np.zeros((num, len(mus), 3))
for i in range(num):
    a, inc, e = a_s[i], incs[i], es[i]
    sep = mm.get_sep_inc(a, inc, 100)
    mask = abs(sep["e"] - e) < 0.005
    poly = np.polyfit(sep["e"][mask], sep["p"][mask], 3)
    p_sep = np.polyval(poly, e)
    p = modRs[i] * p_sep
    ps[i] = p
    for j in range(len(mus)):
        mu = mus[j]
        try:
            run = ml.EMRIGenerator(a, mu, f"rad_orbit > {orb_num}", err_target=1e-15, params=[p, e, inc])
            data[i, j] = [(run["energy"][-1] - run["energy"][0])/(run["tracktime"][-1] * mu),
                        (run["phi_momentum"][-1] - run["phi_momentum"][0])/(run["tracktime"][-1] * mu),
                        (run["carter"][-1] - run["carter"][0])/(run["tracktime"][-1] * mu)]
        except:
            print(f"p={ps[i]:.3f}, e={es[i]:.3f}, inc={incs[i]/np.pi:.3f}pi, a={a_s[i]:.3f}, mu={mu}")
            data[i, j] = [np.nan, np.nan, np.nan]

for i in range(num):
    print(f"p={ps[i]:.3f}, e={es[i]:.3f}, inc={incs[i]/np.pi:.3f}pi, a={a_s[i]:.3f}")
    print(f"(1/mu)E_dot: mean={np.mean(data[i,:,0]):.3e}, std={np.std(data[i,:,0]):.3e}")
    print(f"(1/mu)L_dot: mean={np.mean(data[i,:,1]):.3e}, std={np.std(data[i,:,1]):.3e}")
    print(f"(1/mu)C_dot: mean={np.mean(data[i,:,2]):.3e}, std={np.std(data[i,:,2]):.3e}")
    print("-"*50)