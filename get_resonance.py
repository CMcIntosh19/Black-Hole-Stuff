import numpy as np
import MetricMathStreamline as mm
import MainLoopStreamline as ml
import OrbitPlotter as op
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from fractions import Fraction
from functools import lru_cache

def printy(arg):
    print("\n", arg)

def find_resonance(
    p0, e0, inc0, a0,
    resonance_target,
    vary="p",
    bounds=None,
    num=20,
    resid_limit=1e-10,
    plot=False,
    verbose=True
):

    fig_stuff = []
    params = {
        "p": p0,
        "e": e0,
        "inc": inc0,
        "a": a0
    }

    if vary not in params:
        raise ValueError(f"Unknown parameter: {vary}")

    # Accept either a scalar or an array
    targets = np.atleast_1d(resonance_target)

    if bounds is None:
        if vary == "p":
            sep = mm.get_sep_inc(a0, inc0, 50)
            bounds = (
                np.min(sep["p"]),
                max(
                    np.max(sep["p"][:len(sep["p"])//2]),
                    1.5*p0
                )
            )
        else:
            bounds = {
                "e": (0.0, 0.999),
                "inc": (-np.pi/2, np.pi/2),
                "a": (0.0, 0.999)
            }[vary]

    @lru_cache(maxsize=None)
    def ratio(x):
        pars = params.copy()
        pars[vary] = x

        p, e, inc, a = (
            pars[key] for key in ("p", "e", "inc", "a")
        )

        freqs = mm.freqs_finder4(
            a, params=[p/(1 - e**2), e, inc]
        )

        if not np.all(np.isfinite(freqs)) or 0 in freqs:
            return np.full(3, np.nan)

        fr, ftheta, fphi = freqs

        val = np.abs([fr/ftheta, fr/fphi, fphi/ftheta])
        val = np.where(val <= 1, val, 1/val)
        return val

    def ratio_one(x, k):
        vals = ratio(x)
        return vals if k is None else vals[k]

    # Initial sampling: performed only once
    spacing = np.geomspace if vary == "p" else np.linspace
    xs = spacing(*bounds, num)

    if bounds[0] <= params[vary] <= bounds[1]:
        xs = np.unique(np.append(xs, params[vary]))

    ratios = np.array([ratio(x) for x in xs])

    results = {}

    # Search each resonance using the same initial samples
    for res in targets:
        target = float(res)

        def objective(x, k=None):
            return ratio_one(x, k) - target

        residuals = ratios - target

        roots = [list(xs[np.abs(residuals[:, k]) <= resid_limit]) for k in range(3)]

        # Identify valid brackets using NumPy
        valid = np.isfinite(residuals)
        crossings = np.vstack(np.where(valid[:-1] 
                                       & valid[1:] 
                                       & (np.sign(residuals[:-1]) 
                                          != np.sign(residuals[1:])))).T

        tries, fails = 0, 0
        for j in crossings:
            try:
                root = brentq(
                    objective,
                    xs[j[0]],
                    xs[j[0]+1],
                    args=(j[1],),
                    xtol=1e-13,
                    maxiter=100
                )

                residual = abs(objective(root, j[1]))

                if np.isfinite(residual) and residual <= resid_limit:
                    roots[j[1]].append(root)
                tries += 1

            except (ValueError, RuntimeError) as e:
                print(e)
                fails += 1
                continue

        # Closest root for this particular resonance
        good_x = [min(roots[k], 
                      key=lambda x: abs(x - params[vary]), 
                      default=None) for k in range(3)]

        results[(res.numerator, res.denominator)] = good_x

        res_labels = [r"$r/\theta$", r"$r/\phi$", r"$\phi/\theta$"]
        if verbose:
            for k in range(3):
                if good_x[k] is None:
                    printy(f"No {res_labels[k]} {target:.6f} resonance varying {vary}")
                else:
                    printy(
                        f"good_{vary} ({res_labels[k]}) = {good_x[k]:.12f}, "
                        f"target = {target:.6f}, "
                        f"residual = {abs(objective(good_x[k], k)):.3e}"
                    )

    if plot:
        fig_stuff.append(plt.subplots())
        for k in range(3):
            fig_stuff[-1][1].plot(xs, ratios[:, k], ".-", label=res_labels[k])
        fig_stuff[-1][1].axvline(params[vary], ls=":", c="gray")

        for nd, roots in results.items():
            target = nd[0] / nd[1]
            fig_stuff[-1][1].axhline(target, ls="--", c="gray", alpha=0.4)

            for k in range(3):
                root = roots[k]
                if root is not None:
                    fig_stuff[-1][1].scatter(root, ratio_one(root, k), c="r", zorder=3)

        fig_stuff[-1][1].set_xlabel(vary)
        fig_stuff[-1][1].set_ylabel(r"$f_r/f_\theta$")
        fig_stuff[-1][1].set_title(f"Resonance search varying {vary}")
        fig_stuff[-1][1].legend(title="Frequency Ratios")

    return results

do_plots = True
denom = 5
resonances = sorted({Fraction(i, j) for j in range(2, denom + 1) for i in range(1, j)},
                    key=lambda r: (r.denominator, r.numerator))

p0, e0, inc0, a0 = 12, 0.6, np.pi/3, 0.7
results = {
    var: find_resonance(
        p0, e0, inc0, a0,
        resonances,
        vary=var,
        plot=do_plots,
        verbose=False
    )
    for var in ("p", "e", "inc", "a")
}

if do_plots:
    plt.show()

good_p = results["p"]
good_e = results["e"]
good_inc = results["inc"]
good_a = results["a"]

print("good_p")
oof = [print(f"    {k}: {v}") for k, v, in good_p.items()]
print("good_e")
oof = [print(f"    {k}: {v}") for k, v, in good_e.items()]
print("good_inc")
oof = [print(f"    {k}: {v}") for k, v, in good_inc.items()]
print("good_a")
oof = [print(f"    {k}: {v}") for k, v, in good_a.items()]
