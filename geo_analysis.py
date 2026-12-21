import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from time import perf_counter
from itertools import product

import MetricMathStreamline as mm
from MainLoopStreamline import EMRIGenerator

root = Path(__file__).resolve().parent / "Testing"

# Separate directory for each validation campaign
run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = root / "Geodesic_Validation" / run_name

DATA_DIR = RUN_DIR / "Trajectories"
PLOT_DIR = RUN_DIR / "Plots"

DATA_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = RUN_DIR / "geodesic_summary.csv"
LOG_FILE = RUN_DIR / "geodesic_validation.log"

# --------------------------------------------------
# Validation settings
# --------------------------------------------------

N_ORBITS = 50

TOLERANCES = [
    #1e-14,
    1e-13,
    #1e-12,
]

MS_CORRECTIONS = [
    #"none",
    "temporal",
    #"rescale"
]

PHASE = [
    np.pi / 3,
    np.pi / 4,
    0.0
]

INCLUDE_LIMITING_CASES = True
SAVE_TRAJECTORIES = True
MAKE_PLOTS = True

# --------------------------------------------------
# Representative configurations
# --------------------------------------------------

representative = [
    #("Quasi-spherical", 0.9, 10, 1e-3, -60),
    #("Zoom-whirl", 0.98, 2.6, 0.95, 90),
    ("Near-polar", 0.95, 9.831, 0.4211, 0.2),
    #("Generic", 0.8, 12, 0.35, -30)
]

limiting = [
    #("Circular", 0.6, 12, 0, 90),
    #("Spherical", 0.6, 12, 0, 30),
    ("Polar", 0.6, 12, 0.2, 0),
    #("Schwarzschild", 0.0, 12, 0.8, 45),
    #("Weak-field", 0.6, 120, 0.8, 45),
    #("Retrograde equatorial", 0.6, 12, 0.2, -90),
    #("Near-separatrix", 0.6, 5, 0.3, 45)
]

trajectories = representative.copy()

if INCLUDE_LIMITING_CASES:
    trajectories.extend(limiting)

def analyze_geodesic(states, a):

    states = np.asarray(states)

    # Reconstruct constants throughout the evolution
    constants = np.array([
        mm.getCons(state, a)
        for state in states
    ])

    E, L, C = constants.T

    Q = C + (a*E - L)**2

    E0, L0, C0 = constants[0]
    Q0 = Q[0]

    J2 = L0*L0 + C0
    J = np.sqrt(J2) if J2 > 0 else np.nan

    # Four-velocity normalization
    ms = np.array([
        mm.check_interval(mm.kerr_2, state, a)
        for state in states
    ])

    # Construct array of evolution data
    data = pd.DataFrame({
        "t": states[:, 0] - states[0, 0],

        "r": states[:, 1],
        "theta": states[:, 2],
        "phi": states[:, 3],

        "E": E,
        "L": L,
        "C": C,
        "Q": Q,
        "MS": ms
    })

    # Signed absolute differences
    data["dE"] = E - E0
    data["dL"] = L - L0
    data["dC"] = C - C0
    data["dQ"] = Q - Q0
    data["dMS"] = ms + 1.0

    # Signed scale-normalized differences
    data["dE_rel"] = data["dE"] / abs(E0)
    data["dL_scaled"] = data["dL"] / J
    data["dC_scaled"] = data["dC"] / J2 if J2 > 0 else np.nan
    data["dQ_rel"] = data["dQ"] / abs(Q0) if Q0 != 0 else np.nan

    return data

def summarize_geodesic(data):

    error_cols = [
        "dE", "dL", "dC", "dQ", "dMS",
        "dE_rel", "dL_scaled", "dC_scaled", "dQ_rel"
    ]

    row = {
        "samples": len(data),
        "time_elapsed": data["t"].iloc[-1],
        "finite": np.isfinite(
            data[["r", "theta", "phi", "E", "L", "C", "Q", "MS"]]
        ).all().all()
    }

    for col in error_cols:

        values = data[col]
        errors = abs(values)

        row[f"{col}_final"] = values.iloc[-1]
        row[f"{col}_final_abs"] = errors.iloc[-1]

        row[f"{col}_median"] = errors.median()
        row[f"{col}_p95"] = errors.quantile(0.95)
        row[f"{col}_max"] = errors.max()
        row[f"{col}_rms"] = np.sqrt((values**2).mean())

        if np.isfinite(errors).any():

            idx = errors.idxmax()

            row[f"{col}_max_t"] = data.loc[idx, "t"]
            row[f"{col}_max_r"] = data.loc[idx, "r"]
            row[f"{col}_max_theta"] = data.loc[idx, "theta"]

    return row

def plot_geodesic_errors(data, name, scale="symlog"):

    cols = [
        "dE_rel",
        "dL_scaled",
        "dC_scaled",
        "dQ_rel",
        "dMS"
    ]

    labels = [
        r"$\Delta E/|E_0|$",
        r"$\Delta L_z/\sqrt{L_{z,0}^2+C_0}$",
        r"$\Delta C/(L_{z,0}^2+C_0)$",
        r"$\Delta Q/|Q_0|$",
        "Mass-shell error"
    ]

    fig, axes = plt.subplots(
        len(cols), 1,
        figsize=(11, 10),
        sharex=True,
        constrained_layout=True
    )

    for ax, col, label in zip(axes, cols, labels):

        ax.plot(data["t"], data[col], linewidth=0.7)

        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1e-16)

        else:
            ax.set_yscale("linear")
            ax.ticklabel_format(
                axis="y",
                style="sci",
                scilimits=(0, 0))
            
        ax.set_ylabel(label)
        ax.axhline(
            0,
            color="black",
            linewidth=0.6,
            linestyle="--"
        )

    axes[-1].set_xlabel(r"$t/M$")

    fig.suptitle(f"{name}: Geodesic conservation errors")

    return fig

def get_endflag(e, n_orbits):

    if e == 0.0:
        return f"phi_orbit >= {n_orbits}"

    return f"rad_orbit >= {n_orbits}"

def get_run_status(result, e, n_orbits):

    raw = np.asarray(result["raw"])

    if len(raw) == 0:
        return "empty", 0.0, 0.0

    # Determine the actual number of completed orbits
    phi_orbits = abs(
        raw[-1, 3] - raw[0, 3]
    ) / (2*np.pi)

    anom = np.asarray(result["true_anom"])

    if len(anom) > 0:
        rad_orbits = abs(
            anom[-1] - anom[0]
        ) / (2*np.pi)
    else:
        rad_orbits = np.nan

    # Check for invalid states
    if not np.isfinite(raw).all():
        status = "nonfinite"

    elif result["plunge"] and result["unbind"]:
        status = "invalid_state"

    elif result["plunge"]:
        status = "plunge"

    elif result["unbind"]:
        status = "unbind"

    elif result["stop"]:
        status = "aborted"

    else:

        completed_orbits = (
            phi_orbits if e == 0 else rad_orbits
        )

        if completed_orbits >= n_orbits:
            status = "success"
        else:
            status = "incomplete"

    return status, rad_orbits, phi_orbits

def report(message):
    print(message, flush=True)
    with open(LOG_FILE, "a") as log:
        print(message, file=log)

summary = []

report("=" * 60)
report("EMRICODE GEODESIC VALIDATION")
report(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
report("=" * 60)

report(f"Trajectories: {len(trajectories)}")
report(f"Tolerances: {TOLERANCES}")
report(f"Mass shell corrective policies: {MS_CORRECTIONS}")
report(f"Target orbits: {N_ORBITS}")
report(f"Initial phases: {PHASE}")

for name, a, p, e, inc in trajectories:

    inc_rad = np.deg2rad(inc)

    for tolerance, ms_enforce in product(TOLERANCES, MS_CORRECTIONS):

        label = f"{name}_{ms_enforce}_{tolerance:.0e}"
        endflag = get_endflag(e, N_ORBITS)

        report("\n" + "-" * 60)
        report(label)
        report(f"a={a}, p={p}, e={e}, inc={inc}")
        report(f"Stopping condition: {endflag}")

        row = {
            "name": name,
            "a": a,
            "p": p,
            "e": e,
            "inc": inc,
            "Xr": PHASE[0],
            "Xt": PHASE[1],
            "Xphi": PHASE[2],
            "tolerance": tolerance,
            "target_orbits": N_ORBITS,
            "endflag": endflag,
            "ms_enforce": ms_enforce
        }

        # ------------------------------------------
        # Run the simulation
        # ------------------------------------------

        start = perf_counter()

        try:

            result = EMRIGenerator(
                a,
                endflag=endflag,
                err_target=tolerance,
                label=label,
                params=[p, e, inc_rad],
                phase=PHASE.copy(),
                verbose=0,
                pure=True,
                ms_enforce=ms_enforce
            )

        except Exception as exc:

            row["status"] = "generator_error"
            row["exception"] = repr(exc)
            row["runtime"] = perf_counter() - start

            report(f"Generator failed: {exc}")

            summary.append(row)
            pd.DataFrame(summary).to_csv(
                SUMMARY_FILE, index=False
            )

            continue

        row["runtime"] = perf_counter() - start

        # ------------------------------------------
        # Check the outcome
        # ------------------------------------------

        status, rad_orbits, phi_orbits = get_run_status(
            result, e, N_ORBITS
        )

        raw = np.asarray(result["raw"])

        row["status"] = status
        row["samples"] = len(raw)
        row["rad_orbits"] = rad_orbits
        row["phi_orbits"] = phi_orbits

        row["stop"] = result["stop"]
        row["plunge"] = result["plunge"]
        row["unbind"] = result["unbind"]

        report(f"Status: {status}")
        report(f"Runtime: {row['runtime']:.3f} s")
        report(f"Saved states: {len(raw)}")
        report(f"Radial orbits: {rad_orbits:.6f}")
        report(f"Azimuthal orbits: {phi_orbits:.6f}")

        # ------------------------------------------
        # Save the trajectory
        # ------------------------------------------

        if SAVE_TRAJECTORIES:

            np.savez_compressed(
                DATA_DIR / f"{label}.npz",
                raw=raw,
                proper_time=result["proper_time"],
                true_anom=result["true_anom"],
                interval=result["interval"]
            )

        # ------------------------------------------
        # Analyze the trajectory
        # ------------------------------------------

        if len(raw) > 0 and np.isfinite(raw).all():

            try:

                data = analyze_geodesic(raw, a)

                row.update(
                    summarize_geodesic(data)
                )

                dtau = np.diff(result["proper_time"])
                dt = np.diff(result["time"])

                row.update({
                    "dtau_min": dtau.min(),
                    "dtau_median": np.median(dtau),
                    "dtau_max": dtau.max(),
                    "dt_min": dt.min(),
                    "dt_median": np.median(dt),
                    "dt_max": dt.max()
                })
                ms_error = abs(np.asarray(result["interval"]) - data["MS"].to_numpy())
                report(f"Maximum mass-shell recording discrepancy: {np.max(ms_error)}")

                row["r_spread"] = np.ptp(raw[:, 1])
                row["r_max_deviation"] = np.max(abs(raw[:, 1] - raw[0, 1]))
                row["equatorial_max_deviation"] = np.max(abs(raw[:, 2] - np.pi/2))
                report(f"Radial spread: {row["r_spread"]}")
                report(f"Radial Maximum deviation: {row["r_max_deviation"]}")
                report(f"Equatorial Maximum deviation: {row["equatorial_max_deviation"]}")

                radial_phase = np.abs(result["true_anom"] - result["true_anom"][0]) / (2*np.pi)
                data["radial_phase"] = radial_phase
                data["orbit"] = np.floor(radial_phase).astype(int)
                
                rp_expected = p / (1 + e)
                ra_expected = p / (1 - e)

                rp_observed = raw[:, 1].min()
                ra_observed = raw[:, 1].max()

                theta_min_expected = abs(inc_rad)
                theta_max_expected = np.pi - abs(inc_rad)

                theta_min_observed = raw[:, 2].min()
                theta_max_observed = raw[:, 2].max()

                issues = pd.DataFrame(result["issues"], columns=["Index",
                                                                 "Time",
                                                                 "Type",
                                                                 "Accepted",
                                                                 "Init_norm",
                                                                 "Final_norm"])
                ms_issues = issues[issues["Type"] == "ms"]
                attempted_ms_corrections = len(ms_issues["Index"])
                accepted_ms_corrections = len(ms_issues[ms_issues["Accepted"]==True])

                polar_events = pd.DataFrame(result["polar_events"], columns=["Index",
                                                                             "old_t",
                                                                             "old_r",
                                                                             "old_th",
                                                                             "old_ph",
                                                                             "new_t",
                                                                             "new_r",
                                                                             "new_th",
                                                                             "new_ph",
                                                                             "alpha",
                                                                             "k",
                                                                             "recent_mean",
                                                                             "overall_mean",
                                                                             "t_change",
                                                                             "phi_change",
                                                                             "old_E",
                                                                             "old_L",
                                                                             "old_C",
                                                                             "new_E",
                                                                             "new_L",
                                                                             "new_C"])
                polar_corrections = len(polar_events["Index"])
                row.update({"polar_corrections": polar_corrections})
                if polar_corrections > 0:
                    tags = []
                    for stub in ["t", "r", "th", "ph", "E", "L", "C"]:
                        tags.append(f"d{stub}")
                        polar_events[f"d{stub}"] = polar_events[f"new_{stub}"] - polar_events[f"old_{stub}"]
                    tags = tags + ["alpha", "k", "recent_mean", "overall_mean", "t_change", "phi_change"]
                    for tag in tags:
                        row.update({
                            f"polar_{tag}_mean": np.mean(polar_events[tag]),
                            f"polar_{tag}_median": np.median(polar_events[tag]),
                            f"polar_{tag}_max": np.max(polar_events[tag]),
                            f"polar_{tag}_min": np.min(polar_events[tag]),
                        })

                row.update({
                    "rp_expected": rp_expected,
                    "ra_expected": ra_expected,

                    "rp_observed": rp_observed,
                    "ra_observed": ra_observed,

                    "rp_error": rp_observed - rp_expected,
                    "ra_error": ra_observed - ra_expected,

                    "r_spread_expected": ra_expected - rp_expected,
                    "r_spread_error": ((ra_observed - rp_observed)
                                       - (ra_expected - rp_expected)),

                    "theta_min_error": (
                        theta_min_observed - theta_min_expected),
                    "theta_max_error": (
                        theta_max_observed - theta_max_expected),

                    "attempted_ms_corrections": attempted_ms_corrections,
                    "accepted_ms_corrections": accepted_ms_corrections
                })

                report("Conservation errors:")

                report(
                    f"{'Quantity':<14}"
                    f"{'Final':>12}"
                    f"{'95th pct.':>12}"
                    f"{'Maximum':>12}"
                )

                cols = [
                    "dE_rel",
                    "dL_scaled",
                    "dC_scaled",
                    "dQ_rel",
                    "dMS"
                ]

                for col in cols:
                    report(
                        f"{col:<14}"
                        f"{row[f'{col}_final']:>12.3e}"
                        f"{row[f'{col}_p95']:>12.3e}"
                        f"{row[f'{col}_max']:>12.3e}"
                    )

                # Exclude the final, potentially incomplete orbit bin
                complete = data.loc[data["orbit"] < data["orbit"].max()]

                orbital_stats = (
                    complete.groupby("orbit")[cols].agg(["median", "min", "max"]))

                row["analysis_status"] = "success"

                if MAKE_PLOTS:

                    fig = plot_geodesic_errors(data, label)
                    fig.savefig(PLOT_DIR / f"{label}_symlog.png",
                        dpi=200)
                    plt.close(fig)

                    fig = plot_geodesic_errors(data, label, "linear")
                    fig.savefig(PLOT_DIR / f"{label}_linear.png",
                        dpi=200)
                    plt.close(fig)

                    fig, axes = plt.subplots(len(cols), 1, figsize=(10, 10),
                                             sharex=True, constrained_layout=True)

                    for ax, col in zip(axes, cols):
                        stats = orbital_stats[col]
                        orbit = stats.index.to_numpy() + 0.5

                        ax.fill_between(orbit, stats["min"], stats["max"],
                                        alpha=0.2, label="Error range")

                        ax.plot(orbit, stats["median"], marker=".", 
                                label="Median error")

                        ax.axhline(0, color="black", linestyle="--",
                                linewidth=0.6)

                        ax.set_ylabel(col)

                        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

                    axes[0].legend()
                    axes[-1].set_xlabel("Radial orbit number")

                    fig.savefig(PLOT_DIR / f"{label}_drift_indicator.png",
                                            dpi=200)
                    plt.close(fig)

                    theta_mid = 0.5 * (
                        data["theta"].to_numpy()[1:]
                        + data["theta"].to_numpy()[:-1]
                    )

                    axis_distance = np.abs(np.sin(theta_mid))

                    fig, axes = plt.subplots(
                        2, 2,
                        figsize=(10, 8),
                        constrained_layout=True
                    )

                    for ax, col in zip(axes.flat, cols[:4]):

                        step_error = np.abs(
                            np.diff(data[col].to_numpy())
                        )

                        ax.scatter(
                            axis_distance,
                            np.maximum(step_error, 1e-18),
                            s=3,
                            alpha=0.3
                        )

                        ax.set_xscale("log")
                        ax.set_yscale("log")

                        ax.set_xlabel(r"$|\sin\theta|$")
                        ax.set_ylabel(f"Per-step change in {col}")

                        ax.axvline(
                            0.009,
                            color="red",
                            linestyle="--"
                        )

                    fig.savefig(PLOT_DIR / f"{label}_vs_polar.png",
                                dpi=200)
                    plt.close(fig)

            except Exception as exc:

                row["analysis_status"] = "error"
                row["analysis_exception"] = repr(exc)

                report(f"Analysis failed: {exc}")

        else:
            row["analysis_status"] = "skipped"

        # Save summary after every completed run
        summary.append(row)

        pd.DataFrame(summary).to_csv(
            SUMMARY_FILE, index=False
        )

        del result, raw

        if "data" in locals():
            del data

# --------------------------------------------------
# Campaign summary
# --------------------------------------------------

summary = pd.DataFrame(summary)

report("\n" + "=" * 60)
report("GEODESIC VALIDATION COMPLETE")
report("=" * 60)

report(summary["status"].value_counts().to_string())