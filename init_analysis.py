import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import MetricMathStreamline as mm

from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parent / "Testing"

CSV_FILE = root / "init_validation.csv"
LOG_FILE = root / "validation_log.log"
SUMMARY_FILE = root / "initialization_summary.csv"
PLOT_DIR = root / "Initialization_Plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_FILE)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

param_cols = ["a", "p", "e", "inc", "Xr", "Xt"]
error_cols = ["dE", "dL", "dC", "dp", "de", "dinc", "dMS"]
scaled_cols = ["dE_rel", "dL_scaled", "dC_scaled", "dp_rel"]
init_con_cols = ["E_i", "L_i", "C_i",
                 "E_c", "L_c", "C_c",
                 "p_c", "e_c", "inc_c"]

# Illustrative thresholds - adjust after preliminary analysis
thresholds = pd.Series({"dE": 1e-8, "dL": 1e-8, "dC": 1e-8,
                        "dp": 1e-8, "de": 1e-8, "dinc": 1e-8, "dMS": 1e-8})

init_thresholds = pd.Series({"E_i": 1e-8, "L_i": 1e-8, "C_i": 1e-8, 
                             "E_c": 1e-8, "L_c": 1e-8, "C_c": 1e-8, 
                             "p_c": 1e-8, "e_c": 1e-8, "inc_c": 1e-8})

# --------------------------------------------------
# Absolute errors
# --------------------------------------------------

df["dE"] = abs(df["E_c"] - df["E_i"])
df["dL"] = abs(df["L_c"] - df["L_i"])
df["dC"] = abs(df["C_c"] - df["C_i"])

df["dp"] = abs(df["p_c"] - df["p"])
df["de"] = abs(df["e_c"] - df["e"])
df["dinc"] = abs(df["inc_c"] - df["inc"])

df["dMS"] = abs(df["ms"] + 1.0)

# --------------------------------------------------
# Scale-normalized errors
# --------------------------------------------------

J2 = df["L_i"]**2 + df["C_i"]
J2 = J2.where(J2 > 0)
J = np.sqrt(J2)

df["dE_rel"] = df["dE"] / abs(df["E_i"]).replace(0, np.nan)
df["dL_scaled"] = df["dL"] / J
df["dC_scaled"] = df["dC"] / J2
df["dp_rel"] = df["dp"] / df["p"].where(df["p"] > 0)

# --------------------------------------------------
# Horizon and Separatrix checks
# --------------------------------------------------

# Horizon check
df["r_plus"] = 1 + np.sqrt(1 - df["a"]**2)
df["rp"] = df["p"] / (1 + df["e"])
df["inside_horizon"] = df["rp"] <= df["r_plus"]

# Get separatrix at (a, e, inc)
inputs = zip(df["a"], df["e"], np.deg2rad(df["inc"]))
df["p_sep"] = np.fromiter((mm.get_p_sep(a, e, inc=inc) for a, e, inc in inputs),
                          dtype=float,
                          count=len(df))

# Distance from separatrix
df["dp_sep"] = df["p"] - df["p_sep"]
df["dp_sep_rel"] = df["dp_sep"] / df["p_sep"]
df["inside_separatrix"] = df["dp_sep"] < 0

# Optional classification of numerically ambiguous cases
df["near_sep_boundary"] = np.isclose(df["p"], df["p_sep"],
                                     atol=1e-10, rtol=1e-10)

df["physical_domain"] = np.select([df["inside_horizon"],
                                   df["near_sep_boundary"],
                                   df["inside_separatrix"]],
                                  ["Inside horizon",
                                   "Separatrix boundary",
                                   "Inside separatrix"],
                                  default="Outside separatrix")

# --------------------------------------------------
# Classification
# --------------------------------------------------

df["failed"] = ((df["fail"] != 0) | ~np.isfinite(df[error_cols]).all(axis=1))
df["warning"] = (~df["failed"] & df[error_cols].gt(thresholds).any(axis=1))
df["init_result"] = np.where(df["failed"], "Rejected", "Initialized")

# Give analysis-detected failures their own label
# rather than reporting a confusing "fail_0".

def get_failure_label(code):
    if not np.isfinite(code):
        return "unknown"
    elif code == 0:
        return "nonfinite_error"
    return str(int(code))

df["failure_label"] = df["fail"].apply(get_failure_label)

# --------------------------------------------------
# Separate the two test types
# --------------------------------------------------

specified = df.loc[~df["rand"]]
montes = df.loc[df["rand"]]

groups = list(specified.groupby(["a", "p", "e", "inc", "name"],
                                sort=False))

def record_location(row, prefix, sample):
    """Record the parameters of an individual initialization."""
    for col in param_cols:
        row[f"{prefix}_{col}"] = sample[col]

def summarize_group(group, name, params=None):
    failed = group.loc[group["failed"]]
    valid = group.loc[~group["failed"]]
    monte_carlo = params is None
    row = {"name": name,
           "test_type": "Monte Carlo" if monte_carlo else "Specified",
           "attempted": len(group),
           "successful": len(valid),
           "failed": len(failed),
           "warnings": int(group["warning"].sum()),
           "success_rate": 100 * len(valid) / len(group)}

    if not monte_carlo:
        row.update(dict(zip(param_cols[:4], params)))

    # Failure codes
    for code, count in failed["failure_label"].value_counts().items():
        row[f"fail_{code}"] = count

    # Reconstruction error statistics
    for col in error_cols + scaled_cols:
        values = valid.loc[np.isfinite(valid[col]), col]
        row[f"{col}_median"] = values.median()
        row[f"{col}_p95"] = values.quantile(0.95)
        row[f"{col}_max"] = values.max()
        row[f"{col}_count"] = len(values)

        if col in thresholds:
            row[f"{col}_warnings"] = int((values > thresholds[col]).sum())

        if not values.empty:
            worst = valid.loc[values.idxmax()]
            record_location(row, f"{col}_max", worst)

    # Phase independence, Only meaningful for fixed orbital parameters
    if not monte_carlo:
        for col in init_con_cols:
            values = valid[col]
            row[f"{col}_median"] = values.median()
            row[f"{col}_mean"] = values.mean()
            row[f"{col}_spread"] = values.max() - values.min()

            if not values.empty:
                deviations = abs(values - values.mean())
                worst = valid.loc[deviations.idxmax()]
                record_location(row, f"{col}_max", worst)

    return row


# Summarize all test groups
records = []
for params, group in groups:
    a, p, e, inc, name = params
    records.append(summarize_group(group, name, params=(a, p, e, inc)))

if not montes.empty:
    records.append(summarize_group(montes, "Monte Carlo"))

summary = pd.DataFrame(records)

fail_cols = [col for col in summary.columns if col.startswith("fail_")]

summary[fail_cols] = (summary[fail_cols].fillna(0).astype(int))

summary.to_csv(SUMMARY_FILE, index=False)

def format_location(row, prefix, full=False):
    cols = param_cols if full else ["Xr", "Xt"]
    return ", ".join(f"{col}={row.get(f'{prefix}_{col}', np.nan):.8g}" for col in cols)

with open(LOG_FILE, "a") as log:
    def report(message):
        print(message)
        print(message, file=log)

    report("\n" + "=" * 60)
    report("EMRICODE INITIALIZATION VALIDATION SUMMARY")
    report(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    report("=" * 60)

    report(f"Total initializations: {len(df)}")
    report(f"Successful: {(~df['failed']).sum()}")
    report(f"Failed:     {df['failed'].sum()}")
    report(f"Warnings:   {df['warning'].sum()}")

    report("\nAbsolute error warning thresholds:")
    report(thresholds.to_string())

    for _, row in summary.iterrows():
        monte_carlo = row["test_type"] == "Monte Carlo"
        report("\n" + "-" * 60)
        report(row["name"])

        if not monte_carlo:
            report(
                f"a={row['a']}, p={row['p']}, "
                f"e={row['e']}, inc={row['inc']}")

        report(
            f"Successful: {int(row['successful'])}/"
            f"{int(row['attempted'])} "
            f"({row['success_rate']:.4f}%)")

        report(f"Failed:   {int(row['failed'])}")
        report(f"Warnings: {int(row['warnings'])}")

        # Failure breakdown
        if row["failed"]:
            report("\nFailure breakdown:")

            for col in fail_cols:
                if row[col] > 0:
                    report(f"  {col}: {int(row[col])}")

        # Phase independence
        if not monte_carlo:
            report("\nPhase independence:")
            report(
                f"{'Quantity':<10}"
                f"{'Median':>12}"
                f"{'Mean':>12}"
                f"{'Spread':>12}")

            for col in init_con_cols:
                report(
                    f"{col:<10}"
                    f"{row[f'{col}_median']:>12.3e}"
                    f"{row[f'{col}_mean']:>12.3e}"
                    f"{row[f'{col}_spread']:>12.3e}")

                if row[f"{col}_spread"] > init_thresholds[col]:
                    location = format_location(row, f"{col}_max")
                    report(f"  Largest deviation at {location}")

        # Absolute and scale-normalized errors
        for title, cols in [
            ("Absolute errors", error_cols),
            ("Scale-normalized errors", scaled_cols)]:

            report(f"\n{title}:")
            report(
                f"{'Quantity':<12}"
                f"{'Median':>12}"
                f"{'95th pct.':>12}"
                f"{'Maximum':>12}")

            for col in cols:
                report(
                    f"{col:<12}"
                    f"{row[f'{col}_median']:>12.3e}"
                    f"{row[f'{col}_p95']:>12.3e}"
                    f"{row[f'{col}_max']:>12.3e}")

                if (col in thresholds and row[f"{col}_max"] > thresholds[col]):
                    report(
                        f"  Threshold exceeded by "
                        f"{int(row[f'{col}_warnings'])} samples")

                    location = format_location(row,
                                               f"{col}_max",
                                               full=monte_carlo)

                    report(f"  Maximum error at {location}")

# Plot configuration

axis_labels = {"a": r"$a$",
               "p": r"$p$",
               "e": r"$e$",
               "inc": r"$\theta_-$ (deg)",
               "Xr": r"$X_r$ (rad)",
               "Xt": r"$X_\theta$ (rad)"}

error_labels = {"dE": r"$|\Delta E|$",
                "dL": r"$|\Delta L_z|$",
                "dC": r"$|\Delta C|$",
                "dp": r"$|\Delta p|$",
                "de": r"$|\Delta e|$",
                "dinc": r"$|\Delta\theta_-|$ (deg)",
                "dMS": "Mass-shell error",
                "dE_rel": r"$|\Delta E|/|E_i|$",
                "dL_scaled": r"$|\Delta L_z|/\sqrt{L_{z,i}^2+C_i}$",
                "dC_scaled": r"$|\Delta C|/(L_{z,i}^2+C_i)$",
                "dp_rel": r"$|\Delta p|/p_i$"}

LOG_FLOOR = 1e-18
VMIN = -18
VMAX = -6


def plot_errors(group, name, X, Y, cols, grid=False, 
                show_fails=False, suffix=""):

    valid = group.loc[~group["failed"]]
    failed = group.loc[group["failed"]]

    side_len = int(np.sqrt(len(cols))) + 1
    ncols = max(1, side_len)
    nrows = int(np.ceil(len(cols) / ncols))

    fig, axes = plt.subplots(nrows, ncols, 
                             figsize=(4.5 * ncols, 4 * nrows),
                             constrained_layout=True,
                             squeeze=False)

    for ax, col in zip(axes.flat, cols):
        if grid:
            data = valid.pivot_table(index=Y,
                                     columns=X,
                                     values=col,
                                     aggfunc="max")

            # Preserve the original grid even if
            #   an entire row or column failed.
            data = data.reindex(index=np.sort(group[Y].unique()),
                                columns=np.sort(group[X].unique()))
            z = np.log10(np.maximum(data.to_numpy(), LOG_FLOOR))
            im = ax.pcolormesh(data.columns,
                               data.index,
                               z,
                               shading="auto",
                               cmap="viridis",
                               vmin=VMIN,
                               vmax=VMAX)

        else:
            points = valid.loc[np.isfinite(valid[col])]

            # Plot the largest errors last so they
            #   aren't hidden behind smaller errors.
            points = points.sort_values(col)
            z = np.log10(np.maximum(points[col], LOG_FLOOR))
            im = ax.scatter(points[X], points[Y],
                            c=z, cmap="viridis",
                            vmin=VMIN, vmax=VMAX,
                            s=8, linewidths=0,
                            rasterized=True)

        if show_fails and not failed.empty:
            ax.scatter(failed[X], failed[Y],
                       marker="x", c="red",
                       s=10, alpha=0.6)

        ax.set_xlabel(axis_labels.get(X, X))
        ax.set_ylabel(axis_labels.get(Y, Y))
        ax.set_title(error_labels.get(col, col))

        fig.colorbar(im, ax=ax,
                     label=r"$\log_{10}(\mathrm{error})$",
                     extend="both")

    # Hide unused panels
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)

    fig.suptitle(f"{name}: Initialization errors")

    fig.savefig(PLOT_DIR / f"{name}_{Y}_{X}_{suffix}.png",
                dpi=200)

    plt.close(fig)


# Specified trajectory plots
for params, group in groups:
    a, p, e, inc, name = params
    plot_errors(group, name, "Xr", "Xt",
                error_cols, grid=True, 
                show_fails=True,
                suffix="absolute")

# Monte Carlo plots
labs = [("Xr", "Xt"), ("p", "e"), ("a", "inc")]
if not montes.empty:
    for X, Y in labs:
        plot_errors(montes, "MonteCarlo", X, Y,
                    error_cols, suffix="absolute")

        plot_errors(montes, "MonteCarlo", X, Y,
                    scaled_cols, suffix="normalized")

def plot_failure_rate(group, X, Y, bins=30, min_count=10, special=None):
    failed = group.loc[group["failed"]]
    total_counts, xedges, yedges = np.histogram2d(
        group[X], group[Y],
        bins=bins)

    fail_counts, _, _ = np.histogram2d(
        failed[X], failed[Y],
        bins=[xedges, yedges])

    rate = np.full_like(total_counts, np.nan)

    np.divide(fail_counts, total_counts, out=rate,
              where=total_counts >= min_count)

    fig, ax = plt.subplots(figsize=(8, 6),
                           constrained_layout=True)

    im = ax.pcolormesh(xedges, yedges, 100 * rate.T,
                       cmap="magma", shading="auto",
                       vmin=0, vmax=100)

    fig.colorbar(im, ax=ax, label="Failure rate (%)")

    ax.set_xlabel(axis_labels.get(X, X))
    ax.set_ylabel(axis_labels.get(Y, Y))
    ax.set_title("Monte Carlo initialization failure rate")

    fig_label = f"MonteCarlo_{Y}_{X}_failure_rate"

    if special is not None:
        fig_label += f"_{str(special)}"

    fig.savefig(PLOT_DIR / f"{fig_label}.png", 
                dpi=200)

    plt.close(fig)

if not montes.empty:
    for X, Y in labs:
        plot_failure_rate(montes, X, Y)

# Strong-field specific failure rate for monte carlo
strong_field = montes.loc[montes["p"] < 15]

if not strong_field.empty:
    for X, Y in labs:
        plot_failure_rate(strong_field, X, Y, special="strong_field")


df["axis_distance"] = np.abs(np.sin(df["theta"]))
valid = df.loc[~df["failed"]]

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(valid["axis_distance"], np.maximum(valid["dC_scaled"], 1e-18),
           s=5, alpha=0.3)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel(r"$|\sin\theta|$")
ax.set_ylabel(r"$|\Delta C|/(L_{z,i}^2+C_i)$")

ax.set_title(r"Possible $\Delta C$ Enhancement")

fig.savefig(PLOT_DIR / f"dC_enhancement.png", 
                dpi=200)
plt.close(fig)

valid = montes.loc[~montes["failed"]]
failed = montes.loc[montes["failed"]]

bins = np.linspace(-12, 12, 145)

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    valid["dp_sep"],
    bins=bins,
    alpha=0.7,
    label="Successful",
    color="tab:green"
)

ax.hist(
    failed["dp_sep"],
    bins=bins,
    alpha=0.7,
    label="Rejected",
    color="tab:red"
)

ax.axvline(
    0, color="black", linestyle="--",
    label="Separatrix"
)

ax.set_xlabel(r"$p-p_{\rm sep}$")
ax.set_ylabel("Number of initializations")
ax.set_title("Initialization outcomes near the separatrix")

ax.legend()
fig.tight_layout()
fig.savefig(PLOT_DIR / f"MonteCarlo_failure_vs_dpsep.png", 
                dpi=200)
plt.close(fig)

print(pd.crosstab(
    df["physical_domain"],
    df["init_result"],
    margins=True
))