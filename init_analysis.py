import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parent / "Testing"

CSV_FILE = root / "init_validation.csv"
LOG_FILE = root / "validation_log.log"
SUMMARY_FILE = root / "initialization_summary.csv"

df = pd.read_csv(CSV_FILE)

# Absolute errors
df["dE"] = abs(df["E_c"] - df["E_i"])
df["dL"] = abs(df["L_c"] - df["L_i"])
df["dC"] = abs(df["C_c"] - df["C_i"])
df["dp"] = abs(df["p_c"] - df["p"])
df["de"] = abs(df["e_c"] - df["e"])
df["dinc"] = abs(df["inc_c"] - df["inc"])
df["dMS"] = abs(df["ms"] + 1)

error_cols = ["dE", "dL", "dC", "dp", "de", "dinc", "dMS"]
init_con_cols = ["E_i", "L_i", "C_i", "E_c", "L_c", "C_c", "p_c", "e_c", "inc_c"]

# Illustrative thresholds - adjust after preliminary analysis
thresholds = pd.Series({
    "dE": 1e-8,
    "dL": 1e-8,
    "dC": 1e-8,
    "dp": 1e-8,
    "de": 1e-8,
    "dinc": 1e-8,
    "dMS": 1e-8
})

init_thresholds = pd.Series({
    "E_i": 1e-8,
    "L_i": 1e-8,
    "C_i": 1e-8,
    "E_c": 1e-8,
    "L_c": 1e-8,
    "C_c": 1e-8,
    "p_c": 1e-8,
    "e_c": 1e-8,
    "inc_c": 1e-8,
})

# Classify results
df["failed"] = ((df["fail"] != 0) | ~np.isfinite(df[error_cols]).all(axis=1))
df["warning"] = (~df["failed"] & df[error_cols].gt(thresholds).any(axis=1))


# Group the NON-RANDOMs by orbital configuration
groups = df[df["rand"] == False].groupby(["a", "p", "e", "inc", "name"], sort=False)
# Also split off the monte-carlos
montes = df[df["rand"] == True]

summary = []

for params, group in groups:
    a, p, e, inc, name = params

    failed = group.loc[group["failed"]]
    valid = group.loc[~group["failed"]]
    

    row = {
        "name": name,
        "a": a,
        "p": p,
        "e": e,
        "inc": inc,
        "attempted": len(group),
        "successful": len(valid),
        "failed": len(failed),
        "warnings": group["warning"].sum(),
        "success_rate": 100 * len(valid) / len(group)
    }

    # Count individual failure codes
    for code, count in failed["fail"].value_counts(dropna=False).items():
        row[f"fail_{code}"] = count

    # Calculate error statistics
    for col in error_cols:
        row[f"{col}_median"] = valid[col].median()
        row[f"{col}_p95"] = valid[col].quantile(0.95)
        row[f"{col}_max"] = valid[col].max()

        if not valid.empty:
            worst = valid.loc[valid[col].idxmax()]
            row[f"{col}_max_Xr"] = worst["Xr"]
            row[f"{col}_max_Xt"] = worst["Xt"]

    # Test phase independence of constants
    for col in init_con_cols:
        row[f"{col}_median"] = valid[col].median()
        row[f"{col}_mean"] = valid[col].mean()
        row[f"{col}_spread"] = valid[col].max() - valid[col].min()

        if not valid.empty:
            worst = valid.loc[np.abs(valid[col] - valid[col].mean()).idxmax()]
            row[f"{col}_max_Xr"] = worst["Xr"]
            row[f"{col}_max_Xt"] = worst["Xt"]

    summary.append(row)

# Monte carlo stuff
failed = montes.loc[montes["failed"]]
valid = montes.loc[~montes["failed"]]

row = {
    "name": "Monte Carlo",
    "a": np.nan,
    "p": np.nan,
    "e": np.nan,
    "inc": np.nan,
    "attempted": len(montes),
    "successful": len(valid),
    "failed": len(failed),
    "warnings": montes["warning"].sum(),
    "success_rate": 100 * len(valid) / len(montes)
}

# Count individual failure codes
for code, count in failed["fail"].value_counts(dropna=False).items():
    row[f"fail_{code}"] = count

# Calculate error statistics
for col in error_cols:
    row[f"{col}_median"] = valid[col].median()
    row[f"{col}_p95"] = valid[col].quantile(0.95)
    row[f"{col}_max"] = valid[col].max()

    if not valid.empty:
        worst = valid.loc[valid[col].idxmax()]
        row[f"{col}_max_Xr"] = worst["Xr"]
        row[f"{col}_max_Xt"] = worst["Xt"]

# Test phase independence of constants
for col in init_con_cols:
    row[f"{col}_median"] = valid[col].median() * np.nan
    row[f"{col}_mean"] = valid[col].mean() * np.nan
    row[f"{col}_spread"] = valid[col].max() - valid[col].min() * np.nan

    if not valid.empty:
        worst = valid.loc[np.abs(valid[col] - valid[col].mean()).idxmax()]
        row[f"{col}_max_Xr"] = worst["Xr"] * np.nan
        row[f"{col}_max_Xt"] = worst["Xt"] * np.nan

summary.append(row)

summary = pd.DataFrame(summary)

# Replace missing failure counts with zero
fail_cols = [
    c for c in summary.columns if c.startswith("fail_")
]
summary[fail_cols] = summary[fail_cols].fillna(0)

summary.to_csv(SUMMARY_FILE, index=False)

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

    for _, row in summary.iterrows():
        report("\n" + "-" * 60)

        report(f"name={row['name']}")

        report(
            f"a={row['a']}, p={row['p']}, "
            f"e={row['e']}, inc={row['inc']}"
        )

        report(
            f"Successful: {int(row['successful'])}/"
            f"{int(row['attempted'])} "
            f"({row['success_rate']:.4f}%)"
        )

        report(f"Failed:   {int(row['failed'])}")
        report(f"Warnings: {int(row['warnings'])}")

        if row["failed"]:
            report("\nFailure breakdown:")

            for col in fail_cols:
                if row[col] > 0:
                    report(f"  {col}: {int(row[col])}")

        report(
            f"\n{'Quantity':<10}"
            f"{'Median':>12}"
            f"{'Mean':>12}"
            f"{'Spread':>12}"
        )

        for col in init_con_cols:
            report(
                f"{col:<10}"
                f"{row[f'{col}_median']:>12.3e}"
                f"{row[f'{col}_mean']:>12.3e}"
                f"{row[f'{col}_spread']:>12.3e}"
            )
        
            if row[f"{col}_spread"] > init_thresholds[col]:
                report(
                    f"  Largest deviation from mean at "
                    f"Xr={row[f'{col}_max_Xr']:.3f}, "
                    f"Xt={row[f'{col}_max_Xt']:.3f}"
                )

        report(
            f"\n{'Quantity':<10}"
            f"{'Median':>12}"
            f"{'95th pct.':>12}"
            f"{'Maximum':>12}"
        )

        for col in error_cols:
            report(
                f"{col:<10}"
                f"{row[f'{col}_median']:>12.3e}"
                f"{row[f'{col}_p95']:>12.3e}"
                f"{row[f'{col}_max']:>12.3e}"
            )

            if row[f"{col}_max"] > thresholds[col]:
                report(
                    f"  Maximum error at "
                    f"Xr={row[f'{col}_max_Xr']:.3f}, "
                    f"Xt={row[f'{col}_max_Xt']:.3f}"
                )

import matplotlib.pyplot as plt

PLOT_DIR = root / "Initialization_Plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

for i, (params, group) in enumerate(groups):
    a, p, e, inc, name = params

    # Only produce plots for potentially problematic trajectories
    #if not (group["failed"].any() or group["warning"].any()):
    #    continue

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)

    valid = group.loc[~group["failed"]]

    for ax, col in zip(axes.flat, error_cols):

        grid = valid.pivot(index="Xt", columns="Xr", values=col)

        # Floor used only for logarithmic visualization
        z = np.log10(np.maximum(grid.to_numpy(), 1e-18))
        try:
            im = ax.pcolormesh(
                grid.columns,
                grid.index,
                z,
                shading="auto",
                cmap="viridis",
                vmin=-18,
                vmax=-6
            )

            ax.set_xlabel(r"$X_r$ (deg)")
            ax.set_ylabel(r"$X_\theta$ (deg)")
            ax.set_title(col)

            fig.colorbar(im, ax=ax, label="log10 absolute error")

            # Mark failed initializations directly on the heatmap
            failed = group.loc[group["failed"]]

            ax.scatter(failed["Xr"], failed["Xt"], marker="x", c="red", s=15)
        except:
            pass

    fig.suptitle(f"Initialization: a={a}, p={p}, e={e}, inc={inc}")

    fig.savefig(PLOT_DIR / f"{name}_errors.png", dpi=200)

    plt.close(fig)


labs = [("Xt", "Xr"), ("p", "e"), ("a", "inc")]
valid = montes.loc[~montes["failed"]]
failed = montes.loc[montes["failed"]]
if len(failed["p"]) > 0:
    ran = 2
else:
    ran = 1
for j in range(ran):
    for X, Y in labs:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
        for ax, col in zip(axes.flat, error_cols):

            # Floor used only for logarithmic visualization
            try:
                im = ax.scatter(valid[X], valid[Y], c=np.log10(np.maximum(valid[col], 1e-18)),
                                cmap="viridis", vmin=-18, vmax=-6, s=10)
                ax.set_xlabel(X)
                ax.set_ylabel(Y)
                ax.set_title(col)
                fig.colorbar(im, ax=ax, label="log10 absolute error")
                # Mark failed initializations directly on the heatmap
                
                if j == 0:
                    ax.scatter(failed[X], failed[Y], marker="x", c="red", s=10)
            except:
                pass

        fig.suptitle(f"Monte Carlo Errors w/ {Y} vs {X}")
        if j == 0:
            fig.savefig(PLOT_DIR / f"MonteCarlo_{Y}_{X}_errors.png", dpi=200)
        elif j == 1:
            fig.savefig(PLOT_DIR / f"MonteCarlo_{Y}_{X}_errors_no_fails.png", dpi=200)

        plt.close(fig)