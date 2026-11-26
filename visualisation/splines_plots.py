from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from visualisation.baseline_glm_plots import _safe_feature_names

DRIV_ORDER = ["18-21", "22-25", "26-30", "31-40", "41-50", "51-65", "66-75", "76+"]
BM_ORDER = ["50", "51-60", "61-75", "76-90", "91-100", "101-125", "126+"]
VEH_ORDER = ["0-1", "2-5", "6-10", "11-15", "16+"]


def _make_reference_row(df):
    return pd.DataFrame([{
        "DrivAge": 40,
        "BonusMalus": 50,
        "VehAge": 5,
        "Density": df["Density"].median(),
        "VehBrand": df["VehBrand"].mode()[0],
        "VehPower": df["VehPower"].mode()[0],
        "VehGas": df["VehGas"].mode()[0],
        "Region": df["Region"].mode()[0],
        "Area": df["Area"].mode()[0],
    }])


def _weighted_pp_by_band(df, pred_pp, col, order):
    """Exposure-weighted Actual vs. Predicted Pure Premium for ordered bands."""
    tmp = pd.DataFrame({
        "band": df[col].values,
        "actual_loss": df["PurePremium"].values * df["Exposure"].values,
        "pred_loss": pred_pp * df["Exposure"].values,
        "exposure": df["Exposure"].values,
    })
    g = tmp.groupby("band", observed=False).sum().reindex(order)
    return pd.DataFrame({
        "Actual": g["actual_loss"] / g["exposure"],
        "Predicted": g["pred_loss"] / g["exposure"],
        "Exposure": g["exposure"],
    })


def plot_tariff_structure(
    train_df,
    spline_freq_model,
    freq_tariff,
    sev_tariff,
    add_tariff_bands_fn,
    show=True,
):
    """Figure 1: Smooth Spline vs. Tariff Steps + Frequency/Severity/PP Multipliers."""
    ref = _make_reference_row(train_df)
    ref_banded = add_tariff_bands_fn(ref)

    curve_specs = [
        ("DrivAge", "DrivAgeBand", np.arange(18, 86), 40, DRIV_ORDER, "31-40", "Driver Age"),
        ("BonusMalus", "BonusMalusBand", np.arange(50, 151), 50, BM_ORDER, "50", "Bonus-Malus"),
        ("VehAge", "VehAgeBand", np.arange(0, 26), 5, VEH_ORDER, "2-5", "Vehicle Age"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))

    for i, (col, band_col, grid_vals, ref_val, order, ref_band, title) in enumerate(curve_specs):
        # Row 1: Smooth Spline vs. Banded Step-Function (Frequency)
        grid = pd.concat([ref] * len(grid_vals), ignore_index=True)
        grid[col] = grid_vals
        grid_banded = add_tariff_bands_fn(grid)

        ref_row = ref.copy()
        ref_row[col] = ref_val
        base_rate = spline_freq_model.predict(ref_row)[0]

        spline_rel = spline_freq_model.predict(grid) / base_rate
        band_step_rel = freq_tariff.predict(grid_banded) / base_rate

        ax_top = axes[0, i]
        ax_top.plot(grid_vals, spline_rel, color="navy", linewidth=2.5, label="Smooth Spline (GAM)")
        ax_top.step(grid_vals, band_step_rel, where="mid", color="crimson", linewidth=2.2, label="Tariff-Banded GLM")
        ax_top.axhline(1.0, color="gray", linestyle=":", linewidth=1)
        ax_top.set_title(f"{title}: Spline vs. Tariff Steps")
        ax_top.set_xlabel(col)
        ax_top.set_ylabel("Frequency Relativity")
        ax_top.legend(fontsize=9)
        ax_top.grid(alpha=0.25)

        # Row 2: Band-by-Band Frequency vs. Severity vs. Pure Premium
        band_grid = pd.concat([ref_banded] * len(order), ignore_index=True)
        band_grid[band_col] = order

        ref_b_row = ref_banded.copy()
        ref_b_row[band_col] = ref_band

        freq_rel = freq_tariff.predict(band_grid) / freq_tariff.predict(ref_b_row)[0]
        sev_rel = sev_tariff.predict(band_grid) / sev_tariff.predict(ref_b_row)[0]
        pp_rel = freq_rel * sev_rel

        ax_bot = axes[1, i]
        x = np.arange(len(order))
        ax_bot.bar(x - 0.25, freq_rel, width=0.25, color="steelblue", label="Frequency Rel.")
        ax_bot.bar(x, sev_rel, width=0.25, color="darkorange", label="Severity Rel.")
        ax_bot.bar(x + 0.25, pp_rel, width=0.25, color="purple", alpha=0.85, label="Pure Premium Rel.")
        ax_bot.axhline(1.0, color="black", linestyle="--", linewidth=1)
        ax_bot.set_title(f"{title}: Tariff Multipliers (Ref = {ref_band})")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(order, rotation=40, ha="right")
        ax_bot.set_ylabel("Multiplicative Relativity")
        ax_bot.legend(fontsize=8)
        ax_bot.grid(axis="y", alpha=0.25)

    plt.suptitle("Tariff Band Fit & Frequency vs. Severity Multipliers", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/splines/tariff_structure.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_diagnostics(
    test_banded,
    pp_tariff,
    gini,
    dev,
    show=True,
):
    """Figure 2: 4-Panel Out-of-Sample Actuarial Diagnostic Dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    y_true = test_banded["PurePremium"].values
    exposure = test_banded["Exposure"].values

    # 1. Lorenz Curve
    def get_lorenz(actual, pred, weight):
        order = np.argsort(pred)
        a, w = actual[order], weight[order]
        cum_w = np.cumsum(w) / np.sum(w)
        cum_a = np.cumsum(a * w) / np.sum(a * w)
        return np.insert(cum_w, 0, 0.0), np.insert(cum_a, 0, 0.0)

    x_mod, y_mod = get_lorenz(y_true, pp_tariff, exposure)
    x_orc, y_orc = get_lorenz(y_true, y_true, exposure)

    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Flat-Rate (Gini = 0)")
    ax.plot(x_mod, y_mod, color="navy", linewidth=2.5, label=f"Tariff GLM (Norm Gini = {gini:.4f})")
    ax.plot(x_orc, y_orc, color="crimson", linestyle=":", linewidth=2, label="Perfect Oracle (Gini = 1)")
    ax.fill_between(x_mod, y_mod, x_mod, color="navy", alpha=0.08)
    ax.set_title(f"1. Lorenz Curve (Tweedie Dev = {dev:.2f})")
    ax.set_xlabel("Cumulative % of Exposure (Safest → Riskiest)")
    ax.set_ylabel("Cumulative % of Actual Euro Losses")
    ax.legend()
    ax.grid(alpha=0.25)

    # 2. 10-Decile Calibration Lift Chart
    lift_df = pd.DataFrame({
        "actual_loss": y_true * exposure,
        "pred_loss": pp_tariff * exposure,
        "exposure": exposure,
        "pred": pp_tariff,
    }).sort_values("pred")
    cum_exp = lift_df["exposure"].cumsum() / lift_df["exposure"].sum()
    lift_df["decile"] = np.ceil(cum_exp * 10).clip(1, 10).astype(int)
    dec = lift_df.groupby("decile").sum()

    ax = axes[0, 1]
    ax.plot(dec.index, dec["pred_loss"] / dec["exposure"], marker="o", color="darkorange", linewidth=2.2, label="Predicted PP (€)")
    ax.plot(dec.index, dec["actual_loss"] / dec["exposure"], marker="s", color="steelblue", linewidth=2.2, label="Actual PP (€)")
    ax.set_title("2. Calibration Lift Chart (10 Equal-Exposure Deciles)")
    ax.set_xlabel("Predicted Risk Decile (1 = Safest, 10 = Riskiest)")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.25)

    # 3. Actual vs. Predicted Pure Premium by Driver Age Band
    age_sum = _weighted_pp_by_band(test_banded, pp_tariff, "DrivAgeBand", DRIV_ORDER)
    ax = axes[1, 0]
    x = np.arange(len(age_sum))
    ax.bar(x - 0.18, age_sum["Actual"], width=0.36, color="steelblue", alpha=0.85, label="Actual PP (€)")
    ax.bar(x + 0.18, age_sum["Predicted"], width=0.36, color="darkorange", alpha=0.85, label="Predicted PP (€)")
    ax.set_title("3. Actual vs. Predicted PP by Driver Age Band")
    ax.set_xlabel("DrivAgeBand")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(x)
    ax.set_xticklabels(age_sum.index, rotation=40)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # 4. Actual vs. Predicted Pure Premium by Bonus-Malus Band
    bm_sum = _weighted_pp_by_band(test_banded, pp_tariff, "BonusMalusBand", BM_ORDER)
    ax = axes[1, 1]
    x = np.arange(len(bm_sum))
    ax.bar(x - 0.18, bm_sum["Actual"], width=0.36, color="steelblue", alpha=0.85, label="Actual PP (€)")
    ax.bar(x + 0.18, bm_sum["Predicted"], width=0.36, color="darkorange", alpha=0.85, label="Predicted PP (€)")
    ax.set_title("4. Actual vs. Predicted PP by Bonus-Malus Band")
    ax.set_xlabel("BonusMalusBand")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(x)
    ax.set_xticklabels(bm_sum.index, rotation=40)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("Tariff-Banded 2-Step GLM Out-of-Sample Diagnostics", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/splines/tariff_diagnostics.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_top_multipliers(
    freq_tariff,
    sev_tariff,
    show=True,
):
    """Figure 3: Top 12 Frequency vs. Top 12 Severity Multipliers exp(beta)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, model, title in [
        (axes[0], freq_tariff, "Top 12 Frequency Multipliers — exp(β)"),
        (axes[1], sev_tariff, "Top 12 Severity Multipliers — exp(β)"),
    ]:
        names = _safe_feature_names(model.named_steps["prep"])
        coefs = model.named_steps["glm"].coef_
        rel_df = pd.DataFrame({
            "Feature": names,
            "Relativity": np.exp(coefs),
            "AbsLogCoef": np.abs(coefs),
        }).sort_values("AbsLogCoef", ascending=False).head(12).sort_values("Relativity")

        colors = ["crimson" if r > 1.0 else "teal" for r in rel_df["Relativity"]]
        ax.barh(rel_df["Feature"], rel_df["Relativity"], color=colors, alpha=0.85)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(title)
        ax.set_xlabel("Multiplicative Relativity (1.0 = Reference Baseline)")
        ax.grid(axis="x", alpha=0.25)

    plt.suptitle("Clean Auditable Tariff Multipliers (Frequency vs. Severity)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/splines/traiff_top_multipliers.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run_all_splines_plots(
    train_df,
    test_banded,
    spline_freq_model,
    freq_tariff,
    sev_tariff,
    pp_tariff,
    gini,
    dev,
    add_tariff_bands_fn,
    show=True,
):
    """Convenience wrapper to generate and save all 3figures."""
    Path('visualisation/plots/splines').mkdir(parents=True, exist_ok=True)
    plot_tariff_structure(train_df, spline_freq_model, freq_tariff, sev_tariff, add_tariff_bands_fn, show)
    plot_diagnostics(test_banded, pp_tariff, gini, dev, show)
    plot_top_multipliers(freq_tariff, sev_tariff, show)