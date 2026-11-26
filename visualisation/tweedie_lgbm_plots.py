from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from visualisation.baseline_glm_plots import _get_lorenz

BM_ORDER = ["50", "51-60", "61-75", "76-90", "91-100", "101-125", "126+"]


def plot_model_comparison(test_df, preds_dict, metrics_df, show=False):
    """Figure 1: Overlaid Lorenz Curves + 10-Decile Calibration Lift for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    y_true = test_df["PurePremium"].values
    exposure = test_df["Exposure"].values

    colors = {
        "Tariff 2-Step GLM": "navy",
        "1-Step Tweedie GLM": "darkorange",
        "Monotonic LightGBM": "crimson",
    }

    # --- Panel 1: Overlaid Lorenz Curves ---
    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Flat-Rate (Gini = 0)")
    x_orc, y_orc = _get_lorenz(y_true, y_true, exposure)
    ax.plot(x_orc, y_orc, color="black", linestyle=":", linewidth=1.6, label="Perfect Oracle (Gini = 1)")

    for name, pred in preds_dict.items():
        x_m, y_m = _get_lorenz(y_true, pred, exposure)
        gini_val = metrics_df.loc[name, "NormGini"]
        ax.plot(
            x_m,
            y_m,
            color=colors.get(name, "teal"),
            linewidth=2.2,
            label=f"{name} (Gini = {gini_val:.4f})",
        )

    ax.set_title("1. Lorenz Curve Comparison (Risk Separation)")
    ax.set_xlabel("Cumulative % of Exposure (Safest → Riskiest)")
    ax.set_ylabel("Cumulative % of Actual Euro Losses")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    # --- Panel 2: Monotonic LightGBM 10-Decile Lift Chart ---
    challenger_name = "Monotonic LightGBM"
    pred_lgbm = preds_dict[challenger_name]
    lift_df = pd.DataFrame({
        "actual_loss": y_true * exposure,
        "pred_loss": pred_lgbm * exposure,
        "exposure": exposure,
        "pred": pred_lgbm,
    }).sort_values("pred")

    cum_exp = lift_df["exposure"].cumsum() / lift_df["exposure"].sum()
    lift_df["decile"] = np.ceil(cum_exp * 10).clip(1, 10).astype(int)
    dec = lift_df.groupby("decile").sum()

    ax = axes[1]
    ax.plot(dec.index, dec["pred_loss"] / dec["exposure"], marker="o", color="crimson", linewidth=2.2, label="LightGBM Predicted PP (€)")
    ax.plot(dec.index, dec["actual_loss"] / dec["exposure"], marker="s", color="steelblue", linewidth=2.2, label="Actual PP (€)")
    ax.set_title("2. Monotonic LightGBM Calibration Lift (10 Deciles)")
    ax.set_xlabel("Predicted Risk Decile (1 = Safest, 10 = Riskiest)")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.25)

    plt.suptitle("Benchmark: Tariff 2-Step GLM vs. 1-Step Tweedie GLM vs. Monotonic LightGBM", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/lgbm/model_comparison_lorenz_lift.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.show() if show else plt.close(fig)


def plot_double_lift_and_bm(
    test_banded,
    pp_glm,
    pp_lgbm,
    show=False,
):
    """Figure 2: Actuarial Double-Lift Chart (GLM vs. LightGBM) + Bonus-Malus Tail Check."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    y_true = test_banded["PurePremium"].values
    exposure = test_banded["Exposure"].values

    # --- Panel 1: Double-Lift Chart (Sorted by LightGBM / GLM Ratio) ---
    dl_df = pd.DataFrame({
        "ratio": pp_lgbm / np.clip(pp_glm, 1e-6, None),
        "actual_loss": y_true * exposure,
        "glm_loss": pp_glm * exposure,
        "lgbm_loss": pp_lgbm * exposure,
        "exposure": exposure,
    }).sort_values("ratio")

    cum_exp = dl_df["exposure"].cumsum() / dl_df["exposure"].sum()
    dl_df["decile"] = np.ceil(cum_exp * 10).clip(1, 10).astype(int)
    g = dl_df.groupby("decile").sum()

    ax = axes[0]
    ax.plot(g.index, g["actual_loss"] / g["exposure"], marker="s", color="black", linewidth=2.5, label="Actual PP (€)")
    ax.plot(g.index, g["glm_loss"] / g["exposure"], marker="^", linestyle="--", color="navy", linewidth=2.0, label="Champion: Tariff 2-Step GLM")
    ax.plot(g.index, g["lgbm_loss"] / g["exposure"], marker="o", color="crimson", linewidth=2.2, label="Challenger: Monotonic LightGBM")
    ax.set_title("1. Double-Lift Chart (Sorted by LightGBM / GLM Ratio)")
    ax.set_xlabel("Disagreement Decile (1 = LGBM << GLM  |  10 = LGBM >> GLM)")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.25)

    # --- Panel 2: Bonus-Malus Calibration (Does LightGBM fix the 126+ overprediction?) ---
    bm_df = pd.DataFrame({
        "band": test_banded["BonusMalusBand"].values,
        "actual_loss": y_true * exposure,
        "glm_loss": pp_glm * exposure,
        "lgbm_loss": pp_lgbm * exposure,
        "exposure": exposure,
    })
    bm = bm_df.groupby("band", observed=False).sum().reindex(BM_ORDER)

    ax = axes[1]
    x = np.arange(len(bm))
    ax.bar(x - 0.25, bm["actual_loss"] / bm["exposure"], width=0.25, color="steelblue", label="Actual PP (€)")
    ax.bar(x, bm["glm_loss"] / bm["exposure"], width=0.25, color="navy", alpha=0.85, label="Tariff 2-Step GLM")
    ax.bar(x + 0.25, bm["lgbm_loss"] / bm["exposure"], width=0.25, color="crimson", alpha=0.85, label="Monotonic LightGBM")
    ax.set_title("2. Actual vs. Predicted PP by Bonus-Malus Band")
    ax.set_xlabel("BonusMalusBand")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(x)
    ax.set_xticklabels(bm.index, rotation=35)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("Champion (Tariff GLM) vs. Challenger (Monotonic LightGBM)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/lgbm/double_lift_glm_vs_lgbm.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.show() if show else plt.close(fig)


def plot_lgbm_interpretability(
    lgbm_model,
    X_train_lgbm,
    excess_load,
    show=False,
):
    """Figure 3: LightGBM Gain Importance + Isolated Monotonicity & Interaction Checks."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # --- Panel 1: Gain Feature Importance ---
    imp = pd.Series(
        lgbm_model.booster_.feature_importance(importance_type="gain"),
        index=X_train_lgbm.columns,
    ).sort_values()
    imp_pct = 100.0 * imp / imp.sum()

    ax = axes[0]
    ax.barh(imp_pct.index, imp_pct.values, color="crimson", alpha=0.85)
    ax.set_title("1. LightGBM Feature Importance (% Gain)")
    ax.set_xlabel("Share of Total Tweedie Deviance Reduction (%)")
    ax.grid(axis="x", alpha=0.25)

    # Create baseline profile preserving exact categorical dtypes
    ref = X_train_lgbm.iloc[[0]].copy()
    ref["DrivAge"] = 40
    ref["BonusMalus"] = 50
    ref["VehAge"] = 5
    ref["Density"] = X_train_lgbm["Density"].median()
    for col in ["VehBrand", "VehPower", "VehGas", "Region", "Area"]:
        mode_val = X_train_lgbm[col].mode()[0]
        ref[col] = pd.Series([mode_val], index=ref.index, dtype=X_train_lgbm[col].dtype)

    # --- Panel 2: Bonus-Malus Curve (Verify Strict Monotonicity) ---
    bm_vals = np.arange(50, 151)
    bm_grid = pd.concat([ref] * len(bm_vals), ignore_index=True)
    bm_grid["BonusMalus"] = bm_vals
    bm_preds = lgbm_model.predict(bm_grid) * excess_load

    ax = axes[1]
    ax.plot(bm_vals, bm_preds, color="crimson", linewidth=2.5)
    ax.set_title("2. Monotonicity Check: Bonus-Malus Curve")
    ax.set_xlabel("BonusMalus (Ref Driver, Age = 40)")
    ax.set_ylabel("Predicted Pure Premium (€ / Year)")
    ax.grid(alpha=0.25)

    # --- Panel 3: Interaction Check (DrivAge Curve at BM=50 vs. BM=100 vs. BM=125) ---
    age_vals = np.arange(18, 86)
    ax = axes[2]
    for bm_level, color in [(50, "teal"), (100, "darkorange"), (125, "crimson")]:
        age_grid = pd.concat([ref] * len(age_vals), ignore_index=True)
        age_grid["DrivAge"] = age_vals
        age_grid["BonusMalus"] = bm_level
        age_preds = lgbm_model.predict(age_grid) * excess_load
        ax.plot(age_vals, age_preds, linewidth=2.2, color=color, label=f"BonusMalus = {bm_level}")

    ax.set_title("3. Learned Interaction: DrivAge × Bonus-Malus")
    ax.set_xlabel("Driver Age")
    ax.set_ylabel("Predicted Pure Premium (€ / Year)")
    ax.legend()
    ax.grid(alpha=0.25)

    plt.suptitle("Monotonic LightGBM Interpretability & Actuarial Sanity Checks", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/lgbm/lgbm_interpretability.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.show() if show else plt.close(fig)


def run_all_benchmark_plots(
    test_banded,
    preds_dict,
    metrics_df,
    lgbm_model,
    X_train_lgbm,
    excess_load,
    show=False,
):
    """Generate and save all benchmark figures."""
    Path('visualisation/plots/lgbm').mkdir(parents=True, exist_ok=True)
    plot_model_comparison(test_banded, preds_dict, metrics_df, show=show)
    plot_double_lift_and_bm(
        test_banded,
        pp_glm=preds_dict["Tariff 2-Step GLM"],
        pp_lgbm=preds_dict["Monotonic LightGBM"],
        show=show,
    )
    plot_lgbm_interpretability(
        lgbm_model=lgbm_model,
        X_train_lgbm=X_train_lgbm,
        excess_load=excess_load,
        show=show,
    )