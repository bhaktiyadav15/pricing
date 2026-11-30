from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1F3A52"
TEAL = "#2A7B88"
AMBER = "#C86D2D"
SLATE = "#6C7A89"
LIGHT_GRID = "#E6ECF0"


def plot_plain_double_lift(
    df_test: pd.DataFrame,
    glm_pred_pp: np.ndarray,
    lgbm_pred_pp: np.ndarray,
    out_path: str = "visualisation_2/plots/lgbm/where_models_disagree.png",
) -> None:
    """Double-Lift chart showing actual costs where GLM and LightGBM disagree most."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    ratio = lgbm_pred_pp / np.clip(glm_pred_pp, 1e-6, None)
    work = pd.DataFrame({
        "Ratio": ratio,
        "Exposure": df_test["Exposure"].to_numpy(),
        "Actual": df_test["PurePremium"].to_numpy(),
        "GLM": glm_pred_pp,
        "LGBM": lgbm_pred_pp,
    })

    # Weight-aware deciles by ratio
    work = work.sort_values("Ratio").reset_index(drop=True)
    cum_w = np.cumsum(work["Exposure"]) / np.sum(work["Exposure"])
    work["Decile"] = np.clip(np.floor(cum_w * 10).astype(int) + 1, 1, 10)

    rows = []
    for d, g in work.groupby("Decile"):
        w = g["Exposure"].sum()
        rows.append({
            "Decile": int(d),
            "Actual": np.average(g["Actual"], weights=g["Exposure"]),
            "GLM": np.average(g["GLM"], weights=g["Exposure"]),
            "LGBM": np.average(g["LGBM"], weights=g["Exposure"]),
        })
    tbl = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=180)
    ax.plot(tbl["Decile"], tbl["GLM"], marker="s", markersize=5.5, linewidth=2.0, linestyle="--", color=SLATE, label="Tariff GLM quote (€/yr)")
    ax.plot(tbl["Decile"], tbl["LGBM"], marker="o", markersize=6.0, linewidth=2.4, color=TEAL, label="Monotonic LightGBM quote (€/yr)")
    ax.plot(tbl["Decile"], tbl["Actual"], marker="D", markersize=5.5, linewidth=2.5, color=NAVY, label="Actual claim cost (€/yr)")

    # Callout on rightmost group (where LGBM quotes much higher than GLM)
    d10_act = tbl["Actual"].iloc[-1]
    d10_lgbm = tbl["LGBM"].iloc[-1]
    d10_glm = tbl["GLM"].iloc[-1]

    ax.set_title("When LightGBM and the GLM Disagree, Actual Claims Side With LightGBM", loc="left", pad=22, color=NAVY)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Disagreement Group (1 = GLM Higher Quote  →  10 = LightGBM Higher Quote)")
    ax.set_ylabel("Average Annual Cost per Policy (€)")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)

def plot_balance_calibration_effect(
    uncalibrated_pred_pp: np.ndarray,
    calibrated_pred_pp: np.ndarray,
    actual_mean_pp: float = 179.00,
    out_path: str = "visualisation_2/plots/lgbm/portfolio_balance_check.png",
) -> None:
    """Shows why a balance check matters for overall portfolio pricing."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    labels = [
        "Raw LightGBM\n(Before Balance Fix)",
        "Calibrated LightGBM\n(After Balance Fix)",
        "Actual Test\nPortfolio Mean",
    ]
    vals = [
        float(np.mean(uncalibrated_pred_pp)),
        float(np.mean(calibrated_pred_pp)),
        float(actual_mean_pp),
    ]
    colors = [AMBER, TEAL, NAVY]

    fig, ax = plt.subplots(figsize=(8.4, 4.7), dpi=180)
    bars = ax.bar(labels, vals, color=colors, width=0.46)

    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 3.0,
            f"€{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_title("Fixing Overall Underpricing Without Changing Risk Order", loc="left", pad=22, color=NAVY)
    ax.set_ylabel("Average Annual Cost per Policy (€)")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    
def plot_lgbm_monotonic_bonus_malus(
    df_test: pd.DataFrame,
    glm_pred_pp: np.ndarray,
    lgbm_pred_pp: np.ndarray,
    out_path: str = "visualisation_2/plots/lgbm/monotonic_penalty_guardrail.png",
) -> None:
    """Shows LightGBM's smooth, non-decreasing price climb across Bonus-Malus bands."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    work = pd.DataFrame({
        "BonusMalus": df_test["BonusMalus"].to_numpy(),
        "Exposure": df_test["Exposure"].to_numpy(),
        "Actual": df_test["PurePremium"].to_numpy(),
        "GLM": glm_pred_pp,
        "LGBM": lgbm_pred_pp,
    })
    work = work[work["Exposure"] > 0].copy()
    work["BM_Band"] = pd.cut(
        work["BonusMalus"],
        bins=[49, 55, 75, 100, 125, 400],
        labels=["50\n(Best)", "51–75", "76–100\n(Entry)", "101–125", "126+\n(Highest)"],
    )

    rows = []
    for band, g in work.groupby("BM_Band", observed=False):
        w = g["Exposure"].sum()
        if w > 0:
            rows.append({
                "Band": str(band),
                "Actual": np.average(g["Actual"], weights=g["Exposure"]),
                "GLM": np.average(g["GLM"], weights=g["Exposure"]),
                "LGBM": np.average(g["LGBM"], weights=g["Exposure"]),
            })
    tbl = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=180)
    ax.plot(tbl["Band"], tbl["Actual"], marker="o", linewidth=2.0, linestyle=":", color=SLATE, label="Actual average cost (€/yr)")
    ax.plot(tbl["Band"], tbl["GLM"], marker="s", linewidth=2.0, linestyle="--", color=AMBER, label="Tariff GLM quote (€/yr)")
    ax.plot(tbl["Band"], tbl["LGBM"], marker="o", linewidth=2.6, color=NAVY, label="Monotonic LightGBM quote (€/yr)")

    ax.set_title("Monotonic LightGBM Tames High-Penalty Price Spikes", loc="left", pad=22, color=NAVY)
    ax.set_xlabel("Bonus-Malus Score Band")
    ax.set_ylabel("Average Annual Cost per Policy (€)")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    
    
def plot_lgbm_feature_importance_plain(
    model,
    feature_names: list[str],
    out_path: str = "visualisation_2/plots/lgbm/top_price_drivers.png",
    top_n: int = 7,
) -> None:
    """Horizontal bar chart of top LightGBM split/gain drivers with human-readable labels."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    friendly_names = {
        "BonusMalus": "Driving Penalty Score (Bonus-Malus)",
        "DrivAge": "Driver Age",
        "VehPower": "Vehicle Power",
        "VehAge": "Vehicle Age",
        "Density": "Local Population Density",
        "Region": "Geographic Region",
        "Area": "Urban / Rural Area",
        "VehBrand": "Car Brand",
    }

    gain = model.booster_.feature_importance(importance_type="gain")
    imp = (
        pd.DataFrame({
            "raw": feature_names,
            "label": [friendly_names.get(f, f) for f in feature_names],
            "gain": gain,
        })
        .sort_values("gain", ascending=True)
        .tail(top_n)
    )
    total_gain = max(float(np.sum(gain)), 1e-9)
    imp["share_pct"] = imp["gain"] / total_gain * 100.0

    colors = [SLATE] * (len(imp) - 2) + [TEAL, NAVY]

    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=180)
    bars = ax.barh(imp["label"], imp["share_pct"], color=colors, height=0.56)

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_title("Which Factors Carry the Most Weight in LightGBM?", loc="left", pad=22, color=NAVY)
    ax.set_xlabel("Share of Total Split Gain (%)")
    ax.set_xlim(0, imp["share_pct"].max() * 1.16)
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    