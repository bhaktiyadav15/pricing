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


def plot_model_ladder_summary(
    out_path: str = "visualisation_2/plots/splines/tariff_band_lift.png",
) -> None:
    """Clear comparison showing the jump from quantile GLM to spline-guided tariff GLM."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    stages = [
        "Baseline GLM\n(Quantile Bins)",
        "Tariff GLM\n(Spline-Guided Bands)",
        "1-Step Tweedie GLM\n(Same Tariff Bands)",
    ]
    gini_vals = [0.3911, 0.4152, 0.4141]
    colors = [SLATE, NAVY, TEAL]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    bars = ax.barh(stages[::-1], gini_vals[::-1], color=colors[::-1], height=0.52)

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.0025,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.4f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_title("Spline Guided Bands Beat Quantile Bins on Risk Ranking", loc="left", pad=22, color=NAVY)
    ax.set_xlabel("Normalized Gini Score (Higher Is Better)")
    ax.set_xlim(0.36, 0.465)
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_driver_age_risk_curve(
    df_test: pd.DataFrame,
    tariff_glm_pred_pp: np.ndarray,
    out_path: str = "visualisation_2/plots/splines/driver_age_tariff_curve.png",
) -> None:
    """Shows age-based cost curve from the tariff-banded GLM in plain English."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    work = pd.DataFrame({
        "DrivAge": df_test["DrivAge"].to_numpy(),
        "Exposure": df_test["Exposure"].to_numpy(),
        "ActualPP": df_test["PurePremium"].to_numpy(),
        "PredPP": tariff_glm_pred_pp,
    })
    work = work[(work["DrivAge"] >= 18) & (work["DrivAge"] <= 85)].copy()
    work["AgeBand"] = pd.cut(
        work["DrivAge"],
        bins=[17, 21, 25, 35, 50, 65, 90],
        labels=["18–21", "22–25", "26–35", "36–50", "51–65", "66+"],
    )

    grp_rows = []
    for band, g in work.groupby("AgeBand", observed=False):
        w = g["Exposure"].sum()
        if w > 0:
            grp_rows.append({
                "Band": str(band),
                "Actual": np.average(g["ActualPP"], weights=g["Exposure"]),
                "TariffGLM": np.average(g["PredPP"], weights=g["Exposure"]),
            })
    df_band = pd.DataFrame(grp_rows)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=180)
    ax.plot(df_band["Band"], df_band["Actual"], marker="o", linewidth=2.2, color=SLATE, linestyle="--", label="Actual average claim cost (€/yr)")
    ax.plot(df_band["Band"], df_band["TariffGLM"], marker="o", linewidth=2.5, color=NAVY, label="Tariff GLM predicted cost (€/yr)")

    # Highlight young driver drop from 18-21 to 22-25
    y_18_21 = df_band["TariffGLM"].iloc[0]
    y_22_25 = df_band["TariffGLM"].iloc[1]

    ax.set_title("Tariff GLM: How Expected Claim Cost Changes Across Driver Ages", loc="left", pad=22, color=NAVY)
    ax.set_xlabel("Driver Age Group")
    ax.set_ylabel("Average Annual Cost per Policy")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.legend(loc="upper right", frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    
def plot_bonus_malus_risk_curve(
    df_test: pd.DataFrame,
    tariff_glm_pred_pp: np.ndarray,
    out_path: str = "visualisation_2/plots/splines/bonus_malus_tariff_curve.png",
) -> None:
    """Shows how expected annual claim cost rises across Bonus-Malus driving bands."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    work = pd.DataFrame({
        "BonusMalus": df_test["BonusMalus"].to_numpy(),
        "Exposure": df_test["Exposure"].to_numpy(),
        "ActualPP": df_test["PurePremium"].to_numpy(),
        "PredPP": tariff_glm_pred_pp,
    })
    work = work[work["Exposure"] > 0].copy()
    work["BM_Band"] = pd.cut(
        work["BonusMalus"],
        bins=[49, 55, 75, 100, 125, 400],
        labels=["50\n(Best)", "51–75", "76–100\n(Entry)", "101–125", "126+\n(High Risk)"],
    )

    rows = []
    for band, g in work.groupby("BM_Band", observed=False):
        w = g["Exposure"].sum()
        if w > 0:
            rows.append({
                "Band": str(band),
                "Actual": np.average(g["ActualPP"], weights=g["Exposure"]),
                "TariffGLM": np.average(g["PredPP"], weights=g["Exposure"]),
            })
    df_band = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=180)
    ax.plot(
        df_band["Band"],
        df_band["Actual"],
        marker="o",
        linewidth=2.2,
        linestyle="--",
        color=SLATE,
        label="Actual average claim cost (€/yr)",
    )
    ax.plot(
        df_band["Band"],
        df_band["TariffGLM"],
        marker="o",
        linewidth=2.5,
        color=NAVY,
        label="Tariff GLM predicted cost (€/yr)",
    )

    last_idx = len(df_band) - 1
    last_actual = df_band["Actual"].iloc[last_idx]
    last_pred = df_band["TariffGLM"].iloc[last_idx]

    ax.set_title("Tariff GLM: Expected Claim Cost Across Bonus-Malus Bands", loc="left", pad=22, color=NAVY)
    ax.set_xlabel("Bonus-Malus Score Band")
    ax.set_ylabel("Average Annual Cost per Policy (€)")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)