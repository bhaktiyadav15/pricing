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


def _lorenz_curve(exposure: np.ndarray, actual_pp: np.ndarray, pred_pp: np.ndarray):
    order = np.argsort(pred_pp)
    exp_s = exposure[order]
    loss_s = actual_pp[order] * exp_s

    cum_exp = np.concatenate([[0.0], np.cumsum(exp_s) / np.sum(exp_s)])
    cum_loss = np.concatenate([[0.0], np.cumsum(loss_s) / np.sum(loss_s)])
    return cum_exp, cum_loss


def plot_baseline_risk_separation(
    df_test: pd.DataFrame,
    pred_pp: np.ndarray,
    gini_score: float = 0.3911,
    out_path: str = "visualisation_2/plots/baseline/baseline_risk_separation.png",
) -> None:
    """Plain-English Lorenz / risk-concentration chart for the baseline GLM."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    exp = df_test["Exposure"].to_numpy()
    actual = df_test["PurePremium"].to_numpy()
    cum_exp, cum_loss = _lorenz_curve(exp, actual, pred_pp)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=180)

    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.2, label="No risk separation (flat price for everyone)")
    ax.fill_between(cum_exp, cum_exp, cum_loss, color=TEAL, alpha=0.14)
    ax.plot(cum_exp, cum_loss, color=NAVY, linewidth=2.4, label=f"Baseline GLM ranking (Gini = {gini_score:.4f})")

    # Highlight top 20% highest-risk share (bottom 80% on x-axis -> top 20% on right)
    idx_80 = np.searchsorted(cum_exp, 0.80)
    ax.scatter([cum_exp[idx_80]], [cum_loss[idx_80]], color=AMBER, s=55, zorder=5)

    ax.set_title("Baseline GLM: How Well Does It Spot High-Cost Policies?", loc="left", pad=22, color=NAVY)
    ax.set_xlabel("Share of Policies (Safest → Riskiest)")
    ax.set_ylabel("Share of Total Claim Euros")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_baseline_quantile_blindspot(
    df_test: pd.DataFrame,
    pred_pp: np.ndarray,
    out_path: str = "visualisation_2/plots/baseline/baseline_bonus_malus_blindspot.png",
) -> None:
    """Shows why coarse/equal-count binning blurs high Bonus-Malus risk."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    work = pd.DataFrame({
        "BonusMalus": df_test["BonusMalus"].to_numpy(),
        "Exposure": df_test["Exposure"].to_numpy(),
        "ActualPP": df_test["PurePremium"].to_numpy(),
        "PredPP": pred_pp,
    })

    bins = [49, 55, 75, 100, 125, 400]
    labels = ["50\n(Best)", "51–75", "76–100", "101–125", "126+\n(Highest)"]
    work["BM_Group"] = pd.cut(work["BonusMalus"], bins=bins, labels=labels)

    rows = []
    for grp, g in work.groupby("BM_Group", observed=False):
        w = g["Exposure"].sum()
        if w > 0:
            rows.append({
                "Group": grp,
                "Actual": np.average(g["ActualPP"], weights=g["Exposure"]),
                "Predicted": np.average(g["PredPP"], weights=g["Exposure"]),
            })
    summary = pd.DataFrame(rows)

    x = np.arange(len(summary))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=180)
    bars_act = ax.bar(x - width / 2, summary["Actual"], width, label="Actual claim cost (€/yr)", color=NAVY)
    bars_pred = ax.bar(x + width / 2, summary["Predicted"], width, label="Baseline GLM predicted (€/yr)", color=TEAL, alpha=0.88)

    for b in bars_act:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 14, f"€{h:.0f}", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    for b in bars_pred:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 14, f"€{h:.0f}", ha="center", va="bottom", fontsize=8.5, color=TEAL)

    ax.set_title("Baseline GLM: Predicted vs. Actual Cost by Driving Penalty Score", loc="left", pad=22, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["Group"])
    ax.set_xlabel("Bonus-Malus Driving Score Band")
    ax.set_ylabel("Average Annual Cost per Policy (€)")
    ax.set_ylim(0, max(summary["Actual"].max(), summary["Predicted"].max()) * 1.18)
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)