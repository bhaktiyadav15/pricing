from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _safe_feature_names(prep):
    """Extract clean feature names even if FunctionTransformer omits feature_names_out."""
    try:
        return [f.split("__")[-1] for f in prep.get_feature_names_out()]
    except AttributeError:
        names = []
        for _, trans, cols in prep.transformers_:
            if trans == "drop":
                continue
            if hasattr(trans, "get_feature_names_out"):
                names.extend(trans.get_feature_names_out(cols))
            else:
                names.extend(cols if isinstance(cols, list) else [cols])
        return list(names)


def _get_lorenz(actual, pred, weight):
    order = np.argsort(pred)
    a, w = actual[order], weight[order]
    cum_w = np.cumsum(w) / np.sum(w)
    cum_a = np.cumsum(a * w) / np.sum(a * w)
    return np.insert(cum_w, 0, 0.0), np.insert(cum_a, 0, 0.0)


def plot_baseline_diagnostics(
    test_df,
    test_pp_pred,
    freq_model,
    gini,
    tweedie_dev=None,
    show=True,
):
    """Figure 1: 4-Panel Out-of-Sample Diagnostic Dashboard for the Baseline 2-Step GLM."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    y_true = test_df["PurePremium"].values
    exposure = test_df["Exposure"].values

    # ---------------------------------------------------------
    # 1. Lorenz Curve (Risk Separation)
    # ---------------------------------------------------------
    x_mod, y_mod = _get_lorenz(y_true, test_pp_pred, exposure)
    x_orc, y_orc = _get_lorenz(y_true, y_true, exposure)

    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Flat-Rate Insurer (Gini = 0)")
    ax.plot(x_mod, y_mod, color="navy", linewidth=2.5, label=f"2-Step GLM (Norm Gini = {gini:.4f})")
    ax.plot(x_orc, y_orc, color="crimson", linestyle=":", linewidth=2, label="Perfect Oracle (Norm Gini = 1)")
    ax.fill_between(x_mod, y_mod, x_mod, color="navy", alpha=0.08)
    title_lorenz = (
        f"1. Lorenz Curve (Tweedie Dev = {tweedie_dev:.2f})"
        if tweedie_dev is not None
        else "1. Lorenz Curve (Risk Separation)"
    )
    ax.set_title(title_lorenz)
    ax.set_xlabel("Cumulative % of Policy Exposure (Safest → Riskiest)")
    ax.set_ylabel("Cumulative % of Actual Euro Losses")
    ax.legend()
    ax.grid(alpha=0.25)

    # ---------------------------------------------------------
    # 2. Calibration Lift Chart (10 Equal-Exposure Deciles)
    # ---------------------------------------------------------
    lift_df = pd.DataFrame({
        "actual_loss": y_true * exposure,
        "pred_loss": test_pp_pred * exposure,
        "exposure": exposure,
        "pred": test_pp_pred,
    }).sort_values("pred")

    cum_exp = lift_df["exposure"].cumsum() / lift_df["exposure"].sum()
    lift_df["decile"] = np.ceil(cum_exp * 10).clip(1, 10).astype(int)
    dec = lift_df.groupby("decile").sum()

    ax = axes[0, 1]
    ax.plot(
        dec.index,
        dec["pred_loss"] / dec["exposure"],
        marker="o",
        color="darkorange",
        linewidth=2.2,
        label="Predicted PP (€)",
    )
    ax.plot(
        dec.index,
        dec["actual_loss"] / dec["exposure"],
        marker="s",
        color="steelblue",
        linewidth=2.2,
        label="Actual PP (€)",
    )
    ax.set_title("2. Calibration Lift Chart (10 Equal-Exposure Deciles)")
    ax.set_xlabel("Predicted Risk Decile (1 = Safest, 10 = Riskiest)")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.25)

    # ---------------------------------------------------------
    # 3. Actual vs. Predicted Pure Premium by Driver Age Band
    # ---------------------------------------------------------
    age_labels = ["18-21", "22-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71-80", "81+"]
    age_df = pd.DataFrame({
        "AgeBand": pd.cut(
            test_df["DrivAge"].values,
            bins=[17, 21, 25, 30, 40, 50, 60, 70, 80, 120],
            labels=age_labels,
        ),
        "actual_loss": y_true * exposure,
        "pred_loss": test_pp_pred * exposure,
        "exposure": exposure,
    })
    age_sum = age_df.groupby("AgeBand", observed=False).sum()
    actual_age = age_sum["actual_loss"] / age_sum["exposure"]
    pred_age = age_sum["pred_loss"] / age_sum["exposure"]

    ax = axes[1, 0]
    x_idx = np.arange(len(age_sum))
    ax.bar(x_idx - 0.18, actual_age, width=0.36, color="steelblue", alpha=0.85, label="Actual PP (€)")
    ax.bar(x_idx + 0.18, pred_age, width=0.36, color="darkorange", alpha=0.85, label="Predicted PP (€)")
    ax.set_title("3. Actual vs. Predicted Pure Premium by Driver Age")
    ax.set_xlabel("Driver Age Band")
    ax.set_ylabel("Mean Pure Premium (€ / Policy-Year)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(age_sum.index, rotation=45)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # ---------------------------------------------------------
    # 4. Top 12 Frequency GLM Multipliers — exp(beta)
    # ---------------------------------------------------------
    feat_names = _safe_feature_names(freq_model.named_steps["prep"])
    coefs = freq_model.named_steps["glm"].coef_
    rel_df = (
        pd.DataFrame({
            "Feature": feat_names,
            "Relativity": np.exp(coefs),
            "AbsLogCoef": np.abs(coefs),
        })
        .sort_values("AbsLogCoef", ascending=False)
        .head(12)
        .sort_values("Relativity")
    )

    ax = axes[1, 1]
    colors = ["crimson" if r > 1.0 else "teal" for r in rel_df["Relativity"]]
    ax.barh(rel_df["Feature"], rel_df["Relativity"], color=colors, alpha=0.85)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("4. Top 12 Frequency GLM Multipliers — exp(β)")
    ax.set_xlabel("Multiplicative Relativity (1.0 = Reference Baseline)")
    ax.grid(axis="x", alpha=0.25)

    plt.suptitle("2-Step Frequency × Severity GLM Diagnostics", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/baseline/baseline_glm_diagnostics.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_baseline_multipliers(
    freq_model,
    sev_model,
    top_n=12,
    show=True,
):
    """Figure 2: Side-by-Side Top Frequency vs. Top Severity GLM Multipliers exp(beta)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, model, title in [
        (axes[0], freq_model, f"Top {top_n} Frequency Multipliers — exp(β)"),
        (axes[1], sev_model, f"Top {top_n} Severity Multipliers — exp(β)"),
    ]:
        names = _safe_feature_names(model.named_steps["prep"])
        coefs = model.named_steps["glm"].coef_
        rel_df = (
            pd.DataFrame({
                "Feature": names,
                "Relativity": np.exp(coefs),
                "AbsLogCoef": np.abs(coefs),
            })
            .sort_values("AbsLogCoef", ascending=False)
            .head(top_n)
            .sort_values("Relativity")
        )

        colors = ["crimson" if r > 1.0 else "teal" for r in rel_df["Relativity"]]
        ax.barh(rel_df["Feature"], rel_df["Relativity"], color=colors, alpha=0.85)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(title)
        ax.set_xlabel("Multiplicative Relativity (1.0 = Reference Baseline)")
        ax.grid(axis="x", alpha=0.25)

    plt.suptitle("Baseline GLM Multipliers (Frequency vs. Severity)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = 'visualisation/plots/baseline/baseline_glm_multipliers.png'
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run_all_baseline_plots(
    test_df,
    test_pp_pred,
    freq_model,
    sev_model,
    gini,
    tweedie_dev=None,
    show=True,
):
    """Convenience wrapper to generate and save all baseline GLM figures."""
    Path('visualisation/plots/baseline/').mkdir(parents=True, exist_ok=True)
    plot_baseline_diagnostics( test_df=test_df, test_pp_pred=test_pp_pred, freq_model=freq_model, gini=gini, tweedie_dev=tweedie_dev,show=show)
    plot_baseline_multipliers(freq_model=freq_model, sev_model=sev_model, show=show)