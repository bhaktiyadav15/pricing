# Motor Insurance Pure Premium Pricing: Actuarial GLMs vs. Monotonic LightGBM

A modular actuarial modeling and benchmarking pipeline built on the French Motor Third-Party Liability dataset (**`freMTPL2`**, 678,013 policies). This project progresses systematically from exploratory actuarial auditing to transparent Generalized Linear Models (GLMs), spline-guided tariff banding, and a balance-calibrated Monotonic LightGBM challenger—evaluating every model on out-of-sample ranking power, calibration, and business interpretability.

---

## Key Benchmark Results (Out-of-Sample Test Set)

All models are trained on €50,000-capped losses with exposure/claim-count weighting, recalibrated strictly on the training set to preserve catastrophe excess euros, and evaluated on **uncapped observed Pure Premium** across 135,618 held-out policies:

| Stage | Model | Normalized Gini ↑ | Tweedie Deviance ($p=1.5$) ↓ | Pred. Mean PP | Actual Mean PP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | Quantile-Binned 2-Step GLM (Poisson × Gamma) | 0.3829 | 84.75 | €163.64 | €179.00 |
| **Champion GLM** | Spline-Guided Tariff-Banded 2-Step GLM | 0.4152 | 82.90 | €164.19 | €179.00 |
| **Challenger A** | 1-Step Tweedie GLM ($p=1.5$, log-link) | 0.4141 | 82.90 | €165.12 | €179.00 |
| **Challenger B** | **Balance-Calibrated Monotonic LightGBM** | **0.4300** | **82.08** | **€164.21** | €179.00 |

### Headline Findings
* **+0.0323 Gini jump within linear GLMs:** Replacing equal-count quantile bins with spline-guided actuarial tariff bands unlocked the steep right tail of `BonusMalus` and separated high-risk `18–21` novice drivers from `22–25`.
* **+0.0148 additional Gini from Monotonic LightGBM:** Native continuous splits and learned feature interactions (notably `DrivAge × BonusMalus`) cut the Tariff GLM's 2× overprediction on `BonusMalus 126+` (€1,440 → €895 vs. €725 actual).
* **Restoring the GLM Balance Property for GBDTs:** Regularized Tweedie LightGBM initially underpredicted the portfolio mean by ~8.5% (€150.24 vs. €164.22 training mean). Applying a training-set balance calibration factor restored exact portfolio equilibrium (€164.21) and reduced out-of-sample Tweedie Deviance from `82.18` to `82.08` without altering rankings.

---

## Actuarial & ML Engineering Highlights

* **Zero-Payout Frequency Alignment:** EDA uncovered thousands of policies with `ClaimNb > 0` but no matching payout in the severity table. Modeling `Frequency = SevClaimCount / Exposure` aligned Frequency and Severity onto paid claims and eliminated systematic overpricing.
* **Leak-Free Entity Grouping (`GroupShuffleSplit`):** Because `freMTPL2` splits mid-term policy endorsements into multiple rows without a persistent customer ID, both the 80/20 train/test split and LightGBM's 15% early-stopping validation split group on a 6-feature driver-vehicle signature (`Area`, `VehBrand`, `VehPower`, `VehAge`, `DrivAge`, `Region`).
* **Per-Claim Large-Loss Capping & Catastrophe Loading:** Extreme bodily injury claims are clipped at €50,000 *before* policy-level aggregation to prevent single €4M outliers from hijacking parameters; the removed tail mass is restored via a training-only catastrophe excess load (`~1.27x`).
* **Regulatory Monotonicity:** Enforcing `monotone_constraints` (`+1` on `BonusMalus`) guarantees non-decreasing premiums as a driver's penalty score worsens, eliminating sparse-tail inversions seen in unconstrained splines and GLMs.

---

## Visual Diagnostics

### 1. Spline-Guided Tariff Structure & Frequency vs. Severity Decomposition
Cubic B-splines isolate true multivariate risk shapes (exposing the midlife `DrivAge` bump around age 48 after controlling for `BonusMalus`) and guide clean, auditable tariff cutoffs.
![Tariff Structure](visualisation/plots/splines/tariff_structure.png)

### 2. Champion vs. Challenger: Double-Lift Chart & Bonus-Malus Calibration
Sorting policies by the `LightGBM / GLM` prediction ratio shows actual losses following LightGBM at both extremes—catching GLM overpricing in Decile 1 (€230 GLM vs. €144 LGBM vs. €101 actual) and GLM underpricing in Decile 10 (€142 GLM vs. €221 LGBM vs. €335 actual).
![Double Lift](visualisation/plots/lgbm/double_lift_glm_vs_lgbm.png)

### 3. LightGBM Interpretability & Learned Interactions
Verifies strict monotonicity on `BonusMalus` (automatically capturing the French `BM = 100` entry tier cliff) and uncovers non-multiplicative `DrivAge × BonusMalus` interactions that can be distilled back into production GLMs.
![LightGBM Interpretability](visualisation/plots/lgbm/lgbm_interpretability.png)

---

## Repository Structure

```text
glm_pricing/
├── data/
│   ├── 00_eda.py                     # OpenML ingestion, relational & data-quality audits, EDA plots
│   ├── data_prep.py                  # Per-claim €50k capping, paid-claim targets, GroupShuffleSplit
│   └── eda.png                       # 4-panel empirical EDA dashboard
├── models/
│   ├── baseline_02_glm.py            # Quantile-binned 2-step Poisson-Gamma GLM + Normalized Gini
│   ├── splines_03.py                 # Cubic B-spline Frequency GAM + Tariff-Banded 2-Step GLM
│   └── tweedie_lgbm_04.py            # 3-model benchmark (2-Step GLM, 1-Step Tweedie GLM, Monotonic LGBM)
└── visualisation/
    ├── baseline_glm_plots.py         # Lorenz curve, decile lift, age calibration, exp(beta) relativities
    ├── splines_plots.py              # Spline-vs-step fit, Freq/Sev/PP multipliers, tariff diagnostics
    ├── tweedie_lgbm_plots.py         # Overlaid Lorenz curves, Double-Lift chart, LGBM sanity checks
    └── plots/                        # Generated PNG dashboards (baseline/, splines/, lgbm/)
```

---

## Setup & Usage

### 1. Environment Setup (Python 3.12)
```bash
git clone [https://github.com/](https://github.com/)<your-username>/glm-pricing.git
cd glm-pricing

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Pipeline (from repository root)
Datasets (`OpenML IDs 41214 & 41215`) are fetched automatically on first run.

```bash
# Step 1: Exploratory data audit & distribution plots
python3 data/00_eda.py

# Step 2: Baseline quantile-binned 2-Step GLM
python3 models/baseline_02_glm.py

# Step 3: Spline-guided tariff-banded 2-Step GLM
python3 models/splines_03.py

# Step 4: Full 3-model benchmark (Tariff GLM vs. Tweedie GLM vs. Monotonic LightGBM)
python3 models/tweedie_lgbm_04.py
```

---