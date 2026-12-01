# Motor Insurance Pure Premium Pricing: Actuarial GLMs vs. Monotonic LightGBM

A modular actuarial modeling and benchmarking pipeline built on the French Motor Third-Party Liability dataset (**`freMTPL2`**, 678,013 policies). This project progresses systematically from exploratory actuarial auditing to transparent Generalized Linear Models (GLMs), spline-guided tariff banding, and a balance-calibrated Monotonic LightGBM challenger—evaluating every model on out-of-sample ranking power, calibration, and business interpretability.

---

## Key Benchmark Results (Out-of-Sample Test Set)

All models are trained on €50,000-capped losses with exposure/claim-count weighting, recalibrated strictly on the training set to preserve catastrophe excess euros, and evaluated on **uncapped observed Pure Premium** across 135,618 held-out policies:

| Stage | Model | Normalized Gini ↑ | Tweedie Deviance ($p=1.5$) ↓ | Pred. Mean PP | Actual Mean PP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | Quantile-Binned 2-Step GLM (Poisson × Gamma) | 0.3911 | 84.50 | €163.73 | €179.00 |
| **Champion GLM** | Spline-Guided Tariff-Banded 2-Step GLM | 0.4152 | 82.90 | €164.21 | €179.00 |
| **Challenger A** | 1-Step Tweedie GLM ($p=1.5$, log-link) | 0.4141 | 82.90 | €165.12 | €179.00 |
| **Challenger B** | **Balance-Calibrated Monotonic LightGBM** | **0.4295** | **81.71** | **€164.23** | €179.00 |

### Headline Findings
* **+0.0241 Gini jump within linear GLMs:** Replacing equal-count quantile bins (`0.3911` Gini, `84.50` deviance) with spline-guided actuarial tariff bands (`0.4152` Gini, `82.90` deviance) unlocked the steep right tail of `BonusMalus` and separated high-risk `18–21` novice drivers from `22–25`.
* **+0.0143 additional Gini from Monotonic LightGBM:** Native continuous splits and learned feature interactions (notably `DrivAge × BonusMalus`) pushed out-of-sample Normalized Gini to `0.4295` (`81.71` deviance) and cut the Tariff GLM's 2× overprediction on `BonusMalus 126+` (€1,440 → €895 vs. €725 actual).
* **Restoring the GLM Balance Property for GBDTs:** Regularized Tweedie LightGBM initially underpredicted the portfolio mean by ~8.5% (€150.24 vs. €164.22 training mean). Applying a training-set balance calibration factor restored exact portfolio equilibrium (€164.23 out-of-sample mean) and improved Tweedie Deviance to `81.71` without altering rankings.

---

## Actuarial & ML Engineering Highlights

* **Zero-Payout Frequency Alignment:** EDA uncovered thousands of policies with `ClaimNb > 0` but no matching payout in the severity table. Modeling `Frequency = SevClaimCount / Exposure` aligned Frequency and Severity onto paid claims and eliminated systematic overpricing.
* **Group-Aware Splitting (`GroupShuffleSplit`) to Mitigate Entity Leakage:** Because `freMTPL2` splits mid-term policy endorsements into multiple rows without a persistent customer ID, both the 80/20 train/test split and LightGBM's 15% early-stopping validation split group on a 6-feature driver-vehicle signature (`Area`, `VehBrand`, `VehPower`, `VehAge`, `DrivAge`, `Region`).
* **Per-Claim Large-Loss Capping & Catastrophe Loading:** Extreme bodily injury claims are clipped at €50,000 *before* policy-level aggregation to prevent single €4M outliers from hijacking parameters; the removed tail mass is restored via a training-only catastrophe excess load (`~1.27x`).
* **Regulatory Monotonicity:** Enforcing `monotone_constraints` (`+1` on `BonusMalus`) guarantees non-decreasing premiums as a driver's penalty score worsens, eliminating sparse-tail inversions seen in unconstrained splines and GLMs.

---

## Visual Diagnostics

### 1. Baseline GLM Blindspot: Why Quantile Bins Miss High-Risk Drivers
Equal-count quantile buckets lump high-penalty drivers together, causing the baseline GLM to severely underprice `BonusMalus 101–125` (€367 predicted vs. €797 actual) and `126+` (€394 vs. €725 actual):

![Baseline GLM Bonus-Malus Blindspot](visualisation_2/plots/baseline/baseline_bonus_malus_blindspot.png)

### 2. Spline-Guided Tariff Bands: Recovering Non-Linear Risk Structure
Using cubic B-splines (`SplineTransformer`) to inspect continuous risk curves before defining discrete underwriting bands lifted Normalized Gini by **+0.0241** over quantile binning and isolated the sharp risk drop between `18–21` and `22–25` drivers:

![Tariff Band Gini Lift](visualisation_2/plots/splines/tariff_band_lift.png)

![Driver Age Tariff Curve](visualisation_2/plots/splines/driver_age_tariff_curve.png)

### 3. Monotonic LightGBM vs. Tariff GLM: Tail Control & Double-Lift Validation
Enforcing a `+1` monotonicity constraint on `BonusMalus` ensures prices rise fairly as driving records worsen while taming the Tariff GLM's overshoot on `126+` policies (`€1,448` → `€1,071`). Ordering policies by the `LightGBM / GLM` quote ratio confirms that where the two models disagree most, actual claim costs track LightGBM:

![Monotonic LightGBM Penalty Guardrail](visualisation_2/plots/lgbm/monotonic_penalty_guardrail.png)

![Where LightGBM and GLM Disagree](visualisation_2/plots/lgbm/where_models_disagree.png)

---
## Setup & Usage

### 1. Environment Setup (Python 3.12)
```bash
git clone [https://github.com/](https://github.com/)<your-username>/pricing.git
cd pricing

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