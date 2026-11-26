import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

freq = fetch_openml(data_id=41214, as_frame=True, parser='auto').frame
sev = fetch_openml(data_id= 41215, as_frame= True, parser= 'auto').frame

freq["IDpol"] = freq["IDpol"].astype(int)
sev["IDpol"] = sev["IDpol"].astype(int)
sev["ClaimAmount"] = sev["ClaimAmount"].astype(float)

print("\n=== FREQ TABLE ===")
print("Shape:", freq.shape)
print(freq.head())
print("\nSummary stats (numeric):")
print(freq.describe().T[["count", "mean", "std", "min", "50%", "max"]])

print("\n=== SEV TABLE ===")
print("Shape:", sev.shape)
print(sev.head())
print("\nClaimAmount percentiles (€):")
print(sev["ClaimAmount"].quantile([0.01, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0]))

print("\n=== ACTUARIAL DATA QUALITY CHECKS ===")
zero_claim_pct = (freq["ClaimNb"] == 0).mean() * 100
exp_gt_1 = (freq["Exposure"] > 1.0).sum()
claims_gt_4 = (freq["ClaimNb"] > 4).sum()

freq_pos_ids = set(freq.loc[freq["ClaimNb"] > 0, "IDpol"])
sev_ids = set(sev["IDpol"])
missing_sev = len(freq_pos_ids - sev_ids)  
extra_sev = len(sev_ids - set(freq["IDpol"]))  

print(f"1. Zero-claim policies            : {zero_claim_pct:.2f}%")
print(f"2. Policies with Exposure > 1.0   : {exp_gt_1:,} (max = {freq['Exposure'].max():.2f})")
print(f"3. Policies with ClaimNb > 4      : {claims_gt_4:,} (max = {freq['ClaimNb'].max():.0f})")
print(f"4. Policies with ClaimNb>0 but NO severity record : {missing_sev:,}")
print(f"   Severity IDs not found in freq table           : {extra_sev:,}")
print(f"   Missing values in freq table                   : {freq.isna().sum().sum()}")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

age_bins = pd.cut(freq["DrivAge"], bins=[17, 21, 25, 30, 40, 50, 60, 70, 80, 100])
age_summary = freq.groupby(age_bins, observed=False).agg(
    claims=("ClaimNb", "sum"),
    exposure=("Exposure", "sum"),
)
age_summary["freq"] = age_summary["claims"] / age_summary["exposure"]
age_summary["freq"].plot(kind="bar", ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title("Empirical Claim Frequency by Driver Age")
axes[0, 0].set_ylabel("Claims per Policy-Year")
axes[0, 0].tick_params(axis="x", rotation=45)

bm_bins = pd.cut(freq["BonusMalus"], bins=[49, 50, 60, 75, 90, 100, 125, 250])
bm_summary = freq.groupby(bm_bins, observed=False).agg(
    claims=("ClaimNb", "sum"),
    exposure=("Exposure", "sum"),
)
bm_summary["freq"] = bm_summary["claims"] / bm_summary["exposure"]
bm_summary["freq"].plot(kind="bar", ax=axes[0, 1], color="darkorange")
axes[0, 1].set_title("Empirical Claim Frequency by Bonus-Malus")
axes[0, 1].set_ylabel("Claims per Policy-Year")
axes[0, 1].tick_params(axis="x", rotation=45)

freq["Exposure"].clip(upper=1.2).hist(bins=40, ax=axes[1, 0], color="teal", edgecolor="white")
axes[1, 0].set_title("Policy Exposure Distribution (Years)")
axes[1, 0].set_xlabel("Exposure (Years)")
axes[1, 0].set_ylabel("Policy Count")

np.log10(sev["ClaimAmount"]).hist(bins=50, ax=axes[1, 1], color="crimson", edgecolor="white")
axes[1, 1].axvline(np.log10(50_000), color="black", linestyle="--", label="€50k Cap")
axes[1, 1].set_title("Log10 Claim Severity Distribution (€)")
axes[1, 1].set_xlabel("log10(ClaimAmount)  [3 = €1k, 4 = €10k, 5 = €100k]")
axes[1, 1].legend()

plt.tight_layout()
plt.show()
