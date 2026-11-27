import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import GroupShuffleSplit

# max claim sit safely to the left og 50k cap line.
LARGE_LOSS_CAP = 50_000.0

def load_prep_data():
    # fetch frequency and severity
    freq = fetch_openml(data_id= 41214, as_frame= True, parser= 'auto').frame
    sev = fetch_openml(data_id= 41215, as_frame= True, parser= 'auto').frame
    
    freq['IDpol'] = freq['IDpol'].astype(int)
    sev['IDpol'] = sev['IDpol'].astype(int)
    sev['ClaimAmount'] = sev['ClaimAmount'].astype(float)
    # cap extreme claims before aggregation
    sev["ClaimAmountCapped"] = sev["ClaimAmount"].clip(upper=LARGE_LOSS_CAP)
    
    sev_agg = (
        sev.groupby('IDpol', as_index=False)
        .agg(
            ClaimAmountTotal = ('ClaimAmount', 'sum'),
            ClaimAmountCapped = ('ClaimAmountCapped', 'sum'),
            SevClaimCount = ('ClaimAmount', 'count'),
        )
    ) 
    
    df = freq.merge(sev_agg, on='IDpol', how='left')
    df["ClaimAmountTotal"] = df["ClaimAmountTotal"].fillna(0.0)
    df["ClaimAmountCapped"] = df["ClaimAmountCapped"].fillna(0.0)
    df["SevClaimCount"] = df["SevClaimCount"].fillna(0).astype(int)
    
    df["Exposure"] = df["Exposure"].astype(float).clip(upper=1.0)
    df["ClaimNb"] = df["ClaimNb"].astype(float).clip(upper=4.0)
    
    df["Frequency"] = df["SevClaimCount"] / df["Exposure"]
    # calculates the actual (observed) Pure Premium
    df["PurePremium"] = df["ClaimAmountTotal"] / df["Exposure"]
    df["AvgSeverityCapped"] = np.where(
        df["SevClaimCount"] > 0,
        df["ClaimAmountCapped"] / df["SevClaimCount"],
        0.0,
    )
    
    group_key = (
        df["Area"].astype(str) + "_" +
        df["VehBrand"].astype(str) + "_" +
        df["VehPower"].astype(str) + "_" +
        df["VehAge"].astype(str) + "_" +
        df["DrivAge"].astype(str) + "_" +
        df["Region"].astype(str)
    )
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=group_key))

    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    
if __name__ == "__main__":
    train_df, test_df = load_prep_data()
    print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")
    print(f"Overall frequency: {train_df['SevClaimCount'].sum() / train_df['Exposure'].sum():.4f}")