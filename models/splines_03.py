import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.data_prep_01 import load_prep_data
from models.baseline_glm_02 import normalized_gini
from visualisation.splines_plots import run_all_splines_plots
from visualisation_2.spline_plot import plot_driver_age_risk_curve, plot_model_ladder_summary, plot_bonus_malus_risk_curve

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer
from sklearn.linear_model import PoissonRegressor, GammaRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_tweedie_deviance

def build_tariff_preprocessor():
    return ColumnTransformer([
        ("log_density", FunctionTransformer(np.log1p, feature_names_out='one-to-one'), ["Density"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"),
         ["DrivAgeBand", "BonusMalusBand", "VehAgeBand",
          "VehBrand", "VehPower", "VehGas", "Region", "Area"]),
    ])

def add_tariff_bands(df):
    """Convert continuous features into clean, auditable actuarial tariff bands."""
    out = df.copy()
    out['DrivAgeBand'] = pd.cut(
        out["DrivAge"],
        bins=[17, 21, 25, 30, 40, 50, 65, 75, 120],
        labels=["18-21", "22-25", "26-30", "31-40", "41-50", "51-65", "66-75", "76+"],
    ).astype(str)
    out["BonusMalusBand"] = pd.cut(
        out["BonusMalus"],
        bins=[0, 50, 60, 75, 90, 100, 125, 300],
        labels=["50", "51-60", "61-75", "76-90", "91-100", "101-125", "126+"],
    ).astype(str)
    out["VehAgeBand"] = pd.cut(
        out["VehAge"],
        bins=[-1, 1, 5, 10, 15, 120],
        labels=["0-1", "2-5", "6-10", "11-15", "16+"],
    ).astype(str)
    return out

def fit_spline_model(train_df, test_df):
    # fit smooth spline frequency glm to inspect true curve shapes
    spline_prep = ColumnTransformer([
        ("driv_age_spline", SplineTransformer(n_knots=7, degree=3, include_bias=False), ["DrivAge"]),
        ("bm_spline", SplineTransformer(n_knots=6, degree=3, include_bias=False), ["BonusMalus"]),
        ("veh_age_spline", SplineTransformer(n_knots=5, degree=3, include_bias=False), ["VehAge"]),
        ("log_density", FunctionTransformer(np.log1p), ["Density"]),
        (
            "cat", 
            OneHotEncoder(handle_unknown="ignore", drop="first"),
            ["VehBrand", "VehPower", "VehGas", "Region", "Area"]
        ),
    ])
    
    spline_freq_model = Pipeline([
        ('prep', spline_prep),
        ('glm', PoissonRegressor(alpha=1e-4, max_iter=500)),
    ])
    spline_freq_model.fit(
        train_df,
        train_df['Frequency'],
        glm__sample_weight=train_df['Exposure'],
    )
    
    return spline_freq_model

def fit_tariff_2step_glm(train_df, test_df):
    """Fit the Tariff-Banded 2-Step GLM and return banded frames, models, and test predictions."""
    train_banded = add_tariff_bands(train_df)
    test_banded = add_tariff_bands(test_df)

    freq_tariff = Pipeline([
        ("prep", build_tariff_preprocessor()),
        ("glm", PoissonRegressor(alpha=1e-4, max_iter=500)),
    ])
    freq_tariff.fit(train_banded, train_banded["Frequency"], glm__sample_weight=train_banded["Exposure"])

    sev_train = train_banded[train_banded["SevClaimCount"] > 0]
    sev_tariff = Pipeline([
        ("prep", build_tariff_preprocessor()),
        ("glm", GammaRegressor(alpha=1e-4, max_iter=500)),
    ])
    sev_tariff.fit(sev_train, sev_train["AvgSeverityCapped"], glm__sample_weight=sev_train["SevClaimCount"])

    excess_load = train_df["ClaimAmountTotal"].sum() / train_df["ClaimAmountCapped"].sum()
    pp_tariff = freq_tariff.predict(test_banded) * sev_tariff.predict(test_banded) * excess_load

    return train_banded, test_banded, freq_tariff, sev_tariff, pp_tariff, excess_load

if __name__ == '__main__':
    # Load data
    train_df, test_df = load_prep_data()

    spline_freq_model = fit_spline_model(train_df, test_df)
    train_banded, test_banded, freq_tariff, sev_tariff, pp_tariff, excess_load = fit_tariff_2step_glm(train_df, test_df)

    gini = normalized_gini(test_df["PurePremium"].values, pp_tariff, test_df["Exposure"].values)
    dev = mean_tweedie_deviance(
        test_df["PurePremium"],
        pp_tariff,
        sample_weight=test_df["Exposure"],
        power=1.5,
    )

    print("\n=== STEP 3A: TARIFF-BANDED 2-STEP GLM ===")
    print(f"Out-of-Sample Normalized Gini  : {gini:.4f}")
    print(f"Out-of-Sample Tweedie Deviance : {dev:.2f}")
    print(f"Predicted Mean Pure Premium    : EURO{np.average(pp_tariff, weights=test_df['Exposure']):.2f}")
    print(f"Actual mean Pure Premium   : EURO{np.average(test_df['PurePremium'], weights=test_df['Exposure']):.2f}")

    run_all_splines_plots(
        train_df=train_df,
        test_banded=test_banded,
        spline_freq_model=spline_freq_model,
        freq_tariff=freq_tariff,
        sev_tariff=sev_tariff,
        pp_tariff=pp_tariff,
        gini=gini,
        dev=dev,
        add_tariff_bands_fn=add_tariff_bands,
        show=False,  # Set to False to save PNGs silently without pop-up windows
    )
    
    plot_model_ladder_summary()
    plot_driver_age_risk_curve(
        df_test=test_df,
        tariff_glm_pred_pp=pp_tariff
    )
    
    plot_bonus_malus_risk_curve(
        df_test=test_df,
        tariff_glm_pred_pp=pp_tariff
    )

