import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.data_prep_01 import load_prep_data
from visualisation.baseline_glm_plots import run_all_baseline_plots
from visualisation_2.baseline_plots import plot_baseline_quantile_blindspot, plot_baseline_risk_separation

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder
from sklearn.linear_model import PoissonRegressor, GammaRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_tweedie_deviance

def build_preprocessor():
    '''Transforms continous non linear features into bins and one-hot encode categories.'''
    return ColumnTransformer(
        transformers=[
            ('driv_age_bins', KBinsDiscretizer(n_bins=10, encode='onehot', strategy='quantile'), ['DrivAge']),
            ('veh_age_bins', KBinsDiscretizer(n_bins=6, encode='onehot', strategy='quantile'), ['VehAge']),
            ('bm_bins', KBinsDiscretizer(n_bins=6, encode='onehot', strategy='quantile'), ['BonusMalus']),
            ('log_density', FunctionTransformer(np.log1p, feature_names_out='one-to-one'), ['Density']),
            (
                'cat',
                OneHotEncoder(handle_unknown='ignore', drop='first'),
                ['VehBrand', 'VehPower', 'VehGas', 'Region', 'Area'],
            ),
        ]
    )

def normalized_gini(y_true, y_pred, sample_weight):
    def _lorenz_gini(actual, pred, weight):
        order = np.argsort(pred)
        actual, weight = actual[order], weight[order]
        cum_weight = np.cumsum(weight) / np.sum(weight)
        cum_actual = np.cumsum(actual * weight) / np.sum(actual * weight)
        return 1.0 - 2.0 * np.trapezoid(cum_actual, cum_weight)
    
    return _lorenz_gini(y_true, y_pred, sample_weight) / _lorenz_gini(y_true, y_true, sample_weight)

def fit_2step_glm(train_df, test_df):
    # poisson frequency glm (all policies, weighted by exposure)
    freq_model = Pipeline([
        ('prep', build_preprocessor()),
        ('glm', PoissonRegressor(alpha=1e-4, max_iter=500)),
    ])
    freq_model.fit(
        train_df,
        train_df['Frequency'],
        glm__sample_weight=train_df['Exposure'],
    )
    
    # gamma severity glm (positive claims only, weighted by claim count)
    sev_train = train_df[train_df['SevClaimCount']>0].copy()
    sev_model = Pipeline([
        ('prep', build_preprocessor()),
        ('glm', GammaRegressor(alpha=1e-4, max_iter=500)),
    ])
    sev_model.fit(
        sev_train,
        sev_train['AvgSeverityCapped'],
        glm__sample_weight=sev_train['SevClaimCount']
    )
    
    # excess catastrophe load, computed on train_df to prevent test leakage (so capped excess isn't lost)
    excess_load_multiplier = (
        train_df['ClaimAmountTotal'].sum() / train_df['ClaimAmountCapped'].sum()
    )

    # predit pure premium on test set
    test_freq_pred = freq_model.predict(test_df)
    test_sev_attritional = sev_model.predict(test_df)
    test_sev_pred = test_sev_attritional * excess_load_multiplier
    test_pp_pred = test_freq_pred * test_sev_pred
    
    return excess_load_multiplier, test_pp_pred, freq_model, sev_model


if __name__ == '__main__': 
    # load cleaned, data
    train_df, test_df = load_prep_data()
    print(f'Train policies: {len(train_df):,} | Test policies: {len(test_df):,}')

    excess_load_multiplier, test_pp_pred, freq_model, sev_model = fit_2step_glm(train_df, test_df)

    print(f"Excess catastrophe load: {excess_load_multiplier:.4f}x")
    print(f"Predicted mean Pure Premium: EURO{np.average(test_pp_pred, weights=test_df['Exposure']):.2f}")
    print(f"Actual mean Pure Premium   : EURO{np.average(test_df['PurePremium'], weights=test_df['Exposure']):.2f}")
    print("Train actual mean PP:", np.average(train_df["PurePremium"], weights=train_df["Exposure"]))

    gini = normalized_gini(
        test_df['PurePremium'].values,
        test_pp_pred,
        test_df['Exposure'].values,
    )
    
    tweedie_dev = mean_tweedie_deviance(
        test_df['PurePremium'],
        test_pp_pred,
        sample_weight=test_df['Exposure'],
        power=1.5,
    )

    print(f'Out-of-Sample Normalised Gini: {gini:.4f}')
    print(f'Out-of-Sample Tweedie Deviance: {tweedie_dev:.2f}')

    run_all_baseline_plots(
        test_df=test_df,
        test_pp_pred=test_pp_pred,
        freq_model=freq_model,
        sev_model=sev_model,
        gini=gini,
        tweedie_dev=tweedie_dev,
        show=False,  # Set to False to save PNGs silently without pop-up windows
    )
    
    plot_baseline_risk_separation(
        df_test= test_df,
        pred_pp= test_pp_pred,
        gini_score=gini,
    )
    
    plot_baseline_quantile_blindspot(
        df_test=test_df,
        pred_pp=test_pp_pred,
    )