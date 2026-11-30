import sys 
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import lightgbm as lgb

from data.data_prep_01 import load_prep_data
from models.baseline_glm_02 import normalized_gini
from models.splines_03 import build_tariff_preprocessor, fit_tariff_2step_glm
from visualisation.tweedie_lgbm_plots import run_all_benchmark_plots
from visualisation_2.tweedie_lgbm_plot import plot_plain_double_lift, plot_balance_calibration_effect, plot_lgbm_feature_importance_plain, plot_lgbm_monotonic_bonus_malus

from sklearn.linear_model import TweedieRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_tweedie_deviance

def prep_lgbm_features(train_df, test_df):
    num_col = ['DrivAge', 'BonusMalus', 'VehAge', 'Density']
    cat_col = ['VehBrand', 'VehPower', 'VehGas', 'Region', 'Area']
    all_col = num_col + cat_col
    
    X_train = train_df[all_col].copy()
    X_test = test_df[all_col].copy()
    
    for col in cat_col:
        cats = pd.Categorical(train_df[col].astype(str)).categories
        X_train[col] = pd.Categorical(train_df[col].astype(str), categories=cats)
        X_test[col] = pd.Categorical(test_df[col].astype(str), categories=cats)
        
    return X_train, X_test

train_df, test_df = load_prep_data()

y_train_pp_capped = train_df['ClaimAmountCapped'].values / train_df['Exposure'].values
w_train = train_df['Exposure'].values
y_test_pp = test_df['PurePremium'].values
w_test = test_df['Exposure'].values

train_banded, test_banded, freq_glm, sev_glm, pp_2step, excess_load = fit_tariff_2step_glm(train_df, test_df)

tweedie_glm = Pipeline([
    ('prep', build_tariff_preprocessor()),
    ('glm', TweedieRegressor(power=1.5, alpha=1e-4, link='log', max_iter=1000)),
])

tweedie_glm.fit(train_banded, y_train_pp_capped, glm__sample_weight=w_train)
pp_tweedie_glm = tweedie_glm.predict(test_banded) * excess_load

X_train_lgbm, X_test_lgbm = prep_lgbm_features(train_df, test_df)

monotone_constraints = [0, 1, 0, 0, 0, 0, 0, 0, 0]

lgbm_params = dict(
    objective="tweedie",
    tweedie_variance_power=1.5,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    monotone_constraints=monotone_constraints,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

train_group_key = (
    train_df["Area"].astype(str) + "_" +
    train_df["VehBrand"].astype(str) + "_" +
    train_df["VehPower"].astype(str) + "_" +
    train_df["VehAge"].astype(str) + "_" +
    train_df["DrivAge"].astype(str) + "_" +
    train_df["Region"].astype(str)
)

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tr_idx, val_idx = next(gss.split(X_train_lgbm, groups=train_group_key))
lgbm_cv = lgb.LGBMRegressor(n_estimators=1500, **lgbm_params)
lgbm_cv.fit(
    X_train_lgbm.iloc[tr_idx],
    y_train_pp_capped[tr_idx],
    sample_weight=w_train[tr_idx],
    eval_X=X_train_lgbm.iloc[val_idx],
    eval_y=y_train_pp_capped[val_idx],
    eval_sample_weight=[w_train[val_idx]],
    eval_metric='tweedie',
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)
best_iter = lgbm_cv.best_iteration_
print(f'LightGBM early-stopping optimal trees: {best_iter}')

lgbm_final = lgb.LGBMRegressor(n_estimators=best_iter, **lgbm_params)
lgbm_final.fit(X_train_lgbm, y_train_pp_capped, sample_weight=w_train)

# pp_lgbm = lgbm_final.predict(X_test_lgbm) * excess_load
train_pred_capped = lgbm_final.predict(X_train_lgbm)
lgbm_balance_factor = train_df["ClaimAmountTotal"].sum() / np.sum(train_pred_capped * w_train)

uncalibrated_pred = lgbm_final.predict(X_test_lgbm)
pp_lgbm = uncalibrated_pred * lgbm_balance_factor

preds_dict = {
    "Tariff 2-Step GLM": pp_2step,
    "1-Step Tweedie GLM": pp_tweedie_glm,
    "Monotonic LightGBM": pp_lgbm,
}

rows = []
for name, pred in preds_dict.items():
    rows.append({
        "Model": name,
        "NormGini": normalized_gini(y_test_pp, pred, w_test),
        "TweedieDev": mean_tweedie_deviance(y_test_pp, pred, sample_weight=w_test, power=1.5),
        "PredMeanPP": np.average(pred, weights=w_test),
        "ActualMeanPP": np.average(y_test_pp, weights=w_test),
    })
    
metrics_df = pd.DataFrame(rows).set_index("Model")

print("\n=== OUT-OF-SAMPLE BENCHMARK SUMMARY ===")
print(metrics_df.to_string(float_format=lambda x: f"{x:.4f}"))

run_all_benchmark_plots(
    test_banded=test_banded,
    preds_dict=preds_dict,
    metrics_df=metrics_df,
    lgbm_model=lgbm_final,
    X_train_lgbm=X_train_lgbm,
    excess_load=lgbm_balance_factor,
    show=False,
)

plot_balance_calibration_effect(
    uncalibrated_pred_pp=uncalibrated_pred,
    calibrated_pred_pp=pp_lgbm,
)
plot_plain_double_lift(
    df_test=test_df,
    glm_pred_pp=preds_dict['Tariff 2-Step GLM'],
    lgbm_pred_pp=preds_dict['Monotonic LightGBM']
)
plot_lgbm_monotonic_bonus_malus(
    df_test=test_df,
    glm_pred_pp=preds_dict['Tariff 2-Step GLM'],
    lgbm_pred_pp=preds_dict['Monotonic LightGBM'],
)
plot_lgbm_feature_importance_plain(
    model=lgbm_final,
    feature_names=['DrivAge', 'BonusMalus', 'VehAge', 'Density', 'VehBrand', 'VehPower', 'VehGas', 'Region', 'Area']
)