"""Preprocessing, models and evaluation for the ZameenLens project."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)
from xgboost import XGBRegressor

# ---- Feature sets -------------------------------------------------------
skew_A, plain_A = ['area_sqft'], ['bedrooms', 'baths', 'latitude', 'longitude', 'month_added']
cat_A = ['property_type', 'city', 'province_name', 'location']

skew_B = skew_A + ['density_1km', 'agency_listings']
plain_B = plain_A + ['has_agency']
cat_B = cat_A + ['micro_market', 'area_category']

FEATURE_SETS = {'A': (skew_A, plain_A, cat_A), 'B': (skew_B, plain_B, cat_B)}

# Features clipped to the training range for Ridge (it cannot handle extreme values)
RIDGE_CLIP = ['area_sqft', 'bedrooms', 'baths', 'density_1km', 'agency_listings']


def trim_outliers(train, test):
    """Trim price and area at the 1st/99th percentile (limits from train only)."""
    lo_a, hi_a = train['area_sqft'].quantile([0.01, 0.99])
    lo_p, hi_p = train['price'].quantile([0.01, 0.99])

    def trim(d):
        return d[d['area_sqft'].between(lo_a, hi_a) & d['price'].between(lo_p, hi_p)].copy()

    train_t, test_t = trim(train), trim(test)
    for d in (train_t, test_t):
        d['micro_market'] = d['micro_market'].astype(str)
    return train_t, test_t


def make_pre(skew, plain, cat):
    """Log+scale for skewed numbers, scale for others, one-hot for categories."""
    return ColumnTransformer([
        ('skew', Pipeline([('log', FunctionTransformer(np.log1p)),
                           ('sc', StandardScaler())]), skew),
        ('plain', StandardScaler(), plain),
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=20), cat),
    ])


def get_models():
    """The baseline and the five models with the parameters used in the project."""
    return {
        'Baseline (mean)': DummyRegressor(strategy='mean'),
        'Ridge': Ridge(alpha=1.0),
        'Decision Tree': DecisionTreeRegressor(max_depth=15, min_samples_leaf=5, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                               n_jobs=-1, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, max_depth=5,
                                                       subsample=0.8, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=8,
                                n_jobs=-1, random_state=42),
    }


def metrics(y_true, pred):
    """R2, MAE, RMSE (lakh PKR), MAPE and median APE (percent)."""
    ape = np.abs(pred - y_true) / y_true * 100
    return {'R2': r2_score(y_true, pred),
            'MAE_lakh': mean_absolute_error(y_true, pred) / 1e5,
            'RMSE_lakh': np.sqrt(mean_squared_error(y_true, pred)) / 1e5,
            'MAPE_%': mean_absolute_percentage_error(y_true, pred) * 100,
            'MedianAPE_%': float(np.median(ape))}


def compare_models(train_t, test_t, verbose=True):
    """Train every model on Set A and Set B and evaluate on the trimmed test set."""
    y_tr = np.log1p(train_t['price'])          # model predicts log price
    y_te = test_t['price'].values
    rows = []
    for set_name, (skew, plain, cat) in FEATURE_SETS.items():
        cols = skew + plain + cat
        for name, model in get_models().items():
            pipe = Pipeline([('pre', make_pre(skew, plain, cat)), ('model', model)])
            pipe.fit(train_t[cols], y_tr)

            X_te = test_t[cols].copy()
            if name == 'Ridge':  # clip features to the training range
                for c in RIDGE_CLIP:
                    if c in X_te.columns:
                        X_te[c] = X_te[c].clip(train_t[c].min(), train_t[c].max())

            pred = np.expm1(pipe.predict(X_te))
            rows.append({'Set': set_name, 'Model': name, **metrics(y_te, pred)})
            if verbose:
                print(set_name, name, 'done')
    return pd.DataFrame(rows).sort_values(['Set', 'R2'], ascending=[True, False]).reset_index(drop=True)
