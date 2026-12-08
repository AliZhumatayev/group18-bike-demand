"""Week 2 feature functions and pipeline builders (identical to the Week 3 notebook).

The saved pipelines reference these functions by name (features.merge_weather_4, ...),
so this file must sit next to app.py for joblib.load to work.
"""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def merge_weather_4(X):
    X = X.copy()
    X["weathersit"] = X["weathersit"].clip(upper=3)  # level 4: 3 rows in train
    return X


def add_cyclic(X):
    X = X.copy()
    X["hr_sin"] = np.sin(2 * np.pi * X["hr"] / 24)
    X["hr_cos"] = np.cos(2 * np.pi * X["hr"] / 24)
    X["mnth_sin"] = np.sin(2 * np.pi * X["mnth"] / 12)
    X["mnth_cos"] = np.cos(2 * np.pi * X["mnth"] / 12)
    return X


def add_hr_workingday(X):
    X = X.copy()
    X["hr_wd"] = X["hr"] + 24 * X["workingday"]  # 0-23 non-working, 24-47 working day
    return X


def add_temp_squared(X):
    X = X.copy()
    X["temp_sq"] = X["temp"] ** 2
    return X


weather_num = ["temp", "atemp", "hum", "windspeed", "temp_sq"]
weather_cat = ["weathersit"]
calendar_num = ["yr", "holiday", "workingday", "hr_sin", "hr_cos", "mnth_sin", "mnth_cos"]
calendar_cat = ["season", "weekday", "hr_wd"]


def make_feature_engineering():
    return make_pipeline(
        FunctionTransformer(merge_weather_4),
        FunctionTransformer(add_cyclic),
        FunctionTransformer(add_hr_workingday),
        FunctionTransformer(add_temp_squared),
    )


def _num():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def _cat():
    return make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )


def make_preprocessing(selector):
    weather = ColumnTransformer([("num", _num(), weather_num), ("cat", _cat(), weather_cat)])
    calendar = make_pipeline(
        ColumnTransformer([("num", _num(), calendar_num), ("cat", _cat(), calendar_cat)]),
        selector,
    )
    return ColumnTransformer(
        [("weather", weather, weather_num + weather_cat),
         ("calendar", calendar, calendar_num + calendar_cat)]
    )


def log_target(model):
    return TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)


def make_model_pipeline(model):
    """The Week 2 pipeline with `model` as its last step."""
    return Pipeline([
        ("features", make_feature_engineering()),
        ("preprocessing", make_preprocessing(VarianceThreshold(threshold=0.0))),
        ("model", log_target(model)),
    ])


def make_calendar_pipeline(model):
    """Calendar-only version (no weather block), as in the research-question experiment."""
    calendar = make_pipeline(
        ColumnTransformer([("num", _num(), calendar_num), ("cat", _cat(), calendar_cat)]),
        VarianceThreshold(0.0),
    )
    return Pipeline([
        ("features", make_feature_engineering()),
        ("preprocessing", ColumnTransformer([("calendar", calendar, calendar_num + calendar_cat)])),
        ("model", log_target(model)),
    ])
