"""Week 4: final models for the app, ablation study and error analysis.

Same data, split, pipeline, CV protocol and XGBoost parameters as the Week 3 notebook.
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

sys.path.insert(0, "app")
import features as F  # noqa: E402

XGB_THREADS = 4
BEST = {"subsample": 0.7, "reg_lambda": 10, "n_estimators": 841, "min_child_weight": 1,
        "max_depth": 3, "learning_rate": 0.1, "colsample_bytree": 0.5}
CAL = {"subsample": 0.7, "reg_lambda": 0.1, "n_estimators": 300, "min_child_weight": 1,
       "max_depth": 3, "learning_rate": 0.3, "colsample_bytree": 1.0}  # tuned calendar-only (W3 §9)

# ---------------- data and split (Week 3, section 0) ----------------
df = pd.read_csv("data/hour.csv")
timestamps = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
n_train = int(len(df) * 0.8)
train_set, test_set = df.iloc[:n_train], df.iloc[n_train:]
X_train, y_train = train_set.drop(columns=["cnt"]), train_set["cnt"]
X_test, y_test = test_set.drop(columns=["cnt"]), test_set["cnt"]

tscv = TimeSeriesSplit(n_splits=5, test_size=1000)
scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error",
           "R2": "r2", "MAPE": "neg_mean_absolute_percentage_error"}


def xgb(**params):
    return XGBRegressor(random_state=42, n_jobs=XGB_THREADS, **params)


def evaluate(pipe):
    res = cross_validate(pipe, X_train, y_train, cv=tscv, scoring=scoring, n_jobs=1)
    cv = {m: (res["test_" + m].mean() if m == "R2" else -res["test_" + m].mean()) for m in scoring}
    cv["MAPE"] *= 100
    fitted = clone(pipe).fit(X_train, y_train)
    pred = fitted.predict(X_test)
    test = {"MAE": mean_absolute_error(y_test, pred), "RMSE": root_mean_squared_error(y_test, pred),
            "R2": r2_score(y_test, pred), "MAPE": 100 * mean_absolute_percentage_error(y_test, pred)}
    return cv, test, fitted, pred


# ---------------- ablation pipelines ----------------
def no_selection(model):
    return Pipeline([("features", F.make_feature_engineering()),
                     ("preprocessing", F.make_preprocessing("passthrough")),
                     ("model", F.log_target(model))])


def no_engineering(model):
    """Original columns only: no sin/cos, no hour x working-day label, no temp^2."""
    w_num, w_cat = ["temp", "atemp", "hum", "windspeed"], ["weathersit"]
    c_num, c_cat = ["yr", "holiday", "workingday", "hr", "mnth"], ["season", "weekday"]
    weather = ColumnTransformer([("num", F._num(), w_num), ("cat", F._cat(), w_cat)])
    calendar = make_pipeline(ColumnTransformer([("num", F._num(), c_num), ("cat", F._cat(), c_cat)]),
                             VarianceThreshold(0.0))
    return Pipeline([("features", make_pipeline(FunctionTransformer(F.merge_weather_4))),
                     ("preprocessing", ColumnTransformer([("weather", weather, w_num + w_cat),
                                                          ("calendar", calendar, c_num + c_cat)])),
                     ("model", F.log_target(model))])


def no_log_target(model):
    pipe = F.make_model_pipeline(model)
    pipe.steps[-1] = ("model", model)
    return pipe


configs = {
    "Full pipeline (XGBoost, early stopping)": F.make_model_pipeline(xgb(**BEST)),
    "No feature selection (VarianceThreshold removed)": no_selection(xgb(**BEST)),
    "No engineered features (original columns only)": no_engineering(xgb(**BEST)),
    "No log1p target transform": no_log_target(xgb(**BEST)),
    "No weather block (calendar only)": F.make_calendar_pipeline(xgb(**BEST)),
    "No early stopping (1,000 trees)": F.make_model_pipeline(xgb(**{**BEST, "n_estimators": 1000})),
    "Default hyperparameters (no tuning)": F.make_model_pipeline(xgb()),
}

ablation, preds = {}, {}
for name, pipe in configs.items():
    t0 = time.time()
    cv, test, fitted, pred = evaluate(pipe)
    n_cols = fitted[:-1].transform(X_train.iloc[:5]).shape[1]
    ablation[name] = {"cv": cv, "test": test, "n_columns": int(n_cols)}
    preds[name] = pred
    print(f"{name:52s} cols {n_cols:3d} | CV MAE {cv['MAE']:6.2f} RMSE {cv['RMSE']:6.2f} R2 {cv['R2']:.3f} "
          f"MAPE {cv['MAPE']:5.1f} | test MAE {test['MAE']:6.2f} RMSE {test['RMSE']:6.2f} "
          f"R2 {test['R2']:.3f} MAPE {test['MAPE']:5.1f} | {time.time() - t0:.0f}s", flush=True)
    if name.startswith("Full"):
        full_model = fitted

# ---------------- models for the app ----------------
cal_model = F.make_calendar_pipeline(xgb(**CAL)).fit(X_train, y_train)
cal_pred = cal_model.predict(X_test)
print("calendar-only (own tuning) hold-out MAE %.2f" % mean_absolute_error(y_test, cal_pred))
joblib.dump(full_model, "app/model_full.joblib", compress=3)
joblib.dump(cal_model, "app/model_calendar.joblib", compress=3)

# ---------------- error analysis (hold-out, full model) ----------------
pred = preds["Full pipeline (XGBoost, early stopping)"]
e = test_set[["dteday", "hr", "workingday", "holiday", "weathersit", "mnth", "weekday"]].copy()
e["ts"] = timestamps.iloc[n_train:].values
e["actual"], e["pred"] = y_test.values, pred
e["res"] = e["actual"] - e["pred"]
e["abs"] = e["res"].abs()
out = {"bias": e["res"].mean(), "mae": e["abs"].mean(),
       "share_over_100": 100 * (e["abs"] > 100).mean(),
       "share_under_pred": 100 * (e["res"] > 0).mean()}

# share of the total absolute error carried by the worst 10 % of hours
s = e["abs"].sort_values(ascending=False)
out["top10pct_hours_error_share"] = 100 * s.iloc[: len(s) // 10].sum() / s.sum()

# by demand level
e["level"] = pd.qcut(e["actual"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
lvl = e.groupby("level", observed=True).agg(n=("abs", "size"), mae=("abs", "mean"), bias=("res", "mean"),
                                           mean_actual=("actual", "mean"))
lvl["rel_mae_%"] = 100 * lvl["mae"] / lvl["mean_actual"]
out["by_level"] = lvl.round(2).reset_index().to_dict("records")

# by time band and day type
band = pd.cut(e["hr"], [-1, 5, 9, 15, 19, 23], labels=["night 0-5", "morning 6-9", "midday 10-15",
                                                     "evening 16-19", "late 20-23"])
e["band"] = band
tb = e.groupby(["workingday", "band"], observed=True).agg(n=("abs", "size"), mae=("abs", "mean"),
                                                         bias=("res", "mean"), mean_actual=("actual", "mean"))
out["by_band"] = tb.round(2).reset_index().to_dict("records")

# by weather and by month
out["by_weather"] = e.groupby("weathersit").agg(n=("abs", "size"), mae=("abs", "mean"), bias=("res", "mean"),
                                                mean_actual=("actual", "mean")).round(2).reset_index().to_dict("records")
out["by_month"] = e.groupby("mnth").agg(n=("abs", "size"), mae=("abs", "mean"), bias=("res", "mean"),
                                        mean_actual=("actual", "mean")).round(2).reset_index().to_dict("records")

# rain in the previous 2 hours while the current hour is not coded as rain
ws = pd.Series(df["weathersit"].values, index=timestamps)
grid = ws.reindex(pd.date_range(timestamps.min(), timestamps.max(), freq="h"))
rain_prev = ((grid.shift(1) >= 3) | (grid.shift(2) >= 3)).reindex(e["ts"]).values
e["after_rain"] = rain_prev & (e["weathersit"] < 3)
grp = e[e["weathersit"] < 3].groupby("after_rain").agg(n=("abs", "size"), mae=("abs", "mean"),
                                                       bias=("res", "mean"), mean_actual=("actual", "mean"))
grp["rel_mae_%"] = 100 * grp["mae"] / grp["mean_actual"]
out["after_rain"] = grp.round(2).reset_index().to_dict("records")

# daily view: worst days
day = e.groupby("dteday").agg(mae=("abs", "mean"), bias=("res", "mean"), actual=("actual", "sum"),
                              pred=("pred", "sum"), workingday=("workingday", "first"),
                              holiday=("holiday", "first"), weekday=("weekday", "first"),
                              max_ws=("weathersit", "max"))
out["n_days"] = int(len(day))
out["worst_days"] = day.sort_values("mae", ascending=False).head(10).round(1).reset_index().to_dict("records")
# special days: public holidays and bridge days in the hold-out
special = ["2012-09-03", "2012-10-08", "2012-11-12", "2012-11-22", "2012-11-23", "2012-12-24",
           "2012-12-25", "2012-12-26", "2012-12-27", "2012-12-28", "2012-12-31"]
is_special = e["dteday"].isin(special)
out["special_days"] = {"n_hours": int(is_special.sum()), "mae": e.loc[is_special, "abs"].mean(),
                       "bias": e.loc[is_special, "res"].mean(), "mae_other": e.loc[~is_special, "abs"].mean(),
                       "share_of_total_error_%": 100 * e.loc[is_special, "abs"].sum() / e["abs"].sum(),
                       "share_of_hours_%": 100 * is_special.mean()}

# growth: mean demand per month, 2011 vs 2012 (explains under-prediction)
mm = df.assign(yr=df["yr"]).groupby(["yr", "mnth"])["cnt"].mean().unstack(0)
out["monthly_mean_2011_2012"] = mm.round(1).reset_index().to_dict("records")

json.dump({"ablation": ablation, "errors": out}, open("w4_results.json", "w"), indent=1, default=float)
e.to_csv("holdout_errors.csv", index=False)
print(json.dumps(out, indent=1, default=float)[:6000])
