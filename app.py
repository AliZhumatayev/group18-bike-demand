"""Group 18 - hourly bike-rental demand with and without weather (Streamlit app).

Model: Week 3 final pipeline (Week 2 feature engineering + XGBoost, log1p target), trained on
Capital Bikeshare data, Jan 2011 - Aug 2012. Weather can come from the dataset (2011-2012), from a
live forecast for Washington DC (Open-Meteo, next 7 days) or from manual input. SHAP explains every prediction.
"""
import datetime as dt
from zoneinfo import ZoneInfo

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import threading  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402
from pandas.tseries.holiday import USFederalHolidayCalendar  # noqa: E402

import features  # noqa: E402,F401  (the saved pipelines call functions from this module)

st.set_page_config(page_title="Bike demand forecast · Group 18", page_icon="🚲", layout="wide")

DC_LAT, DC_LON, DC_TZ = 38.9072, -77.0369, "America/New_York"
FIRST_DAY, LAST_DATA_DAY = dt.date(2011, 1, 1), dt.date(2012, 12, 31)
HOLDOUT_START = pd.Timestamp("2012-08-07 12:00")
WEATHER = {1: "Clear or partly cloudy", 2: "Mist or cloudy", 3: "Light rain or light snow",
           4: "Heavy rain, storm or snow"}
DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
SEASONS = {1: "winter", 2: "spring", 3: "summer", 4: "autumn"}
SRC_DATA, SRC_LIVE, SRC_MANUAL = ("Recorded weather of that hour (dataset)",
                                  "Live forecast for Washington DC (Open-Meteo)", "Manual input")


@st.cache_resource
def load():
    full = joblib.load("model_full.joblib")
    calendar_only = joblib.load("model_calendar.joblib")
    explainer = shap.TreeExplainer(full.named_steps["model"].regressor_)
    names = [n.split("__")[-1] for n in full.named_steps["preprocessing"].get_feature_names_out()]
    data = pd.read_csv("hour_data.csv")
    data["ts"] = pd.to_datetime(data["dteday"]) + pd.to_timedelta(data["hr"], unit="h")
    return full, calendar_only, explainer, names, data.set_index("ts")


full, calendar_only, explainer, feature_names, data = load()


@st.cache_resource
def plot_lock():
    return threading.Lock()


@st.cache_data
def federal_holidays(year):
    return set(USFederalHolidayCalendar().holidays(f"{year}-01-01", f"{year}-12-31").date)


def season_of(day):  # season boundaries as in the dataset
    md = (day.month, day.day)
    if md >= (12, 21) or md < (3, 21):
        return 1
    return 2 if md < (6, 21) else (3 if md < (9, 23) else 4)


def calendar_for(day):
    """Calendar features: from the dataset for 2011-2012, computed from the date afterwards."""
    if day <= LAST_DATA_DAY:
        row = data[data["dteday"] == day.isoformat()].iloc[0]
        return {k: int(row[k]) for k in ["season", "yr", "mnth", "holiday", "weekday", "workingday"]}
    weekday = (day.weekday() + 1) % 7  # dataset: 0 = Sunday
    holiday = int(day in federal_holidays(day.year))
    return {"season": season_of(day), "yr": 1,  # the model knows 2011 (0) and 2012 (1) only
            "mnth": day.month, "holiday": holiday, "weekday": weekday,
            "workingday": int(weekday in range(1, 6) and not holiday)}


def wmo_to_weathersit(code):
    """Open-Meteo WMO weather code -> the dataset's four weather situations."""
    if code in (0, 1, 2):
        return 1
    if code in (3, 45, 48):
        return 2
    if code in (63, 65, 67, 75, 81, 82, 86, 95, 96, 99):
        return 4
    return 3  # drizzle, light rain, light snow, light showers


@st.cache_data(ttl=1800, show_spinner="Loading the weather forecast for Washington DC ...")
def dc_forecast():
    resp = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
        "latitude": DC_LAT, "longitude": DC_LON, "timezone": DC_TZ, "forecast_days": 7,
        "hourly": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code"})
    resp.raise_for_status()
    h = resp.json()["hourly"]
    return pd.DataFrame({"weathersit": [wmo_to_weathersit(c) for c in h["weather_code"]],
                         "temp_c": h["temperature_2m"], "atemp_c": h["apparent_temperature"],
                         "hum_pct": h["relative_humidity_2m"], "wind_kmh": h["wind_speed_10m"]},
                        index=pd.to_datetime(h["time"]))


def recorded_weather(day):
    d = data[data["dteday"] == day.isoformat()]
    return pd.DataFrame({"weathersit": d["weathersit"].values, "temp_c": d["temp"].values * 41,
                         "atemp_c": d["atemp"].values * 50, "hum_pct": d["hum"].values * 100,
                         "wind_kmh": d["windspeed"].values * 67}, index=d["hr"].values)


def make_rows(day, weather):
    """Raw rows in the format of hour.csv; `weather` is indexed by hour (0-23)."""
    cal = calendar_for(day)
    return pd.DataFrame({
        "instant": 0, "dteday": day.isoformat(), **{k: v for k, v in cal.items()},
        "hr": weather.index.astype(int), "weathersit": weather["weathersit"].astype(int).values,
        "temp": (weather["temp_c"].values / 41).clip(0, 1), "atemp": (weather["atemp_c"].values / 50).clip(0, 1),
        "hum": (weather["hum_pct"].values / 100).clip(0, 1), "windspeed": (weather["wind_kmh"].values / 67).clip(0, 1),
        "casual": 0, "registered": 0,
    })


def label(name):
    if name.startswith("hr_wd_"):
        h = int(name[6:])
        return f"{h % 24:02d}:00 on a {'working' if h >= 24 else 'non-working'} day"
    if name.startswith("weathersit_"):
        return f"weather: {WEATHER[int(float(name.split('_')[1]))].lower()}"
    if name.startswith("weekday_"):
        return DAYS[int(float(name.split("_")[1]))]
    if name.startswith("season_"):
        return f"season: {SEASONS[int(float(name.split('_')[1]))]}"
    return {"hr_sin": "time of day (sin)", "hr_cos": "time of day (cos)", "mnth_sin": "month (sin)",
            "mnth_cos": "month (cos)", "yr": "year 2012 (system growth)", "temp": "temperature",
            "atemp": "feels-like temperature", "temp_sq": "temperature squared", "hum": "humidity",
            "windspeed": "wind speed", "holiday": "public holiday", "workingday": "working day"}.get(name, name)


# ---------------- sidebar: user input ----------------
today_dc = dt.datetime.now(ZoneInfo(DC_TZ)).date()
st.sidebar.header("1. When?")
day = st.sidebar.date_input("Date (Washington DC)", today_dc, min_value=FIRST_DAY,
                            max_value=today_dc + dt.timedelta(days=6))
hour = st.sidebar.slider("Hour", 0, 23, 17, format="%d:00")

st.sidebar.header("2. Weather for that hour")
if day <= LAST_DATA_DAY:
    sources = [SRC_DATA, SRC_MANUAL]
elif day >= today_dc:
    sources = [SRC_LIVE, SRC_MANUAL]
else:
    sources = [SRC_MANUAL]
source = st.sidebar.radio("Source of the weather", sources)

weather_day, note = None, None
if source == SRC_DATA:
    weather_day = recorded_weather(day)
    if hour not in weather_day.index:
        note = "This hour is missing in the dataset (no rentals recorded or a system outage); enter the weather manually."
        weather_day, source = None, SRC_MANUAL
elif source == SRC_LIVE:
    try:
        fc = dc_forecast()
        part = fc[fc.index.normalize() == pd.Timestamp(day)]
        weather_day = part.set_axis(part.index.hour)
        if hour not in weather_day.index:
            raise ValueError("hour not in forecast")
    except Exception:  # no internet or API problem: fall back to manual input
        note = "The live forecast is not available right now; enter the weather manually."
        weather_day, source = None, SRC_MANUAL

if source == SRC_MANUAL:
    ws = st.sidebar.selectbox("Weather", list(WEATHER), format_func=WEATHER.get)
    t = st.sidebar.slider("Temperature, °C", -8.0, 39.0, 20.0, 0.5)
    at = st.sidebar.slider("Feels-like temperature, °C", -16.0, 50.0, 20.0, 0.5)
    hu = st.sidebar.slider("Humidity, %", 0, 100, 60)
    wi = st.sidebar.slider("Wind speed, km/h", 0.0, 57.0, 12.0, 0.5)
    weather_day = pd.DataFrame({"weathersit": ws, "temp_c": t, "atemp_c": at, "hum_pct": hu, "wind_kmh": wi},
                               index=range(24))
w = weather_day.loc[hour]
if source != SRC_MANUAL:
    st.sidebar.markdown(f"**{WEATHER[int(w.weathersit)]}**  \n{w.temp_c:.1f} °C (feels like {w.atemp_c:.1f} °C)  \n"
                        f"humidity {w.hum_pct:.0f} %, wind {w.wind_kmh:.0f} km/h")

# ---------------- prediction ----------------
row = make_rows(day, weather_day.loc[[hour]])
pred_full = float(full.predict(row)[0])
pred_cal = float(calendar_only.predict(row)[0])
cal = calendar_for(day)
day_type = "public holiday" if cal["holiday"] else ("working day" if cal["workingday"] else "weekend")
ts = pd.Timestamp(day) + pd.Timedelta(hours=hour)
actual = int(data.loc[ts, "cnt"]) if ts in data.index else None

st.title("🚲 How many bikes will be rented this hour?")
st.caption("Group 18 · MSc Machine Learning · Capital Bikeshare (Washington DC), UCI Bike Sharing data. "
           "Model: Week 2 feature pipeline + XGBoost (log target), trained on Jan 2011 - Aug 2012.")
st.write(f"**{DAYS[cal['weekday']]}, {day:%d %B %Y}, {hour:02d}:00** · {day_type} · "
         f"{WEATHER[int(w.weathersit)].lower()}, {w.temp_c:.0f} °C, humidity {w.hum_pct:.0f} %, "
         f"wind {w.wind_kmh:.0f} km/h · weather source: {source.split(' (')[0].lower()}")
if note:
    st.warning(note)
if day > LAST_DATA_DAY:
    st.info("The model was trained on Capital Bikeshare data from 2011-2012. For later dates it uses the 2012 "
            "demand level (year = 2012): the daily pattern and the effect of the weather are what the model "
            "learned, but the absolute number of rentals of today's system may differ.")

Z = full[:-1].transform(row)
sv = explainer(Z)
weather_cols = [i for i, n in enumerate(feature_names)
                if n.split("_")[0] in ("temp", "atemp", "hum", "windspeed", "weathersit")]
weather_factor = float(np.exp(sv.values[0][weather_cols].sum()))
weather_bikes = pred_full - pred_full / weather_factor

cols = st.columns(4 if actual is not None else 3)
cols[0].metric("Forecast with weather (bikes/hour)", f"{pred_full:.0f}",
               f"{pred_full - pred_cal:+.0f} vs calendar-only model")
cols[1].metric("Calendar-only model (bikes/hour)", f"{pred_cal:.0f}")
cols[2].metric("Weather effect inside the model (SHAP)", f"×{weather_factor:.2f}",
               f"{weather_bikes:+.0f} vs average weather")
if actual is not None:
    cols[3].metric("Actually rented (dataset)", f"{actual}", f"model error {pred_full - actual:+.0f}",
                   delta_color="off")
    seen = "was **never seen** by the model (hold-out test period)" if ts >= HOLDOUT_START else \
        "was part of the **training** period"
    st.caption(f"This hour {seen}. Typical error on the hold-out (Aug-Dec 2012): about ±41 bikes/hour (MAE).")
else:
        st.caption("Typical error of the model on unseen months (Aug-Dec 2012): about ±41 bikes/hour (MAE). "
               "The first difference compares two separate models (our research question); the SHAP effect "
               "compares this weather with average weather inside the same model, so the two numbers differ.")

# ---------------- SHAP explanation ----------------
st.subheader("Why this number? SHAP explanation")
engineered = full.named_steps["features"].transform(row)
shown = Z[0].copy()
for i, name in enumerate(feature_names):  # show real values, not standardised ones
    if name in engineered.columns:
        shown[i] = engineered[name].iloc[0]
exp = shap.Explanation(values=sv.values[0], base_values=float(sv.base_values[0]), data=shown,
                       feature_names=[label(n) for n in feature_names])
left, right = st.columns([3, 2])
with left:
    try:  # pyplot is global state: one plot at a time across all sessions of the server
        with plot_lock():
            plt.close("all")
            plt.figure(figsize=(7, 5))
            shap.plots.waterfall(exp, max_display=10, show=False)
            fig = plt.gcf()
            plt.title("Contributions on the log scale (log1p of bikes/hour)", fontsize=10)
            st.pyplot(fig)
            plt.close(fig)
    except Exception:  # fallback without pyplot: a plain bar chart of the 10 largest contributions
        plt.close("all")
        top = np.argsort(-np.abs(exp.values))[:10][::-1]
        fig = Figure(figsize=(7, 5))
        ax = fig.subplots()
        ax.barh([exp.feature_names[i] for i in top], exp.values[top],
                color=["#ff0051" if exp.values[i] > 0 else "#008bfb" for i in top])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("SHAP value (log1p scale): + raises, - lowers the forecast")
        fig.tight_layout()
        st.pyplot(fig)
with right:
    st.markdown(f"The model starts from an **average hour ≈ {np.expm1(exp.base_values):.0f} bikes** and multiplies "
                "it by the effect of each feature (SHAP values are on the log scale, so +0.69 ≈ ×2).")
    for i in np.argsort(-np.abs(exp.values))[:5]:
        factor = np.exp(exp.values[i])
        st.markdown(f"- **{exp.feature_names[i]}** {'raises' if factor >= 1 else 'lowers'} the forecast "
                    f"**×{factor:.2f}**")
    st.markdown(f"All weather inputs together: **×{weather_factor:.2f}** for this hour "
                f"(about {weather_bikes:+.0f} bikes relative to average weather conditions).")

# ---------------- the whole day ----------------
title = {SRC_DATA: "The whole day with the recorded weather of every hour",
         SRC_LIVE: "The whole day with the hourly weather forecast",
         SRC_MANUAL: "The whole day with the same weather"}[source]
st.subheader(title)
rows_day = make_rows(day, weather_day)
day_df = pd.DataFrame({"with weather": full.predict(rows_day), "calendar only": calendar_only.predict(rows_day)},
                      index=pd.Index(rows_day["hr"].values, name="hour"))
if day <= LAST_DATA_DAY:
    rec = data[data["dteday"] == day.isoformat()].set_index("hr")["cnt"]
    day_df["actually rented"] = rec.reindex(day_df.index)
st.line_chart(day_df)

with st.expander("About the model and its limits"):
    st.markdown(
        "- **Research question:** do weather inputs reduce the hourly error by at least 20 % compared with a "
        "calendar-only model? With forecast-like noise the gain was 21.2 % (95 % CI 14.4-26.8 %): positive, "
        "but inconclusive with respect to the 20 % threshold.\n"
        "- **Inputs:** the calendar (hour, working day, holiday, season, year) comes from the chosen date; the "
        "weather comes from the dataset, from the live Open-Meteo forecast for Washington DC or from manual input. "
        "Temperatures are normalised as in the dataset (°C / 41 and / 50), humidity / 100, wind / 67.\n"
        "- **Known failure modes:** rain in the hours *before* the predicted hour, bridge days such as the day "
        "after Thanksgiving, extreme events (Hurricane Sandy, 29-30 Oct 2012), and the growth of the system "
        "after 2012, which the model cannot know.")