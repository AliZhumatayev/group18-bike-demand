"""Group 18 - hourly bike-rental demand with and without weather (Streamlit app).

Model: Week 3 final pipeline (Week 2 feature engineering + XGBoost, log1p target),
trained on Capital Bikeshare data, Jan 2011 - Aug 2012. SHAP explains every prediction.
"""
import datetime as dt

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402

import features  # noqa: E402,F401  (the saved pipelines call functions from this module)

st.set_page_config(page_title="Bike demand forecast · Group 18", page_icon="🚲", layout="wide")

WEATHER = {1: "Clear or partly cloudy", 2: "Mist or cloudy", 3: "Light rain or light snow",
           4: "Heavy rain, storm or snow"}
DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
SEASONS = {1: "winter", 2: "spring", 3: "summer", 4: "autumn"}


@st.cache_resource
def load():
    full = joblib.load("model_full.joblib")
    calendar_only = joblib.load("model_calendar.joblib")
    explainer = shap.TreeExplainer(full.named_steps["model"].regressor_)
    names = [n.split("__")[-1] for n in full.named_steps["preprocessing"].get_feature_names_out()]
    cal = pd.read_csv("calendar_2011_2012.csv", index_col="dteday")
    return full, calendar_only, explainer, names, cal


full, calendar_only, explainer, feature_names, calendar = load()


def make_rows(day, hours, weathersit, temp_c, atemp_c, hum_pct, wind_kmh):
    """Raw rows in the format of hour.csv (weather normalised as in the dataset)."""
    c = calendar.loc[day.isoformat()]
    return pd.DataFrame({
        "instant": 0, "dteday": day.isoformat(),
        "season": int(c.season), "yr": int(c.yr), "mnth": int(c.mnth), "hr": list(hours),
        "holiday": int(c.holiday), "weekday": int(c.weekday), "workingday": int(c.workingday),
        "weathersit": weathersit, "temp": temp_c / 41, "atemp": atemp_c / 50,
        "hum": hum_pct / 100, "windspeed": wind_kmh / 67, "casual": 0, "registered": 0,
    })


def label(name, value):
    """Readable name for a model column and its value in this row."""
    if name.startswith("hr_wd_"):
        h = int(name[6:])
        return f"{h % 24:02d}:00 on a {'working' if h >= 24 else 'non-working'} day"
    if name.startswith("weathersit_"):
        return f"weather: {WEATHER[int(float(name.split('_')[1]))].lower()}"
    if name.startswith("weekday_"):
        return f"{DAYS[int(float(name.split('_')[1]))]}"
    if name.startswith("season_"):
        return f"season: {SEASONS[int(float(name.split('_')[1]))]}"
    return {"hr_sin": "time of day (sin)", "hr_cos": "time of day (cos)", "mnth_sin": "month (sin)",
            "mnth_cos": "month (cos)", "yr": "year 2012 (system growth)", "temp": "temperature",
            "atemp": "feels-like temperature", "temp_sq": "temperature squared", "hum": "humidity",
            "windspeed": "wind speed", "holiday": "public holiday", "workingday": "working day"}.get(name, name)


# ---------------- sidebar: user input ----------------
st.sidebar.header("1. When?")
day = st.sidebar.date_input("Date (2011-2012, Washington DC)", dt.date(2012, 9, 21),
                            min_value=dt.date(2011, 1, 1), max_value=dt.date(2012, 12, 31))
hour = st.sidebar.slider("Hour", 0, 23, 17, format="%d:00")
st.sidebar.header("2. Weather forecast for that hour")
weathersit = st.sidebar.selectbox("Weather", list(WEATHER), format_func=WEATHER.get)
temp_c = st.sidebar.slider("Temperature, °C", -8.0, 39.0, 28.0, 0.5)
atemp_c = st.sidebar.slider("Feels-like temperature, °C", -16.0, 50.0, 32.0, 0.5)
hum_pct = st.sidebar.slider("Humidity, %", 0, 100, 57)
wind_kmh = st.sidebar.slider("Wind speed, km/h", 0.0, 57.0, 19.0, 0.5)

# ---------------- prediction ----------------
row = make_rows(day, [hour], weathersit, temp_c, atemp_c, hum_pct, wind_kmh)
pred_full = float(full.predict(row)[0])
pred_cal = float(calendar_only.predict(row)[0])
c = calendar.loc[day.isoformat()]
day_type = "public holiday" if c.holiday else ("working day" if c.workingday else "weekend")

st.title("🚲 How many bikes will be rented this hour?")
st.caption("Group 18 · MSc Machine Learning · Capital Bikeshare (Washington DC), UCI Bike Sharing data. "
           "Model: Week 2 feature pipeline + XGBoost (log target), trained on Jan 2011 - Aug 2012.")
st.write(f"**{DAYS[int(c.weekday)]}, {day:%d %B %Y}, {hour:02d}:00** · {day_type} · "
         f"{WEATHER[weathersit].lower()}, {temp_c:.0f} °C, humidity {hum_pct} %, wind {wind_kmh:.0f} km/h")

Z = full[:-1].transform(row)
sv = explainer(Z)
weather_cols = [i for i, n in enumerate(feature_names)
                if n.split("_")[0] in ("temp", "atemp", "hum", "windspeed", "weathersit")]
weather_factor = float(np.exp(sv.values[0][weather_cols].sum()))
weather_bikes = pred_full - pred_full / weather_factor

col1, col2, col3 = st.columns(3)
col1.metric("Forecast with weather", f"{pred_full:.0f} bikes/hour")
col2.metric("Effect of the weather inputs (SHAP)", f"×{weather_factor:.2f}", f"{weather_bikes:+.0f} bikes")
col3.metric("Calendar-only model (reference)", f"{pred_cal:.0f} bikes/hour")
st.caption("Typical error of the weather model on unseen months (Aug-Dec 2012): about ±39 bikes/hour (MAE). "
           "The calendar-only model is a separate model without weather inputs: the reference model of our "
           "research question.")

# ---------------- SHAP explanation ----------------
st.subheader("Why this number? SHAP explanation")
engineered = full.named_steps["features"].transform(row)
shown = Z[0].copy()
for i, name in enumerate(feature_names):  # show real values, not standardised ones
    if name in engineered.columns:
        shown[i] = engineered[name].iloc[0]
exp = shap.Explanation(values=sv.values[0], base_values=float(sv.base_values[0]), data=shown,
                       feature_names=[label(n, v) for n, v in zip(feature_names, shown)])

left, right = st.columns([3, 2])
with left:
    fig = plt.figure(figsize=(7, 5))
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title("Contributions on the log scale (log1p of bikes/hour)", fontsize=10)
    st.pyplot(plt.gcf(), clear_figure=True)
with right:
    base = np.expm1(exp.base_values)
    st.markdown(f"The model starts from an **average hour ≈ {base:.0f} bikes** and multiplies it "
                "by the effect of each feature (SHAP values are on the log scale, so +0.69 ≈ ×2).")
    order = np.argsort(-np.abs(exp.values))[:5]
    for i in order:
        factor = np.exp(exp.values[i])
        verb = "raises" if factor >= 1 else "lowers"
        st.markdown(f"- **{exp.feature_names[i]}** {verb} the forecast **×{factor:.2f}**")
    st.markdown(f"All weather inputs together: **×{weather_factor:.2f}** for this hour "
                f"(about {weather_bikes:+.0f} bikes relative to average weather conditions).")

# ---------------- the whole day ----------------
st.subheader("The whole day with the same weather")
rows_day = make_rows(day, range(24), weathersit, temp_c, atemp_c, hum_pct, wind_kmh)
day_df = pd.DataFrame({"with weather": full.predict(rows_day), "calendar only": calendar_only.predict(rows_day)},
                      index=pd.Index(range(24), name="hour"))
st.line_chart(day_df)

with st.expander("About the model and its limits"):
    st.markdown(
        "- **Research question:** do weather inputs reduce the hourly error by at least 20 % compared with a "
        "calendar-only model? With forecast-like noise the gain was 21.2 % (95 % CI 14.4-26.8 %): positive, "
        "but inconclusive with respect to the 20 % threshold.\n"
        "- **Inputs:** the calendar (hour, working day, holiday, season, year) comes from the chosen date; "
        "the weather fields play the role of a forecast. Temperatures are normalised as in the dataset "
        "(°C / 41 and / 50), humidity / 100, wind / 67.\n"
        "- **Known failure modes:** rain in the hours *before* the predicted hour, bridge days such as the day "
        "after Thanksgiving, and extreme events (Hurricane Sandy, 29-30 Oct 2012). The model only knows "
        "2011-2012, so the date is limited to that period.")
