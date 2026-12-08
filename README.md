# Group 18 — Hourly bike-rental demand with and without weather

MSc Machine Learning group project (KBTU, 2026). Streamlit app for the Week 4 deliverable.

- **Data:** UCI Bike Sharing, hourly (Capital Bikeshare, Washington DC, 2011–2012).
- **Model:** Week 2 feature pipeline + XGBoost (log1p target, early stopping), trained on Jan 2011 – Aug 2012.
- **App:** choose a date, an hour and the weather; the app returns the predicted rentals per hour, a SHAP waterfall
  explanation, the effect of the weather inputs and the calendar-only reference model.

Run locally: `pip install -r requirements.txt && streamlit run app.py`

Team: Ainel Pirali (Feature Engineer), Ali Zhumatayev (Modelling and Deployment Lead), Akhmad Abuallaban (Report Lead).