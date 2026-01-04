import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="COVID-19 India Analytics & Prediction",
    layout="wide"
)

st.title("COVID-19 India Analytics & Future Prediction")
st.caption("Interactive dashboard with visualization and 30-day future prediction")

# =====================================================
# LOAD & CLEAN DATA
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv("covid_19_india.csv")
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in ["Confirmed", "Cured", "Deaths"]:
        df[col] = (
            df[col].astype(str)
            .str.replace("-", "0")
            .str.replace(",", "")
        )
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df

df_all = load_data()

# =====================================================
# SIDEBAR FILTERS
# =====================================================
st.sidebar.header("🔍 Filters")

state_list = ["All States"] + sorted(df_all["State/UnionTerritory"].unique())
selected_state = st.sidebar.selectbox("Select State", state_list)

metric = st.sidebar.selectbox(
    "Select Case Type",
    ["Confirmed", "Cured", "Deaths"]
)

min_date = df_all["Date"].min().date()
max_date = df_all["Date"].max().date()

start_date, end_date = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Apply filters
mask = (
    (df_all["Date"] >= pd.to_datetime(start_date)) &
    (df_all["Date"] <= pd.to_datetime(end_date))
)
df_filtered = df_all[mask]

if selected_state != "All States":
    df_filtered = df_filtered[df_filtered["State/UnionTerritory"] == selected_state]

if df_filtered.empty:
    st.error("No data available for selected filters.")
    st.stop()

# =====================================================
# TABS
# =====================================================
tab1, tab2, tab3 = st.tabs(
    ["📊 Visualization Dashboard", "🤖 Prediction Dashboard", "⬇️ Download"]
)

# =====================================================
# TAB 1 — VISUALIZATION
# =====================================================
with tab1:

    st.subheader("📈 Trend Over Time")

    trend_df = (
        df_filtered.groupby(["Date", "State/UnionTerritory"])[metric]
        .sum()
        .reset_index()
    )

    fig_line = px.line(
        trend_df,
        x="Date",
        y=metric,
        color="State/UnionTerritory",
        markers=True,
        title=f"{metric} Trend Over Time",
        hover_data=["State/UnionTerritory", metric]
    )
    st.plotly_chart(fig_line, width="stretch")

    # ---------------- PIE CHART ----------------
    st.subheader("🥧 Distribution by State")

    pie_df = (
        df_filtered.groupby("State/UnionTerritory")[metric]
        .max()
        .reset_index()
    )

    fig_pie = px.pie(
        pie_df,
        names="State/UnionTerritory",
        values=metric,
        hole=0.4,
        title="State-wise Distribution"
    )
    st.plotly_chart(fig_pie, width="stretch")

    # ---------------- HEATMAP ----------------
    st.subheader("🔥 Monthly Heatmap")

    heat_df = df_filtered.copy()
    heat_df["Month"] = heat_df["Date"].dt.to_period("M").astype(str)

    heat_pivot = (
        heat_df.groupby(["State/UnionTerritory", "Month"])[metric]
        .max()
        .reset_index()
        .pivot(index="State/UnionTerritory", columns="Month", values=metric)
        .fillna(0)
    )

    fig_heat = px.imshow(
        heat_pivot,
        labels=dict(x="Month", y="State", color=metric),
        aspect="auto",
        title="Heatmap: State vs Month"
    )
    st.plotly_chart(fig_heat, width="stretch")

    # ---------------- CORRELATION ----------------
    st.subheader("📊 Correlation Analysis")

    corr = df_filtered[["Confirmed", "Cured", "Deaths"]].corr()

    plt.figure(figsize=(6, 4))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    st.pyplot(plt.gcf())
    plt.close()

# =====================================================
# TAB 2 — PREDICTION
# =====================================================
with tab2:

    st.subheader("📅 Next 30-Day Prediction")

    if selected_state == "All States":
        st.warning("Please select a specific state for prediction.")
    else:
        df_state = df_all[df_all["State/UnionTerritory"] == selected_state]
        df_state = df_state.sort_values("Date")

        series = df_state[["Date", metric]].copy()
        series["Daily_New"] = series[metric].diff().fillna(0)
        series["Daily_New"] = series["Daily_New"].clip(lower=0)

        # Lag features
        for i in range(1, 8):
            series[f"lag_{i}"] = series["Daily_New"].shift(i)

        series.dropna(inplace=True)

        X = series[[f"lag_{i}" for i in range(1, 8)]]
        y = series["Daily_New"]

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = math.sqrt(mean_squared_error(y_test, y_pred))

        st.success(f"MAE: {mae:.2f} | RMSE: {rmse:.2f}")

        # -------- FORECAST 30 DAYS --------
        horizon = 30
        last_lags = list(series["Daily_New"].iloc[-7:])
        future_daily = []

        for _ in range(horizon):
            X_input = pd.DataFrame(
                [last_lags[-7:]],
                columns=[f"lag_{i}" for i in range(1, 8)]
            )
            pred = model.predict(X_input)[0]
            pred = max(0, pred)
            future_daily.append(pred)
            last_lags.append(pred)

        future_dates = pd.date_range(
            series["Date"].iloc[-1] + pd.Timedelta(days=1),
            periods=horizon
        )

        future_cumulative = np.cumsum(future_daily)

        pred_df = pd.DataFrame({
            "Date": future_dates,
            "Daily Prediction": future_daily,
            "Cumulative Prediction": future_cumulative,
            "State": selected_state
        })

        # -------- NORMAL LINE GRAPH --------
        fig_pred = px.line(
            pred_df,
            x="Date",
            y="Daily Prediction",
            markers=True,
            title=f"30-Day Daily Prediction – {selected_state}",
            hover_data=["State", "Daily Prediction"]
        )
        st.plotly_chart(fig_pred, width="stretch")

        # -------- CUMULATIVE AREA CHART --------
        fig_area = px.area(
            pred_df,
            x="Date",
            y="Cumulative Prediction",
            title="Cumulative Predicted Cases (Area View)",
        )
        st.plotly_chart(fig_area, width="stretch")

# =====================================================
# TAB 3 — DOWNLOAD
# =====================================================
with tab3:

    st.subheader("⬇️ Download Prediction Data")

    if selected_state != "All States":
        st.download_button(
            "Download 30-Day Prediction CSV",
            pred_df.to_csv(index=False),
            file_name=f"{selected_state}_{metric}_prediction.csv",
            mime="text/csv"
        )
    else:
        st.info("Select a state to enable download.")

st.success("✅ Dashboard Loaded Successfully")
