"""
SDG Tracker Dashboard
Global Sustainable Development Goals tracker: EDA, tiered 2030 forecasting,
automated rule-based insights, and cross-goal impact analysis.
"""

import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & STYLE
# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SDG Tracker | 2030 Outlook",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --sdg-navy: #0a2540;
    --sdg-teal: #1cabe2;
    --sdg-accent: #ff6b6b;
}
.main .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1400px; }

h1, h2, h3 { color: var(--sdg-navy); font-family: 'Segoe UI', sans-serif; }

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff 0%, #f4f9fc 100%);
    border: 1px solid #e3edf5;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 2px 10px rgba(10,37,64,0.05);
}
[data-testid="stMetricLabel"] { font-weight: 600; color: #5b7a94 !important; }
[data-testid="stMetricValue"] { color: var(--sdg-navy) !important; }
[data-testid="stMetricValue"] div { color: var(--sdg-navy) !important; }
[data-testid="stMetricDelta"] { color: #1c8a4b !important; }

.tier-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.tier-reliable { background: #e3f7ea; color: #1c8a4b; }
.tier-moderate { background: #fff3d6; color: #a56c00; }
.tier-unreliable { background: #fde3e3; color: #b3261e; }

.insight-card {
    background: #f8fbfd;
    border-left: 4px solid var(--sdg-teal);
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 10px;
    font-size: 0.95rem;
    line-height: 1.5;
    color: var(--sdg-navy) !important;
}
.insight-card b { color: var(--sdg-navy) !important; }
.goal-header {
    background: linear-gradient(90deg, var(--sdg-navy), #123a5e);
    color: white;
    padding: 14px 20px;
    border-radius: 12px;
    margin-bottom: 14px;
}
[data-testid="stSidebar"] { background: #0a2540; }
[data-testid="stSidebar"] * { color: #eaf3fa !important; }
[data-testid="stSidebar"] .stSlider { color: white; }
hr { border-color: #e3edf5; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# CONSTANTS: SDG GOAL MAPPING
# ────────────────────────────────────────────────────────────────────────────
SDG_GOAL_MAP = {
    'poverty_headcount': 1, 'gini_index': 1,
    'child_stunting': 2,
    'child_mortality_owid': 3, 'maternal_mortality_ratio': 3, 'ncd_mortality_3070': 3,
    'life_expectancy_who': 3, 'healthy_life_expectancy': 3, 'life_expectancy': 3,
    'adult_literacy_owid': 4, 'primary_enrollment': 4,
    'female_labor_participation': 5, 'women_parliament_seats': 5,
    'safe_drinking_water': 6,
    'electricity_access': 7,
    'unemployment': 8,
    'rnd_expenditure_pct_gdp': 9, 'internet_users_pct': 9,
    'urban_slum_population_pct': 11, 'pm25_air_pollution': 11,
    'municipal_waste_recycling_rate': 12, 'plastic_waste_per_capita': 12,
    'co2_per_capita_owid': 13,
    'sustainable_fish_stocks_pct': 14, 'marine_protected_areas_pct': 14,
    'forest_area_pct': 15,
    'homicide_rate': 16, 'physicians_density': 16,
    'net_oda_received_pct_gni': 17,
}

GOAL_NAMES = {
    1: 'No Poverty', 2: 'Zero Hunger', 3: 'Good Health & Well-being',
    4: 'Quality Education', 5: 'Gender Equality', 6: 'Clean Water & Sanitation',
    7: 'Affordable & Clean Energy', 8: 'Decent Work & Economic Growth',
    9: 'Industry, Innovation & Infrastructure', 10: 'Reduced Inequalities',
    11: 'Sustainable Cities & Communities', 12: 'Responsible Consumption & Production',
    13: 'Climate Action', 14: 'Life Below Water', 15: 'Life on Land',
    16: 'Peace, Justice & Strong Institutions', 17: 'Partnerships for the Goals',
}

GOAL_COLORS = {
    1: '#E5243B', 2: '#DDA63A', 3: '#4C9F38', 4: '#C5192D', 5: '#FF3A21',
    6: '#26BDE2', 7: '#FCC30B', 8: '#A21942', 9: '#FD6925', 10: '#DD1367',
    11: '#FD9D24', 12: '#BF8B2E', 13: '#3F7E44', 14: '#0A97D9', 15: '#56C02B',
    16: '#00689D', 17: '#19486A',
}

# Approximate SDG 2030 target reference values (illustrative, used for gap-to-target visuals)
SDG_TARGETS = {
    'poverty_headcount': 3.0, 'child_stunting': 0.0, 'child_mortality_owid': 25.0,
    'maternal_mortality_ratio': 70.0, 'adult_literacy_owid': 100.0,
    'primary_enrollment': 100.0, 'safe_drinking_water': 100.0,
    'electricity_access': 100.0, 'unemployment': 0.0,
    'women_parliament_seats': 50.0, 'internet_users_pct': 100.0,
    'homicide_rate': 0.0, 'co2_per_capita_owid': 0.0,
    'forest_area_pct': None, 'gini_index': None,
}

MIN_POINTS_DEFAULT = 6
HOLDOUT_YEARS = 3
TARGET_YEAR = 2030

# ────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading SDG dataset...")
def load_data(path="masterclean.csv"):
    df = pd.read_csv(path)
    # Force 'value' to numeric — source CSVs often contain placeholder strings
    # like "N/A", "..", "-" which otherwise silently make the whole column
    # object-dtype and break every downstream mean/std/groupby aggregation
    # (this is what was causing the blank metric boxes / empty plots too).
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    df['country_iso3'] = df['country_iso3'].where(df['country_iso3'].isna(), df['country_iso3'].astype(str).str.strip())
    df['country_name'] = df['country_name'].where(df['country_name'].isna(), df['country_name'].astype(str).str.strip())
    # Blank/placeholder strings after stripping should be treated as missing, not a fake "country"
    df.loc[df['country_iso3'].isin(['', 'nan', 'None', 'NaN', 'N/A']), 'country_iso3'] = np.nan
    df.loc[df['country_name'].isin(['', 'nan', 'None', 'NaN', 'N/A']), 'country_name'] = np.nan
    df['sdg_goal'] = df['indicator_name'].map(SDG_GOAL_MAP)
    return df


@st.cache_data(show_spinner=False)
def build_goal_wide(df, goal_num):
    goal_df = df[df.sdg_goal == goal_num]
    if goal_df.empty:
        return None, []
    wide = goal_df.pivot_table(
        index=['country_iso3', 'country_name', 'year'],
        columns='indicator_name', values='value'
    ).reset_index()
    wide.columns.name = None
    indicators = [c for c in wide.columns if c not in ['country_iso3', 'country_name', 'year']]
    return wide, indicators


def filter_sparse_countries(wide, indicators, min_points):
    """Auto-remove countries that don't have enough data points to be meaningfully analyzed."""
    valid_rows = wide.dropna(subset=indicators, how='all')
    counts = valid_rows.groupby('country_name').size()
    keep = counts[counts >= min_points].index
    removed = counts[counts < min_points].index.tolist()
    return wide[wide.country_name.isin(keep)], removed, counts


@st.cache_data(show_spinner=False)
def get_global_series(df, indicator):
    s = df[df.indicator_name == indicator].groupby('year')['value'].mean().reset_index()
    return s.sort_values('year').dropna()


# ────────────────────────────────────────────────────────────────────────────
# FORECASTING (ARIMA, global-average, tiered reliability)
# ────────────────────────────────────────────────────────────────────────────
def _fit_arima(series):
    from pmdarima import auto_arima
    return auto_arima(series, seasonal=False, stepwise=True, suppress_warnings=True,
                       error_action='ignore', max_p=3, max_q=3, max_d=2)


@st.cache_data(show_spinner=False)
def forecast_indicator(df, indicator, target_year=TARGET_YEAR, clip_0_100=True):
    series_df = get_global_series(df, indicator)
    if len(series_df) < 6:
        return series_df, None
    series = series_df.set_index('year')['value']
    try:
        model = _fit_arima(series)
    except Exception:
        return series_df, None
    n_periods = target_year - int(series_df['year'].max())
    if n_periods <= 0:
        return series_df, None
    forecast, conf_int = model.predict(n_periods=n_periods, return_conf_int=True)
    future_years = list(range(int(series_df['year'].max()) + 1, target_year + 1))
    result = pd.DataFrame({
        'year': future_years, 'yhat': np.asarray(forecast),
        'yhat_lower': conf_int[:, 0], 'yhat_upper': conf_int[:, 1]
    })
    if clip_0_100:
        for c in ['yhat', 'yhat_lower', 'yhat_upper']:
            result[c] = result[c].clip(0, 100)
    return series_df, result


@st.cache_data(show_spinner=False)
def backtest_indicator(df, indicator, holdout_years=HOLDOUT_YEARS, clip_0_100=True):
    series_df = get_global_series(df, indicator)
    if len(series_df) < holdout_years + 6:
        return None
    train = series_df.iloc[:-holdout_years]
    test = series_df.iloc[-holdout_years:].reset_index(drop=True)
    try:
        model = _fit_arima(train.set_index('year')['value'])
    except Exception:
        return None
    forecast, conf_int = model.predict(n_periods=len(test), return_conf_int=True)
    comp = test.copy()
    comp['yhat'] = np.asarray(forecast)
    comp['yhat_lower'] = conf_int[:, 0]
    comp['yhat_upper'] = conf_int[:, 1]
    if clip_0_100:
        comp['yhat'] = comp['yhat'].clip(0, 100)
    comp['abs_pct_error'] = np.where(comp['value'] != 0,
                                      (comp['value'] - comp['yhat']).abs() / comp['value'] * 100, np.nan)
    comp['within_interval'] = (comp['value'] >= comp['yhat_lower']) & (comp['value'] <= comp['yhat_upper'])
    return comp


def tier_from_metrics(normalized_error, coverage_pct):
    if normalized_error is None or pd.isna(normalized_error):
        return 'Unreliable'
    if normalized_error < 0.5 and coverage_pct >= 66:
        return 'Reliable'
    elif normalized_error < 1.0:
        return 'Moderate'
    return 'Unreliable'


@st.cache_data(show_spinner="Backtesting forecast reliability across indicators...")
def build_reliability_table(df, indicators):
    rows = []
    for ind in indicators:
        series_df = get_global_series(df, ind)
        comp = backtest_indicator(df, ind)
        hist_std = series_df['value'].std() if len(series_df) else np.nan
        if comp is not None and hist_std and hist_std > 0:
            mae = (comp['value'] - comp['yhat']).abs().mean()
            coverage = comp['within_interval'].mean() * 100
            norm_err = mae / hist_std
            tier = tier_from_metrics(norm_err, coverage)
        else:
            mae, coverage, norm_err, tier = np.nan, np.nan, np.nan, 'Unreliable'
        rows.append({'indicator': ind, 'mae': mae, 'coverage_pct': coverage,
                      'normalized_error': norm_err, 'tier': tier, 'n_years': len(series_df)})
    result = pd.DataFrame(rows)
    # Belt-and-suspenders: guarantee numeric dtype even if every row is NaN.
    for c in ['mae', 'coverage_pct', 'normalized_error']:
        result[c] = pd.to_numeric(result[c], errors='coerce')
    return result


# ────────────────────────────────────────────────────────────────────────────
# RULE-BASED NLP INSIGHT GENERATION
# (Template + statistics driven natural-language synthesis — not an LLM call.
#  Runs fully offline so the dashboard has no external API dependency.)
# ────────────────────────────────────────────────────────────────────────────
def _trend_phrase(slope, std):
    if std == 0 or np.isnan(std):
        return "shown no meaningful movement"
    normalized_slope = slope / std
    if normalized_slope > 0.15:
        return "improved steadily"
    elif normalized_slope > 0.03:
        return "improved slightly"
    elif normalized_slope < -0.15:
        return "worsened steadily"
    elif normalized_slope < -0.03:
        return "worsened slightly"
    return "remained roughly flat"


def generate_indicator_insight(df, indicator, goal_num):
    series_df = get_global_series(df, indicator)
    if len(series_df) < 3:
        return f"**{indicator.replace('_',' ').title()}** — insufficient data ({len(series_df)} years) to characterize a trend."

    x = series_df['year'].values.astype(float)
    y = series_df['value'].values.astype(float)
    slope = np.polyfit(x, y, 1)[0]
    std = y.std()
    trend_word = _trend_phrase(slope, std)

    latest_year = int(series_df['year'].max())
    latest_val = series_df[series_df.year == latest_year]['value'].values[0]
    first_val = series_df['value'].iloc[0]
    first_year = int(series_df['year'].iloc[0])
    pct_change = ((latest_val - first_val) / first_val * 100) if first_val != 0 else np.nan

    target = SDG_TARGETS.get(indicator)
    target_phrase = ""
    if target is not None:
        gap = latest_val - target
        if abs(gap) < 0.5:
            target_phrase = " It is now essentially at the SDG target level."
        else:
            direction = "above" if gap > 0 else "below"
            target_phrase = f" It currently sits {abs(gap):.1f} points {direction} the SDG target of {target:.0f}."

    change_phrase = f" (from {first_val:.1f} in {first_year} to {latest_val:.1f} in {latest_year}, a {pct_change:+.0f}% change)" if not np.isnan(pct_change) else ""

    return (f"**{indicator.replace('_',' ').title()}** (Goal {goal_num} — {GOAL_NAMES.get(goal_num,'')}) has "
            f"{trend_word} globally over the observed period{change_phrase}.{target_phrase}")


def generate_goal_summary(df, goal_num, indicators, reliability_df=None):
    insights = [generate_indicator_insight(df, ind, goal_num) for ind in indicators]
    if reliability_df is not None:
        rel = reliability_df[reliability_df.indicator.isin(indicators)]
        reliable_ct = (rel.tier == 'Reliable').sum()
        if len(rel) > 0:
            insights.append(
                f"Forecast confidence: {reliable_ct}/{len(rel)} indicator(s) in this goal have a "
                f"reliable trend projection to {TARGET_YEAR}; the rest should be read as directional only."
            )
    return insights


# ────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────────────────────────────────────
df = load_data()
all_indicators = sorted(df['indicator_name'].dropna().unique().tolist())
available_goals = sorted([g for g in df['sdg_goal'].dropna().unique().astype(int)])

st.sidebar.markdown("## 🌍 SDG Tracker")
st.sidebar.caption("234 countries · 29 indicators · 1990–2025")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📊 Goal Deep-Dive", "🔮 2030 Forecast", "🧠 AI Insights", "🔗 Cross-Impact Matrix"],
)

st.sidebar.markdown("---")
min_points = st.sidebar.slider(
    "Minimum data points per country",
    min_value=2, max_value=15, value=MIN_POINTS_DEFAULT,
    help="Countries with fewer valid data points than this are automatically excluded from analysis."
)
st.sidebar.caption("Countries below this threshold are silently dropped from goal-level charts to avoid misleading straight-line trends.")

st.sidebar.markdown("---")
st.sidebar.caption("Built on World Bank, WHO GHO, and OWID sourced indicators mapped to the 17 SDGs.")

# ────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.title("🌍 SDG Tracker — Global Progress to 2030")
    st.caption("A data-driven view of the 17 Sustainable Development Goals across 234 countries and territories.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Countries", df.country_iso3.nunique())
    c2.metric("Indicators", df.indicator_name.nunique())
    c3.metric("Goals Covered", f"{len(available_goals)}/17")
    c4.metric("Total Records", f"{len(df):,}")

    st.markdown("---")
    st.subheader("Data Coverage Heatmap — All Indicators")
    st.caption("% of 234 countries reporting each indicator, per year. Darker = more complete. This is the single most important chart for judging how much to trust any given goal's analysis.")

    coverage = df.groupby(['indicator_name', 'year'])['country_iso3'].nunique().unstack(fill_value=0)
    coverage_pct = (coverage / df.country_iso3.nunique()) * 100
    # order rows by SDG goal for readability
    order = sorted(coverage_pct.index, key=lambda i: (SDG_GOAL_MAP.get(i, 99), i))
    coverage_pct = coverage_pct.reindex(order)

    fig = px.imshow(
        coverage_pct, aspect='auto', color_continuous_scale='Blues',
        labels=dict(x="Year", y="Indicator", color="% Countries"),
    )
    fig.update_layout(height=750, template='plotly_white')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Records per SDG Goal")
    goal_counts = df.dropna(subset=['sdg_goal']).groupby('sdg_goal').agg(
        rows=('value', 'size'), countries=('country_iso3', 'nunique')
    ).reset_index()
    goal_counts['sdg_goal'] = goal_counts['sdg_goal'].astype(int)
    goal_counts['goal_name'] = goal_counts['sdg_goal'].map(GOAL_NAMES)
    goal_counts['color'] = goal_counts['sdg_goal'].map(GOAL_COLORS)

    fig2 = px.bar(
        goal_counts.sort_values('sdg_goal'), x='goal_name', y='rows',
        color='sdg_goal', color_continuous_scale=None,
        hover_data=['countries'], text='rows'
    )
    fig2.update_traces(marker_color=goal_counts.sort_values('sdg_goal')['color'], textposition='outside')
    fig2.update_layout(showlegend=False, template='plotly_white', height=450,
                        xaxis_title="", yaxis_title="Rows", xaxis_tickangle=-40)
    st.plotly_chart(fig2, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# PAGE: GOAL DEEP-DIVE
# ────────────────────────────────────────────────────────────────────────────
elif page == "📊 Goal Deep-Dive":
    goal_num = st.selectbox(
        "Select SDG Goal", available_goals,
        format_func=lambda g: f"Goal {g} — {GOAL_NAMES.get(g,'')}"
    )
    st.markdown(
        f"<div class='goal-header'><h2 style='color:white;margin:0;'>Goal {goal_num}: {GOAL_NAMES.get(goal_num,'')}</h2></div>",
        unsafe_allow_html=True
    )

    wide, indicators = build_goal_wide(df, goal_num)
    if wide is None or not indicators:
        st.warning("No indicator data mapped to this goal.")
        st.stop()

    wide_f, removed, counts = filter_sparse_countries(wide, indicators, min_points)
    c1, c2, c3 = st.columns(3)
    c1.metric("Indicators", len(indicators))
    c2.metric("Countries (after filtering)", wide_f.country_name.nunique())
    c3.metric("Countries removed (sparse)", len(removed))
    if removed:
        with st.expander(f"View {len(removed)} countries excluded for insufficient data (< {min_points} points)"):
            st.write(", ".join(sorted(removed)))

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["🌐 Global Trend", "🏳️ Country Comparison", "🔬 Scatter Relationship", "🔥 Correlation"])

    with tab1:
        animate_trend = st.checkbox("Animate trend lines (year by year)", value=False, key="animate_global_trend")
        for ind in indicators:
            series_df = get_global_series(df, ind)
            if len(series_df) < 2:
                continue
            target = SDG_TARGETS.get(ind)
            if animate_trend:
                # go.Scatter has no animation_frame — it just draws once, statically.
                # To animate a line growing year-by-year we need px.line with a
                # cumulative 'frame' column, same trick as the tab2 animated line.
                years_sorted = sorted(series_df['year'].unique())
                frames = []
                for y in years_sorted:
                    snap = series_df[series_df['year'] <= y].copy()
                    snap['frame_year'] = y
                    frames.append(snap)
                growing_df = pd.concat(frames, ignore_index=True)
                fig = px.line(
                    growing_df, x='year', y='value', animation_frame='frame_year',
                    markers=True, template='plotly_white',
                    category_orders={'frame_year': years_sorted},
                    range_x=[series_df['year'].min(), series_df['year'].max()],
                    range_y=[0, series_df['value'].max() * 1.1 if series_df['value'].max() > 0 else 1],
                )
                fig.update_traces(line=dict(color=GOAL_COLORS.get(goal_num, '#1cabe2'), width=3))
                if fig.layout.updatemenus:
                    fig.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = 400
            else:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=series_df.year, y=series_df.value, mode='lines+markers',
                                          name=ind, line=dict(color=GOAL_COLORS.get(goal_num, '#1cabe2'), width=3)))
            if target is not None:
                fig.add_hline(y=target, line_dash='dash', line_color='gray',
                              annotation_text=f'2030 Target ({target:.0f})')
            fig.update_layout(title=ind.replace('_', ' ').title(), template='plotly_white', height=380)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        top_countries = counts.sort_values(ascending=False).head(15).index.tolist()
        selected = st.multiselect("Countries to compare", sorted(wide_f.country_name.unique()),
                                   default=top_countries[:5])
        if selected:
            comp_df = wide_f[wide_f.country_name.isin(selected)].dropna(subset=indicators, how='all')
            long_df = comp_df.melt(id_vars=['country_name', 'year'], value_vars=indicators,
                                    var_name='indicator', value_name='value').dropna()
            if not long_df.empty:
                long_df['year'] = long_df['year'].astype(int)
                y_max = long_df['value'].max()
                fig = px.bar(
                    long_df, x='country_name', y='value', color='indicator',
                    animation_frame='year', barmode='group', template='plotly_white',
                    title="Country Comparison Over Time",
                    category_orders={'country_name': sorted(long_df['country_name'].unique())},
                    range_y=[0, y_max * 1.1 if y_max > 0 else 1],
                )
                fig.update_layout(height=550)
                # Keep each animation frame visible for long enough to actually read
                if fig.layout.updatemenus:
                    fig.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = 800
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("##### Animated trend line — watch the lines grow year by year")
                line_ind = st.selectbox(
                    "Indicator for the animated line chart", indicators,
                    format_func=lambda i: i.replace('_', ' ').title(), key="animated_line_indicator"
                )
                line_src = long_df[long_df['indicator'] == line_ind]
                if not line_src.empty:
                    # Plotly Express animation_frame only ever shows the rows tagged with the
                    # CURRENT frame value — it does not "reveal more of a line" on its own.
                    # To get a line that grows year-by-year, each frame has to be built with
                    # every year up to that point already included (cumulative), so the trace
                    # keeps extending instead of being replaced each frame.
                    years_sorted = sorted(line_src['year'].unique())
                    frames = []
                    for y in years_sorted:
                        snap = line_src[line_src['year'] <= y].copy()
                        snap['frame_year'] = y
                        frames.append(snap)
                    growing_df = pd.concat(frames, ignore_index=True)

                    line_fig = px.line(
                        growing_df, x='year', y='value', color='country_name',
                        animation_frame='frame_year', markers=True, template='plotly_white',
                        title=f"{line_ind.replace('_', ' ').title()} — Animated Trend",
                        category_orders={'frame_year': years_sorted},
                        range_x=[line_src['year'].min(), line_src['year'].max()],
                        range_y=[0, line_src['value'].max() * 1.1 if line_src['value'].max() > 0 else 1],
                    )
                    line_fig.update_layout(height=550)
                    if line_fig.layout.updatemenus:
                        line_fig.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = 500
                    st.plotly_chart(line_fig, use_container_width=True)
        else:
            st.info("Select at least one country.")

    with tab3:
        if len(indicators) >= 2:
            colx, coly = st.columns(2)
            x_ind = colx.selectbox("X-axis indicator", indicators, index=0)
            y_ind = coly.selectbox("Y-axis indicator", indicators, index=min(1, len(indicators)-1))
            plot_df = wide_f.dropna(subset=[x_ind, y_ind]).copy()
            if not plot_df.empty:
                plot_df['year'] = plot_df['year'].astype(int)
                x_pad = (plot_df[x_ind].max() - plot_df[x_ind].min()) * 0.1 or 1
                y_pad = (plot_df[y_ind].max() - plot_df[y_ind].min()) * 0.1 or 1
                fig = px.scatter(
                    plot_df, x=x_ind, y=y_ind, animation_frame='year',
                    animation_group='country_iso3', hover_name='country_name',
                    color='country_name', size=y_ind if (plot_df[y_ind] >= 0).all() else None,
                    size_max=30, template='plotly_white',
                    range_x=[plot_df[x_ind].min() - x_pad, plot_df[x_ind].max() + x_pad],
                    range_y=[plot_df[y_ind].min() - y_pad, plot_df[y_ind].max() + y_pad],
                )
                fig.update_layout(showlegend=False, height=600)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This goal has only one indicator — no relationship to plot.")

    with tab4:
        if len(indicators) >= 2:
            corr = wide_f[indicators].corr()
            fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                             template='plotly_white')
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This goal has only one indicator — no correlation to show.")

# ────────────────────────────────────────────────────────────────────────────
# PAGE: 2030 FORECAST
# ────────────────────────────────────────────────────────────────────────────
elif page == "🔮 2030 Forecast":
    st.title("🔮 2030 Outlook — Tiered Forecast Reliability")
    st.caption(
        "Global-average ARIMA forecasts, backtested on the last 3 known years. "
        "Only indicators with strong backtested accuracy get a full projection — "
        "the rest are shown as a status snapshot instead of a false-confidence forecast."
    )

    with st.spinner("Running backtests across all indicators (first load only, cached after)..."):
        reliability_df = build_reliability_table(df, all_indicators)

    tier_counts = reliability_df.tier.value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("🟢 Reliable", int(tier_counts.get('Reliable', 0)))
    c2.metric("🟡 Moderate", int(tier_counts.get('Moderate', 0)))
    c3.metric("🔴 Unreliable (snapshot only)", int(tier_counts.get('Unreliable', 0)))

    st.markdown("---")
    selected_tier = st.radio("Filter by reliability tier", ["All", "Reliable", "Moderate", "Unreliable"], horizontal=True)
    filtered = reliability_df if selected_tier == "All" else reliability_df[reliability_df.tier == selected_tier]
    filtered = filtered.sort_values('normalized_error', na_position='last')

    indicator_choice = st.selectbox(
        "Select indicator",
        filtered.indicator.tolist(),
        format_func=lambda i: f"{i.replace('_',' ').title()}  [{reliability_df.set_index('indicator').loc[i,'tier']}]"
    )

    tier = reliability_df.set_index('indicator').loc[indicator_choice, 'tier']
    tier_class = {'Reliable': 'tier-reliable', 'Moderate': 'tier-moderate', 'Unreliable': 'tier-unreliable'}[tier]
    st.markdown(f"<span class='tier-badge {tier_class}'>{tier.upper()}</span>", unsafe_allow_html=True)

    if tier == 'Unreliable':
        st.warning(
            "This indicator's backtest showed high error and/or poor confidence-interval coverage — "
            "not enough signal for a trustworthy trend projection. Showing latest known value instead of a forecast."
        )
        series_df = get_global_series(df, indicator_choice)
        if not series_df.empty:
            latest = series_df.iloc[-1]
            target = SDG_TARGETS.get(indicator_choice)
            c1, c2 = st.columns(2)
            c1.metric(f"Latest value ({int(latest.year)})", f"{latest.value:.1f}")
            if target is not None:
                c2.metric("Distance from 2030 target", f"{abs(latest.value - target):.1f}")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=series_df.year, y=series_df.value, mode='lines+markers',
                                      line=dict(color='#b3261e')))
            fig.update_layout(title=f"{indicator_choice.replace('_',' ').title()} — Historical (No Projection)",
                              template='plotly_white', height=450)
            st.plotly_chart(fig, use_container_width=True)
    else:
        historical, forecast = forecast_indicator(df, indicator_choice)
        if forecast is None:
            st.error("Forecast could not be generated for this indicator.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=historical.year, y=historical.value, mode='lines+markers',
                                      name='Historical', line=dict(color='#0a2540', width=3)))
            fig.add_trace(go.Scatter(x=forecast.year, y=forecast.yhat, mode='lines+markers',
                                      name='Forecast', line=dict(color='#ff6b6b', width=3, dash='dash')))
            fig.add_trace(go.Scatter(x=forecast.year, y=forecast.yhat_upper, mode='lines',
                                      line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=forecast.year, y=forecast.yhat_lower, mode='lines', fill='tonexty',
                                      line=dict(width=0), name='Confidence Interval',
                                      fillcolor='rgba(255,107,107,0.2)'))
            target = SDG_TARGETS.get(indicator_choice)
            if target is not None:
                fig.add_hline(y=target, line_dash='dot', line_color='gray', annotation_text='2030 Target')
            fig.add_vline(x=TARGET_YEAR, line_dash='dash', line_color='#888')
            fig.update_layout(title=f"{indicator_choice.replace('_',' ').title()} — Forecast to {TARGET_YEAR}",
                              template='plotly_white', height=500)
            st.plotly_chart(fig, use_container_width=True)

            proj_2030 = forecast[forecast.year == TARGET_YEAR]
            if not proj_2030.empty:
                row = proj_2030.iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric(f"Projected {TARGET_YEAR} value", f"{row.yhat:.1f}")
                c2.metric("Lower bound", f"{row.yhat_lower:.1f}")
                c3.metric("Upper bound", f"{row.yhat_upper:.1f}")
                if tier == 'Moderate':
                    st.caption("⚠️ Moderate-confidence forecast — treat as directional, not precise.")

    st.markdown("---")
    st.subheader("Full Reliability Table")
    display_df = reliability_df.copy()
    display_df['mae'] = pd.to_numeric(display_df['mae'], errors='coerce').round(3)
    display_df['coverage_pct'] = pd.to_numeric(display_df['coverage_pct'], errors='coerce').round(0)
    display_df['normalized_error'] = pd.to_numeric(display_df['normalized_error'], errors='coerce').round(3)
    st.dataframe(display_df.sort_values('normalized_error', na_position='last'), use_container_width=True, hide_index=True)

# ────────────────────────────────────────────────────────────────────────────
# PAGE: AI INSIGHTS (rule-based NLP synthesis)
# ────────────────────────────────────────────────────────────────────────────
elif page == "🧠 AI Insights":
    st.title("🧠 Automated Insights")
    st.caption(
        "Statistically-driven natural language summaries generated from trend slope, volatility, "
        "and target-distance calculations — a template-based synthesis engine, not a live LLM call, "
        "so this page works fully offline."
    )

    with st.spinner("Computing reliability context..."):
        reliability_df = build_reliability_table(df, all_indicators)

    goal_num = st.selectbox("Select a goal for a narrative summary",
                             available_goals, format_func=lambda g: f"Goal {g} — {GOAL_NAMES.get(g,'')}")
    wide, indicators = build_goal_wide(df, goal_num)

    if indicators:
        insights = generate_goal_summary(df, goal_num, indicators, reliability_df)
        for text in insights:
            st.markdown(f"<div class='insight-card'>{text}</div>", unsafe_allow_html=True)
    else:
        st.info("No indicators mapped to this goal.")

    st.markdown("---")
    st.subheader("Global Headlines — Fastest Movers")
    st.caption("Indicators with the strongest positive and negative global trend slope, normalized by volatility.")

    movers = []
    for ind in all_indicators:
        s = get_global_series(df, ind)
        if len(s) < 4:
            continue
        slope = np.polyfit(s.year.values.astype(float), s.value.values.astype(float), 1)[0]
        std = s.value.std()
        movers.append({'indicator': ind, 'normalized_slope': slope / std if std > 0 else 0,
                        'goal': SDG_GOAL_MAP.get(ind)})
    movers_df = pd.DataFrame(movers).dropna(subset=['normalized_slope'])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**📈 Most improved**")
        for _, r in movers_df.sort_values('normalized_slope', ascending=False).head(5).iterrows():
            st.markdown(f"<div class='insight-card'>Goal {int(r.goal)} — <b>{r.indicator.replace('_',' ').title()}</b> "
                        f"shows the strongest positive global trend.</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("**📉 Most worsened**")
        for _, r in movers_df.sort_values('normalized_slope', ascending=True).head(5).iterrows():
            st.markdown(f"<div class='insight-card'>Goal {int(r.goal)} — <b>{r.indicator.replace('_',' ').title()}</b> "
                        f"shows the strongest negative global trend.</div>", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# PAGE: SDG CROSS-IMPACT MATRIX
# ────────────────────────────────────────────────────────────────────────────
elif page == "🔗 Cross-Impact Matrix":
    st.title("🔗 SDG Cross-Impact Matrix")
    st.caption(
        "Correlation between goal-level global trends (each goal's indicators averaged into one yearly series, "
        "then normalized). High positive correlation suggests goals that tend to move together; strong negative "
        "correlation suggests a potential trade-off. This is a statistical association, not a proven causal link."
    )

    goal_series = {}
    for g in available_goals:
        _, inds = build_goal_wide(df, g)
        if not inds:
            continue
        yearly = df[df.sdg_goal == g].groupby('year')['value'].mean()
        # z-normalize so goals on different scales are comparable
        if yearly.std() > 0:
            goal_series[f"G{g}: {GOAL_NAMES.get(g,'')[:18]}"] = (yearly - yearly.mean()) / yearly.std()

    goal_matrix = pd.DataFrame(goal_series)
    corr = goal_matrix.corr()

    fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                     template='plotly_white', aspect='auto')
    fig.update_layout(height=750, title="Cross-Goal Correlation (Normalized Global Trends)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Strongest Relationships")
    corr_pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().reset_index()
    corr_pairs.columns = ['Goal A', 'Goal B', 'Correlation']
    corr_pairs = corr_pairs.reindex(corr_pairs.Correlation.abs().sort_values(ascending=False).index)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🤝 Strongest positive (goals moving together)**")
        pos = corr_pairs[corr_pairs.Correlation > 0].head(5)
        for _, r in pos.iterrows():
            st.markdown(f"<div class='insight-card'>{r['Goal A']} ↔ {r['Goal B']}: "
                        f"<b>r = {r.Correlation:.2f}</b></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("**⚖️ Strongest negative (potential trade-offs)**")
        neg = corr_pairs[corr_pairs.Correlation < 0].head(5)
        for _, r in neg.iterrows():
            st.markdown(f"<div class='insight-card'>{r['Goal A']} ↔ {r['Goal B']}: "
                        f"<b>r = {r.Correlation:.2f}</b></div>", unsafe_allow_html=True)

    st.caption(
        "Note: correlation here reflects two global trend lines moving together over the same ~20-year window "
        "(e.g. both broadly improving with global development), which does not by itself prove one goal drives "
        "the other. Treat this matrix as a starting point for hypotheses, not a conclusion."
    )
