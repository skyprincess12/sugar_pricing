"""
Sugar Price Monte Carlo Risk Model — Streamlit App
Run with: streamlit run sugar_montecarlo_app.py
Requires: pip install streamlit plotly numpy scipy
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sugar Price Risk Model",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  h1, h2, h3 { font-family: 'DM Serif Display', serif; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #0f1923;
    color: #e8dcc8;
  }
  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] .stSelectbox label,
  section[data-testid="stSidebar"] p {
    color: #c9bfac !important;
    font-size: 0.82rem;
    font-weight: 500;
    letter-spacing: 0.03em;
  }
  section[data-testid="stSidebar"] .stSlider > div > div > div { background: #d4a843; }

  /* Metric cards */
  div[data-testid="metric-container"] {
    background: #0f1923;
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    color: #e8dcc8;
  }
  div[data-testid="metric-container"] label { color: #8a9ab0 !important; font-size: 0.75rem; letter-spacing: 0.06em; text-transform: uppercase; }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] { color: #e8dcc8; font-size: 1.6rem; font-weight: 600; }
  div[data-testid="metric-container"] div[data-testid="stMetricDelta"] { font-size: 0.8rem; }

  /* Main area */
  .main .block-container { padding-top: 1.5rem; }
  .section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.1rem;
    color: #4a7fa5;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 0.3rem;
    margin: 1.5rem 0 1rem 0;
  }
  .info-pill {
    display: inline-block;
    background: #1e2d3d;
    color: #a8c4d8;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 2px 3px;
  }
  .alert-danger { background: #2d1a1a; border-left: 3px solid #e05252; padding: 0.6rem 1rem; border-radius: 6px; font-size: 0.85rem; color: #f5a0a0; }
  .alert-safe   { background: #122d1e; border-left: 3px solid #52c87a; padding: 0.6rem 1rem; border-radius: 6px; font-size: 0.85rem; color: #8de8a8; }
  .stButton > button {
    background: #d4a843;
    color: #0f1923;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    font-size: 0.95rem;
    padding: 0.55rem 1.8rem;
    letter-spacing: 0.04em;
    width: 100%;
  }
  .stButton > button:hover { background: #e8bf5a; color: #0f1923; }
</style>
""", unsafe_allow_html=True)


# ── Simulation engine ──────────────────────────────────────────────────────────
def run_gbm_terminal(S0, mu, sigma, T, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(N)
    return S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)


def run_mean_revert_terminal(S0, kappa, theta, sigma, T, N, steps_per_year, seed):
    rng = np.random.default_rng(seed)
    steps = max(1, int(T * steps_per_year))
    dt = T / steps
    ln_S = np.full(N, np.log(S0))
    ln_theta = np.log(theta) - sigma**2 / (2 * kappa)
    sqrt_dt = np.sqrt(dt)
    for _ in range(steps):
        Z = rng.standard_normal(N)
        ln_S += kappa * (ln_theta - ln_S) * dt + sigma * sqrt_dt * Z
    return np.exp(ln_S)


def run_gbm_paths(S0, mu, sigma, T, steps_per_year, K, seed):
    rng = np.random.default_rng(seed)
    steps = max(1, int(T * steps_per_year))
    dt = T / steps
    paths = np.zeros((steps + 1, K))
    paths[0] = S0
    for t in range(1, steps + 1):
        Z = rng.standard_normal(K)
        paths[t] = paths[t - 1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
    times = np.linspace(0, T, steps + 1)
    return times, paths


def run_mean_revert_paths(S0, kappa, theta, sigma, T, steps_per_year, K, seed):
    rng = np.random.default_rng(seed)
    steps = max(1, int(T * steps_per_year))
    dt = T / steps
    ln_theta = np.log(theta) - sigma**2 / (2 * kappa)
    sqrt_dt = np.sqrt(dt)
    ln_paths = np.zeros((steps + 1, K))
    ln_paths[0] = np.log(S0)
    for t in range(1, steps + 1):
        Z = rng.standard_normal(K)
        ln_paths[t] = ln_paths[t - 1] + kappa * (ln_theta - ln_paths[t - 1]) * dt + sigma * sqrt_dt * Z
    times = np.linspace(0, T, steps + 1)
    return times, np.exp(ln_paths)


# ── Sidebar inputs ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍬 Sugar Price\nMonte Carlo Risk Model")
    st.markdown("---")

    st.markdown("### Model Setup")
    model = st.selectbox("Price model", ["GBM (Lognormal)", "Mean-Reverting"], help="GBM: prices drift with random shocks. Mean-Reverting: prices tend to return to a long-run average.")

    S0 = st.number_input("Current spot price (₱/Lkg)", min_value=100.0, max_value=20000.0, value=2400.0, step=50.0)
    T  = st.slider("Forecast horizon (years)", 1, 15, 5)

    st.markdown("---")
    st.markdown("### Model Parameters")

    if "GBM" in model:
        mu    = st.slider("Annual drift μ", -0.20, 0.30, 0.03, 0.01, format="%.2f", help="Expected annual price growth (e.g. 0.03 = 3%/yr)")
        sigma = st.slider("Annual volatility σ", 0.01, 0.60, 0.18, 0.01, format="%.2f", help="Higher = more uncertainty in price paths")
    else:
        kappa = st.slider("Mean-reversion speed κ", 0.05, 3.0, 0.60, 0.05, format="%.2f", help="How fast prices return to the long-run mean (higher = faster)")
        theta = st.number_input("Long-run mean θ (₱/Lkg)", min_value=100.0, max_value=20000.0, value=2400.0, step=50.0)
        sigma = st.slider("Annual volatility σ", 0.01, 0.60, 0.18, 0.01, format="%.2f")

    st.markdown("---")
    st.markdown("### Risk & Volume")
    breakeven = st.number_input("Break-even / alert price (₱/Lkg)", min_value=0.0, max_value=20000.0, value=2000.0, step=50.0)
    volume    = st.number_input("Annual volume (Lkg, 0 = ignore)", min_value=0.0, value=0.0, step=1000.0)

    st.markdown("---")
    st.markdown("### Simulation Settings")
    N    = st.select_slider("Terminal simulations (N)", [1000, 2000, 5000, 10000, 20000], value=5000)
    K    = st.slider("Sample paths to display", 10, 100, 30)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42)

    run = st.button("▶  Run Simulation", use_container_width=True)


# ── Title ──────────────────────────────────────────────────────────────────────
st.title("Sugar Price Monte Carlo Risk Model")
col_model, col_spot, col_horizon = st.columns(3)
with col_model:
    st.markdown(f'<span class="info-pill">Model: {model}</span>', unsafe_allow_html=True)
with col_spot:
    st.markdown(f'<span class="info-pill">Spot: ₱{S0:,.0f}/Lkg</span>', unsafe_allow_html=True)
with col_horizon:
    st.markdown(f'<span class="info-pill">Horizon: {T} yr{"s" if T>1 else ""}</span>', unsafe_allow_html=True)

if not run:
    st.info("👈  Adjust the settings in the sidebar, then click **Run Simulation** to generate results.", icon="💡")
    st.stop()


# ── Run simulation ─────────────────────────────────────────────────────────────
with st.spinner("Running Monte Carlo simulation…"):
    if "GBM" in model:
        terminal = run_gbm_terminal(S0, mu, sigma, T, N, seed)
        times, paths = run_gbm_paths(S0, mu, sigma, T, 12, K, seed + 1)
    else:
        terminal = run_mean_revert_terminal(S0, kappa, theta, sigma, T, N, 12, seed)
        times, paths = run_mean_revert_paths(S0, kappa, theta, sigma, T, 12, K, seed + 1)

    mean_p   = float(np.mean(terminal))
    median_p = float(np.median(terminal))
    std_p    = float(np.std(terminal))
    p05      = float(np.percentile(terminal, 5))
    p25      = float(np.percentile(terminal, 25))
    p75      = float(np.percentile(terminal, 75))
    p95      = float(np.percentile(terminal, 95))
    var95    = S0 - p05
    es_vals  = terminal[terminal <= p05]
    es95     = float(np.mean(es_vals)) if len(es_vals) > 0 else p05
    prob_be  = float(np.mean(terminal <= breakeven))
    rev_risk = var95 * volume if volume > 0 else None


# ── KPI row ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Key Statistics at Horizon</div>', unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Mean Price",   f"₱{mean_p:,.0f}",  f"{(mean_p/S0-1)*100:+.1f}% vs spot")
k2.metric("Median Price", f"₱{median_p:,.0f}", f"{(median_p/S0-1)*100:+.1f}% vs spot")
k3.metric("Std Deviation", f"₱{std_p:,.0f}")
k4.metric("VaR 95%",      f"₱{var95:,.0f}",   "Max likely downside (1-in-20)")
k5.metric("P(Price ≤ Break-even)", f"{prob_be*100:.1f}%")

# Risk alert
st.markdown("")
if prob_be > 0.30:
    st.markdown(f'<div class="alert-danger">⚠️  High risk: there is a <b>{prob_be*100:.1f}%</b> probability that the terminal price falls at or below your break-even of ₱{breakeven:,.0f}/Lkg.</div>', unsafe_allow_html=True)
elif prob_be > 0.10:
    st.markdown(f'<div class="alert-danger">⚠️  Moderate risk: <b>{prob_be*100:.1f}%</b> probability of finishing at or below ₱{breakeven:,.0f}/Lkg.</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="alert-safe">✅  Low risk: only <b>{prob_be*100:.1f}%</b> probability of finishing at or below ₱{breakeven:,.0f}/Lkg.</div>', unsafe_allow_html=True)

if rev_risk is not None:
    st.markdown(f'<div class="alert-danger" style="margin-top:6px">Revenue at Risk (VaR × Volume): <b>₱{rev_risk:,.0f}</b></div>', unsafe_allow_html=True)


# ── Charts ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Price Distribution at Horizon</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 Distribution", "📈 Price Paths", "🔢 Percentile Table"])

DARK_BG   = "#0f1923"
GRID_CLR  = "#1e2d3d"
TEXT_CLR  = "#c9bfac"
GOLD      = "#d4a843"
TEAL      = "#4a9fb5"
RED_ALERT = "#e05252"
GREEN_OK  = "#52c87a"

# ── Tab 1: Distribution ──
with tab1:
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=terminal,
        nbinsx=80,
        name="Simulated prices",
        marker_color=TEAL,
        opacity=0.75,
        hovertemplate="Price: ₱%{x:,.0f}<br>Count: %{y}<extra></extra>",
    ))

    # Shading: below P05
    hist_vals, bin_edges = np.histogram(terminal, bins=80)
    below_p05_mask = bin_edges[:-1] <= p05
    fig.add_trace(go.Bar(
        x=bin_edges[:-1][below_p05_mask],
        y=hist_vals[below_p05_mask],
        width=np.diff(bin_edges)[0],
        marker_color=RED_ALERT,
        opacity=0.6,
        name="Below P05 (VaR zone)",
        hovertemplate="Price: ₱%{x:,.0f}<br>Count: %{y}<extra></extra>",
    ))

    # Vertical lines
    for val, label, color in [
        (p05,      f"P05  ₱{p05:,.0f}",      RED_ALERT),
        (p95,      f"P95  ₱{p95:,.0f}",      GREEN_OK),
        (mean_p,   f"Mean ₱{mean_p:,.0f}",   GOLD),
        (breakeven,f"Break-even ₱{breakeven:,.0f}", "#e8a0a0"),
    ]:
        fig.add_vline(x=val, line_dash="dash", line_color=color, line_width=1.5,
                      annotation_text=label, annotation_font_color=color,
                      annotation_font_size=11, annotation_position="top")

    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font_color=TEXT_CLR,
        xaxis=dict(title="Terminal Price (₱/Lkg)", gridcolor=GRID_CLR, zeroline=False),
        yaxis=dict(title="Number of simulations", gridcolor=GRID_CLR),
        legend=dict(bgcolor=DARK_BG, bordercolor=GRID_CLR, borderwidth=1),
        margin=dict(t=30, b=50, l=50, r=30),
        height=420,
        barmode="overlay",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Annotations
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P05 (worst 5%)",  f"₱{p05:,.0f}",  f"{(p05/S0-1)*100:+.1f}% vs spot")
    c2.metric("P25",             f"₱{p25:,.0f}",  f"{(p25/S0-1)*100:+.1f}% vs spot")
    c3.metric("P75",             f"₱{p75:,.0f}",  f"{(p75/S0-1)*100:+.1f}% vs spot")
    c4.metric("P95 (best 5%)",   f"₱{p95:,.0f}",  f"{(p95/S0-1)*100:+.1f}% vs spot")

    st.caption(f"Expected Shortfall (avg price when ≤ P05): **₱{es95:,.0f}/Lkg**  —  Based on {N:,} simulations.")


# ── Tab 2: Paths ──
with tab2:
    fig2 = go.Figure()

    # Fan: P05–P95 and P25–P75
    path_at_t = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
    fig2.add_trace(go.Scatter(
        x=np.concatenate([times, times[::-1]]),
        y=np.concatenate([path_at_t[4], path_at_t[0][::-1]]),
        fill="toself", fillcolor="rgba(74,159,181,0.1)", line_color="rgba(0,0,0,0)",
        name="P05–P95 range", hoverinfo="skip",
    ))
    fig2.add_trace(go.Scatter(
        x=np.concatenate([times, times[::-1]]),
        y=np.concatenate([path_at_t[3], path_at_t[1][::-1]]),
        fill="toself", fillcolor="rgba(74,159,181,0.2)", line_color="rgba(0,0,0,0)",
        name="P25–P75 range", hoverinfo="skip",
    ))

    # Sample paths
    display_k = min(K, 25)
    for i in range(display_k):
        fig2.add_trace(go.Scatter(
            x=times, y=paths[:, i],
            mode="lines", line=dict(color=TEAL, width=0.6),
            opacity=0.35, showlegend=False, hoverinfo="skip",
        ))

    # Median path
    fig2.add_trace(go.Scatter(
        x=times, y=path_at_t[2], mode="lines",
        line=dict(color=GOLD, width=2.5), name="Median path",
    ))

    # Break-even line
    fig2.add_hline(y=breakeven, line_dash="dot", line_color=RED_ALERT, line_width=1.5,
                   annotation_text=f"Break-even ₱{breakeven:,.0f}", annotation_font_color=RED_ALERT)

    fig2.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font_color=TEXT_CLR,
        xaxis=dict(title="Years from now", gridcolor=GRID_CLR),
        yaxis=dict(title="Price (₱/Lkg)", gridcolor=GRID_CLR),
        legend=dict(bgcolor=DARK_BG, bordercolor=GRID_CLR, borderwidth=1),
        margin=dict(t=30, b=50, l=50, r=30),
        height=430,
    )
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(f"Showing {display_k} sample paths with P05–P95 and P25–P75 confidence bands.")


# ── Tab 3: Percentile table ──
with tab3:
    pcts = [1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95, 99]
    vals = np.percentile(terminal, pcts)
    rows = []
    for p, v in zip(pcts, vals):
        chg = (v / S0 - 1) * 100
        rows.append({
            "Percentile": f"P{p:02d}",
            "Price (₱/Lkg)": f"₱{v:,.0f}",
            "Change vs Spot": f"{chg:+.1f}%",
            "Below Break-even?": "❌ Yes" if v <= breakeven else "✅ No",
        })

    import pandas as pd
    df_table = pd.DataFrame(rows)
    st.dataframe(df_table, use_container_width=True, hide_index=True, height=520)
    st.caption(f"Spot price: ₱{S0:,.0f}/Lkg | Break-even: ₱{breakeven:,.0f}/Lkg | Model: {model}")


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Mill-gate raw sugar price model. "
    "GBM assumes lognormally distributed returns. "
    "Mean-Reverting uses an Ornstein–Uhlenbeck process on log-prices. "
    "Results are probabilistic estimates, not forecasts."
)
