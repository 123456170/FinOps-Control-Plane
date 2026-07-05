import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import date, timedelta
from dataclasses import dataclass
from typing import Dict, List

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="CloudCost Copilot",
    page_icon="☁️",
    layout="wide",
)

# ---------------------------
# Mock Data Models
# ---------------------------
@dataclass
class User:
    email: str
    password: str
    name: str
    role: str
    org_id: str
    team: str


@dataclass
class CloudAccount:
    account_id: str
    org_id: str
    provider: str
    account_name: str
    status: str


# ---------------------------
# Seed Data
# ---------------------------
def seed_users() -> Dict[str, User]:
    return {
        "owner@acme.com": User("owner@acme.com", "password123", "Olivia Owner", "Owner", "org_1", "FinOps"),
        "admin@acme.com": User("admin@acme.com", "password123", "Adam Admin", "Admin", "org_1", "Engineering"),
        "member@acme.com": User("member@acme.com", "password123", "Mia Member", "Member", "org_1", "Data"),
        "viewer@acme.com": User("viewer@acme.com", "password123", "Victor Viewer", "Viewer", "org_1", "Ops"),
        "owner@beta.com": User("owner@beta.com", "password123", "Bella Beta", "Owner", "org_2", "Finance"),
    }


def seed_accounts() -> List[CloudAccount]:
    return [
        CloudAccount("aws_1001", "org_1", "AWS", "Acme-Prod-AWS", "Connected"),
        CloudAccount("gcp_1002", "org_1", "GCP", "Acme-Analytics-GCP", "Connected"),
        CloudAccount("az_1003", "org_1", "Azure", "Acme-Enterprise-Azure", "Connected"),
        CloudAccount("aws_2001", "org_2", "AWS", "Beta-Prod-AWS", "Connected"),
    ]


# ---------------------------
# Mock Connectors
# ---------------------------
def fetch_mock_billing(provider: str, account_id: str, days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(abs(hash(account_id)) % (2**32))
    end = date.today()
    start = end - timedelta(days=days - 1)
    dates = pd.date_range(start=start, end=end, freq="D")

    base = {"AWS": 1200, "GCP": 900, "Azure": 1000}.get(provider, 800)
    trend = np.linspace(0, 120, len(dates))
    noise = rng.normal(0, 90, len(dates))
    seasonality = 80 * np.sin(np.arange(len(dates)) * 2 * np.pi / 7)
    spend = np.maximum(50, base + trend + seasonality + noise)

    anomaly_idx = rng.choice(len(dates), size=max(2, len(dates) // 30), replace=False)
    spend[anomaly_idx] *= rng.uniform(1.5, 2.4, size=len(anomaly_idx))

    return pd.DataFrame(
        {
            "date": dates,
            "provider": provider,
            "account_id": account_id,
            "daily_spend_usd": spend.round(2),
        }
    )


# ---------------------------
# Ingestion Pipeline
# ---------------------------
@st.cache_data(show_spinner=False)
def run_ingestion(org_id: str, accounts: List[CloudAccount], days: int = 90) -> pd.DataFrame:
    all_dfs = []
    for acct in accounts:
        if acct.org_id == org_id and acct.status == "Connected":
            all_dfs.append(fetch_mock_billing(acct.provider, acct.account_id, days=days))

    if not all_dfs:
        return pd.DataFrame(columns=["date", "provider", "account_id", "daily_spend_usd"])

    return pd.concat(all_dfs, ignore_index=True)


# ---------------------------
# Analytics
# ---------------------------
def detect_anomalies(df: pd.DataFrame, threshold_std: float = 2.0) -> pd.DataFrame:
    if df.empty:
        out = df.copy()
        out["is_anomaly"] = False
        out["z_score"] = 0.0
        return out

    result = []
    for acc, grp in df.groupby("account_id"):
        m = grp["daily_spend_usd"].mean()
        s = grp["daily_spend_usd"].std(ddof=0) or 1.0
        g = grp.copy()
        g["z_score"] = (g["daily_spend_usd"] - m) / s
        g["is_anomaly"] = g["z_score"].abs() >= threshold_std
        result.append(g)
    return pd.concat(result, ignore_index=True)


def forecast_next_30_days(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "forecast_spend_usd"])

    daily = df.groupby("date", as_index=False)["daily_spend_usd"].sum().sort_values("date")
    tail = daily.tail(14)
    base = tail["daily_spend_usd"].mean() if not tail.empty else daily["daily_spend_usd"].mean()
    trend = (
        (tail["daily_spend_usd"].iloc[-1] - tail["daily_spend_usd"].iloc[0]) / max(1, len(tail) - 1)
        if len(tail) > 1
        else 0
    )

    future_dates = pd.date_range(start=daily["date"].max() + pd.Timedelta(days=1), periods=30, freq="D")
    vals = []
    for i, d in enumerate(future_dates, start=1):
        pred = max(0, base + trend * i + 20 * np.sin(i * 2 * np.pi / 7))
        vals.append({"date": d, "forecast_spend_usd": round(float(pred), 2)})
    return pd.DataFrame(vals)


def generate_recommendations(df: pd.DataFrame, anomalies: pd.DataFrame) -> List[str]:
    if df.empty:
        return ["No billing data available. Connect cloud accounts and run ingestion."]

    recs = []
    provider_spend = df.groupby("provider")["daily_spend_usd"].mean().sort_values(ascending=False)
    if not provider_spend.empty:
        recs.append(
            f"Prioritize optimization in {provider_spend.index[0]}: it has the highest average daily spend."
        )

    anomaly_count = int(anomalies["is_anomaly"].sum()) if not anomalies.empty else 0
    if anomaly_count > 0:
        recs.append(
            f"Detected {anomaly_count} anomalous spend days. Enable budget alerts and approval workflows for bursty services."
        )

    recs.extend(
        [
            "Rightsize underutilized compute instances (CPU <40% for 7+ days).",
            "Purchase Savings Plans/Reserved Instances for stable workloads.",
            "Adopt storage lifecycle policies for cold/unused data.",
            "Enforce auto-shutdown schedules for non-production environments.",
            "Tag all resources and set chargeback reports by team/project.",
        ]
    )
    return recs


def ai_explain_anomaly(row: pd.Series) -> str:
    direction = "higher" if row["z_score"] > 0 else "lower"
    magnitude = abs(row["z_score"])
    return (
        f"On {row['date'].date()}, account {row['account_id']} had {direction}-than-usual spend "
        f"(${row['daily_spend_usd']:.2f}, z-score {magnitude:.2f}). "
        f"Likely causes: workload spike, misconfigured autoscaling, or one-time data transfer. "
        f"Suggested actions: inspect top services, validate deployment changes, and apply rightsizing."
    )


# ---------------------------
# Architecture Docs
# ---------------------------
API_DOC = """
### Backend REST API (Design)
- `POST /api/v1/auth/login` – authenticate user
- `GET /api/v1/orgs/{org_id}/accounts` – list cloud accounts
- `POST /api/v1/orgs/{org_id}/ingestion/run` – trigger billing ingestion
- `GET /api/v1/orgs/{org_id}/spend/daily?from=&to=` – daily spend
- `GET /api/v1/orgs/{org_id}/anomalies` – anomaly list
- `GET /api/v1/orgs/{org_id}/forecast?days=30` – forecast
- `GET /api/v1/orgs/{org_id}/recommendations` – optimization recommendations
- `POST /api/v1/assistant/explain` – explain anomaly + actions
"""

POSTGRES_SCHEMA = """
### PostgreSQL Schema (DDL)

CREATE TABLE organizations (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE users (
  id TEXT PRIMARY KEY,
  org_id TEXT REFERENCES organizations(id),
  email TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL,
  name TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('Owner','Admin','Member','Viewer')),
  team TEXT,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE cloud_accounts (
  id TEXT PRIMARY KEY,
  org_id TEXT REFERENCES organizations(id),
  provider TEXT NOT NULL CHECK (provider IN ('AWS','GCP','Azure')),
  account_name TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE billing_daily (
  id BIGSERIAL PRIMARY KEY,
  org_id TEXT REFERENCES organizations(id),
  account_id TEXT REFERENCES cloud_accounts(id),
  spend_date DATE NOT NULL,
  cost_usd NUMERIC(12,2) NOT NULL,
  service TEXT,
  tags JSONB,
  UNIQUE(org_id, account_id, spend_date, service)
);

CREATE TABLE anomalies (
  id BIGSERIAL PRIMARY KEY,
  org_id TEXT REFERENCES organizations(id),
  account_id TEXT REFERENCES cloud_accounts(id),
  spend_date DATE NOT NULL,
  z_score NUMERIC(8,4) NOT NULL,
  observed_cost_usd NUMERIC(12,2) NOT NULL,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE recommendations (
  id BIGSERIAL PRIMARY KEY,
  org_id TEXT REFERENCES organizations(id),
  title TEXT NOT NULL,
  description TEXT NOT NULL,
  estimated_savings_usd NUMERIC(12,2),
  status TEXT DEFAULT 'open',
  created_at TIMESTAMP DEFAULT NOW()
);
"""

ARCH_NOTES = """
### Background Jobs & Redis Caching
- Jobs: daily ingestion, anomaly scan, forecast refresh, recommendation refresh.
- Queue options: Celery/RQ with Redis broker.
- Cache keys:
  - `spend:org:{org_id}:last_30d`
  - `anomalies:org:{org_id}:latest`
  - `forecast:org:{org_id}:30d`
- TTL: 1h for dashboard reads.
"""

TEST_NOTES = """
### Tests (Suggested)
- Unit:
  - connector parsing/normalization
  - anomaly detector correctness
  - forecast function output bounds
  - recommendation rules
- Integration:
  - login + role guard checks
  - ingestion endpoint -> persisted rows
  - anomalies endpoint returns expected schema
"""

DOCKER_COMPOSE = """
### Docker Compose (Suggested)
version: "3.9"
services:
  web:
    build: .
    command: streamlit run app.py --server.port=8501 --server.address=0.0.0.0
    ports:
      - "8501:8501"
    depends_on:
      - db
      - redis
  db:
    image: postgres:16
    environment:
      POSTGRES_USER: finops
      POSTGRES_PASSWORD: finops
      POSTGRES_DB: cloudcost
    ports:
      - "5432:5432"
  redis:
    image: redis:7
    ports:
      - "6379:6379"
"""

README_SNIPPET = """
### Deployment
1. `pip install -r requirements.txt`
2. `streamlit run app.py`
3. (Prod) Put Streamlit behind Nginx + TLS, run with process manager, externalize secrets/env vars.
"""

# ---------------------------
# Session State
# ---------------------------
if "users" not in st.session_state:
    st.session_state.users = seed_users()
if "accounts" not in st.session_state:
    st.session_state.accounts = seed_accounts()
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None


# ---------------------------
# Auth UI
# ---------------------------
def login_view():
    st.title("☁️ CloudCost Copilot")
    st.caption("Multi-tenant FinOps SaaS (Streamlit prototype)")

    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Email", placeholder="owner@acme.com")
        password = st.text_input("Password", type="password", placeholder="password123")
        submitted = st.form_submit_button("Sign In")

    st.info("Demo users: owner@acme.com / admin@acme.com / member@acme.com / viewer@acme.com (password: password123)")

    if submitted:
        user = st.session_state.users.get(email.lower().strip())
        if user and user.password == password:
            st.session_state.auth_user = user
            st.success(f"Welcome, {user.name} ({user.role})")
            st.rerun()
        else:
            st.error("Invalid credentials.")


def app_view():
    user: User = st.session_state.auth_user
    org_id = user.org_id

    with st.sidebar:
        st.header("Workspace")
        st.write(f"**User:** {user.name}")
        st.write(f"**Org:** {org_id}")
        st.write(f"**Role:** {user.role}")
        st.write(f"**Team:** {user.team}")
        if st.button("Logout"):
            st.session_state.auth_user = None
            st.rerun()

        st.divider()
        st.subheader("Cloud Connectors")
        org_accounts = [a for a in st.session_state.accounts if a.org_id == org_id]
        for a in org_accounts:
            st.write(f"- {a.provider}: {a.account_name} ({a.status})")

    st.title("FinOps Control Plane")
    tab_dash, tab_anom, tab_fc, tab_recs, tab_ai, tab_arch = st.tabs(
        ["Daily Spend Dashboard", "Anomaly Detection", "Forecast", "Recommendations", "AI Assistant", "Architecture"]
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        days = st.selectbox("Ingestion Window (days)", [30, 60, 90, 180], index=2)
    with col2:
        if st.button("Run Ingestion Pipeline", use_container_width=True):
            _ = run_ingestion(org_id, st.session_state.accounts, days=days)
            st.success("Ingestion completed.")
    with col3:
        st.caption("Simulates AWS/GCP/Azure billing API pulls, normalization, and loading.")

    df = run_ingestion(org_id, st.session_state.accounts, days=days)
    anomalies = detect_anomalies(df)
    forecast_df = forecast_next_30_days(df)
    recs = generate_recommendations(df, anomalies)

    with tab_dash:
        st.subheader("Daily Spend")
        if df.empty:
            st.warning("No data yet. Run ingestion.")
        else:
            daily = df.groupby("date", as_index=False)["daily_spend_usd"].sum()
            total = daily["daily_spend_usd"].sum()
            avg = daily["daily_spend_usd"].mean()
            peak = daily["daily_spend_usd"].max()

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Spend", f"${total:,.2f}")
            m2.metric("Avg Daily Spend", f"${avg:,.2f}")
            m3.metric("Peak Daily Spend", f"${peak:,.2f}")

            fig = px.line(daily, x="date", y="daily_spend_usd", title="Organization Daily Spend")
            st.plotly_chart(fig, use_container_width=True)

            provider_daily = df.groupby(["date", "provider"], as_index=False)["daily_spend_usd"].sum()
            fig2 = px.area(provider_daily, x="date", y="daily_spend_usd", color="provider", title="Spend by Cloud Provider")
            st.plotly_chart(fig2, use_container_width=True)

    with tab_anom:
        st.subheader("Anomaly Detection")
        threshold = st.slider("Z-score threshold", 1.5, 4.0, 2.0, 0.1)
        anomalies = detect_anomalies(df, threshold_std=threshold)
        flagged = anomalies[anomalies["is_anomaly"]].sort_values("date", ascending=False)

        st.metric("Anomalies Found", int(flagged.shape[0]))
        if flagged.empty:
            st.success("No anomalies detected at current threshold.")
        else:
            st.dataframe(
                flagged[["date", "provider", "account_id", "daily_spend_usd", "z_score"]]
                .rename(columns={"daily_spend_usd": "spend_usd"})
                .reset_index(drop=True),
                use_container_width=True,
            )

    with tab_fc:
        st.subheader("30-Day Forecast")
        if forecast_df.empty:
            st.warning("Insufficient data for forecast.")
        else:
            hist = df.groupby("date", as_index=False)["daily_spend_usd"].sum().rename(columns={"daily_spend_usd": "actual"})
            fc = forecast_df.rename(columns={"forecast_spend_usd": "forecast"})
            fig = px.line(hist, x="date", y="actual", title="Actual vs Forecast")
            fig.add_scatter(x=fc["date"], y=fc["forecast"], mode="lines", name="forecast")
            st.plotly_chart(fig, use_container_width=True)

    with tab_recs:
        st.subheader("Optimization Recommendation Engine")
        for r in recs:
            st.markdown(f"- {r}")

    with tab_ai:
        st.subheader("AI Cost Assistant")
        st.caption("No API key needed. Rule-based assistant for demo purposes.")

        flagged = anomalies[anomalies["is_anomaly"]].sort_values("date", ascending=False)
        if flagged.empty:
            st.info("No anomalies currently flagged.")
        else:
            selected_idx = st.selectbox(
                "Select anomaly row to explain",
                options=list(flagged.index),
                format_func=lambda i: f"{flagged.loc[i, 'date'].date()} | {flagged.loc[i, 'account_id']} | ${flagged.loc[i, 'daily_spend_usd']:.2f}",
            )
            explanation = ai_explain_anomaly(flagged.loc[selected_idx])
            st.write(explanation)

        user_q = st.text_area("Ask the assistant", placeholder="How can we reduce compute costs this month?")
        if st.button("Get Answer"):
            q = user_q.lower().strip()
            if not q:
                st.warning("Please enter a question.")
            elif "anomal" in q:
                st.write("Focus on accounts with repeated spikes. Add budget thresholds, alert routing, and deployment-change correlation.")
            elif "compute" in q or "ec2" in q or "vm" in q:
                st.write("Use rightsizing + autoscaling policies + Savings Plans/Reserved capacity for stable baseline workloads.")
            elif "storage" in q or "s3" in q:
                st.write("Enable lifecycle tiering, remove orphaned volumes/snapshots, and compress/archive cold datasets.")
            else:
                st.write("Start with tagging coverage, owner accountability, budget alerts, and weekly FinOps reviews.")

    with tab_arch:
        st.subheader("Production Architecture Blueprint")
        st.markdown(API_DOC)
        st.markdown(POSTGRES_SCHEMA)
        st.markdown(ARCH_NOTES)
        st.markdown(TEST_NOTES)
        st.markdown(DOCKER_COMPOSE)
        st.markdown(README_SNIPPET)


if st.session_state.auth_user is None:
    login_view()
else:
    app_view()