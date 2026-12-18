import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from pytorch_tabnet.tab_model import TabNetClassifier

# --- CONSTANTS ---
MODEL_PATH = "tabnet_fraud_model.zip"
PREPROCESSOR_PATH = "preprocessors.joblib"
FRAUD_CLASS_WEIGHT = 50.0  # Must match weights={0: 1, 1: 50} in fraud_detection.py

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="FinGuard Enterprise | TabNet Fraud & Risk Ops",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ---
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.15rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.15rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .stop-switch-banner {
        background-color: #7F1D1D;
        color: white;
        padding: 0.85rem 1.2rem;
        border-radius: 0.5rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- BAYES PRIOR-ODDS CALIBRATION HELPERS ---
def bayes_calibrate(p_weighted, weight_ratio: float = FRAUD_CLASS_WEIGHT):
    """Convert weighted TabNet output probability back to real-world prior scale."""
    p_w = np.clip(np.asarray(p_weighted, dtype=np.float64), 0.0, 1.0)
    scaled = p_w / weight_ratio
    p_real = scaled / ((1.0 - p_w) + scaled)
    return float(p_real) if np.ndim(p_weighted) == 0 else p_real


def raw_from_calibrated(p_real, weight_ratio: float = FRAUD_CLASS_WEIGHT):
    """Convert a real-world probability back to the equivalent weighted cutoff."""
    p_r = np.clip(np.asarray(p_real, dtype=np.float64), 0.0, 1.0)
    num = weight_ratio * p_r
    p_w = num / ((1.0 - p_r) + num)
    return float(p_w) if np.ndim(p_real) == 0 else p_w


# --- LOAD SAVED TABNET MODEL & PREPROCESSOR BUNDLE ---
@st.cache_resource
def load_artifacts():
    clf = TabNetClassifier()
    clf.load_model(MODEL_PATH)
    prep = joblib.load(PREPROCESSOR_PATH)
    return clf, prep


try:
    model, prep = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Missing required artifact ({e.filename}). "
        f"Ensure both `{MODEL_PATH}` and `{PREPROCESSOR_PATH}` are in the same folder as `app.py`."
    )
    st.stop()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

FEATURE_NAMES = prep["feature_names"]
SAVED_RAW_THRESHOLD = float(prep.get("threshold", 0.9996))
SAVED_CAL_THRESHOLD_PCT = bayes_calibrate(SAVED_RAW_THRESHOLD) * 100.0
TEST_ROC_AUC = float(prep.get("test_roc_auc", 0.9928))
TEST_PR_AUC = float(prep.get("test_pr_auc", 0.8235))


# --- SHARED INFERENCE PREPROCESSING PIPELINE ---
def preprocess_dataframe(raw_df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Transform raw PaySim or 8-feature CSV rows identically to fraud_detection.py."""
    df = raw_df.copy()
    feature_names = bundle["feature_names"]
    cat_cols = bundle.get("cat_cols") or []
    binary_cols = bundle.get("binary_cols") or []
    num_cols = bundle.get("num_cols") or []
    cat_imputer = bundle.get("cat_imputer")
    num_imputer = bundle.get("num_imputer")
    cat_maps = bundle.get("cat_maps") or {}
    scaler = bundle.get("scaler")
    cols_to_drop = bundle.get("cols_to_drop") or []

    # Engineer 1-bit merchant flag if missing (supports raw PaySim CSVs and 8-col inputs)
    if "dest_is_merchant" in feature_names and "dest_is_merchant" not in df.columns:
        if "nameDest" in df.columns:
            df["dest_is_merchant"] = df["nameDest"].astype(str).str.startswith("M").astype(np.float32)
        elif "type" in df.columns:
            df["dest_is_merchant"] = (
                df["type"].astype(str).str.upper() == "PAYMENT"
            ).astype(np.float32)
        else:
            raise ValueError("Cannot derive `dest_is_merchant`: provide `dest_is_merchant`, `nameDest`, or `type`.")

    # Drop target labels, raw high-cardinality account IDs, and zero-variance columns
    drop_candidates = set(cols_to_drop) | {
        "nameOrig", "nameDest", "name_orig", "name_dest",
        "is_fraud", "Is Fraud?", "Class", "isFraud", "Fraud",
    }
    present_drops = [c for c in drop_candidates if c in df.columns and c not in feature_names]
    if present_drops:
        df = df.drop(columns=present_drops)

    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    df = df[feature_names].copy()

    # Categorical imputation + embedding map lookup (safe unseen fallback -> unknown_idx)
    if cat_cols:
        if cat_imputer is not None:
            cat_fill = getattr(cat_imputer, "fill_value", "Unknown")
            for col in cat_cols:
                df[col] = df[col].fillna(cat_fill)
        for col in cat_cols:
            info = cat_maps[col]
            mapping = info["mapping"]
            unknown_idx = info["unknown_idx"]
            df[col] = (
                df[col]
                .astype(str)
                .map(mapping)
                .fillna(unknown_idx)
                .astype(np.int64)
            )

    # Binary engineered columns (never scaled)
    for col in binary_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)

    # Numeric imputation + scaling (maps training medians by column name to handle dropped cols)
    if num_cols:
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

        if num_imputer is not None:
            fit_cols = list(getattr(num_imputer, "feature_names_in_", num_cols))
            medians = dict(zip(fit_cols, num_imputer.statistics_))
            for col in num_cols:
                fill_val = medians.get(col, df[col].median())
                df[col] = df[col].fillna(0.0 if pd.isna(fill_val) else float(fill_val))
        else:
            df[num_cols] = df[num_cols].fillna(0.0)

        if scaler is not None:
            df[num_cols] = scaler.transform(df[num_cols])

    arr = df[feature_names].values.astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values detected after preprocessing.")
    return arr


# --- SESSION STATE INITIALIZATION ---
defaults = {
    "tx_type": "PAYMENT",
    "prev_tx_type": "PAYMENT",
    "step": 1,
    "amount": 250.0,
    "old_orig": 5000.0,
    "dest_is_merchant": True,
    "is_new_recipient": False,
    "new_device": False,
    "geo_anomaly": False,
    "high_velocity": False,
    "stop_switch_active": False,
    "customer_tx_limit": 25000.0,
    "trusted_person_enabled": True,
    "audit_log": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def set_preset(
    tx_type,
    amt,
    o_orig,
    step=1,
    dest_merchant=None,
    new_recip=False,
    new_dev=False,
    geo=False,
    vel=False,
):
    st.session_state.tx_type = tx_type
    st.session_state.prev_tx_type = tx_type
    st.session_state.step = int(step)
    st.session_state.amount = float(amt)
    st.session_state.old_orig = float(o_orig)
    st.session_state.dest_is_merchant = (
        (tx_type == "PAYMENT") if dest_merchant is None else bool(dest_merchant)
    )
    st.session_state.is_new_recipient = new_recip
    st.session_state.new_device = new_dev
    st.session_state.geo_anomaly = geo
    st.session_state.high_velocity = vel


# --- FRAUD TYPOLOGY & CUSTOMER ADVISORY ENGINE ---
def diagnose_fraud_and_advise(
    tx_type, amount, old_orig, new_orig, is_new_recipient, ctx_flags, decision_zone
):
    drain_ratio = (amount / old_orig * 100) if (old_orig > 0 and tx_type != "CASH_IN") else 0.0

    if decision_zone == "GREEN":
        return {
            "typology": "Legitimate Transaction Pattern",
            "severity": "LOW",
            "summary": "Calibrated TabNet probability and session signals align with normal customer behavior.",
            "customer_actions": [
                "Cleared for instant settlement with zero step-up friction.",
                "Keep real-time SMS/App alerts enabled for continuous account monitoring.",
                "Never share UPI PIN, OTP, or banking credentials with unverified callers.",
            ],
        }

    if decision_zone == "AMBER":
        return {
            "typology": "Moderate Anomaly — Step-Up Verification Required",
            "severity": "MEDIUM",
            "summary": "Calibrated probability or contextual risk crossed the Amber guardrail; routed to Risk-Based Authentication.",
            "customer_actions": [
                "**Complete Dynamic 2FA / Biometric Check:** Verify transaction parameters (amount & payee) via app-bound biometric token.",
                "**Trusted Person Mechanism (TPM) Approval:** If enabled, secondary confirmation from your registered Trusted Contact is requested before release.",
                "**Verify Payee Details:** Confirm the recipient was not provided via an unsolicited call, SMS, or screen-sharing app.",
            ],
        }

    # RED ZONE DIAGNOSES
    if drain_ratio >= 85.0 and tx_type in ["TRANSFER", "CASH_OUT"]:
        return {
            "typology": "Account Takeover (ATO) & Full-Balance Drain",
            "severity": "CRITICAL",
            "summary": f"Attempted liquidation of {drain_ratio:.1f}% of available funds in a single {tx_type} operation.",
            "customer_actions": [
                "**Activate Emergency Stop Switch:** Immediately halt all customer-initiated outbound debits (inward credits remain unaffected).",
                "**Revoke Active Sessions & Reset Password:** Force-logout all devices and reset net-banking/UPI credentials.",
                "**Check for SIM-Swap / Malware:** Verify cellular network connectivity and uninstall any third-party remote-access apps.",
                "**File Cyber-Fraud Dispute:** Report immediately to preserve zero-liability protection.",
            ],
        }

    if tx_type == "TRANSFER" and is_new_recipient:
        return {
            "typology": "Money Mule / Funnel Account Routing",
            "severity": "HIGH",
            "summary": "Funds routed to a newly added or zero-balance destination account commonly used to layer illicit proceeds.",
            "customer_actions": [
                "**Independent Beneficiary Verification:** Call the recipient via a known, trusted phone number before re-initiating.",
                "**Avoid Task/Commission Scams:** Never receive or forward funds on behalf of unknown third parties.",
                "**Enforce Beneficiary Cooling-Off:** Apply a 24-hour cooling window for newly added payees.",
            ],
        }

    if tx_type in ["CASH_OUT", "DEBIT"]:
        return {
            "typology": "Unauthorized Card / ATM Skimming Attack",
            "severity": "HIGH",
            "summary": f"Anomalous {tx_type} withdrawal of ${amount:,.2f} flagged by TabNet feature masks.",
            "customer_actions": [
                "**Hotlist Card Immediately:** Disable physical and virtual card channels via Customer Controls.",
                "**Regenerate PIN & Restrict Channels:** Reset ATM PIN and disable international/contactless usage.",
                "**Audit Mini-Statement:** Check for small unauthorized 'card-testing' debits.",
            ],
        }

    return {
        "typology": "Authorized Push Payment (APP) / Social Engineering Scam",
        "severity": "HIGH",
        "summary": "High-risk payment anomaly matching impersonation, fake KYC update, or urgent payment coercion.",
        "customer_actions": [
            "**Pause & Verify Caller Claims:** Banks and police never threaten digital arrest or ask you to move money to a 'safe account'.",
            "**Never Approve Unknown Collect Requests:** Entering your PIN/OTP always *deducts* funds—never use it to claim refunds.",
            "**Call Official Bank Helpline:** Dial the toll-free number on the back of your debit card.",
        ],
    }


# --- HEADER ---
st.markdown(
    '<div class="main-header">🛡️ FinGuard Enterprise: AI Fraud Detection & Risk Ops Platform</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">PyTorch TabNet (8 Features • Weighted Sampling • Bayes-Calibrated Routing) | Shreyansh Giri (CSE • Roll No: 2408390100060)</div>',
    unsafe_allow_html=True,
)

if st.session_state.stop_switch_active:
    st.markdown(
        '<div class="stop-switch-banner">🛑 EMERGENCY STOP SWITCH ACTIVE: All customer-initiated outbound debits are LOCKED. Inward credits remain active.</div>',
        unsafe_allow_html=True,
    )

# --- SIDEBAR: PRESETS, CUSTOMER CONTROLS & CALIBRATED POLICY SLIDERS ---
with st.sidebar:
    st.header("⚡ Live Demo Scenarios")
    st.caption("One-click simulation presets:")

    if st.button("✅ Normal Merchant Payment", width="stretch"):
        set_preset("PAYMENT", 250.0, 5000.0, step=12, dest_merchant=True)

    if st.button("🟡 Medium-Risk Step-Up Case", width="stretch"):
        set_preset("TRANSFER", 3200.0, 8000.0, step=24, dest_merchant=False, new_dev=True)

    if st.button("🚨 Account Takeover Drain", width="stretch"):
        set_preset("TRANSFER", 9500.0, 9500.0, step=10, dest_merchant=False, new_recip=True, new_dev=True, geo=True, vel=True)

    if st.button("🕵️ Mule Account Transfer", width="stretch"):
        set_preset("TRANSFER", 4500.0, 12000.0, step=35, dest_merchant=False, new_recip=True, vel=True)

    if st.button("💳 Suspicious ATM Cash-Out", width="stretch"):
        set_preset("CASH_OUT", 15000.0, 15000.0, step=18, dest_merchant=False, geo=True)

    st.divider()
    st.header("🔒 Customer Self-Controls")
    st.session_state.stop_switch_active = st.toggle(
        "🛑 Emergency Outbound Stop Switch",
        value=st.session_state.stop_switch_active,
        help="Immediately blocks all outbound customer-initiated debits while keeping inward credits active.",
    )
    st.session_state.customer_tx_limit = st.number_input(
        "Per-Transaction Self Limit ($)",
        min_value=100.0,
        max_value=100000.0,
        value=float(st.session_state.customer_tx_limit),
        step=500.0,
    )
    st.session_state.trusted_person_enabled = st.checkbox(
        "Trusted Person Mechanism (TPM)",
        value=st.session_state.trusted_person_enabled,
        help="Requires secondary approval from a registered Trusted Contact for Amber-zone transfers.",
    )

    st.divider()
    st.header("🎛️ Calibrated Risk Policy Bands")
    default_amber_pct = round(bayes_calibrate(0.50) * 100.0, 1)  # 2.0% (exact 1.96% -> p_w=0.50)
    default_red_pct = min(99.5, max(50.0, round(SAVED_CAL_THRESHOLD_PCT, 1)))  # 98.0% (p_w=0.9996)

    amber_thresh = st.slider(
        "Amber Step-Up Threshold (p_real %)",
        min_value=0.5,
        max_value=49.5,
        value=float(default_amber_pct),
        step=0.5,
        help="Transactions above this Bayes-calibrated probability trigger Step-Up Auth.",
    )
    red_thresh = st.slider(
        "Red Auto-Block Threshold (p_real %)",
        min_value=50.0,
        max_value=99.5,
        value=float(default_red_pct),
        step=0.1,
        help="Transactions above this Bayes-calibrated probability are auto-blocked.",
    )

    amber_raw_eq = raw_from_calibrated(amber_thresh / 100.0)
    red_raw_eq = raw_from_calibrated(red_thresh / 100.0)
    st.caption(
        f"Equivalent raw `p_w` cutoffs (w={FRAUD_CLASS_WEIGHT:.0f}×): "
        f"Amber `{amber_raw_eq:.4f}` | Red `{red_raw_eq:.4f}` "
        f"(Val F1-optimal: `{SAVED_RAW_THRESHOLD:.4f}` → `{SAVED_CAL_THRESHOLD_PCT:.2f}%`)."
    )

# --- MAIN NAVIGATION TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Real-Time Risk & Decision Engine",
    "📂 Batch CSV Audit",
    "📋 Analyst Case Queue & HITL",
    "📊 Executive ROI & XAI Telemetry",
])

# ==========================================
# TAB 1: REAL-TIME RISK & DECISION ENGINE
# ==========================================
with tab1:
    col_input, col_result = st.columns([1.05, 1.15], gap="large")

    with col_input:
        st.subheader("1. Transaction & Session Telemetry")

        tx_type_options = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
        tx_type = st.selectbox(
            "Transaction Channel",
            tx_type_options,
            index=tx_type_options.index(st.session_state.tx_type),
        )
        # Auto-sync merchant default only when the user manually changes channel
        if tx_type != st.session_state.prev_tx_type:
            st.session_state.tx_type = tx_type
            st.session_state.prev_tx_type = tx_type
            st.session_state.dest_is_merchant = tx_type == "PAYMENT"

        c1, c2, c3 = st.columns([1.2, 1.2, 0.85])
        with c1:
            amount = st.number_input(
                "Transaction Amount ($)",
                min_value=0.0,
                value=float(st.session_state.amount),
                step=100.0,
            )
        with c2:
            old_orig = st.number_input(
                "Sender Current Balance ($)",
                min_value=0.0,
                value=float(st.session_state.old_orig),
                step=500.0,
            )
        with c3:
            step = st.number_input(
                "Hour (`step`)",
                min_value=1,
                max_value=744,
                value=int(st.session_state.step),
                step=1,
                help="PaySim time step (1–744 hours).",
            )

        f1, f2 = st.columns(2)
        dest_is_merchant = f1.checkbox(
            "Destination is a Merchant (`M...`)",
            value=bool(st.session_state.dest_is_merchant),
            help="Maps to engineered `dest_is_merchant` flag (1 for merchant, 0 for customer).",
        )
        st.session_state.dest_is_merchant = dest_is_merchant

        is_new_recipient = False
        if tx_type == "TRANSFER":
            is_new_recipient = f2.checkbox(
                "New / $0-balance recipient",
                value=bool(st.session_state.is_new_recipient),
            )

        # Contextual Behavioral & Device Signals
        st.markdown("#### 📱 Contextual Session & Device Signals")
        s1, s2, s3 = st.columns(3)
        new_device = s1.checkbox("New Device / SIM", value=st.session_state.new_device)
        geo_anomaly = s2.checkbox("Geo-Velocity Jump", value=st.session_state.geo_anomaly)
        high_velocity = s3.checkbox("Burst Velocity (4+/10m)", value=st.session_state.high_velocity)

        # Automatic Balance Ledger Calculation
        if tx_type == "CASH_IN":
            new_orig = old_orig + amount
            old_dest, new_dest = 0.0, 0.0
            insufficient_funds = False
        else:
            insufficient_funds = amount > old_orig
            new_orig = max(0.0, old_orig - amount)
            if tx_type == "TRANSFER":
                old_dest = 0.0 if is_new_recipient else 1500.0
                new_dest = old_dest + amount
            else:
                old_dest, new_dest = 0.0, 0.0

        # Auto-Calculated Ledger Preview
        st.markdown("#### 🧾 Auto-Calculated Ledger State")
        l1, l2 = st.columns(2)
        l1.metric(
            "Sender Post-Tx Balance",
            f"${new_orig:,.2f}",
            delta=f"{'+' if tx_type == 'CASH_IN' else '-'}${amount:,.2f}",
            delta_color="normal" if tx_type == "CASH_IN" else "off",
        )
        if tx_type == "TRANSFER":
            l2.metric(
                "Recipient Post-Tx Balance",
                f"${new_dest:,.2f}",
                delta=f"+${amount:,.2f} (Old: ${old_dest:,.2f})",
            )
        else:
            l2.metric(
                "Recipient Ledger",
                "Merchant (`M`)" if dest_is_merchant else "Customer (`C`)",
                delta="No dest ledger tracked" if dest_is_merchant else "External/ATM channel",
                delta_color="off",
            )

        if insufficient_funds:
            st.warning("⚠️ Amount exceeds available balance. Post-transaction balance clamped to $0.00.")

        analyze_btn = st.button("🚀 Evaluate Transaction Risk", type="primary", width="stretch")

        # Interactive What-If Sensitivity Curve (8 features -> preprocessors.joblib -> Bayes-calibrated)
        with st.expander("📈 Amount Risk Sensitivity Curve (Current Balance)"):
            test_amounts = np.linspace(0.0, max(old_orig * 1.1, 1000.0), 25)
            sim_rows = []
            for a in test_amounts:
                n_o = (old_orig + a) if tx_type == "CASH_IN" else max(0.0, old_orig - a)
                o_d = (0.0 if is_new_recipient else 1500.0) if tx_type == "TRANSFER" else 0.0
                n_d = (o_d + a) if tx_type == "TRANSFER" else 0.0
                sim_rows.append({
                    "step": float(step),
                    "type": tx_type,
                    "amount": float(a),
                    "oldbalanceOrg": float(old_orig),
                    "newbalanceOrig": float(n_o),
                    "oldbalanceDest": float(o_d),
                    "newbalanceDest": float(n_d),
                    "dest_is_merchant": float(dest_is_merchant),
                })
            X_sim = preprocess_dataframe(pd.DataFrame(sim_rows), prep)
            sim_raw = model.predict_proba(X_sim)[:, 1]
            sim_cal = bayes_calibrate(sim_raw) * 100.0
            sim_df = pd.DataFrame({
                "Amount ($)": test_amounts,
                "Calibrated Risk (%)": sim_cal,
                "Raw Weighted Score (%)": sim_raw * 100.0,
            }).set_index("Amount ($)")
            st.line_chart(sim_df)

    with col_result:
        st.subheader("2. Hybrid Risk Decision & Advisory")

        if analyze_btn:
            # 1. Check Customer Stop Switch & Self-Limit Guardrails first
            if st.session_state.stop_switch_active and tx_type != "CASH_IN":
                st.error("### 🛑 BLOCKED BY CUSTOMER STOP SWITCH")
                st.write(
                    "Customer-initiated outbound debits are currently disabled via the Emergency Stop Switch. "
                    "Deactivate the switch in the sidebar after completing identity verification to resume payments."
                )
            elif amount > st.session_state.customer_tx_limit and tx_type != "CASH_IN":
                st.warning(f"### ⚠️ BLOCKED BY CUSTOMER SELF-LIMIT (${st.session_state.customer_tx_limit:,.2f})")
                st.write(f"Transaction amount (${amount:,.2f}) exceeds your configured per-transaction limit.")
            else:
                # 2. TabNet Neural Inference (identical preprocessing to fraud_detection.py)
                single_df = pd.DataFrame([{
                    "step": float(step),
                    "type": tx_type,
                    "amount": float(amount),
                    "oldbalanceOrg": float(old_orig),
                    "newbalanceOrig": float(new_orig),
                    "oldbalanceDest": float(old_dest),
                    "newbalanceDest": float(new_dest),
                    "dest_is_merchant": float(dest_is_merchant),
                }])
                X_proc = preprocess_dataframe(single_df, prep)
                raw_prob = float(model.predict_proba(X_proc)[0, 1])
                cal_prob_pct = bayes_calibrate(raw_prob) * 100.0

                # 3. Contextual Risk Uplift (Device + Geo + Velocity)
                context_uplift = 0.0
                active_flags = []
                if new_device:
                    context_uplift += 12.0
                    active_flags.append("New Device / SIM-Swap Risk (+12%)")
                if geo_anomaly:
                    context_uplift += 15.0
                    active_flags.append("Impossible Geo-Velocity (+15%)")
                if high_velocity:
                    context_uplift += 10.0
                    active_flags.append("High Burst Velocity (+10%)")

                composite_risk = (
                    min(99.99, cal_prob_pct + context_uplift)
                    if tx_type != "CASH_IN"
                    else cal_prob_pct
                )

                # 4. Bayes-Calibrated Three-Zone Decision Routing
                if composite_risk >= red_thresh:
                    decision_zone = "RED"
                    decision_label = "AUTO-BLOCKED (RED)"
                elif composite_risk >= amber_thresh:
                    decision_zone = "AMBER"
                    decision_label = "STEP-UP AUTH (AMBER)"
                else:
                    decision_zone = "GREEN"
                    decision_label = "APPROVED (GREEN)"

                advisory = diagnose_fraud_and_advise(
                    tx_type, amount, old_orig, new_orig, is_new_recipient, active_flags, decision_zone
                )

                # Log to Session Case Queue
                st.session_state.audit_log.insert(0, {
                    "Case ID": f"FG-{1001 + len(st.session_state.audit_log)}",
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Channel": tx_type,
                    "Amount ($)": round(amount, 2),
                    "Raw p_w": round(raw_prob, 4),
                    "Calibrated (%)": round(cal_prob_pct, 2),
                    "Composite (%)": round(composite_risk, 2),
                    "System Action": decision_label,
                    "Typology": advisory["typology"],
                    "Analyst Status": "Pending Review" if decision_zone != "GREEN" else "Auto-Cleared",
                })

                # Render Decision Banner
                if decision_zone == "RED":
                    st.error(f"### 🚨 {decision_label} — {advisory['typology']}")
                elif decision_zone == "AMBER":
                    st.warning(f"### 🟡 {decision_label} — {advisory['typology']}")
                else:
                    st.success(f"### ✅ {decision_label} — {advisory['typology']}")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Calibrated Prob", f"{cal_prob_pct:.2f}%")
                m2.metric("Raw Weighted `p_w`", f"{raw_prob:.4f}", delta=f"Cutoff: {red_raw_eq:.4f}", delta_color="off")
                m3.metric(
                    "Context Uplift",
                    f"+{context_uplift:.0f}%",
                    delta=f"{len(active_flags)} flags" if active_flags else "Clean",
                    delta_color="inverse" if active_flags else "off",
                )
                m4.metric(
                    "Composite Risk",
                    f"{composite_risk:.2f}%",
                    delta=advisory["severity"],
                    delta_color="inverse" if decision_zone != "GREEN" else "normal",
                )

                st.progress(min(max(composite_risk / 100.0, 0.0), 1.0))

                # Step-Up Interactive Challenge for AMBER Zone
                if decision_zone == "AMBER":
                    with st.container(border=True):
                        st.markdown("#### 🔐 Step-Up Authentication Challenge")
                        st.write("Complete secondary verification to release this transaction:")
                        c_otp, c_tpm = st.columns(2)
                        otp_ok = c_otp.checkbox("Verify App Biometric / TOTP")
                        tpm_ok = c_tpm.checkbox(
                            "Trusted Person Approval",
                            disabled=not st.session_state.trusted_person_enabled,
                            value=not st.session_state.trusted_person_enabled,
                        )
                        if otp_ok and tpm_ok:
                            st.success("Step-Up Verified! Transaction released for settlement.")

                # Emergency One-Click Stop Switch inside Red Alert
                if decision_zone == "RED":
                    if st.button("🛑 Activate Emergency Outbound Stop Switch Now", type="secondary", width="stretch"):
                        st.session_state.stop_switch_active = True
                        st.rerun()

                # Customer Remediation & Protection Guidance
                st.markdown("#### 🛡️ Customer Protection & Actionable Suggestions")
                st.write(f"**Diagnosis:** {advisory['summary']}")
                for item in advisory["customer_actions"]:
                    st.markdown(f"- {item}")

                # Live Instance-Level TabNet Explainable AI (XAI) Masks
                with st.expander("🧠 View TabNet Live XAI Attribution (Entmax Masks)", expanded=True):
                    drain_ratio = (amount / old_orig * 100) if (old_orig > 0 and tx_type != "CASH_IN") else 0.0
                    st.markdown(
                        f"- **Balance Depletion (`newbalanceOrig` / `oldbalanceOrg`):** `{drain_ratio:.1f}%` moved (Remaining: `${new_orig:,.2f}`)."
                    )
                    st.markdown(
                        f"- **Channel & Destination:** `{tx_type}` | `dest_is_merchant={int(dest_is_merchant)}` | `step={int(step)}`."
                    )
                    if active_flags:
                        st.markdown(f"- **Contextual Signals Triggered:** {', '.join(active_flags)}")

                    try:
                        explain_matrix, _ = model.explain(X_proc)
                        attn = explain_matrix[0]
                        if attn.sum() > 0:
                            attn_pct = (attn / attn.sum()) * 100.0
                            local_imp_df = (
                                pd.DataFrame({"Feature": FEATURE_NAMES, "Attention (%)": np.round(attn_pct, 2)})
                                .sort_values("Attention (%)", ascending=True)
                                .set_index("Feature")
                            )
                            st.caption("Per-transaction sparse Entmax attention breakdown:")
                            st.bar_chart(local_imp_df, horizontal=True)
                    except Exception as ex:
                        st.caption(f"Per-instance mask visualization unavailable: {ex}")
        else:
            st.info("Configure transaction details & session signals on the left, then click **Evaluate Transaction Risk**.")

# ==========================================
# TAB 2: BATCH CSV AUDIT
# ==========================================
with tab2:
    st.subheader("Bulk Transaction Screening")
    st.write(
        "Upload either an **8-column FinGuard CSV** (with string `type` and `dest_is_merchant`) "
        "or a **raw PaySim CSV** (`bank_transactions.csv` format — IDs and zero-variance columns are handled automatically)."
    )

    sample_df = pd.DataFrame(
        [
            [12, "PAYMENT", 250.0, 5000.0, 4750.0, 0.0, 0.0, 1],
            [10, "TRANSFER", 9500.0, 9500.0, 0.0, 0.0, 9500.0, 0],
            [18, "CASH_OUT", 14500.0, 14500.0, 0.0, 0.0, 14500.0, 0],
        ],
        columns=[
            "step", "type", "amount",
            "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest",
            "dest_is_merchant",
        ],
    )
    st.download_button(
        "📥 Download 8-Feature Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="finguard_batch_template_8feat.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        try:
            X_batch = preprocess_dataframe(df_batch, prep)
            raw_probs = model.predict_proba(X_batch)[:, 1]
            cal_probs_pct = bayes_calibrate(raw_probs) * 100.0

            zones = np.where(
                cal_probs_pct >= red_thresh,
                "RED (BLOCK)",
                np.where(cal_probs_pct >= amber_thresh, "AMBER (STEP-UP)", "GREEN (APPROVE)"),
            )
            out_df = df_batch.copy()
            out_df["Raw_p_w"] = np.round(raw_probs, 4)
            out_df["Calibrated_Risk_%"] = np.round(cal_probs_pct, 2)
            out_df["Decision_Zone"] = zones

            blocked_mask = cal_probs_pct >= red_thresh
            amber_mask = (cal_probs_pct >= amber_thresh) & (~blocked_mask)
            blocked_amt = out_df.loc[blocked_mask, "amount"].sum() if "amount" in out_df.columns else 0.0

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Total Audited", f"{len(out_df):,}")
            b2.metric("Red Auto-Blocked", f"{int(blocked_mask.sum()):,}")
            b3.metric("Amber Step-Up", f"{int(amber_mask.sum()):,}")
            b4.metric("Exposure Blocked", f"${blocked_amt:,.2f}")

            st.dataframe(out_df.head(500), width="stretch")
            if len(out_df) > 500:
                st.caption(f"Showing first 500 of {len(out_df):,} scored rows. Download CSV for full results.")

            st.download_button(
                "📥 Download Scored Batch CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="finguard_scored_results.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Batch preprocessing failed: {e}")

# ==========================================
# TAB 3: ANALYST CASE QUEUE & HUMAN-IN-THE-LOOP (HITL)
# ==========================================
with tab3:
    st.subheader("Fraud Operations Center — Human-in-the-Loop (HITL) Case Queue")
    st.caption(
        "Review flagged transactions, override false positives, and export labeled feedback for incremental TabNet retraining."
    )

    if st.session_state.audit_log:
        log_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(log_df, width="stretch")

        case_ids = [row["Case ID"] for row in st.session_state.audit_log]
        c_sel, c_act, c_btn = st.columns([1.2, 1.5, 1])
        selected_case = c_sel.selectbox("Select Case ID", case_ids)
        new_status = c_act.selectbox(
            "Analyst Disposition",
            ["Confirmed Fraud (True Positive)", "Override: False Positive (Whitelist)"],
        )
        if c_btn.button("Update Case Status", width="stretch"):
            for row in st.session_state.audit_log:
                if row["Case ID"] == selected_case:
                    row["Analyst Status"] = new_status
            st.rerun()

        st.divider()
        c_dl, c_clr = st.columns([1.5, 4])
        with c_dl:
            st.download_button(
                "📥 Export Retraining & Audit CSV",
                data=pd.DataFrame(st.session_state.audit_log).to_csv(index=False).encode("utf-8"),
                file_name="finguard_hitl_feedback.csv",
                mime="text/csv",
            )
        with c_clr:
            if st.button("🗑️ Reset Session Queue"):
                st.session_state.audit_log = []
                st.rerun()
    else:
        st.info("No transactions evaluated yet. Run scenarios in Tab 1 to populate the Fraud Operations Case Queue.")

# ==========================================
# TAB 4: EXECUTIVE ROI & XAI TELEMETRY
# ==========================================
with tab4:
    st.subheader("Live Financial Impact & Untouched Test-Set Benchmarks")

    blocked_rows = [r for r in st.session_state.audit_log if "RED" in r["System Action"]]
    stepup_rows = [r for r in st.session_state.audit_log if "AMBER" in r["System Action"]]
    prevented_loss = sum(r["Amount ($)"] for r in blocked_rows)

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Session Fraud Prevented", f"${prevented_loss:,.2f}", f"{len(blocked_rows)} Blocked")
    e2.metric("Step-Up Challenges", f"{len(stepup_rows)}", "Friction-Balanced")
    e3.metric("Test ROC-AUC (Leak-Free)", f"{TEST_ROC_AUC:.4f}", "157,287 untouched rows")
    e4.metric("Test PR-AUC (0.11% Base)", f"{TEST_PR_AUC:.4f}", "Epoch 11 optimal weights")

    st.divider()
    st.markdown("#### Untouched Test Set Three-Zone Routing Performance (`n = 157,287`, `172` frauds)")
    routing_df = pd.DataFrame([
        {
            "Zone": "GREEN (Auto-Approve)",
            "Calibrated Cutoff (p_real)": "< 1.96% (p_w < 0.50)",
            "Legitimate Tx": "148,483",
            "Fraud Tx": "6",
            "Volume Share": "94.41%",
            "Key Operational Metric": "3.49% FNR (missed)",
        },
        {
            "Zone": "AMBER (Step-Up Auth)",
            "Calibrated Cutoff (p_real)": "1.96% – 98.04% (0.50 ≤ p_w < 0.9996)",
            "Legitimate Tx": "8,622",
            "Fraud Tx": "50",
            "Volume Share": "5.51%",
            "Key Operational Metric": "96.51% cumulative recall",
        },
        {
            "Zone": "RED (Auto-Block)",
            "Calibrated Cutoff (p_real)": "≥ 98.04% (p_w ≥ 0.9996)",
            "Legitimate Tx": "10",
            "Fraud Tx": "116",
            "Volume Share": "0.08%",
            "Key Operational Metric": "92.06% precision | 0.0064% FPR",
        },
    ])
    st.dataframe(routing_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Global TabNet Sequential Attention Feature Importance")

    # pytorch-tabnet does not persist feature_importances_ inside tabnet_fraud_model.zip
    saved_imps = prep.get("feature_importances")
    if saved_imps is not None:
        imp_map = (
            dict(saved_imps)
            if isinstance(saved_imps, dict)
            else dict(zip(FEATURE_NAMES, [float(v) for v in saved_imps]))
        )
        imp_source = "Loaded from `preprocessors.joblib`"
    elif hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
        imp_map = dict(zip(FEATURE_NAMES, [float(v) for v in model.feature_importances_]))
        imp_source = "Computed from loaded TabNet model"
    else:
        # Exact global importances printed by your completed Epoch 11 training run
        imp_map = {
            "newbalanceOrig": 0.4177,
            "step": 0.1656,
            "oldbalanceOrg": 0.1342,
            "type": 0.0803,
            "amount": 0.0757,
            "newbalanceDest": 0.0518,
            "dest_is_merchant": 0.0406,
            "oldbalanceDest": 0.0342,
        }
        imp_source = "Epoch 11 training log (TabNet `.zip` omits `feature_importances_`)"

    importance_data = (
        pd.DataFrame({
            "Feature": list(imp_map.keys()),
            "Importance (%)": [round(float(v) * 100.0, 2) for v in imp_map.values()],
        })
        .sort_values("Importance (%)", ascending=False)
        .set_index("Feature")
    )
    st.bar_chart(importance_data)
    st.caption(f"Source: {imp_source}")