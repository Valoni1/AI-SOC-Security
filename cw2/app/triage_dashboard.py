"""
7CS537 CW2 artefact: TeleComNet hybrid alert triage dashboard (academic prototype).
Student number: 100810453

What it does
- Loads the CICIDS2017 flows of one test day and scores every flow LIVE with the two trained models:
  XGBoost (Notebook 04, trained only on earlier days) and the autoencoder (Notebook 05, trained on benign
  Monday traffic), run here in NumPy.
- Sets the autoencoder alert threshold from benign traffic of earlier days only, for a chosen false alarm target.
- Ranks the day's flows into a queue capped at the analyst team's daily capacity, using one of three strategies.
- Explains any alert: XGBoost SHAP values (TreeSHAP) and the autoencoder's worst-rebuilt features, each shown
  next to the normal (benign Monday median) value.
- Gives every alert a plain-language reason ("why flagged"), built from the same SHAP values and autoencoder
  errors, so an analyst can read the queue like an incident list.
- Case handling modelled on commercial SOC tools (Microsoft Sentinel, CrowdStrike Falcon): a severity per alert,
  a status (New, In progress, Escalated, Closed), an owner, a decision (escalate, or close as false alarm or as
  benign but unusual), a MITRE ATT&CK technique chosen by the analyst, and a comment. Decisions are saved to
  cw2/data/analyst_decisions.csv (not pushed to GitHub) and can be downloaded as an audit log.
- Context for each alert: destination port and its usual service (this CICIDS2017 release has no IPs or timestamps).
- Optional grouping of look-alike alerts into one incident (method of Notebook 07), and filters on the queue.
- Human in the loop: the dashboard never blocks or closes anything on its own.
- Evaluation mode reveals the true labels, so the queue's real attacks can be counted. An analyst would not
  have these labels; they are hidden by default.

Run from the repository folder, after Notebooks 03 to 06:  streamlit run cw2/app/triage_dashboard.py
PyTorch is deliberately not imported: it crashes alongside XGBoost on macOS. The autoencoder weights were
converted to NumPy by Notebook 06 (cw2/models/05_autoencoder_weights.npz).
"""
import os
import json

import numpy as np
import pandas as pd
import joblib
import altair as alt
import streamlit as st
import xgboost as xgb
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CW2 = os.path.join(ROOT, "cw2")
MODELS = os.path.join(CW2, "models")
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TEST_DAYS = {"Friday": "E1", "Wednesday": "E2_Wednesday", "Thursday": "E2_Thursday"}
STRATEGIES = ["Hybrid tiers", "XGBoost score", "Autoencoder error"]
DECISIONS = ["Not reviewed", "Escalate: open an incident", "Close: false alarm", "Close: benign but unusual"]
TECHNIQUES = ["Not tagged", "T1498 Network Denial of Service", "T1499 Endpoint Denial of Service",
              "T1046 Network Service Discovery", "T1110 Brute Force", "T1190 Exploit Public-Facing Application",
              "T1071 Application Layer Protocol", "Other or unknown"]
SERVICES = {20: "FTP data", 21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 80: "HTTP", 88: "Kerberos",
            110: "POP3", 123: "NTP", 135: "RPC", 137: "NetBIOS", 138: "NetBIOS", 139: "NetBIOS", 143: "IMAP",
            389: "LDAP", 443: "HTTPS", 445: "SMB", 993: "IMAPS", 3268: "LDAP GC", 3389: "RDP", 8080: "HTTP alt"}
CASE_FIELDS = {"decision": DECISIONS[0], "owner": "", "technique": TECHNIQUES[0], "comment": ""}
CASE_FILE = os.path.join(CW2, "data", "analyst_decisions.csv")
GROUP_STEP = 0.5    # rounding step for grouping, in standard deviations of normal traffic (as Notebook 07)

st.set_page_config(page_title="TeleComNet alert triage", layout="wide")


# ---------- Loading (cached so it happens once) ----------
@st.cache_data(show_spinner="Loading CICIDS2017 flows and splits...")
def load_data():
    df = pd.read_parquet(os.path.join(ROOT, "data", "cicids2017_clean.parquet"))
    with open(os.path.join(ROOT, "outputs", "01_feature_list.txt")) as fh:
        features = [line.strip() for line in fh if line.strip()]
    splits = pd.read_parquet(os.path.join(CW2, "data", "03_splits.parquet"))
    X = df[features].to_numpy(dtype=np.float32)
    meta = pd.DataFrame({"day": splits["day"].astype(str).to_numpy(),
                         "ae_role": splits["ae_role"].astype(str).to_numpy(),
                         "Label": df["Label"].astype(str).to_numpy(),
                         "is_attack": df["is_attack"].to_numpy().astype(int),
                         "port": df["Destination Port"].to_numpy().astype(int)})
    saved_xgb = pd.read_parquet(os.path.join(CW2, "data", "04_xgb_test_scores.parquet"))
    saved_ae = pd.read_parquet(os.path.join(CW2, "data", "05_anomaly_scores.parquet"))["ae_error"].to_numpy()
    normal_median = np.median(X[meta["ae_role"].to_numpy() == "ae_train"], axis=0)
    return X, features, meta, saved_xgb, saved_ae, normal_median


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    xgb_models = {}
    for d, exp in TEST_DAYS.items():
        m = XGBClassifier()
        m.load_model(os.path.join(MODELS, f"04_xgb_{exp}.json"))
        xgb_models[d] = m
    w = np.load(os.path.join(MODELS, "05_autoencoder_weights.npz"))
    names = sorted({k.rsplit(".", 1)[0] for k in w.files},
                   key=lambda n: (n.split(".")[0] != "encoder", int(n.split(".")[1])))
    layers = [(w[f"{n}.weight"], w[f"{n}.bias"]) for n in names]
    prep = joblib.load(os.path.join(MODELS, "05_preprocess.joblib"))
    return xgb_models, layers, prep


X, FEATURES, META, SAVED_XGB, SAVED_AE, NORMAL_MEDIAN = load_data()
XGB_MODELS, LAYERS, PREP = load_models()
FEAT = np.array(FEATURES)


def preprocess(x):
    z = np.sign(x) * np.log1p(np.abs(x))
    return np.clip(PREP["scaler"].transform(z), -PREP["clip"], PREP["clip"]).astype(np.float32)


def ae_feature_errors(rows):
    xs = preprocess(X[rows])
    h = xs
    for i, (w, b) in enumerate(LAYERS):
        h = h @ w.T + b
        if i < len(LAYERS) - 1:
            h = np.maximum(h, 0)
    return (h - xs) ** 2


@st.cache_data(show_spinner="Scoring every flow of the day with both models...")
def score_day(day):
    idx = np.where(META["day"].to_numpy() == day)[0]
    xgb_p = XGB_MODELS[day].predict_proba(X[idx])[:, 1]
    ae = np.concatenate([ae_feature_errors(idx[i:i + 200000]).mean(axis=1) for i in range(0, len(idx), 200000)])
    check = {"xgb": float(np.max(np.abs(xgb_p - SAVED_XGB[TEST_DAYS[day]].to_numpy()[idx]))),
             "ae": float(np.max(np.abs(ae - SAVED_AE[idx]) / np.maximum(SAVED_AE[idx], 1e-6)))}
    return idx, xgb_p, ae, check


@st.cache_data
def ae_threshold(day, target):
    # Benign flows before the test day only: Monday hold-out + benign Tuesday up to the day before
    before = DAY_ORDER[1:DAY_ORDER.index(day)]
    m = (META["ae_role"] == "ae_val") | (META["day"].isin(before) & (META["is_attack"] == 0))
    cal = np.where(m.to_numpy())[0]
    errs = np.concatenate([ae_feature_errors(cal[i:i + 200000]).mean(axis=1) for i in range(0, len(cal), 200000)])
    return float(np.quantile(errs, 1 - target)), len(cal)


def xgb_contribs(day, rows):
    # TreeSHAP contributions (log-odds) for each flow; last column is the bias term
    return XGB_MODELS[day].get_booster().predict(xgb.DMatrix(X[rows]), pred_contribs=True)[:, :-1]


def compare(i, value):
    m = NORMAL_MEDIAN[i]
    return "higher than normal" if value > m else ("lower than normal" if value < m else "same as normal")


@st.cache_data(show_spinner=False)
def why_flagged(day, rows, tiers):
    # One plain-language reason per alert, from the feature that most raised XGBoost's score
    # and the feature the autoencoder rebuilt worst. No labels are used.
    shap = xgb_contribs(day, rows)
    fe = ae_feature_errors(rows)
    out = []
    for n, (flow, t) in enumerate(zip(rows, tiers)):
        i_x, i_a = int(np.argmax(shap[n])), int(np.argmax(fe[n]))
        known = f"looks like a known attack ({FEAT[i_x]} {compare(i_x, X[flow, i_x])})"
        odd = f"unusual traffic ({FEAT[i_a]} {compare(i_a, X[flow, i_a])})"
        out.append({1: f"Both models: {known}; {odd}", 2: f"XGBoost: {known}", 3: f"Autoencoder: {odd}"}
                   .get(t, f"Below both alarms; closest: {odd}"))
    return out


def service(port):
    return f"{port} {SERVICES[port]}" if port in SERVICES else f"{port}"


def severity(t, xp, a, thr):
    # Fixed rule, set before use: P1 Critical; P2 High if XGBoost >= 0.9 else Medium;
    # P3 High if the error is at least twice the alarm line else Medium; P4 Low.
    if t == 1:
        return "Critical"
    if t == 2:
        return "High" if xp >= 0.9 else "Medium"
    if t == 3:
        return "High" if a >= 2 * thr else "Medium"
    return "Low"


def load_cases():
    cases = {}
    if os.path.exists(CASE_FILE):
        try:
            for r in pd.read_csv(CASE_FILE, keep_default_na=False).to_dict("records"):
                cases[(str(r["day"]), int(r["flow_row"]))] = {f: str(r.get(f, CASE_FIELDS[f])) for f in CASE_FIELDS}
        except Exception:
            pass        # a damaged file never stops the dashboard
    return cases


def save_cases():
    rows_out = [{"day": d, "flow_row": f, **c} for (d, f), c in st.session_state.cases.items() if c != CASE_FIELDS]
    try:
        pd.DataFrame(rows_out, columns=["day", "flow_row", *CASE_FIELDS]).to_csv(CASE_FILE, index=False)
    except OSError:
        pass


def case(key):
    return st.session_state.cases.get(key, CASE_FIELDS)


def status(c):
    if c["decision"].startswith("Close"):
        return "Closed"
    if c["decision"].startswith("Escalate"):
        return "Escalated"
    return "In progress" if c["owner"] or c["comment"] or c["technique"] != TECHNIQUES[0] else "New"


def save_field(key, field):
    value = st.session_state[f"{field}_{key[0]}_{key[1]}"]
    c = dict(case(key))
    c[field] = value.strip() if isinstance(value, str) and field in ("owner", "comment") else value
    st.session_state.cases[key] = c
    save_cases()


def clear_cases():
    st.session_state.cases = {}
    save_cases()


@st.cache_data(show_spinner="Grouping look-alike alerts...")
def group_ids(day):
    idx = np.where(META["day"].to_numpy() == day)[0]
    key = np.concatenate([np.round(preprocess(X[idx[i:i + 200000]]) / GROUP_STEP).astype(np.int16)
                          for i in range(0, len(idx), 200000)])
    _, gid = np.unique(key, axis=0, return_inverse=True)
    return gid.ravel()


def rank(strategy, xgb_p, ae, thr):
    xf, af = xgb_p >= 0.5, ae >= thr
    tier = np.where(xf & af, 1, np.where(xf, 2, np.where(af, 3, 4)))
    if strategy == "XGBoost score":
        order = np.argsort(-xgb_p, kind="stable")
    elif strategy == "Autoencoder error":
        order = np.argsort(-ae, kind="stable")
    else:
        order = np.lexsort((np.where(tier <= 2, -xgb_p, -ae), tier))
    return order, tier


# ---------- Sidebar ----------
st.sidebar.title("Analyst settings")
day = st.sidebar.selectbox("Test day", list(TEST_DAYS), index=0,
                           help="XGBoost for each day was trained only on earlier days.")
strategy = st.sidebar.radio("Rank alerts by", STRATEGIES, index=0,
                            help="Hybrid tiers: P1 both models, P2 XGBoost only, P3 autoencoder only.")
capacity = st.sidebar.slider("Alerts the team can review today", 100, 5000, 1000, step=100)
target = st.sidebar.select_slider("Autoencoder false alarm target", options=[0.005, 0.01, 0.02, 0.05], value=0.01,
                                  format_func=lambda v: f"{v:.1%}",
                                  help="Threshold = this percentile of benign traffic from earlier days.")
grouped = st.sidebar.toggle("Group look-alike alerts into incidents", value=False,
                            help="Flows whose features match after rounding (0.5 standard deviations of normal traffic) "
                                 "become one incident, shown once at the rank of its highest-ranked flow (Notebook 07).")
evaluation = st.sidebar.toggle("Evaluation mode (show true labels)", value=False,
                               help="Labels are hidden by default because an analyst would not have them.")
st.sidebar.button("Clear saved analyst decisions", on_click=clear_cases,
                  help="Empties cw2/data/analyst_decisions.csv, for example before a demo.")
st.sidebar.caption("Academic prototype for 7CS537 CW2. CICIDS2017 stands in for TeleComNet traffic. "
                   "Not production-ready.")

# ---------- Scoring and queue ----------
idx, xgb_p, ae, check = score_day(day)
thr, n_cal = ae_threshold(day, target)
order, tier = rank(strategy, xgb_p, ae, thr)
y = META["is_attack"].to_numpy()
if grouped:
    gid = group_ids(day)
    first_pos = np.full(gid.max() + 1, len(order))
    np.minimum.at(first_pos, gid[order], np.arange(len(order)))
    rep_groups = np.argsort(first_pos, kind="stable")[:capacity]
    top = order[first_pos[rep_groups]]                      # highest-ranked flow of each incident
    g_size = np.bincount(gid)[rep_groups]
    g_att = np.bincount(gid, weights=y[idx])[rep_groups]
else:
    top = order[:capacity]
    g_size = np.ones(len(top), dtype=int)
    g_att = y[idx[top]].astype(float)
rows = idx[top]
if "cases" not in st.session_state:
    st.session_state.cases = load_cases()

st.title("TeleComNet SOC: hybrid alert triage")
st.caption(f"{day}: {len(idx):,} flows scored live with XGBoost and the autoencoder. "
           f"Autoencoder threshold {thr:.3f} from {n_cal:,} benign flows of earlier days ({target:.1%} target).")

c = st.columns(5)
c[0].metric("Flows today", f"{len(idx):,}")
c[1].metric("Flagged by XGBoost", f"{int((xgb_p >= 0.5).sum()):,}", help="Flows with an XGBoost score of 0.5 or more.")
c[2].metric("Flagged by autoencoder", f"{int((ae >= thr).sum()):,}")
c[3].metric("Incidents in today's queue" if grouped else "In today's queue", f"{len(rows):,}",
            f"{int(g_size.sum()):,} flows" if grouped else None, delta_color="off")
if evaluation:
    real = int((g_att > g_size / 2).sum())
    c[4].metric("Real attacks in queue", f"{real:,}",
                f"{real / len(rows):.1%} precision" + (f", {int(g_att.sum()):,} attack flows" if grouped else ""),
                delta_color="off")
else:
    c[4].metric("Real attacks in queue", "hidden", help="Turn on evaluation mode to see labels.")

ok = check["xgb"] < 1e-4 and check["ae"] < 1e-3
st.caption(("✅ " if ok else "⚠️ ") + f"Live scores match the notebook results (largest difference: XGBoost "
           f"{check['xgb']:.1e}, autoencoder {check['ae']:.1e} relative).")

tab_queue, tab_detail, tab_about = st.tabs(["Alert queue", "Alert details", "About this prototype"])

with tab_queue:
    cs = [case((day, int(f))) for f in rows]
    q = pd.DataFrame({"Rank": np.arange(1, len(rows) + 1), "Tier": [f"P{t}" for t in tier[top]],
                      "Severity": [severity(t, xp, a, thr) for t, xp, a in zip(tier[top], xgb_p[top], ae[top])],
                      "Status": [status(c) for c in cs]})
    if grouped:
        q["Flows in incident"] = g_size
    q["XGBoost score (0 to 1, alarm 0.5)"] = np.round(xgb_p[top], 4)
    q[f"Autoencoder error (0 and up, alarm {thr:.3f})"] = np.round(ae[top], 4)
    q["Port and service"] = [service(int(pt)) for pt in META["port"].to_numpy()[rows]]
    q["Why flagged"] = why_flagged(day, rows, tier[top])
    q["Owner"] = [c["owner"] for c in cs]
    q["Analyst decision"] = [c["decision"] for c in cs]
    q["ATT&CK (analyst)"] = [c["technique"] for c in cs]
    q["Analyst comment"] = [c["comment"] for c in cs]
    if evaluation:   # placed next to Status so it is visible without scrolling
        q.insert(q.columns.get_loc("Status") + 1, "True label", META["Label"].to_numpy()[rows])
    f1, f2, f3 = st.columns(3)
    sel_tier = f1.multiselect("Filter by tier", ["P1", "P2", "P3", "P4"], placeholder="All tiers")
    sel_sev = f2.multiselect("Filter by severity", ["Critical", "High", "Medium", "Low"], placeholder="All severities")
    sel_status = f3.multiselect("Filter by status", ["New", "In progress", "Escalated", "Closed"], placeholder="All statuses")
    keep = np.ones(len(q), dtype=bool)
    for col, sel in [("Tier", sel_tier), ("Severity", sel_sev), ("Status", sel_status)]:
        if sel:
            keep &= q[col].isin(sel).to_numpy()
    shown = q[keep]
    if len(shown) < len(q):
        st.caption(f"Showing {len(shown):,} of {len(q):,} alerts. Filters change the view only, not the queue.")
    st.dataframe(shown, hide_index=True, width="stretch", height=420)
    if evaluation:
        counts = q.loc[q["True label"] != "BENIGN", "True label"].value_counts()
        st.write("**Attack types in the queue:** " + (", ".join(f"{k} {v:,}" for k, v in counts.items()) or "none")
                 + (" (label of each incident's top-ranked flow)" if grouped else ""))
    tiers = pd.Series([f"P{t}" for t in tier]).value_counts().reindex(["P1", "P2", "P3"], fill_value=0)
    st.caption(f"Whole day, before capacity: P1 {tiers['P1']:,}, P2 {tiers['P2']:,}, P3 {tiers['P3']:,} alerts.")
    made = sorted(k for k, c in st.session_state.cases.items() if c != CASE_FIELDS)
    st.caption(f"Human in the loop: the AI ranks and explains, an analyst decides. Alerts handled so far: {len(made)} "
               "(saved, all days). Handle an alert in the Alert details tab.")
    if made:
        log = pd.DataFrame([{"day": d, "flow_row": f, "status": status(case((d, f))), **case((d, f))} for d, f in made])
        st.download_button("Download decision log (CSV)", log.to_csv(index=False), "analyst_decisions.csv", "text/csv")

with tab_detail:
    r = st.number_input("Queue rank to inspect", min_value=1, max_value=len(rows), value=1, step=1)
    k = top[r - 1]
    flow = idx[k]
    key = (day, int(flow))
    a, b, c3 = st.columns(3)
    a.metric("Tier and severity", f"P{tier[k]} · {severity(tier[k], xgb_p[k], ae[k], thr)}", status(case(key)), delta_color="off")
    b.metric("XGBoost score (0 to 1)", f"{xgb_p[k]:.4f}", "above alarm 0.5" if xgb_p[k] >= 0.5 else "below alarm 0.5", delta_color="off")
    c3.metric("Autoencoder error (0 and up)", f"{ae[k]:.4f}",
              f"{'above' if ae[k] >= thr else 'below'} alarm {thr:.3f}", delta_color="off")
    st.caption("The two scores use different scales and are never compared with each other: "
               "each is only checked against its own alarm level.")
    st.markdown(f"**Why flagged:** {why_flagged(day, np.array([flow]), np.array([tier[k]]))[0]}.  \n"
                f"**Context:** destination port {service(int(META['port'].to_numpy()[flow]))}"
                + (f"; this incident holds {int(g_size[r - 1]):,} look-alike flow{'s' if g_size[r - 1] != 1 else ''}" if grouped else "") + ".")
    cur = case(key)
    st.markdown("**Case handling** (the AI never acts on its own; decisions are saved)")
    o1, o2 = st.columns(2)
    o1.text_input("Owner (assigned analyst)", value=cur["owner"], key=f"owner_{day}_{int(flow)}",
                  on_change=save_field, args=(key, "owner"), placeholder="e.g. Analyst 1")
    o2.selectbox("MITRE ATT&CK technique (chosen by the analyst)", TECHNIQUES,
                 index=TECHNIQUES.index(cur["technique"]) if cur["technique"] in TECHNIQUES else 0,
                 key=f"technique_{day}_{int(flow)}", on_change=save_field, args=(key, "technique"))
    st.radio("Analyst decision", DECISIONS, horizontal=True,
             index=DECISIONS.index(cur["decision"]) if cur["decision"] in DECISIONS else 0,
             key=f"decision_{day}_{int(flow)}", on_change=save_field, args=(key, "decision"))
    st.text_input("Analyst comment (why this decision, what to check next)", value=cur["comment"],
                  key=f"comment_{day}_{int(flow)}", on_change=save_field, args=(key, "comment"),
                  placeholder="e.g. Long idle connection from a known host; checked its other flows; closing.")
    if evaluation:
        st.info(f"True label: **{META['Label'].to_numpy()[flow]}**")

    shap = xgb_contribs(day, np.array([flow]))[0]
    err = ae_feature_errors(np.array([flow]))[0]
    left, right = st.columns(2)
    for col, title, values, note in [
        (left, "Why XGBoost scored it (SHAP, log-odds)", shap, "Positive pushes towards attack."),
        (right, "What the autoencoder found unusual", err, "Squared error in standard deviations of normal traffic.")]:
        j = np.argsort(-np.abs(values) if values is shap else -values)[:8]
        d = pd.DataFrame({"Feature": FEAT[j], "Contribution": values[j],
                          "This flow": [f"{X[flow, i]:,.6g}" for i in j],
                          "Normal median": [f"{NORMAL_MEDIAN[i]:,.6g}" for i in j]})
        chart = alt.Chart(d).mark_bar().encode(
            x=alt.X("Contribution:Q"), y=alt.Y("Feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.Contribution > 0", alt.value("#C44E52"), alt.value("#4C72B0")),
            tooltip=["Feature", "Contribution", "This flow", "Normal median"])
        col.subheader(title)
        col.altair_chart(chart, width="stretch")
        col.dataframe(d, hide_index=True, width="stretch")
        col.caption(note)
    st.caption("Explanations show what drove each model's score. They are a starting point for investigation, "
               "not proof of cause; related features can share credit.")

with tab_about:
    st.markdown("""
**Problem.** TeleComNet's SOC needs to notice new attack campaigns without drowning analysts in alerts.

**Pipeline.** CICIDS2017 flows (62 features, cleaned in CW1) → time-ordered split by capture day → XGBoost
trained on earlier days (known attacks) + autoencoder trained on benign Monday traffic (unusual traffic) →
benign-only threshold → priority tiers → daily queue capped at analyst capacity → explanation per alert.

**Key results (Notebooks 04 to 06).** XGBoost trained on earlier days caught 0.12% of Friday's new attacks at
its 0.5 threshold. The autoencoder caught 78.4% of Wednesday's new DoS attacks at a 1.2% false positive rate,
but Friday's normal traffic drifted (6.7% false positive rate). Ranking against capacity worked better than fixed
thresholds, and no single ranking was best on every day.

**Human in the loop.** The prototype never blocks or closes anything. It ranks and explains; an analyst decides
and records the decision, with an owner, a MITRE ATT&CK technique and a comment, which is the only option the results support (the top Friday alert, flagged by both
models, was benign, and 6.7% of Friday's normal traffic crossed the autoencoder's alarm line). In SOC tools such as
Microsoft Sentinel, analysts likewise set an incident's status and classify it on closing; recorded decisions could
later become new training labels.

**Limitations.** 2017 lab data; flow-by-flow view misses scans and brute force that are only visible across many
flows; thresholds drift between days; no adversarial testing; not production-ready.
""")
