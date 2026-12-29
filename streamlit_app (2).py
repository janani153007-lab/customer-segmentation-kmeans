# ==========================================================
#  Customer Segmentation Web App
#  Python + Streamlit + Pandas + RFM + K-Means + Matplotlib
#  Run locally:  streamlit run streamlit_app.py
# ==========================================================
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", page_icon="📊", layout="wide")

SAMPLE = pd.DataFrame(
    [("C001", 25, 30000, 5), ("C002", 2, 1000, 90), ("C003", 12, 15000, 15),
     ("C004", 1, 500, 120), ("C005", 30, 40000, 3), ("C006", 18, 22000, 8),
     ("C007", 6, 7000, 30), ("C008", 3, 2000, 75), ("C009", 9, 11000, 20),
     ("C010", 1, 800, 150)],
    columns=["Customer ID", "Shopping Count", "Total Spent (Rs)", "Days Since Last Purchase"],
)
EMPTY = SAMPLE.iloc[0:0]
OFFER = {
    "High-Value Customers": "20% discount + VIP rewards",
    "Regular Customers": "10% discount",
    "Inactive / At-Risk Customers": "5% discount",
}
COLOR = {
    "High-Value Customers": "green",
    "Regular Customers": "orange",
    "Inactive / At-Risk Customers": "red",
}


def segment_customers(data):
    df = data.rename(columns={
        "Customer ID": "Customer_ID", "Shopping Count": "Frequency",
        "Total Spent (Rs)": "Monetary", "Days Since Last Purchase": "Recency",
    }).set_index("Customer_ID")
    df = df.astype({"Frequency": float, "Monetary": float, "Recency": float})

    df["R_Score"] = df["Recency"].rank(ascending=False, pct=True).mul(5).round().clip(1, 5).astype(int)
    df["F_Score"] = df["Frequency"].rank(pct=True).mul(5).round().clip(1, 5).astype(int)
    df["M_Score"] = df["Monetary"].rank(pct=True).mul(5).round().clip(1, 5).astype(int)
    df["RFM_Score"] = df["R_Score"] + df["F_Score"] + df["M_Score"]

    X = StandardScaler().fit_transform(df[["Recency", "Frequency", "Monetary"]])
    df["Cluster"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

    sc = pd.DataFrame(X, columns=["R", "F", "M"], index=df.index)
    sc["Cluster"] = df["Cluster"]
    centre = sc.groupby("Cluster").mean()
    order = (centre["F"] + centre["M"] - centre["R"]).sort_values(ascending=False).index.tolist()
    labels = list(COLOR.keys())
    names = {c: labels[i] for i, c in enumerate(order)}
    df["Segment"] = df["Cluster"].map(names)
    df["Offer"] = df["Segment"].map(OFFER)
    return df


def make_figure(df):
    fig = Figure(figsize=(11, 4.6))
    ax1, ax2 = fig.subplots(1, 2)
    for seg, c in COLOR.items():
        d = df[df["Segment"] == seg]
        if d.empty:
            continue
        ax1.scatter(d["Frequency"], d["Monetary"], s=100 + d["Recency"] * 3, c=c,
                    alpha=0.7, edgecolors="black")
    for cid, r in df.iterrows():
        ax1.annotate(cid, (r["Frequency"], r["Monetary"]), xytext=(6, 6),
                     textcoords="offset points", fontsize=8)
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=8, markerfacecolor=c,
                      markeredgecolor="black", label=s) for s, c in COLOR.items()]
    ax1.legend(handles=handles, fontsize=7)
    ax1.set_xlabel("Shopping Count (Frequency)")
    ax1.set_ylabel("Total Spent (Rs)")
    ax1.set_title("Customer Clusters\n(bubble size = days since last purchase)", fontsize=10)
    ax1.grid(alpha=0.3)

    counts = df["Segment"].value_counts().reindex(list(COLOR.keys())).fillna(0)
    bars = ax2.bar(["High-Value", "Regular", "At-Risk"], counts.values, color=list(COLOR.values()))
    ax2.bar_label(bars)
    ax2.set_title("Customers in each group", fontsize=10)
    ax2.set_ylabel("Number of customers")
    ax2.set_yticks(range(0, int(counts.max()) + 2))
    fig.tight_layout()
    return fig



# ---------------------------------------------------------
# Login + Sign up
#   New users create an account with their email and their own password.
#   Passwords are never stored as plain text (salted PBKDF2 hash).
#   Accounts are kept in a small SQLite file.
#   NOTE: on free Streamlit Cloud this file is temporary and can reset
#   when the app restarts. For permanent users, use an online database.
#   Fallback demo account:  admin / admin123
# ---------------------------------------------------------
import hashlib
import hmac
import os
import re
import secrets as pysecrets
import sqlite3
import tempfile

DEMO_USERS = {"admin": "admin123"}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def db_path():
    custom = os.environ.get("USERS_DB")
    if custom:
        return custom
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db")
    try:
        with open(here, "a"):
            pass
        return here
    except OSError:
        return os.path.join(tempfile.gettempdir(), "users.db")


def db_connect():
    con = sqlite3.connect(db_path())
    con.execute("CREATE TABLE IF NOT EXISTS users ("
                "email TEXT PRIMARY KEY, salt TEXT NOT NULL, pw_hash TEXT NOT NULL)")
    return con


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def create_user(email, password):
    """Returns (ok, message)."""
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        return False, "Please enter a valid email address."
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    salt = pysecrets.token_hex(16)
    try:
        with db_connect() as con:
            con.execute("INSERT INTO users VALUES (?, ?, ?)",
                        (email, salt, hash_password(password, salt)))
    except sqlite3.IntegrityError:
        return False, "This email is already registered. Please log in."
    return True, "Account created! Now go to the Login tab and log in."


def verify_user(email, password):
    email = email.strip().lower()
    with db_connect() as con:
        row = con.execute("SELECT salt, pw_hash FROM users WHERE email = ?", (email,)).fetchone()
    if row is None:
        return False
    return hmac.compare_digest(row[1], hash_password(password, row[0]))


def get_fixed_users():
    """Admin-defined users from Streamlit secrets, else the demo account."""
    try:
        if "users" in st.secrets:
            return dict(st.secrets["users"]), False
    except Exception:
        pass
    return DEMO_USERS, True


def check_login(user, password):
    fixed, _ = get_fixed_users()
    stored = fixed.get(user)
    if stored is not None and hmac.compare_digest(str(stored), password):
        return True
    return verify_user(user, password)


def login_page():
    st.title("🔐 Customer Segmentation")
    tab_login, tab_signup = st.tabs(["Login", "Sign up"])

    with tab_login:
        with st.form("login_form"):
            user = st.text_input("Email / Username", key="login_user")
            pw = st.text_input("Password", type="password", key="login_pw")
            go = st.form_submit_button("Login", type="primary")
        _, demo = get_fixed_users()
        if demo:
            st.info("Demo account  ->  Username: **admin**   Password: **admin123**")
        if go:
            if check_login(user.strip(), pw):
                st.session_state.logged_in = True
                st.session_state.user = user.strip()
                st.rerun()
            else:
                st.error("Wrong email/username or password.")

    with tab_signup:
        st.caption("New here? Create an account with your email and set your own password.")
        with st.form("signup_form"):
            email = st.text_input("Email", key="su_email")
            pw1 = st.text_input("Create password (min 8 characters)", type="password", key="su_pw1")
            pw2 = st.text_input("Confirm password", type="password", key="su_pw2")
            create = st.form_submit_button("Create account", type="primary")
        if create:
            if pw1 != pw2:
                st.error("Passwords do not match.")
            else:
                ok, msg = create_user(email, pw1)
                (st.success if ok else st.error)(msg)


if not st.session_state.get("logged_in", False):
    login_page()
    st.stop()

with st.sidebar:
    st.write(f"👤 Logged in as **{st.session_state.get('user', '')}**")
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.user = ""
        st.rerun()

# ---------------------------------------------------------
# UI
# ---------------------------------------------------------
st.title("📊 E-commerce Customer Segmentation")
st.caption("RFM analysis + K-Means clustering (K = 3). Enter customer details, then click Generate Graph.")

if "data" not in st.session_state:
    st.session_state.data = SAMPLE.copy()

c1, c2, c3 = st.columns([1, 1, 2])
if c1.button("Load Sample Data"):
    st.session_state.data = SAMPLE.copy()
    st.rerun()
if c2.button("Clear All"):
    st.session_state.data = EMPTY.copy()
    st.rerun()
uploaded = c3.file_uploader("Or upload a CSV (columns: Customer ID, Shopping Count, "
                            "Total Spent (Rs), Days Since Last Purchase)", type="csv")
if uploaded is not None:
    try:
        up = pd.read_csv(uploaded)
        st.session_state.data = up[list(SAMPLE.columns)]
    except Exception:
        st.error("CSV must have these columns: " + ", ".join(SAMPLE.columns))

st.subheader("1. Customer details")
st.write("Edit cells, or click the empty last row to add a new customer.")
edited = st.data_editor(st.session_state.data, num_rows="dynamic",
                        width="stretch", key="editor")

if st.button("Generate Graph  ➜", type="primary"):
    data = edited.dropna(how="all")
    problems = []
    if data.isna().any().any():
        problems.append("Some rows have empty cells. Fill them or delete those rows.")
    else:
        data = data.copy()
        data["Customer ID"] = data["Customer ID"].astype(str).str.strip()
        if (data["Customer ID"] == "").any():
            problems.append("Customer ID cannot be empty.")
        if data["Customer ID"].duplicated().any():
            problems.append("Customer IDs must be unique.")
        if (data[list(SAMPLE.columns[1:])] < 0).any().any():
            problems.append("Values cannot be negative.")
        if len(data) < 3:
            problems.append("Please add at least 3 customers to create 3 groups.")
    if problems:
        for p in problems:
            st.error(p)
    else:
        df = segment_customers(data)
        st.subheader("2. Results")
        st.pyplot(make_figure(df))

        cols = st.columns(3)
        for col, seg in zip(cols, COLOR):
            ids = ", ".join(df.index[df["Segment"] == seg]) or "None"
            n = int((df["Segment"] == seg).sum())
            col.metric(seg, f"{n} customers")
            col.write(f"**Customers:** {ids}")
            col.write(f"**Offer:** {OFFER[seg]}")

        st.subheader("3. Business insight")
        st.write(f"- Most frequent shopper: **{df['Frequency'].idxmax()}**")
        st.write(f"- Highest spender: **{df['Monetary'].idxmax()}**")
        st.write(f"- Inactive for the longest time: **{df['Recency'].idxmax()}**")

        st.dataframe(df[["Recency", "Frequency", "Monetary", "RFM_Score", "Segment", "Offer"]],
                     width="stretch")
        st.download_button("Download results (CSV)", df.to_csv().encode("utf-8"),
                           "customer_segments_output.csv", "text/csv")
