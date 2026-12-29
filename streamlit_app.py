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
# Login
#   Users come from Streamlit secrets (recommended). If no secrets are set,
#   a demo account is used:  username = admin   password = admin123
# ---------------------------------------------------------
import hmac

DEMO_USERS = {"admin": "admin123"}


def get_users():
    try:
        if "users" in st.secrets:
            return dict(st.secrets["users"]), False
    except Exception:
        pass
    return DEMO_USERS, True


def check_login(username, password):
    users, _ = get_users()
    stored = users.get(username)
    return stored is not None and hmac.compare_digest(str(stored), password)


def login_page():
    st.title("🔐 Customer Segmentation Login")
    st.caption("Please log in to use the app.")
    _, using_demo = get_users()
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", type="primary")
    if using_demo:
        st.info("Demo account  ->  Username: **admin**   Password: **admin123**")
    if submitted:
        if check_login(username.strip(), password):
            st.session_state.logged_in = True
            st.session_state.user = username.strip()
            st.rerun()
        else:
            st.error("Wrong username or password.")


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
