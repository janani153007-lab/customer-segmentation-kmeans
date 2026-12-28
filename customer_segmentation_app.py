# ==========================================================
#  Customer Segmentation App (Mini Project)
#  Python + Tkinter + Pandas + RFM + K-Means + Matplotlib
#
#  Run:  python customer_segmentation_app.py
#  Page 1: type customer details  ->  click "Generate Graph"
#  Page 2: graph, group counts and personalized offers
# ==========================================================
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------
SAMPLE = [
    ("C001", 25, 30000, 5), ("C002", 2, 1000, 90), ("C003", 12, 15000, 15),
    ("C004", 1, 500, 120), ("C005", 30, 40000, 3), ("C006", 18, 22000, 8),
    ("C007", 6, 7000, 30), ("C008", 3, 2000, 75), ("C009", 9, 11000, 20),
    ("C010", 1, 800, 150),
]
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


# ---------------------------------------------------------
# RFM + K-Means logic
# ---------------------------------------------------------
def segment_customers(rows):
    df = pd.DataFrame(rows, columns=["Customer_ID", "Frequency", "Monetary", "Recency"])
    df = df.set_index("Customer_ID")

    # RFM scores (1 to 5, 5 = best)
    df["R_Score"] = df["Recency"].rank(ascending=False, pct=True).mul(5).round().clip(1, 5).astype(int)
    df["F_Score"] = df["Frequency"].rank(pct=True).mul(5).round().clip(1, 5).astype(int)
    df["M_Score"] = df["Monetary"].rank(pct=True).mul(5).round().clip(1, 5).astype(int)
    df["RFM_Score"] = df["R_Score"] + df["F_Score"] + df["M_Score"]

    # Scale and cluster
    X = StandardScaler().fit_transform(df[["Recency", "Frequency", "Monetary"]])
    df["Cluster"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

    # Name clusters: high frequency + high spend + low recency = best
    sc = pd.DataFrame(X, columns=["R", "F", "M"], index=df.index)
    sc["Cluster"] = df["Cluster"]
    centre = sc.groupby("Cluster").mean()
    quality = (centre["F"] + centre["M"] - centre["R"]).sort_values(ascending=False)
    order = quality.index.tolist()
    names = {}
    labels = ["High-Value Customers", "Regular Customers", "Inactive / At-Risk Customers"]
    for i, c in enumerate(order):
        names[c] = labels[i]
    df["Segment"] = df["Cluster"].map(names)
    df["Offer"] = df["Segment"].map(OFFER)
    return df


# ---------------------------------------------------------
# The App
# ---------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Customer Segmentation - RFM + K-Means")
        self.geometry("1100x720")
        self.minsize(900, 600)
        self.customers = []          # list of (id, count, spent, days)
        self.fig = None

        self.page1 = ttk.Frame(self, padding=15)
        self.page2 = ttk.Frame(self, padding=15)
        self.build_page1()
        self.show_page1()

    # ---------------- Page 1: input ----------------
    def build_page1(self):
        f = self.page1
        ttk.Label(f, text="E-commerce Customer Segmentation",
                  font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(f, text="Enter customer details, add at least 3 customers, then click Generate Graph.",
                  font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 10))

        form = ttk.LabelFrame(f, text="Customer details", padding=10)
        form.pack(fill="x")
        self.e_id = tk.StringVar()
        self.e_count = tk.StringVar()
        self.e_spent = tk.StringVar()
        self.e_days = tk.StringVar()
        fields = [("Customer ID (e.g. C001)", self.e_id),
                  ("Shopping count (orders)", self.e_count),
                  ("Total spent (Rs)", self.e_spent),
                  ("Days since last purchase", self.e_days)]
        self.entries = []
        for i, (label, var) in enumerate(fields):
            ttk.Label(form, text=label).grid(row=0, column=i, sticky="w", padx=6)
            e = ttk.Entry(form, textvariable=var, width=22)
            e.grid(row=1, column=i, padx=6, pady=4)
            e.bind("<Return>", lambda ev: self.add_customer())
            self.entries.append(e)
        ttk.Button(form, text="Add Customer", command=self.add_customer
                   ).grid(row=1, column=4, padx=10)

        # Table
        table_frame = ttk.Frame(f)
        table_frame.pack(fill="both", expand=True, pady=10)
        cols = ("id", "count", "spent", "days")
        self.table = ttk.Treeview(table_frame, columns=cols, show="headings", height=12)
        for c, t in zip(cols, ["Customer ID", "Shopping Count", "Total Spent (Rs)", "Days Since Last Purchase"]):
            self.table.heading(c, text=t)
            self.table.column(c, anchor="center", width=200)
        sb = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set)
        self.table.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # Buttons
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Button(bar, text="Load Sample Data", command=self.load_sample).pack(side="left", padx=4)
        ttk.Button(bar, text="Delete Selected", command=self.delete_selected).pack(side="left", padx=4)
        ttk.Button(bar, text="Clear All", command=self.clear_all).pack(side="left", padx=4)
        self.count_label = ttk.Label(bar, text="Customers: 0")
        self.count_label.pack(side="left", padx=20)
        ttk.Button(bar, text="Generate Graph  >>", command=self.generate
                   ).pack(side="right", padx=4, ipadx=12, ipady=4)

    def refresh_table(self):
        self.table.delete(*self.table.get_children())
        for row in self.customers:
            self.table.insert("", "end", values=row)
        self.count_label.config(text=f"Customers: {len(self.customers)}")

    def add_customer(self):
        cid = self.e_id.get().strip()
        if not cid:
            messagebox.showwarning("Missing", "Please enter a Customer ID.")
            return
        if any(r[0] == cid for r in self.customers):
            messagebox.showwarning("Duplicate", f"Customer ID '{cid}' is already added.")
            return
        try:
            count = int(float(self.e_count.get().replace(",", "")))
            spent = float(self.e_spent.get().replace(",", ""))
            days = int(float(self.e_days.get().replace(",", "")))
            if count < 0 or spent < 0 or days < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid input",
                                   "Shopping count, total spent and days must be positive numbers.")
            return
        self.customers.append((cid, count, spent, days))
        self.refresh_table()
        for v in (self.e_id, self.e_count, self.e_spent, self.e_days):
            v.set("")
        self.entries[0].focus_set()

    def load_sample(self):
        self.customers = list(SAMPLE)
        self.refresh_table()

    def delete_selected(self):
        for item in self.table.selection():
            cid = self.table.item(item)["values"][0]
            self.customers = [r for r in self.customers if str(r[0]) != str(cid)]
        self.refresh_table()

    def clear_all(self):
        self.customers = []
        self.refresh_table()

    # ---------------- Page 2: results ----------------
    def generate(self):
        if len(self.customers) < 3:
            messagebox.showwarning("Not enough data",
                                   "Please add at least 3 customers to create 3 groups.")
            return
        try:
            df = segment_customers(self.customers)
        except Exception as e:
            messagebox.showerror("Error", f"Could not create clusters:\n{e}")
            return
        self.build_page2(df)
        self.page1.pack_forget()
        self.page2.pack(fill="both", expand=True)

    def build_page2(self, df):
        for w in self.page2.winfo_children():
            w.destroy()
        f = self.page2
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Button(top, text="<<  Back", command=self.show_page1).pack(side="left")
        ttk.Label(top, text="  Customer Segmentation Results",
                  font=("Segoe UI", 18, "bold")).pack(side="left")
        ttk.Button(top, text="Save Graph", command=self.save_graph).pack(side="right")
        ttk.Button(top, text="Save Results (CSV)",
                   command=lambda: self.save_csv(df)).pack(side="right", padx=6)

        # Graphs
        self.fig = Figure(figsize=(10, 4.4), dpi=100)
        ax1, ax2 = self.fig.subplots(1, 2)
        for seg, c in COLOR.items():
            d = df[df["Segment"] == seg]
            if d.empty:
                continue
            ax1.scatter(d["Frequency"], d["Monetary"], s=100 + d["Recency"] * 3,
                        c=c, alpha=0.7, edgecolors="black", label=seg)
        for cid, r in df.iterrows():
            ax1.annotate(cid, (r["Frequency"], r["Monetary"]),
                         xytext=(6, 6), textcoords="offset points", fontsize=8)
        ax1.set_xlabel("Shopping Count (Frequency)")
        ax1.set_ylabel("Total Spent (Rs)")
        ax1.set_title("Customer Clusters\n(bubble size = days since last purchase)", fontsize=10)
        handles = [Line2D([0], [0], marker="o", linestyle="", markersize=8,
                          markerfacecolor=c, markeredgecolor="black", label=seg)
                   for seg, c in COLOR.items()]
        ax1.legend(handles=handles, fontsize=7)
        ax1.grid(alpha=0.3)

        counts = df["Segment"].value_counts().reindex(list(COLOR.keys())).fillna(0)
        bars = ax2.bar(["High-Value", "Regular", "At-Risk"], counts.values, color=list(COLOR.values()))
        ax2.bar_label(bars)
        ax2.set_title("Customers in each group", fontsize=10)
        ax2.set_ylabel("Number of customers")
        ax2.set_yticks(range(0, int(counts.max()) + 2))
        self.fig.tight_layout()

        canvas = FigureCanvasTkAgg(self.fig, master=f)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, pady=8)

        # Text summary
        box = tk.Text(f, height=9, font=("Consolas", 10), wrap="word")
        box.pack(fill="x")
        for seg in COLOR:
            ids = ", ".join(df.index[df["Segment"] == seg]) or "None"
            n = int((df["Segment"] == seg).sum())
            box.insert("end", f"{seg} ({n}): {ids}\n    Offer -> {OFFER[seg]}\n")
        box.insert("end", "\n")
        box.insert("end", f"Most frequent shopper     : {df['Frequency'].idxmax()}\n")
        box.insert("end", f"Highest spender           : {df['Monetary'].idxmax()}\n")
        box.insert("end", f"Inactive for longest time : {df['Recency'].idxmax()}\n")
        box.config(state="disabled")

    def save_graph(self):
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG image", "*.png")],
                                            initialfile="customer_clusters.png")
        if path:
            self.fig.savefig(path, dpi=130)
            messagebox.showinfo("Saved", f"Graph saved:\n{path}")

    def save_csv(self, df):
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV file", "*.csv")],
                                            initialfile="customer_segments_output.csv")
        if path:
            df.to_csv(path)
            messagebox.showinfo("Saved", f"Results saved:\n{path}")

    def show_page1(self):
        self.page2.pack_forget()
        self.page1.pack(fill="both", expand=True)


if __name__ == "__main__":
    App().mainloop()