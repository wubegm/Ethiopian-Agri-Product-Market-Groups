import os
import html
import urllib.parse
from datetime import datetime

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="የገበያ ቡድኖች | Market Groups", layout="wide")

# ---------- Settings ----------
PUBLIC_UPLOAD = False  # True = anyone can upload their own CSV (session only). False = owner only.
TEMPLATE_FILE = "template.csv"
DEFAULT_FILES = ["Customer_Insights_Dashboard_filled.csv", "Customer Insights Dashboard.csv"]

FEATURES = ["price_volatility", "price_trend_yr", "rain_anomaly_mean", "rain_anomaly_sd", "dist_addis_km"]
REQUIRED_BASE = ["market", "product", "region", *FEATURES]

GROUP_LABEL = {
    0: "ከአዲስ አበባ ርቀው ያሉ የእህል ገበያዎች (Distant grain markets)",
    1: "ከአዲስ አበባ ቅርብ የእህል ገበያዎች (Near-market grain markets)",
    2: "በዝናብ ለውጥ የሚነኩ ገበያዎች (Markets hit by rain changes)",
    3: "ዋጋ በፍጥነት የሚቀየርባቸው ገበያዎች (Fast-changing prices)",
    4: "በደረቅ ወቅት የሚቸገሩ ገበያዎች (Dry-season markets)",
}
GROUP_EN = {
    0: "Distant grain markets",
    1: "Near-market grain markets",
    2: "Markets hit by rain changes",
    3: "Fast-changing prices",
    4: "Dry-season markets",
}
GROUP_ADVICE = {
    0: "ዋጋው ብዙም አይቀየርም (Prices change little). ወደ ገበያ ለመድረስ የትራንስፖርት ወጪ ከፍተኛ ነው (Transport cost is high).",
    1: "ዋጋው የተረጋጋ ነው (Prices are stable). ወደ ዋናው ገበያ ቅርብ ስለሆነ ለመሸጥ ምቹ ነው (Close to the main market, good for selling).",
    2: "ዝናቡ ያልተረጋጋ ነው (Rain is unpredictable). ብዙ አክሲዮን አትያዙ፤ ቀድመው ይሽጡ (Do not hold large stock; sell early).",
    3: "ዋጋው በፍጥነት ይቀያየራል (Prices change fast). በትንሽ መጠን ይሽጡ እና ዋጋውን በየሳምንቱ ይከታተሉ (Sell small amounts and check prices weekly).",
    4: "ዝናቡ ከተለመደው ያነሰ ነው (Rain is below normal). በድርቅ ወቅት አቅርቦቱ እንዳይቀንስ ይከታተሉ (Watch supply in dry periods).",
}
LEVEL_CUTS = [("ዝቅተኛ (Low)", 0.30), ("መካከለኛ (Medium)", 0.35), ("ከፍተኛ (High)", float("inf"))]
FEATURE_AM = {
    "price_volatility": "የዋጋ ለውጥ (Price ups and downs)",
    "price_trend_yr": "የዋጋ አቅጣጫ (Price direction)",
    "rain_anomaly_mean": "ዝናብ ከተለመደው (Rain vs normal)",
    "rain_anomaly_sd": "የዝናብ አለመረጋጋት (Rain unpredictability)",
    "dist_addis_km": "ከአዲስ አበባ ርቀት (Distance from Addis)",
}
PALETTE = ["#1b5e3a", "#d97706", "#2563eb", "#b91c1c", "#0f766e"]
VIEWS = [
    "የገበያ ሁኔታ ለማወቅ (market condition)",
    "ለተንታኞች (For analysts)",
    "ሙሉ መረጃ በሰንጠረዥ (All table data)",
]

st.session_state.setdefault("email_messages", [])
st.session_state.setdefault("uploader_nonce", 0)


# ---------- Helpers ----------
def level_label(v):
    if pd.isna(v):
        return "ያልታወቀ (Unknown)"
    for label, cut in LEVEL_CUTS:
        if v <= cut:
            return label
    return "ከፍተኛ (High)"


def get_owner_password():
    try:
        return st.secrets["OWNER_PASSWORD"]
    except Exception:
        return ""


def is_owner():
    if st.session_state.get("owner"):
        return True
    pwd = st.sidebar.text_input("Owner password", type="password", key="owner_pwd_input")
    expected = get_owner_password()
    if pwd and expected and pwd == expected:
        st.session_state["owner"] = True
        return True
    return False


@st.cache_data(show_spinner=False)
def load_default(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def add_clusters(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if "cluster" in data.columns and data["cluster"].notna().all():
        data["cluster"] = data["cluster"].astype(int)
        return data

    valid = data[FEATURES].dropna()
    cluster = pd.Series(-1, index=data.index, dtype=int)
    n = min(5, len(valid))
    if n >= 2:
        scaled = StandardScaler().fit_transform(valid)
        labels = AgglomerativeClustering(n_clusters=n, linkage="ward").fit_predict(scaled)
        cluster.loc[valid.index] = labels
    data["cluster"] = cluster
    return data


# ---------- Sidebar: file ----------
st.sidebar.header("ፋይል(File)")

if os.path.exists(TEMPLATE_FILE):
    with open(TEMPLATE_FILE, "rb") as f:
        st.sidebar.download_button("Download blank template", f.read(), "template.csv", "text/csv")
else:
    st.sidebar.warning("template.csv አልተገኘም (template.csv not found).")

st.sidebar.info(
    "How to fill the template: keep the header line, add one row per market-product pair, "
    "replace the example row, use decimals for volatility and rain values. "
    "No cluster column is needed; groups are calculated automatically."
)

uploaded_file = None
owner_active = is_owner()
if PUBLIC_UPLOAD or owner_active:
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV",
        type="csv",
        key=f"csv_uploader_{st.session_state['uploader_nonce']}",
    )
    if uploaded_file is not None and st.sidebar.button("ፋይል አጽዳ (Clear upload)"):
        st.session_state["uploader_nonce"] += 1
        st.rerun()

if owner_active and st.sidebar.button("ውጣ (Logout owner)"):
    st.session_state["owner"] = False
    st.rerun()

df = None
source_label = None
is_uploaded_source = False

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        source_label = uploaded_file.name
        is_uploaded_source = True
    except Exception:
        st.sidebar.error("ፋይሉን ማንበብ አልተቻለም (Could not read the file).")
else:
    for name in DEFAULT_FILES:
        if os.path.exists(name):
            df = load_default(name)
            source_label = name
            break

if df is None:
    st.sidebar.info("ዳታ አልተጫነም (No data loaded yet).")
    st.info("እባክዎ CSV ፋይል ይጫኑ (Please upload a CSV file to begin).")
    st.stop()

missing_cols = [c for c in REQUIRED_BASE if c not in df.columns]
if missing_cols:
    st.error(f"የጎደሉ አምዶች (Missing columns): {missing_cols}")
    st.stop()

for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = add_clusters(df)
df["group_label"] = df["cluster"].map(lambda c: GROUP_LABEL.get(c, f"ቡድን {c} (Group {c})"))
df["group_en"] = df["cluster"].map(lambda c: GROUP_EN.get(c, f"Group {c}"))

st.sidebar.success(f"ተጭኗል (Loaded): {source_label}")

# ---------- Sidebar: selections ----------
products = sorted(df["product"].dropna().unique())
if not products:
    st.error("ምርት የለም (No products in the data).")
    st.stop()

sel_product = st.sidebar.selectbox(
    "ምርት (Product)", products, index=products.index("Rice") if "Rice" in products else 0
)

markets_for_prod = sorted(df.loc[df["product"] == sel_product, "market"].dropna().unique())
default_mkt = "Abaala" if "Abaala" in markets_for_prod else markets_for_prod[0]
sel_market = st.sidebar.selectbox(
    "ገበያ (Market)", markets_for_prod, index=markets_for_prod.index(default_mkt)
)

sel_regions = st.sidebar.multiselect(
    "ክልል ይምረጡ (ከተፈለገ) (Region, optional)", sorted(df["region"].dropna().unique())
)

view_df = df[df["region"].isin(sel_regions)] if sel_regions else df
if view_df.empty:
    st.warning("በዚህ ክልል ምንም መረጃ የለም (No rows match the region filter).")
    st.stop()

# ---------- Styling ----------
st.markdown(
    """
    <style>
        .stApp { background: linear-gradient(180deg, #f6f8f5 0%, #eef3ec 100%); color: #16221b; }
        .hero-card {
            background: linear-gradient(135deg, #1b5e3a 0%, #2e7d52 100%);
            color: #ffffff; padding: 1.35rem 1.6rem; border-radius: 14px;
            margin-bottom: 0.85rem; box-shadow: 0 6px 18px rgba(22, 34, 27, 0.08);
        }
        .hero-card h1 { margin: 0 0 0.35rem 0; font-size: 1.8rem; color: #ffffff; }
        .hero-card p { margin: 0; color: #e6f4ec; font-size: 1rem; }
        .top-upload-alert {
            background: #fffbeb; border: 1px solid #f59e0b; border-left: 6px solid #d97706;
            color: #451a03; padding: 0.85rem 1.15rem; border-radius: 10px;
            margin-bottom: 0.9rem; font-size: 0.96rem;
        }
        .info-box {
            background: #ffffff; border-left: 4px solid #d97706; padding: 0.85rem 1rem;
            border-radius: 8px; margin: 0.5rem 0 0.9rem 0; font-size: 0.98rem; color: #16221b;
        }
        .advice-box {
            background: #ecf7f0; border-left: 4px solid #1b5e3a; padding: 0.9rem 1.1rem;
            border-radius: 8px; margin: 0.5rem 0 1rem 0; font-size: 1.02rem; color: #16221b;
        }
        .footer-card {
            background: #ffffff; border: 1px solid #d7e2da; border-radius: 12px;
            padding: 1.1rem 1.4rem; margin-top: 1.5rem; color: #1f2d25;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff; border: 1px solid #c9d6cc;
            padding: 0.85rem 1rem; border-radius: 12px;
        }
        div[data-testid="stMetric"] label, div[data-testid="stMetric"] div { color: #16221b !important; }
        div[data-testid="stRadio"] label, div[data-testid="stRadio"] label p,
        div[data-testid="stRadio"] label div { color: #16221b !important; opacity: 1 !important; font-weight: 600; }
        div[data-testid="stRadio"] input[type="radio"] + div { border-color: #1b5e3a !important; background: #ffffff !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.markdown(
    """
    <div class="hero-card">
        <h1>የኢትዮጵያ የግብርና ምርት ገበያ ምድብ | Ethiopian Agri-Product Market Groups</h1>
        <p>ገበያዎችን በዋጋ ለውጥ፣ በዝናብ እና በመንገድ ርቀት እንዲሁም ተመሳሳይ ገበያዎችን ለመረዳት ይጠቅማል።
           (Understand markets by price changes, rain, and distance to Addis Ababa.)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top upload alert banner (appears immediately when a user uploads a CSV)
if is_uploaded_source:
    mode_txt = "የባለቤት ሁነታ (Owner mode)" if owner_active else "የሕዝብ ሰቀላ (Session upload)"
    st.markdown(
        f"""
        <div class="top-upload-alert">
            <strong>⚠️ አዲስ ፋይል ተሰቅሏል (File Uploaded):</strong>
            <code>{html.escape(source_label)}</code> ({len(view_df):,} ረድፎች) — በዚህ session ብቻ ይሠራል፤
            ለሌሎች ጎብኚዎች አይታይም። [{mode_txt}]
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="info-box">
        <strong>የመረጃ ምንጭ (Data source):</strong> የዓለም የምግብ ፕሮግራም (WFP) የኢትዮጵያ የምግብ ዋጋ (HDX)፤
        ከዝናብ መረጃ (2022–2026) እና ከአዲስ አበባ ርቀት ጋር የተጣመረ።
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Active action bar (Buttons + Email popover) ----------
with st.expander("የመገናኛ መረጃ (Contact details: click to edit)", expanded=False):
    cc1, cc2, cc3 = st.columns(3)
    contact_email = cc1.text_input("ኢሜይል (Email)", value="prome68wube@gmail.com")
    contact_phone = cc2.text_input("ስልክ (Phone)", value="+251926203758")
    contact_org = cc3.text_input("ድርጅት (Organization)", value="Ethiopian Agri Market Analytics (WFP HDX based)")

act1, act2, act3 = st.columns([1.2, 1.2, 1.6])

with act1:
    with st.popover("✉️ ኢሜይል ይላኩ (Email)", width="stretch"):
        st.markdown("**መልዕክት / ኢሜይል ማስገቢያ (Send an email note)**")
        with st.form("email_form", clear_on_submit=True):
            sender_email = st.text_input("የእርስዎ ኢሜይል (Your email)", placeholder="name@example.com")
            subject = st.text_input("ርዕስ (Subject)", value=f"Market query: {sel_market} - {sel_product}")
            message = st.text_area("መልዕክት (Message)", height=100, placeholder="ጥያቄዎን ወይም አስተያየትዎን እዚህ ይጻፉ...")
            submitted = st.form_submit_button("መልዕክት አስቀምጥና አዘጋጅ (Save & Prepare)")
        if submitted:
            if not sender_email.strip() or "@" not in sender_email:
                st.error("እባክዎ ትክክለኛ ኢሜይል ያስገቡ (Enter a valid email address).")
            elif not message.strip():
                st.error("እባክዎ መልዕክት ያስገቡ (Enter a message).")
            else:
                entry = {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "from": sender_email.strip(),
                    "subject": subject.strip(),
                    "message": message.strip(),
                }
                st.session_state["email_messages"].append(entry)
                mailto_url = (
                    f"mailto:{urllib.parse.quote(contact_email)}"
                    f"?subject={urllib.parse.quote(subject.strip())}"
                    f"&body={urllib.parse.quote(f'From: {sender_email.strip()}\\n\\n{message.strip()}')}"
                )
                st.success("መልዕክቱ በsession ውስጥ ተቀምጧል (Saved in session).")
                st.link_button("በኢሜይል መተግበሪያ ክፈት (Open mail client)", mailto_url)

with act2:
    if os.path.exists(TEMPLATE_FILE):
        with open(TEMPLATE_FILE, "rb") as f:
            st.download_button(
                "📄 ቴምፕሌት አውርድ (Template)",
                f.read(),
                file_name="template.csv",
                mime="text/csv",
                width="stretch",
            )
    else:
        st.button("📄 ቴምፕሌት የለም", disabled=True, width="stretch")

with act3:
    if is_uploaded_source:
        if st.button("🔄 ወደ ነባሪ ዳታ ተመለስ (Reset upload)", width="stretch"):
            st.session_state["uploader_nonce"] += 1
            st.rerun()
    else:
        st.caption(f"የተቀመጡ የኢሜይል መልዕክቶች: {len(st.session_state['email_messages'])}")

if st.session_state["email_messages"]:
    with st.expander(f"የተላኩ/የተቀመጡ የኢሜይል መልዕክቶች ({len(st.session_state['email_messages'])})", expanded=False):
        st.dataframe(pd.DataFrame(st.session_state["email_messages"]), width="stretch")

# ---------- KPIs ----------
k1, k2, k3, k4 = st.columns(4)
k1.metric("የምርትና ገበያ ጥምረቶች (Combinations)", f"{len(view_df):,}")
k2.metric("ገበያዎች (Markets)", f"{view_df['market'].nunique()}")
k3.metric("ምርቶች (Products)", f"{view_df['product'].nunique()}")
k4.metric("አማካይ የዋጋ ለውጥ (Avg price change)", level_label(view_df["price_volatility"].mean()))

choice = st.radio(
    "ክፍል ይምረጡ (Choose a view)", VIEWS, horizontal=True, label_visibility="collapsed"
)

# ---------- View 1: market condition ----------
if choice == VIEWS[0]:
    pair_rows = df[(df["product"] == sel_product) & (df["market"] == sel_market)]
    if pair_rows.empty:
        st.info("ለዚህ ምርትና ገበያ መረጃ የለም (No record for this product and market).")
    else:
        row = pair_rows.iloc[0]
        cl = int(row["cluster"])
        sel_label = GROUP_LABEL.get(cl, f"ቡድን {cl}")
        seg_avg = df[df["cluster"] == cl][FEATURES].mean()

        st.subheader(f"{sel_product} በ{sel_market} (in {sel_market})")
        st.markdown(f"**የገበያ ቡድን (Market group):** {sel_label}")
        st.markdown(
            f'<div class="advice-box"><strong>ምክር (Advice):</strong> {GROUP_ADVICE.get(cl, "")}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### ቡድኖችን ማነጻጸር (Compare groups): የዋጋ ለውጥ (price ups and downs)")
        chart_df = view_df.groupby("group_label", as_index=False)["price_volatility"].mean()
        bars = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("price_volatility:Q", title="የዋጋ ለውጥ (Mean price ups and downs)"),
                y=alt.Y(
                    "group_label:N", sort="-x", title=None,
                    axis=alt.Axis(labelLimit=600, labelFontSize=12),
                ),
                color=alt.condition(
                    alt.FieldEqualPredicate(field="group_label", equal=sel_label),
                    alt.value("#d97706"),
                    alt.value("#9fb8a7"),
                ),
                tooltip=[
                    alt.Tooltip("group_label:N", title="ቡድን (Group)"),
                    alt.Tooltip("price_volatility:Q", title="የዋጋ ለውጥ (Price change)", format=".3f"),
                ],
            )
            .properties(height=60 + 45 * len(chart_df))
        )
        st.altair_chart(bars, width="stretch")
        st.caption("ብርቱካናማው አሞሌ የመረጡት ገበያ ቡድን ነው (The orange bar is the group of your chosen market).")

        st.markdown("#### ይህ ገበያ ከቡድኑ ጋር (This market vs its group)")

        def fmt(value, feature):
            if feature == "dist_addis_km":
                return "ያልታወቀ (Unknown)" if pd.isna(value) else f"{value:.0f} ኪ.ሜ (km)"
            return level_label(value)

        comp = pd.DataFrame(
            {
                "ይህ ገበያ (This market)": [fmt(row[f], f) for f in FEATURES],
                "የቡድኑ አማካይ (Group average)": [fmt(seg_avg[f], f) for f in FEATURES],
            },
            index=[FEATURE_AM[f] for f in FEATURES],
        )
        st.dataframe(comp, width="stretch")
        st.caption("ዝርዝር ቁጥር ለማየት «ሙሉ መረጃ» ክፍሉን ይጠቀሙ (For exact numbers, open the All data view).")

# ---------- View 2: analysts ----------
elif choice == VIEWS[1]:
    st.markdown(
        '<div class="info-box">ይህ ክፍል ለተንታኞች ነው። ገበታዎቹ በእንግሊዝኛ ናቸው '
        "(This section is for analysts; the charts are in English).</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        counts = view_df["group_en"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            counts.values, labels=None, autopct="%1.0f%%", startangle=140,
            colors=PALETTE[: len(counts)], wedgeprops=dict(width=0.45, edgecolor="white"),
        )
        ax.legend(counts.index, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
        ax.set_title("Share of market-product pairs by group")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for idx, (g_name, g) in enumerate(view_df.groupby("group_en")):
            ax.scatter(
                g["dist_addis_km"], g["price_volatility"], label=g_name,
                alpha=0.75, s=28, color=PALETTE[idx % len(PALETTE)],
            )
        ax.set_xlabel("Distance from Addis Ababa (km)")
        ax.set_ylabel("Mean price volatility")
        ax.set_title("Distance and price volatility")
        ax.legend(fontsize=7, loc="best")
        st.pyplot(fig)
        plt.close(fig)

# ---------- View 3: all data ----------
else:
    st.dataframe(view_df, width="stretch")
    st.download_button(
        "መረጃውን አውርድ (Download filtered data)",
        view_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_market_groups.csv",
        mime="text/csv",
    )

# ---------- Footer ----------
st.markdown(
    f"""
    <div class="footer-card">
        <strong>መገናኛ (Contact)</strong><br>
        <span><strong>ድርጅት (Organization):</strong> {html.escape(contact_org)}</span><br>
        <span><strong>ኢሜይል (Email):</strong> {html.escape(contact_email)}</span> &nbsp;|&nbsp;
        <span><strong>ስልክ (Phone):</strong> {html.escape(contact_phone)}</span><br>
        <span><strong>ምንጭ (Source):</strong> የዓለም የምግብ ፕሮግራም (WFP) የኢትዮጵያ የምግብ ዋጋ (World Food Programme, Ethiopia Food Prices, HDX)</span>
    </div>
    """,
    unsafe_allow_html=True,
)
