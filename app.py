import html
import os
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

FEATURES = [
    "price_volatility",
    "price_trend_yr",
    "rain_anomaly_mean",
    "rain_anomaly_sd",
    "dist_addis_km",
]
REQUIRED_BASE = ["market", "product", "region", *FEATURES]

MARKET_AM = {
    "Example market": "የምሳሌ ገበያ",
    "Abaala": "አባላ",
    "Addis Ababa": "አዲስ አበባ",
    "Adama": "አዳማ",
    "Bahir Dar": "ባሕር ዳር",
    "Gondar": "ጎንደር",
    "Hawassa": "ሐዋሳ",
    "Mekelle": "መቀሌ",
    "Dire Dawa": "ድሬ ዳዋ",
}
AM_TO_MARKET = {v.strip(): k for k, v in MARKET_AM.items()}

PRODUCT_AM = {
    "Wheat flour": "የስንዴ ዱቄት",
    "Maize": "በቆሎ",
    "Wheat": "ስንዴ",
    "Teff": "ጤፍ",
    "Rice": "ሩዝ",
    "Barley": "ገብስ",
    "Sorghum": "ማሽላ",
}
AM_TO_PRODUCT = {v.strip(): k for k, v in PRODUCT_AM.items()}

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
def to_english_market(val: str) -> str:
    s = "" if pd.isna(val) else str(val).strip()
    if s in MARKET_AM:
        return s
    if s in AM_TO_MARKET:
        return AM_TO_MARKET[s]
    if "(" in s and ")" in s:
        inside = s.split("(", 1)[1].split(")", 1)[0].strip()
        if inside in MARKET_AM:
            return inside
        if inside in AM_TO_MARKET:
            return AM_TO_MARKET[inside]
    return s


def to_english_product(val: str) -> str:
    s = "" if pd.isna(val) else str(val).strip()
    if s in PRODUCT_AM:
        return s
    if s in AM_TO_PRODUCT:
        return AM_TO_PRODUCT[s]
    if "(" in s and ")" in s:
        inside = s.split("(", 1)[1].split(")", 1)[0].strip()
        if inside in PRODUCT_AM:
            return inside
        if inside in AM_TO_PRODUCT:
            return AM_TO_PRODUCT[inside]
    return s


def normalize_dataframe_to_english(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if "market" in data.columns:
        data["market"] = data["market"].apply(to_english_market)
    if "product" in data.columns:
        data["product"] = data["product"].apply(to_english_product)
    return data


def market_label(name: str) -> str:
    en = to_english_market(name)
    am = MARKET_AM.get(en)
    return f"{am} ({en})" if am else en


def product_label(name: str) -> str:
    en = to_english_product(name)
    am = PRODUCT_AM.get(en)
    return f"{am} ({en})" if am else en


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
    return normalize_dataframe_to_english(pd.read_csv(path))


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
    "How to fill the template: keep the header line (market, product, category, region, ...), "
    "add one row per market-product pair, and use decimals for volatility and rain values. "
    "Amharic or English market/product names are normalized to English internally."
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
        raw_df = pd.read_csv(uploaded_file)
        df = normalize_dataframe_to_english(raw_df)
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
products_en = sorted(df["product"].dropna().unique())
if not products_en:
    st.error("ምርት የለም (No products in the data).")
    st.stop()

default_prod = "Wheat flour" if "Wheat flour" in products_en else ("Rice" if "Rice" in products_en else products_en[0])
sel_product_en = st.sidebar.selectbox(
    "ምርት (Product)",
    products_en,
    index=products_en.index(default_prod),
    format_func=product_label,
)

markets_en = sorted(df.loc[df["product"] == sel_product_en, "market"].dropna().unique())
default_mkt = "Abaala" if "Abaala" in markets_en else markets_en[0]
sel_market_en = st.sidebar.selectbox(
    "ገበያ (Market)",
    markets_en,
    index=markets_en.index(default_mkt),
    format_func=market_label,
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

if is_uploaded_source:
    mode_txt = "የባለቤት ሁነታ (Owner mode)" if owner_active else "የሕዝብ ሰቀላ (Session upload)"
    st.markdown(
        f"""
        <div class="top-upload-alert">
            <strong>⚠️ አዲስ ፋይል ተሰቅሏል (File Uploaded):</strong>
            <code>{html.escape(source_label)}</code> ({len(view_df):,} ረድፎች) — በውስጥ በእንግሊዝኛ ተስተካክሏል፤
            በዚህ session ብቻ ይሠራል። [{mode_txt}]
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

# ---------- Contact & active buttons ----------
with st.expander("የመገናኛ መረጃ (Contact details: click to edit)", expanded=False):
    cc1, cc2, cc3 = st.columns(3)
    contact_email = cc1.text_input("ኢሜይል (Email)", value="prome68wube@gmail.com")
    contact_phone = cc2.text_input("ስልክ (Phone)", value="+251926203758")
    contact_org = cc3.text_input("ድርጅት (Organization)", value="Ethiopian Agri Market Analytics (WFP HDX based)")

act1, act2, act3 = st.columns([1.2, 1.2, 1.6])

sel_market_am = MARKET_AM.get(sel_market_en, sel_market_en)
sel_product_am = PRODUCT_AM.get(sel_product_en, sel_product_en)

with act1:
    with st.popover("✉️ ኢሜይል ይላኩ (Email)", width="stretch"):
        st.markdown("**መልዕክት / ኢሜይል ማስገቢያ (Amharic UI → English code)**")
        with st.form("email_form", clear_on_submit=True):
            sender_email = st.text_input("የእርስዎ ኢሜይል (Your email)", placeholder="name@example.com")
            market_input = st.text_input("ገበያ በአማርኛ ወይም እንግሊዝኛ (Market)", value=sel_market_am)
            product_input = st.text_input("ምርት በአማርኛ ወይም እንግሊዝኛ (Product)", value=sel_product_am)
            subject = st.text_input("ርዕስ (Subject)", value=f"የገበያ ጥያቄ፦ {market_input} - {product_input}")
            message = st.text_area("መልዕክት (Message)", height=90, placeholder="ጥያቄዎን እዚህ ይጻፉ...")
            submitted = st.form_submit_button("መልዕክት አስቀምጥና አዘጋጅ (Save & Prepare)")
        if submitted:
            mkt_en_out = to_english_market(market_input)
            prod_en_out = to_english_product(product_input)
            if not sender_email.strip() or "@" not in sender_email:
                st.error("እባክዎ ትክክለኛ ኢሜይል ያስገቡ (Enter a valid email address).")
            elif not message.strip():
                st.error("እባክዎ መልዕክት ያስገቡ (Enter a message).")
            else:
                entry = {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "from": sender_email.strip(),
                    "market_am": market_input.strip(),
                    "market_en": mkt_en_out,
                    "product_am": product_input.strip(),
                    "product_en": prod_en_out,
                    "subject": subject.strip(),
                    "message": message.strip(),
                }
                st.session_state["email_messages"].append(entry)
                body_text = (
                    f"From: {sender_email.strip()}\n"
                    f"Market (EN): {mkt_en_out} | Product (EN): {prod_en_out}\n\n"
                    f"{message.strip()}"
                )
                mailto_url = (
                    f"mailto:{urllib.parse.quote(contact_email)}"
                    f"?subject={urllib.parse.quote(subject.strip())}"
                    f"&body={urllib.parse.quote(body_text)}"
                )
                st.success(f"ተቀምጧል — ኮድ: {mkt_en_out} / {prod_en_out}")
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
    with st.expander(f"የተቀመጡ የኢሜይል መልዕክቶች ({len(st.session_state['email_messages'])})", expanded=False):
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
    pair_rows = df[(df["product"] == sel_product_en) & (df["market"] == sel_market_en)]
    if pair_rows.empty:
        st.info("ለዚህ ምርትና ገበያ መረጃ የለም (No record for this product and market).")
    else:
        row = pair_rows.iloc[0]
        cl = int(row["cluster"])
        sel_label = GROUP_LABEL.get(cl, f"ቡድን {cl}")
        seg_avg = df[df["cluster"] == cl][FEATURES].mean()

        st.subheader(f"{product_label(sel_product_en)} በ{market_label(sel_market_en)}")
        if "category" in row and pd.notna(row["category"]):
            st.caption(f"ምድብ (Category): {row['category']}")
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
                    "group_label:N",
                    sort="-x",
                    title=None,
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
            counts.values,
            labels=None,
            autopct="%1.0f%%",
            startangle=140,
            colors=PALETTE[: len(counts)],
            wedgeprops=dict(width=0.45, edgecolor="white"),
        )
        ax.legend(counts.index, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
        ax.set_title("Share of market-product pairs by group")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for idx, (g_name, g) in enumerate(view_df.groupby("group_en")):
            ax.scatter(
                g["dist_addis_km"],
                g["price_volatility"],
                label=g_name,
                alpha=0.75,
                s=28,
                color=PALETTE[idx % len(PALETTE)],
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
