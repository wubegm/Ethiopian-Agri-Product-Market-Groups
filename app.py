import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Market Groups", layout="wide")

st.markdown(
    """
    <style>
        .stApp { background: linear-gradient(180deg, #f6f8f5 0%, #eef3ec 100%); color: #16221b; }
        .hero-card {
            background: linear-gradient(135deg, #1b5e3a 0%, #2e7d52 100%);
            color: #ffffff; padding: 1.35rem 1.6rem; border-radius: 14px;
            margin-bottom: 1rem; box-shadow: 0 6px 18px rgba(22, 34, 27, 0.08);
        }
        .hero-card h1 { margin: 0 0 0.35rem 0; font-size: 1.8rem; color: #ffffff; }
        .hero-card p { margin: 0; color: #e6f4ec; font-size: 1rem; }
        .info-box {
            background: #ffffff; border-left: 4px solid #d97706; padding: 0.85rem 1rem;
            border-radius: 8px; margin: 0.75rem 0 1rem 0; font-size: 0.95rem; color: #16221b;
        }
        .advice-box {
            background: #ecf7f0; border-left: 4px solid #1b5e3a; padding: 0.85rem 1rem;
            border-radius: 8px; margin: 0.5rem 0 1rem 0; font-size: 1rem; color: #16221b;
        }
        .footer-card {
            background: #ffffff; border: 1px solid #d7e2da; border-radius: 12px;
            padding: 1.1rem 1.4rem; margin-top: 2rem; color: #1f2d25;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff; border: 1px solid #c9d6cc;
            padding: 0.85rem 1rem; border-radius: 12px;
        }
        div[data-testid="stMetric"] label, div[data-testid="stMetric"] div { color: #16221b !important; }
        div[data-testid="stRadio"] label, div[data-testid="stRadio"] label p,
        div[data-testid="stRadio"] label div { color: #16221b !important; opacity: 1 !important; font-weight: 600;
        div[data-testid="stRadio"] input[type="radio"] + div { border-color: #1b5e3a !important; background: #ffffff !important; }
 }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <h1>የኢትዮጵያ የግብርና ምርት ገበያ ምድብ | Ethiopian Agri-Product Market Groups</h1>
        <p>ገበያዎችን በዋጋ ለውጥ፣ በዝናብ እና በመንገድ ርቀት እንዲሁም ተመሳሳይ ገበያዎችን ለመረዳት ይጠቅማል።
           |Understand markets by price changes, rain, and distance to Addis Ababa.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="info-box">
        <strong>የመረጃ ምንጭ | Data source:</strong> የዓለም የምግብ ፕሮግራም (WFP)፣ የኢትዮጵያ የምግብ ዋጋ (HDX)፤
        ከዝናብ መረጃ (2022–2026) እና ከአዲስ አበባ ርቀት ጋር የተጣመረ።
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("የመገናኛ መረጃ | Contact details (ለማስተካከል ይጫኑ | click to edit)", expanded=False):
    cc1, cc2, cc3 = st.columns(3)
    contact_email = cc1.text_input("ኢሜይል | Email", value="your-email@example.com")
    contact_phone = cc2.text_input("ስልክ | Phone", value="+251-XXX-XXXXXX")
    contact_note = cc3.text_input("ድርጅት | Organization", value="Ethiopian Agri Market Analytics (WFP HDX based)")

# ቡድን -> (አማርኛ ስም | English name, አጭር ምክር)
GROUPS = {
    0: ("ከአዲስ አበባ ርቀው ያሉ የእህል ገበያዎች | Distant grain markets",
        "ዋጋው ብዙም አይቀየርም፤ ነገር ግን ወደ ገበያ ለመድረስ የትራንስፖርት ወጪ ከፍተኛ ነው።"),
    1: ("ከአዲስ አበባ ቅርብ የሆኑ የእህል ገበያዎች | Near-market grain markets",
        "ዋጋው የተረጋጋ ነው፤ ወደ ዋናው ገበያ ቅርብ ስለሆኑ ለመሸጥ ምቹ ናቸው።"),
    2: ("በዝናብ ለውጥ የሚነኩ ገበያዎች | Markets hit by rain changes",
        "ዝናቡ ያልተረጋጋ ነው፤ ለወቅቱ ብዙ አክሲዮን አትያዙ፣ ቀድመው ይሽጡ።"),
    3: ("ዋጋቸው በፍጥነት የሚቀየር የከብት ስጋና ጥራጥሬ | Fast-changing livestock and pulses",
        "ዋጋው በፍጥነት ይቀያየራል፤ በትንሽ መጠን ይሽጡ እና ዋጋውን በየሳምንቱ ይከታተሉ።"),
    4: ("በደረቅ ወቅት የሚቸገሩ ገበያዎች | Markets affected in dry season",
        "ዝናቡ ከተለመደው ያነሰ ነው፤ በድርቅ ወቅት የምርት አቅርቦት እንዳይቀንስ ይከታተሉ።"),
}

def english_name(name):
    return name.split("|")[-1].strip()

LEVEL_CUTS = [("ዝቅተኛ | Low", 0.30), ("መካከለኛ | Medium", 0.40), ("ከፍተኛ | High", float("inf"))]

def level_label(v):
    for label, cut in LEVEL_CUTS:
        if v <= cut:
            return label
    return "ከፍተኛ | High"

PALETTE = ["#1b5e3a", "#d97706", "#2563eb", "#b91c1c", "#0f766e"]
FEATURES = ["price_volatility", "price_trend_yr", "rain_anomaly_mean", "rain_anomaly_sd", "dist_addis_km"]
FEATURE_AM = {
    "price_volatility": "የዋጋ ለውጥ | Price ups and downs",
    "price_trend_yr": "የዋጋ አቅጣጫ በዓመት | Yearly price direction",
    "rain_anomaly_mean": "ዝናቡ ከተለመደው | Rain vs normal",
    "rain_anomaly_sd": "የዝናብ አለመረጋጋት | Rain unpredictability",
    "dist_addis_km": "ከአዲስ አበባ ርቀት (ኪ.ሜ) | Distance from Addis (km)",
}
REQUIRED = ["market", "product", "category", "region", "cluster", *FEATURES]
DEFAULT_FILES = ["Customer_Insights_Dashboard_filled.csv", "Customer Insights Dashboard.csv"]
VIEWS = ["Compare markets", "Check one product", "All data"]

st.sidebar.header("የፋይል ምርጫ| File select")
uploaded = st.sidebar.file_uploader("ጫን | Upload", type="csv")

source_data, source_label = None, None
if uploaded is not None:
    source_data, source_label = uploaded, uploaded.name
else:
    for fname in DEFAULT_FILES:
        if os.path.exists(fname):
            source_data, source_label = fname, fname
            break

df = view_df = None

if source_data is None:
    st.info("ፋይሉን ጫን | Upload the file from the sidebar to see the charts.")
else:
    df = pd.read_csv(source_data)
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        st.error(f"የጎደሉ አምዶች | Missing columns: {missing_cols}")
        st.stop()

    st.sidebar.success(f"ተጭኗል | Loaded: {source_label}")
    df["group"] = df["cluster"].map(lambda c: GROUPS[c][0] if c in GROUPS else f"ቡድን {c} | Group {c}")
    df["group_en"] = df["group"].map(english_name)

    products = sorted(df["product"].dropna().unique())
    sel_product = st.sidebar.selectbox(
        "ምርት | Product", products, index=products.index("Rice") if "Rice" in products else 0
    )
    markets_for_prod = sorted(df.loc[df["product"] == sel_product, "market"].dropna().unique())
    default_mkt = "Abaala" if "Abaala" in markets_for_prod else markets_for_prod[0]
    sel_market = st.sidebar.selectbox(
        "ገበያ | Market", markets_for_prod, index=markets_for_prod.index(default_mkt)
    )
    sel_regions = st.sidebar.multiselect(
        "ክልል ይምረጡ (ከተፈለገ) | Region (optional)", sorted(df["region"].dropna().unique())
    )

    view_df = df[df["region"].isin(sel_regions)] if sel_regions else df
    if view_df.empty:
        st.warning("በዚህ ክልል ምንም መረጃ የለም | No rows match the region filter.")
        st.stop()

if df is not None and view_df is not None:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("የምርትና ገበያ ጥምረቶች | Combinations", f"{len(view_df):,}")
    k2.metric("ገበያዎች | Markets", f"{view_df['market'].nunique()}")
    k3.metric("ምርቶች | Products", f"{view_df['product'].nunique()}")
    k4.metric("አማካይ የዋጋ ለውጥ | Avg price change", level_label(view_df["price_volatility"].mean()))

    choice = st.radio("ክፍል ይምረጡ | Choose a view", VIEWS, horizontal=True, label_visibility="collapsed")

    if choice == "Compare markets":
        st.markdown(
            '<div class="info-box">ይህ ገበታ ስንት የምርትና ገበያ ጥምረት በእያንዳንዱ ቡድን እንዳሉ ያሳያል።'
            ' | This shows how many product and market combinations fall in each group.</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            counts = view_df["group_en"].value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.pie(counts.values, labels=None, autopct="%1.0f%%", startangle=140,
                   colors=PALETTE[: len(counts)], wedgeprops=dict(width=0.45, edgecolor="white"))
            ax.legend(counts.index, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
            ax.set_title("Share of groups")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with c2:
            vol = view_df.groupby("group_en")["price_volatility"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(vol.index, vol.values, color="#1b5e3a")
            ax.set_xlabel("Mean price volatility")
            ax.set_title("Groups by price volatility")
            ax.tick_params(axis="y", labelsize=7)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        st.markdown(
            '<div class="info-box">ረዣዥም አሞሌዎች ዋጋ ከወር ወር በብዙ የሚቀየርባቸው ቡድኖች ናቸው፤ ለገዢና ሻጭ ስጋቱ ከፍ ያለ ነው።'
            ' | Longer bars mean prices change more from month to month, so buyers and sellers face more risk.</div>',
            unsafe_allow_html=True,
        )

        fig, ax = plt.subplots(figsize=(10, 4))
        for idx, (g_name, g) in enumerate(view_df.groupby("group_en")):
            ax.scatter(g["dist_addis_km"], g["price_volatility"], label=g_name, alpha=0.78, s=30,
                       color=PALETTE[idx % len(PALETTE)])
        ax.set_xlabel("Distance from Addis Ababa (km)")
        ax.set_ylabel("Mean price volatility")
        ax.set_title("Distance and price volatility")
        ax.legend(fontsize=7, loc="best")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif choice == "Check one product":
        pair_rows = df[(df["product"] == sel_product) & (df["market"] == sel_market)]
        if pair_rows.empty:
            st.info("ለዚህ ምርትና ገበያ መረጃ የለም | No record for this product and market.")
        else:
            row = pair_rows.iloc[0]
            cl = int(row["cluster"])
            name, advice = GROUPS.get(cl, (f"ቡድን {cl} | Group {cl}", ""))
            seg_avg = df[df["cluster"] == cl][FEATURES].mean()

            st.subheader(f"{sel_product} በ{sel_market} | {sel_product} in {sel_market}")
            st.markdown(f"**ቡድን | Group:** {name}")
            st.markdown(f'<div class="advice-box">ምክር | Advice: {advice}</div>', unsafe_allow_html=True)

            comp = pd.DataFrame(
                {
                    "ይህ ገበያ | This market": [
                        f"{row[f]:.0f} ኪ.ሜ | km" if f == "dist_addis_km" else level_label(row[f])
                        for f in FEATURES
                    ],
                    "የቡድኑ አማካይ | Group average": [
                        f"{seg_avg[f]:.0f} ኪ.ሜ | km" if f == "dist_addis_km" else level_label(seg_avg[f])
                        for f in FEATURES
                    ],
                },
                index=[FEATURE_AM[f] for f in FEATURES],
            )
            st.dataframe(comp, width="stretch")
            st.caption("ዝርዝር ቁጥር ለሚፈልጉ የሙሉ መረጃ ክፍሉን ይመልከቱ | For exact numbers, choose All data.")

    else:  # All data
        st.dataframe(view_df, width="stretch")
        st.download_button(
            "መረጃውን አውርድ | Download filtered data",
            view_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_market_groups.csv",
            mime="text/csv",
        )

st.markdown(
    f"""
    <div class="footer-card">
        <strong>መገናኛ | Contact e</strong><br>
        <span><strong>ድርጅት | Organization:</strong> {contact_note}</span><br>
        <span><strong>ኢሜይል | Email:</strong> {contact_email}</span> &nbsp;|&nbsp;
        <span><strong>ስልክ | Phone:</strong> {contact_phone}</span><br>
        <span><strong>ምንጭ | Source:</strong> የዓለም የምግብ ፕሮግራም (WFP) የኢትዮጵያ የምግብ ዋጋ | World Food Programme (WFP) Ethiopia Food Prices (HDX)</span>
    </div>
    """,
    unsafe_allow_html=True,
)