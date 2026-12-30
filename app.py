import html
import os
import sqlite3
import urllib.parse
from datetime import datetime

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import resend
import streamlit as st
import streamlit.components.v1 as components
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="የገበያ ቡድኖች | Market Groups", layout="wide")

# ---------- Settings ----------
PUBLIC_UPLOAD = True
TEMPLATE_FILE = "template.csv"
DB_FILE = os.environ.get("INBOX_DB_FILE", "inbox_store.db")
DEFAULT_FILES = [
    "Ethiopia Agricultural Products Market data.csv",
    "Customer_Insights_Dashboard_filled.csv",
    "Customer Insights Dashboard.csv",
]

FEATURES = [
    "price_volatility",
    "price_trend_yr",
    "rain_anomaly_mean",
    "rain_anomaly_sd",
    "dist_addis_km",
]
REQUIRED_BASE = ["market", "product", "region"]

MISSING_TOKENS = {"", "xx", "xxx", "na", "n/a", "null", "none", "-", "?", "nan"}

MARKET_DIST_KM = {
    "Shashemene": 250.0,
    "Hawassa": 275.0,
    "Adama": 100.0,
    "Bahir Dar": 565.0,
    "Mekele": 780.0,
    "Dire Dawa": 515.0,
    "Gondar": 740.0,
    "Jimma": 355.0,
    "Harar": 525.0,
    "Jijiga": 630.0,
    "Arba Minch": 505.0,
    "Dessie": 400.0,
}

TEMPLATE_SAMPLE_CSV = (
    "market,product,region,price_etb,price_volatility,price_trend_yr,rain_anomaly_mean,rain_anomaly_sd,dist_addis_km\n"
    "Shashemene,Maize (white),Oromia,2450,XX,XX,XX,XX,XX\n"
    "Hawassa,Coffee,SNNPR,8200,,,,,,\n"
    "Mekele,Teff (white),Tigray,,XX,,,,\n"
)

REGION_AM = {
    "Afar": "አፋር",
    "Amhara": "አማራ",
    "B. Gumuz": "ቤንሻንጉል ጉሙዝ",
    "Dire Dawa": "ድሬ ዳዋ",
    "Gambela": "ጋምቤላ",
    "Harari": "ሐረሪ",
    "Oromia": "ኦሮሚያ",
    "SNNPR": "ደቡብ ብ/ብ/ሕ (SNNPR)",
    "Somali": "ሶማሌ",
    "Tigray": "ትግራይ",
}

CATEGORY_AM = {
    "cereals and tubers": "እህሎችና ሥር-አገዳዎች",
    "meat, fish and eggs": "ሥጋ፣ ዓሳና እንቁላል",
    "milk and dairy": "ወተትና የወተት ተዋጽኦ",
    "miscellaneous food": "ሌሎች የምግብ ምርቶች",
    "oil and fats": "ዘይትና ቅባቶች",
    "pulses and nuts": "ጥራጥሬና ለውዝ",
    "vegetables and fruits": "አትክልትና ፍራፍሬ",
}

PRODUCT_AM = {
    "Avocados": "አቮካዶ",
    "Bananas": "ሙዝ",
    "Barley": "ገብስ",
    "Beans": "ባቄላ",
    "Beans (fava)": "ባቄላ (አተር/ቦሎቄ)",
    "Beans (haricot)": "አደንጓሬ",
    "Beans (kidney)": "ኪድኒ ቦሎቄ",
    "Beetroots": "ቀይ ሥር",
    "Cabbage": "ጥቅል ጎመን",
    "Carrots": "ካሮት",
    "Chickpeas": "ሽንብራ",
    "Coffee": "ቡና",
    "Eggs": "እንቁላል",
    "Groundnuts": "ለውዝ",
    "Guava": "ጓቫ",
    "Kale": "ጎመን",
    "Lentils": "ምስር",
    "Lettuce": "ሰላጣ",
    "Lin seed": "ተልባ",
    "Livestock (Goat)": "ፍየል",
    "Livestock (Sheep)": "በግ",
    "Livestock (bull)": "ኮርማ",
    "Livestock (camel)": "ግመል",
    "Livestock (cattle)": "ከብት",
    "Livestock (ox)": "በሬ",
    "Maize (white)": "ነጭ በቆሎ",
    "Mangoes": "ማንጎ",
    "Milk": "ወተት",
    "Milk (camel)": "የግመል ወተት",
    "Oat": "አጃ",
    "Oil (palm)": "የዘንባባ ዘይት",
    "Oil (vegetable)": "የአትክልት ዘይት",
    "Onions": "ሽንኩርት",
    "Oranges": "ብርቱካን",
    "Papaya": "ፓፓያ",
    "Pasta": "ፓስታ",
    "Pasta (macaroni)": "ማካሮኒ",
    "Pasta (spaghetti)": "ስፓጌቲ",
    "Peas": "አተር",
    "Peas (split, dry)": "ክክ አተር",
    "Peppers (green)": "አረንጓዴ ቃሪያ",
    "Potatoes": "ድንች",
    "Rice": "ሩዝ",
    "Salt": "ጨው",
    "Sesame": "ሰሊጥ",
    "Sorghum (red)": "ቀይ ማሽላ",
    "Sorghum (white)": "ነጭ ማሽላ",
    "Soybeans": "አኩሪ አተር",
    "Sugar": "ስኳር",
    "Sweet potatoes": "ስኳር ድንች",
    "Swiss chard": "ቆስጣ",
    "Teff (mixed)": "ሰርገኛ ጤፍ",
    "Teff (white)": "ነጭ ጤፍ",
    "Tomatoes": "ቲማቲም",
    "Wheat": "ስንዴ",
    "Wheat (food aid)": "ስንዴ (እርዳታ)",
    "Wheat (white)": "ነጭ ስንዴ",
    "Wheat flour": "የስንዴ ዱቄት",
}

MARKET_AM = {
    "Abaala": "አባላ",
    "Abi Adi": "ዓቢይ ዓዲ",
    "Abomsa": "አቦምሳ",
    "Adighageray": "ዓዲ ገረይ",
    "Adigrat": "ዓዲግራት",
    "Adiha (Ayder Sub City)": "ዓዲ ሃ (ዓይደር)",
    "Adihaqui": "ዓዲ ሃቂ",
    "Adwa": "ዓድዋ",
    "Ajeber": "አጀበር",
    "Alaba": "አላባ",
    "Alamata": "አላማጣ",
    "Aleta Wondo": "አሌታ ወንዶ",
    "Amaro": "አማሮ",
    "Amdework": "አምደወርቅ",
    "Arba Minch": "አርባ ምንጭ",
    "Asayta": "አሳይታ",
    "Assosa": "አሶሳ",
    "Awash arba": "አዋሽ አርባ",
    "Axum": "አክሱም",
    "Babile": "ባቢሌ",
    "Bati": "ባቲ",
    "Beddenno": "በደኖ",
    "Bedessa": "በደሳ",
    "Biki": "ቢኪ",
    "Bistima": "ቢስቲማ",
    "Charati": "ጨራቲ",
    "Chifra": "ቺፍራ",
    "Chiro": "ጭሮ",
    "Dalifagi": "ዳሊፋጊ",
    "Dalocha": "ዳሎቻ",
    "Debark": "ደባርቅ",
    "Deder": "ደደር",
    "Dekasuftu": "ደካሱፍቱ",
    "Dila": "ዲላ",
    "Diredawa": "ድሬ ዳዋ",
    "Dolo Ado": "ዶሎ አዶ",
    "Ebinat": "እብናት",
    "Enseno": "እንሰኖ",
    "Erer": "ኤረር",
    "Fedis": "ፈዲስ",
    "Filtu": "ፊልቱ",
    "Flakit": "ፍላኪት",
    "Gambela": "ጋምቤላ",
    "Gilgelbeles": "ግልገል በለስ",
    "Ginnir": "ጊንር",
    "Girawa": "ግራዋ",
    "Gode": "ጎዴ",
    "Gohatsiyon/GebreGuracha": "ጎሐ ጽዮን / ገብረ ጉራቻ",
    "Gubiya/yalo": "ጉቢያ / ያሎ",
    "Harar": "ሐረር",
    "Harbu": "ሐርቡ",
    "Haromaya": "ሐሮማያ",
    "Hawassa": "ሐዋሳ",
    "Hawzien": "ሐውዜን",
    "Hossana": "ሆሳዕና",
    "Jijiga": "ጅጅጋ",
    "Jinka": "ጅንካ",
    "Karati": "ካራቲ",
    "Kebele 17": "ቀበሌ 17",
    "Kebri Dehar": "ቀብሪ ደሃር",
    "Kemashi": "ከማሺ",
    "Key Afer": "ቀይ አፈር",
    "Kobo": "ቆቦ",
    "Korem": "ኮረም",
    "Kowerneng/Korgang": "ኮወርነንግ / ኮርጋንግ",
    "Kurfa Chelle": "ኩርፋ ጨሌ",
    "Maichow": "ማይጨው",
    "Masha": "ማሻ",
    "May Tsemre": "ማይ ጸምሪ",
    "Mechara": "መቻራ",
    "Mehoni": "መሆኒ",
    "Mekele": "መቀሌ",
    "Mersa": "መርሳ",
    "Meti": "ሜቲ",
    "Mota": "ሞጣ",
    "Moyale": "ሞያሌ",
    "Nefas Mewcha": "ነፋስ መውጫ",
    "Negele": "ነገሌ",
    "Punido": "ፑኒዶ",
    "Quiha": "ኩዊሃ",
    "Robe": "ሮቤ",
    "Sawla": "ሳውላ",
    "Sekota": "ሰቆጣ",
    "Shahigubi": "ሻሂጉቢ",
    "Shalla": "ሻላ",
    "Shashemene": "ሻሸመኔ",
    "Sheraro": "ሽራሮ",
    "Sherkole": "ሸርኮሌ",
    "Shewa Robit": "ሸዋ ሮቢት",
    "Shire": "ሽሬ",
    "Sodo": "ሶዶ",
    "Turmi": "ቱርሚ",
    "Wekro": "ውቅሮ",
    "Werer": "ወረር",
    "Wolenchiti": "ወለንጪቲ",
    "Wukro": "ውቅሮ",
    "Yabelo": "ያቤሎ",
}

AM_TO_PRODUCT = {v.strip(): k for k, v in PRODUCT_AM.items()}
AM_TO_MARKET = {v.strip(): k for k, v in MARKET_AM.items()}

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
LEVEL_CUTS = [("ዝቅተኛ (Low)", 0.30), ("መካከለኛ (Medium)", 0.35), ("ከፍተኛ (High)", float("inf"))]

st.session_state.setdefault("owner", False)
st.session_state.setdefault("owner_pwd_nonce", 0)
st.session_state.setdefault("owner_auth_error", "")
st.session_state.setdefault("last_email_sent_notice", None)
st.session_state.setdefault("uploader_nonce", 0)
st.session_state.setdefault("user_upload_data", None)
st.session_state.setdefault("user_upload_name", "")
st.session_state.setdefault("selected_msg_id", None)
st.session_state.setdefault("inbox_expanded", False)
st.session_state.setdefault("scroll_to_msg_id", None)


# ---------- Persistent SQLite Inbox ----------
def _db_conn():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _db_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS email_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT NOT NULL,
                sender TEXT NOT NULL,
                market_am TEXT NOT NULL,
                market_en TEXT NOT NULL,
                product_am TEXT NOT NULL,
                product_en TEXT NOT NULL,
                subject TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                smtp_status TEXT NOT NULL DEFAULT 'pending'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS email_replies (
                msg_id INTEGER PRIMARY KEY,
                time TEXT NOT NULL,
                reply TEXT NOT NULL,
                smtp_status TEXT NOT NULL DEFAULT 'saved'
            )
            """
        )


init_db()


def db_fetch_messages() -> list[dict]:
    with _db_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, time, sender, market_am, market_en, product_am, product_en,
                   subject, message, is_read, smtp_status
            FROM email_messages
            ORDER BY id ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def db_fetch_replies() -> dict[int, dict]:
    with _db_conn() as conn:
        rows = conn.execute("SELECT msg_id, time, reply, smtp_status FROM email_replies").fetchall()
    return {r["msg_id"]: dict(r) for r in rows}


def db_mark_read(msg_id: int):
    with _db_conn() as conn:
        conn.execute("UPDATE email_messages SET is_read = 1 WHERE id = ?", (msg_id,))


def db_mark_all_read():
    with _db_conn() as conn:
        conn.execute("UPDATE email_messages SET is_read = 1")


def db_save_reply(msg_id: int, reply_text: str, smtp_status: str):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with _db_conn() as conn:
        conn.execute(
            """
            INSERT INTO email_replies (msg_id, time, reply, smtp_status)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(msg_id) DO UPDATE SET
                time = excluded.time,
                reply = excluded.reply,
                smtp_status = excluded.smtp_status
            """,
            (msg_id, now_str, reply_text, smtp_status),
        )
        conn.execute("UPDATE email_messages SET is_read = 1 WHERE id = ?", (msg_id,))


def db_clear_all():
    with _db_conn() as conn:
        conn.execute("DELETE FROM email_replies")
        conn.execute("DELETE FROM email_messages")


# ---------- Secrets & Resend Sender ----------
def _secret_or_env(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, None)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def send_resend_email(to_addr: str, subject: str, body: str, reply_to: str = "") -> tuple[bool, str]:
    api_key = _secret_or_env("RESEND_API_KEY")
    from_addr = _secret_or_env("RESEND_FROM", "onboarding@resend.dev")

    if not api_key:
        return False, "RESEND_API_KEY አልተዋቀረም (Saved to DB only; use mailto fallback)."

    payload = {
        "from": from_addr,
        "to": [to_addr],
        "subject": subject,
        "text": body,
    }
    if reply_to:
        payload["reply_to"] = reply_to

    try:
        resend.api_key = api_key
        res = resend.Emails.send(payload)
        msg_id = res.get("id", "") if isinstance(res, dict) else getattr(res, "id", "")
        return True, f"Sent via Resend ({msg_id})" if msg_id else "Sent via Resend"
    except Exception as exc:
        return False, f"Resend error: {exc}"


def focus_inbox_message(msg_id: int):
    st.session_state["selected_msg_id"] = msg_id
    st.session_state["inbox_expanded"] = True
    st.session_state["scroll_to_msg_id"] = msg_id
    db_mark_read(msg_id)


# ---------- Light Theme CSS + Clickable Notification CSS ----------
st.markdown(
    """
    <style>
        :root { color-scheme: light; }
        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main,
        section.main, .block-container {
            background: linear-gradient(180deg, #f4f8f5 0%, #eaf1ec 55%, #f8faf8 100%) !important;
            color: #142219 !important;
        }
        .hero-banner {
            background: linear-gradient(125deg, #14532d 0%, #1b5e3a 52%, #2f855a 100%);
            color: #ffffff !important;
            padding: 1.55rem 1.8rem;
            border-radius: 18px;
            margin-bottom: 1rem;
        }
        .hero-banner h1, .hero-banner p { color: #ffffff !important; margin: 0; }
        .st-key-top_notif_btn {
            position: fixed !important;
            top: 3.4rem !important;
            right: 1.25rem !important;
            z-index: 1000050 !important;
            width: auto !important;
        }
        .st-key-top_notif_btn > button {
            border-radius: 999px !important;
            padding: 0.42rem 0.95rem !important;
            font-weight: 700 !important;
            border: 2px solid #ffffff !important;
            white-space: nowrap !important;
        }
        .st-key-top_notif_btn.notif-alert > button {
            background-color: #dc2626 !important;
            color: #ffffff !important;
        }
        .st-key-top_notif_btn.notif-idle > button {
            background-color: #334155 !important;
            color: #ffffff !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _lookup_en(val, mapping_am_to_en, mapping_en_to_am):
    s = "" if pd.isna(val) else str(val).strip()
    if s in mapping_en_to_am:
        return s
    if s in mapping_am_to_en:
        return mapping_am_to_en[s]
    if "(" in s and ")" in s:
        inside = s.split("(", 1)[1].split(")", 1)[0].strip()
        if inside in mapping_en_to_am:
            return inside
        if inside in mapping_am_to_en:
            return mapping_am_to_en[inside]
    return s


def to_english_market(val):
    return _lookup_en(val, AM_TO_MARKET, MARKET_AM)


def to_english_product(val):
    return _lookup_en(val, AM_TO_PRODUCT, PRODUCT_AM)


def market_label(name):
    en = to_english_market(name)
    am = MARKET_AM.get(en)
    return f"{am} ({en})" if am else en


def product_label(name):
    en = to_english_product(name)
    am = PRODUCT_AM.get(en)
    return f"{am} ({en})" if am else en


def _clean_numeric_series(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.strip().str.lower()
    cleaned = cleaned.replace({tok: np.nan for tok in MISSING_TOKENS})
    return pd.to_numeric(cleaned, errors="coerce")


def fill_missing_features(data: pd.DataFrame, reference_df: pd.DataFrame | None = None) -> pd.DataFrame:
    data = data.copy()
    for col in [*FEATURES, "price_etb"]:
        if col in data.columns:
            data[col] = _clean_numeric_series(data[col])

    if "dist_addis_km" not in data.columns:
        data["dist_addis_km"] = np.nan

    if "market" in data.columns:
        data["dist_addis_km"] = data["dist_addis_km"].fillna(data["market"].map(MARKET_DIST_KM))
        if reference_df is not None and "dist_addis_km" in reference_df.columns:
            ref_dist = reference_df.groupby("market")["dist_addis_km"].median()
            data["dist_addis_km"] = data["dist_addis_km"].fillna(data["market"].map(ref_dist))

    defaults = {
        "price_volatility": 0.15,
        "price_trend_yr": 0.0,
        "rain_anomaly_mean": 0.0,
        "rain_anomaly_sd": 0.10,
        "dist_addis_km": 300.0,
    }
    for col in FEATURES:
        if col not in data.columns:
            data[col] = np.nan
        if reference_df is not None and col in reference_df.columns:
            ref_vals = pd.to_numeric(reference_df[col], errors="coerce")
            if "product" in data.columns and "product" in reference_df.columns:
                prod_med = reference_df.assign(_v=ref_vals).groupby("product")["_v"].median()
                data[col] = data[col].fillna(data["product"].map(prod_med))
            ref_med = ref_vals.median()
            if pd.notna(ref_med):
                data[col] = data[col].fillna(float(ref_med))
        data[col] = data[col].fillna(defaults[col])

    return data


def adapt_and_normalize(data: pd.DataFrame, reference_df: pd.DataFrame | None = None) -> pd.DataFrame:
    data = data.copy()
    rename_map = {
        "market_name": "market",
        "product_name": "product",
        "region_name": "region",
        "product_category": "category",
    }
    data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})

    if "market" in data.columns:
        data["market"] = data["market"].apply(to_english_market)
    if "product" in data.columns:
        data["product"] = data["product"].apply(to_english_product)

    if not all(c in data.columns for c in FEATURES) and {"price_relative_capped", "rain_anomaly"}.issubset(data.columns):
        price_col = "price_relative_capped" if "price_relative_capped" in data.columns else "price_relative"
        group_cols = [c for c in ["market", "product", "region", "category"] if c in data.columns]
        agg = (
            data.groupby(group_cols, dropna=False)
            .agg(
                price_volatility=(price_col, "std"),
                price_trend_yr=(price_col, lambda s: float(np.nanmax(s) - np.nanmin(s)) if len(s) > 1 else 0.0),
                rain_anomaly_mean=("rain_anomaly", "mean"),
                rain_anomaly_sd=("rain_anomaly", "std"),
                dist_addis_km=("dist_addis_km", "mean"),
            )
            .reset_index()
        )
        return fill_missing_features(agg, reference_df=reference_df)

    return fill_missing_features(data, reference_df=reference_df)


def get_template_bytes() -> bytes:
    if os.path.exists(TEMPLATE_FILE):
        with open(TEMPLATE_FILE, "rb") as f:
            return f.read()
    return TEMPLATE_SAMPLE_CSV.encode("utf-8")


def render_template_download():
    st.download_button(
        "📄 ቴምፕሌት አውርድ (XX/ባዶ የሚቀበል)",
        get_template_bytes(),
        file_name="template.csv",
        mime="text/csv",
        width="stretch",
        key="main_template_download",
    )


def get_owner_password():
    return _secret_or_env("OWNER_PASSWORD")


def render_owner_auth():
    if st.session_state.get("owner"):
        st.sidebar.success("የባለቤት ሁነታ (Owner mode)")
        if st.sidebar.button("ውጣ (Logout)", key="logout_owner_btn"):
            st.session_state["owner"] = False
            st.rerun()
        return True

    pwd_key = f"owner_pwd_input_{st.session_state['owner_pwd_nonce']}"
    with st.sidebar.form("owner_login_form", clear_on_submit=False):
        pwd = st.text_input("Owner password", type="password", key=pwd_key)
        login_clicked = st.form_submit_button("ግባ (Login)", width="stretch")

    if login_clicked:
        expected = get_owner_password()
        if expected and pwd == expected:
            st.session_state["owner"] = True
            st.session_state["owner_auth_error"] = ""
            st.session_state["owner_pwd_nonce"] += 1
            st.rerun()
        else:
            st.session_state["owner_auth_error"] = "የተሳሳተ የይለፍ ቃል ወይም OWNER_PASSWORD አልተዋቀረም።"

    if st.session_state.get("owner_auth_error"):
        st.sidebar.error(st.session_state["owner_auth_error"])
    return False


@st.cache_data(show_spinner=False)
def load_default(path):
    return adapt_and_normalize(pd.read_csv(path))


@st.cache_data(show_spinner=False)
def add_clusters(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    valid = data[FEATURES].dropna()
    cluster = pd.Series(-1, index=data.index, dtype=int)
    n = min(5, len(valid))
    if n >= 2:
        scaled = StandardScaler().fit_transform(valid)
        labels = AgglomerativeClustering(n_clusters=n, linkage="ward").fit_predict(scaled)
        cluster.loc[valid.index] = labels
    elif len(valid) == 1:
        cluster.loc[valid.index] = 0
    data["cluster"] = cluster
    return data


# ---------- Sidebar ----------
st.sidebar.header("ፋይል (File)")
owner_active = render_owner_auth()

df, source_label, is_uploaded_source = None, None, False
if PUBLIC_UPLOAD and st.session_state.get("user_upload_data") is not None:
    df = st.session_state["user_upload_data"].copy()
    source_label = st.session_state.get("user_upload_name") or "uploaded.csv"
    is_uploaded_source = True
else:
    for name in DEFAULT_FILES:
        if os.path.exists(name):
            df = load_default(name)
            source_label = name
            break

if df is None:
    st.info("ፋይል ይጫኑ (upload file).")
    st.stop()

missing_cols = [c for c in REQUIRED_BASE if c not in df.columns]
if missing_cols:
    st.error(f"የጎደሉ አምዶች (Missing columns): {missing_cols}")
    st.stop()

df = add_clusters(df)
df["group_label"] = df["cluster"].map(lambda c: GROUP_LABEL.get(c, f"ቡድን {c} (Group {c})"))
st.sidebar.success(f"ተጭኗል: {source_label}")

products_en = sorted(df["product"].dropna().unique())
sel_product_en = st.sidebar.selectbox("ምርት (Product)", products_en, format_func=product_label)
markets_en = sorted(df.loc[df["product"] == sel_product_en, "market"].dropna().unique())
sel_market_en = st.sidebar.selectbox("ገበያ (Market)", markets_en, format_func=market_label)
sel_regions = st.sidebar.multiselect("ክልል (Region, optional)", sorted(df["region"].dropna().unique()))
view_df = df[df["region"].isin(sel_regions)] if sel_regions else df

# ---------- Inbox State & Top-Right Notification ----------
msg_list = db_fetch_messages()
replies_map = db_fetch_replies()
msg_count = len(msg_list)
unread_count = sum(1 for m in msg_list if not m.get("is_read"))

if owner_active:
    if unread_count > 0:
        latest = msg_list[-1]
        preview = (latest.get("message", ""))[:34] + ("..." if len(latest.get("message", "")) > 34 else "")
        btn_label = f"✉️ ማሳወቂያ: {preview}  ({unread_count})"
        state_cls = "notif-alert"
    else:
        latest = msg_list[-1] if msg_list else None
        btn_label = f"✉️ ሁሉም ተነብበዋል ({msg_count})"
        state_cls = "notif-idle"

    clicked_notif = st.button(btn_label, key="top_notif_btn")
    components.html(
        f"""
        <script>
          (function() {{
            const doc = window.parent.document;
            const wrap = doc.querySelector('.st-key-top_notif_btn');
            if (wrap) {{
              wrap.classList.remove('notif-alert', 'notif-idle');
              wrap.classList.add('{state_cls}');
            }}
          }})();
        </script>
        """,
        height=0,
    )
    if clicked_notif and latest is not None:
        focus_inbox_message(latest["id"])
        st.rerun()

# ---------- Header & Template Download ----------
st.markdown(
    """
    <div class="hero-banner">
        <h1>የኢትዮጵያ የግብርና ምርት ገበያ ምድብ | Ethiopian Agri-Product Market Groups</h1>
        <p>የዋጋ ለውጥን፣ የዝናብ መዛባትን እና ከአዲስ አበባ ያለውን ርቀት በመተንተን የገበያ ቡድኖችን ያወዳድሩ።</p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_template_download()

# ---------- User-Only CSV Upload ----------
if PUBLIC_UPLOAD and not owner_active:
    with st.expander("📤 CSV ፋይል ይጫኑ (XX ወይም ባዶ ቢሆን ሲስተሙ ይሞላል)", expanded=False):
        user_csv = st.file_uploader(
            "የገበያ CSV ፋይል ይምረጡ",
            type="csv",
            key=f"users_csv_uploader_{st.session_state['uploader_nonce']}",
        )
        if st.button("⬆️ ፋይሉን አስገባ (Upload CSV)", key="users_upload_btn", width="stretch"):
            if user_csv is None:
                st.error("እባክዎ መጀመሪያ CSV ፋይል ይምረጡ።")
            else:
                try:
                    raw_df = pd.read_csv(user_csv, dtype=str)
                    parsed_user_df = adapt_and_normalize(raw_df, reference_df=df)
                    st.session_state["user_upload_data"] = parsed_user_df
                    st.session_state["user_upload_name"] = user_csv.name
                    st.success(f"ተጭኗልና የጎደሉት ካልኩሌሽኖች ተሞልተዋል: {user_csv.name}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"ፋይሉን ማንበብ አልተቻለም: {exc}")

# ---------- Owner Inbox & Resend Reply ----------
if owner_active:
    resend_ready = bool(_secret_or_env("RESEND_API_KEY"))
    with st.expander(
        f"📥 የገቡ የኢሜይል መልዕክቶችና መልስ መስጫ ({msg_count} | {unread_count} unread)",
        expanded=st.session_state["inbox_expanded"],
    ):
        c1, c2 = st.columns(2)
        if c1.button("ሁሉንም እንደተነበበ ምልክት አድርግ", key="mark_all_read_btn", width="stretch"):
            db_mark_all_read()
            st.rerun()
        if c2.button("ሁሉንም መልዕክቶች አጽዳ", key="clear_all_msgs_btn", width="stretch"):
            db_clear_all()
            st.session_state["selected_msg_id"] = None
            st.rerun()

        for m in reversed(msg_list):
            mid = m["id"]
            badge = "🔴 NEW" if not m.get("is_read") else "✅ Read"
            st.markdown(f'<div id="msg-{mid}"></div>', unsafe_allow_html=True)
            st.markdown(
                f"**#{mid} [ {badge} ] | ከ:** `{html.escape(m['from'])}` — {html.escape(m['time'])}  \n"
                f"**ገበያ/ምርት:** {html.escape(m['market_am'])} / {html.escape(m['product_am'])}  \n"
                f"**ርዕስ:** {html.escape(m['subject'])}  \n"
                f"**መልዕክት:** {html.escape(m['message'])}"
            )
            existing_reply = replies_map.get(mid)
            reply_text = st.text_area(
                "መልስ ይጻፉ (Reply)",
                value=existing_reply["reply"] if existing_reply else "",
                key=f"reply_box_{mid}",
                height=90,
            )
            mailto_href = (
                f"mailto:{urllib.parse.quote(m['from'])}"
                f"?subject={urllib.parse.quote(f'Re: {m[\"subject\"]}')}"
                f"&body={urllib.parse.quote(reply_text or '')}"
            )
            b1, b2, b3 = st.columns([1.5, 1.1, 0.8])
            send_label = "መልስ አስቀምጥና ላክ (Resend)" if resend_ready else "መልስ አስቀምጥ (Resend key missing)"
            if b1.button(send_label, key=f"send_reply_{mid}", width="stretch"):
                ok, status_msg = send_resend_email(
                    to_addr=m["from"],
                    subject=f"Re: {m['subject']}",
                    body=reply_text,
                    reply_to=_secret_or_env("RESEND_FROM", "onboarding@resend.dev"),
                )
                db_save_reply(mid, reply_text, status_msg)
                st.rerun()
            b2.link_button("በኢሜይል መልስ ላክ (mailto)", mailto_href, width="stretch")
            if b3.button("ተነቧል", key=f"mark_read_{mid}", width="stretch"):
                db_mark_read(mid)
                st.rerun()

        target_id = st.session_state.get("scroll_to_msg_id")
        if target_id is not None:
            components.html(
                f"""
                <script>
                  (function() {{
                    const doc = window.parent.document;
                    const el = doc.getElementById("msg-{target_id}");
                    if (el) el.scrollIntoView({{ behavior: "smooth", block: "center" }});
                  }})();
                </script>
                """,
                height=0,
            )
            st.session_state["scroll_to_msg_id"] = None

