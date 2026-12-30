import html
import os
import smtplib
import sqlite3
import urllib.parse
from datetime import datetime
from email.message import EmailMessage

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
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
REQUIRED_BASE = ["market", "product", "region", *FEATURES]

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
GROUP_ADVICE = {
    0: "ዋጋው ብዙም አይቀየርም። የትራንስፖርት ወጪ ከፍተኛ ነው።",
    1: "ዋጋው የተረጋጋ ነው። ለመሸጥ ምቹ ነው።",
    2: "ዝናቡ ያልተረጋጋ ነው። ብዙ አክሲዮን አትያዙ፤ ቀድመው ይሽጡ።",
    3: "ዋጋው በፍጥነት ይቀያየራል። በትንሽ መጠን ይሽጡና በየሳምንቱ ይከታተሉ።",
    4: "ዝናቡ ከተለመደው ያነሰ ነው። በድርቅ ወቅት አቅርቦቱን ይከታተሉ።",
}
LEVEL_CUTS = [("ዝቅተኛ (Low)", 0.30), ("መካከለኛ (Medium)", 0.35), ("ከፍተኛ (High)", float("inf"))]
FEATURE_AM = {
    "price_volatility": "የዋጋ ለውጥ (Volatility)",
    "price_trend_yr": "የዋጋ አቅጣጫ (Trend)",
    "rain_anomaly_mean": "ዝናብ ከተለመደው (Rain anomaly)",
    "rain_anomaly_sd": "የዝናብ አለመረጋጋት (Rain SD)",
    "dist_addis_km": "ከአዲስ አበባ ርቀት (km)",
}
PALETTE = ["#1b5e3a", "#d97706", "#2563eb", "#b91c1c", "#0f766e"]
VIEWS = [
    "የገበያ ሁኔታ ለማወቅ (market condition)",
    "ለተንታኞች (For analysts)",
    "ሙሉ መረጃ በሰንጠረዥ (All table data)",
]

st.session_state.setdefault("owner", False)
st.session_state.setdefault("owner_pwd_nonce", 0)
st.session_state.setdefault("owner_auth_error", "")
st.session_state.setdefault("last_email_sent_notice", None)
st.session_state.setdefault("uploader_nonce", 0)
st.session_state.setdefault("user_upload_data", None)
st.session_state.setdefault("user_upload_name", "")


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


def db_insert_message(payload: dict) -> int:
    with _db_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO email_messages (
                time, sender, market_am, market_en, product_am, product_en,
                subject, message, is_read, smtp_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                payload["time"],
                payload["from"],
                payload["market_am"],
                payload["market_en"],
                payload["product_am"],
                payload["product_en"],
                payload["subject"],
                payload["message"],
                payload.get("smtp_status", "saved"),
            ),
        )
        return int(cur.lastrowid)


def db_update_smtp_status(msg_id: int, status: str):
    with _db_conn() as conn:
        conn.execute("UPDATE email_messages SET smtp_status = ? WHERE id = ?", (status, msg_id))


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
    return [
        {
            "id": r["id"],
            "time": r["time"],
            "from": r["sender"],
            "market_am": r["market_am"],
            "market_en": r["market_en"],
            "product_am": r["product_am"],
            "product_en": r["product_en"],
            "subject": r["subject"],
            "message": r["message"],
            "is_read": bool(r["is_read"]),
            "smtp_status": r["smtp_status"],
        }
        for r in rows
    ]


def db_fetch_replies() -> dict[int, dict]:
    with _db_conn() as conn:
        rows = conn.execute("SELECT msg_id, time, reply, smtp_status FROM email_replies").fetchall()
    return {
        r["msg_id"]: {"time": r["time"], "reply": r["reply"], "smtp_status": r["smtp_status"]}
        for r in rows
    }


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


# ---------- Real SMTP Sender ----------
def _secret_or_env(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, None)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def send_smtp_email(to_addr: str, subject: str, body: str, reply_to: str = "") -> tuple[bool, str]:
    host = _secret_or_env("SMTP_HOST")
    user = _secret_or_env("SMTP_USER")
    password = _secret_or_env("SMTP_PASS")
    from_addr = _secret_or_env("SMTP_FROM", user)
    port_raw = _secret_or_env("SMTP_PORT", "587")
    use_tls_raw = _secret_or_env("SMTP_USE_TLS", "true").lower()

    if not host or not user or not password or not from_addr:
        return False, "SMTP አልተዋቀረም (Saved to DB only; configure SMTP_* in secrets.toml)."

    try:
        port = int(port_raw)
    except ValueError:
        port = 587

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    if reply_to:
        msg["Reply-To"] = reply_to
    msg.set_content(body)

    try:
        if port == 465 and use_tls_raw == "false":
            with smtplib.SMTP_SSL(host, port, timeout=15) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as server:
                if use_tls_raw in ("true", "1", "yes"):
                    server.starttls()
                server.login(user, password)
                server.send_message(msg)
        return True, "Sent via SMTP"
    except Exception as exc:
        return False, f"SMTP error: {exc}"


# ---------- Light Theme CSS + Notification CSS ----------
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
        [data-testid="stHeader"] {
            background: rgba(244, 248, 245, 0.92) !important;
            backdrop-filter: blur(8px);
            border-bottom: 1px solid #d5e2d8;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
            background: linear-gradient(180deg, #ffffff 0%, #f1f6f2 100%) !important;
            color: #142219 !important;
            border-right: 1px solid #d3e0d6;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        .stMarkdown, .stMarkdown p, .stMarkdown li, label {
            color: #142219 !important;
        }
        .hero-banner {
            background: linear-gradient(125deg, #14532d 0%, #1b5e3a 52%, #2f855a 100%);
            color: #ffffff !important;
            padding: 1.55rem 1.8rem;
            border-radius: 18px;
            margin-bottom: 1rem;
            box-shadow: 0 12px 28px rgba(20, 83, 45, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #ffffff !important;
        }
        .hero-banner p {
            margin: 0;
            color: #e6f6ec !important;
            font-size: 1.02rem;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.16);
            color: #ffffff !important;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 600;
        }
        .surface-card {
            background: #ffffff !important;
            border: 1px solid #d4e1d7;
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin: 0.65rem 0 1rem 0;
            box-shadow: 0 4px 14px rgba(20, 34, 25, 0.05);
            color: #142219 !important;
        }
        .advice-card {
            background: #edf8f1 !important;
            border: 1px solid #b7dfc6;
            border-left: 5px solid #1b5e3a;
            border-radius: 12px;
            padding: 0.95rem 1.2rem;
            margin: 0.65rem 0 1rem 0;
            color: #13311f !important;
        }
        .owner-alert-card {
            background: #fff7ed !important;
            border: 1px solid #fdba74;
            border-left: 5px solid #dc2626;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin: 0.65rem 0 1rem 0;
            color: #7c2d12 !important;
        }
        div[data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid #cfe0d4;
            padding: 0.9rem 1.05rem;
            border-radius: 14px;
            box-shadow: 0 3px 10px rgba(20, 34, 25, 0.04);
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div {
            color: #142219 !important;
        }
        div[data-testid="stExpander"],
        div[data-testid="stPopoverBody"] {
            background: #ffffff !important;
            color: #142219 !important;
            border-radius: 12px;
        }
        .stButton > button, .stDownloadButton > button, .stLinkButton > a {
            background: #ffffff !important;
            color: #14532d !important;
            border: 1px solid #86b89a !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
            background: #1b5e3a !important;
            color: #ffffff !important;
            border-color: #1b5e3a !important;
        }

        [data-testid="stTextInput"] div[data-baseweb="input"],
        [data-testid="stTextInput"] div[data-baseweb="base-input"],
        [data-testid="stTextInput"] input {
            background-color: #ffffff !important;
            color: #142219 !important;
            -webkit-text-fill-color: #142219 !important;
        }
        [data-testid="stTextInput"] div[data-baseweb="input"] {
            border: 1px solid #86b89a !important;
            border-radius: 10px !important;
        }
        [data-testid="stTextInput"] button {
            color: #14532d !important;
        }

        [data-testid="stSidebar"] [data-testid="stAlert"],
        [data-testid="stSidebar"] [data-testid="stAlert"] > div {
            background-color: #e6f4ea !important;
            color: #14532d !important;
            border: 1px solid #86b89a !important;
            border-radius: 10px !important;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] p,
        [data-testid="stSidebar"] [data-testid="stAlert"] span {
            color: #14532d !important;
        }

        [data-testid="stPopover"] > button,
        [data-testid="stPopover"] button {
            background-color: #ffffff !important;
            color: #14532d !important;
            border: 1px solid #86b89a !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }
        [data-testid="stPopover"] > button p,
        [data-testid="stPopover"] > button span,
        [data-testid="stPopover"] > button svg {
            color: #14532d !important;
            fill: #14532d !important;
        }
        [data-testid="stPopover"] > button:hover {
            background-color: #1b5e3a !important;
            color: #ffffff !important;
            border-color: #1b5e3a !important;
        }
        [data-testid="stPopover"] > button:hover p,
        [data-testid="stPopover"] > button:hover span,
        [data-testid="stPopover"] > button:hover svg {
            color: #ffffff !important;
            fill: #ffffff !important;
        }

        .notif-bar-fixed {
            position: fixed;
            top: 3.4rem;
            right: 1.25rem;
            z-index: 1000050;
        }
        .notif-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 0.9rem;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 700;
            border: 2px solid #ffffff;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.14);
        }
        .notif-pill.idle {
            background-color: #334155 !important;
            color: #ffffff !important;
        }
        .notif-pill.alert {
            background-color: #dc2626 !important;
            color: #ffffff !important;
            animation: pulseRed 1.8s infinite;
        }
        .notif-count {
            background-color: #ffffff;
            color: #111827;
            border-radius: 999px;
            padding: 0.05rem 0.48rem;
            font-size: 0.8rem;
            font-weight: 800;
        }
        .notif-pill.alert .notif-count {
            color: #dc2626;
        }
        @keyframes pulseRed {
            0% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.55); }
            70% { box-shadow: 0 0 0 9px rgba(220, 38, 38, 0); }
            100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0); }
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


def adapt_and_normalize(data: pd.DataFrame) -> pd.DataFrame:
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
                price_etb_mean=("price_etb", "mean") if "price_etb" in data.columns else (price_col, "mean"),
            )
            .reset_index()
        )
        for col in ["price_volatility", "rain_anomaly_sd"]:
            agg[col] = agg[col].fillna(0.0)
        return agg

    return data


def level_label(v):
    if pd.isna(v):
        return "ያልታወቀ (Unknown)"
    for label, cut in LEVEL_CUTS:
        if v <= cut:
            return label
    return "ከፍተኛ (High)"


def get_owner_password():
    try:
        return str(st.secrets["OWNER_PASSWORD"])
    except Exception:
        return os.environ.get("OWNER_PASSWORD", "")


def logout_owner():
    st.session_state["owner"] = False
    st.session_state["owner_pwd_nonce"] += 1
    st.session_state["owner_auth_error"] = ""
    st.session_state["uploader_nonce"] += 1
    st.rerun()


def render_owner_auth():
    if st.session_state.get("owner"):
        st.sidebar.success("የባለቤት ሁነታ (Owner mode)")
        if st.sidebar.button("ውጣ (Logout)", key="logout_owner_btn"):
            logout_owner()
        return True

    pwd_key = f"owner_pwd_input_{st.session_state['owner_pwd_nonce']}"
    with st.sidebar.form("owner_login_form", clear_on_submit=False):
        pwd = st.text_input("Owner password", type="password", key=pwd_key)
        login_clicked = st.form_submit_button("ግባ (Login)", width="stretch")

    if login_clicked:
        expected = get_owner_password()
        if not expected:
            st.session_state["owner_auth_error"] = "OWNER_PASSWORD በ st.secrets ላይ አልተዋቀረም።"
        elif pwd == expected:
            st.session_state["owner"] = True
            st.session_state["owner_auth_error"] = ""
            st.session_state["owner_pwd_nonce"] += 1
            st.rerun()
        else:
            st.session_state["owner_auth_error"] = "የተሳሳተ የይለፍ ቃል (Invalid password)."

    if st.session_state.get("owner_auth_error"):
        st.sidebar.error(st.session_state["owner_auth_error"])
    return False


@st.cache_data(show_spinner=False)
def load_default(path):
    return adapt_and_normalize(pd.read_csv(path))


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
    elif len(valid) == 1:
        cluster.loc[valid.index] = 0
    data["cluster"] = cluster
    return data


def render_template_download():
    if os.path.exists(TEMPLATE_FILE):
        with open(TEMPLATE_FILE, "rb") as f:
            st.download_button(
                "📄 ቴምፕሌት አውርድ (Download template)",
                f.read(),
                file_name="template.csv",
                mime="text/csv",
                width="stretch",
                key="main_template_download",
            )
    else:
        st.button("📄 ቴምፕሌት የለም", disabled=True, width="stretch", key="main_template_missing")


# ---------- Sidebar ----------
st.sidebar.header("ፋይል (File)")
st.sidebar.caption("ቴምፕሌት ለማውረድ በዋናው ገጽ ላይ ያለውን «ቴምፕሌት አውርድ» በተን ይጠቀሙ።")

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

for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = add_clusters(df)
df["group_label"] = df["cluster"].map(lambda c: GROUP_LABEL.get(c, f"ቡድን {c} (Group {c})"))
df["group_en"] = df["cluster"].map(lambda c: GROUP_EN.get(c, f"Group {c}"))
st.sidebar.success(f"ተጭኗል: {source_label}")

products_en = sorted(df["product"].dropna().unique())
sel_product_en = st.sidebar.selectbox("ምርት (Product)", products_en, format_func=product_label)
markets_en = sorted(df.loc[df["product"] == sel_product_en, "market"].dropna().unique())
sel_market_en = st.sidebar.selectbox("ገበያ (Market)", markets_en, format_func=market_label)
sel_regions = st.sidebar.multiselect("ክልል (Region, optional)", sorted(df["region"].dropna().unique()))
view_df = df[df["region"].isin(sel_regions)] if sel_regions else df

# ---------- Load Persistent Inbox State ----------
msg_list = db_fetch_messages()
replies_map = db_fetch_replies()
msg_count = len(msg_list)
unread_count = sum(1 for m in msg_list if not m.get("is_read"))

# ---------- Owner-Only Fixed Top-Right Email Notification ----------
if owner_active:
    if unread_count > 0:
        latest = msg_list[-1]
        raw_msg = latest.get("message", "")
        preview = html.escape(raw_msg[:38] + ("..." if len(raw_msg) > 38 else ""))
        sender = html.escape(latest.get("from", ""))
        pill_class = "notif-pill alert"
        pill_text = f"የባለቤት ኖቲፊኬሽን: {preview}"
        title_txt = f"Unread ({unread_count}) — From: {sender}: {html.escape(raw_msg)}"
    else:
        pill_class = "notif-pill idle"
        pill_text = "ኢሜል ኖቲፊኬሽን (All read)"
        title_txt = f"Total messages: {msg_count}, Unread: 0"

    st.markdown(
        f"""
        <div class="notif-bar-fixed" title="{title_txt}">
            <div class="{pill_class}">
                <span>✉️ {pill_text}</span>
                <span class="notif-count">{unread_count}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- Header & Upload Alert ----------
st.markdown(
    """
    <div class="hero-banner">
        <h1>የኢትዮጵያ የግብርና ምርት ገበያ ምድብ | Ethiopian Agri-Product Market Groups</h1>
        <p>የዋጋ ለውጥን፣ የዝናብ መዛባትን እና ከአዲስ አበባ ያለውን ርቀት በመተንተን የገበያ ቡድኖችን ያወዳድሩ።</p>
        <div class="hero-badges">
            <span class="hero-badge">97 Markets</span>
            <span class="hero-badge">58 Products</span>
            <span class="hero-badge">10 Regions</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Persistent "Email sent" confirmation for the user/sender page
sent_notice = st.session_state.get("last_email_sent_notice")
if not owner_active and sent_notice:
    n_col1, n_col2 = st.columns([5, 1])
    n_col1.success(
        f"✅ Email sent! መልዕክትዎ ለባለቤቱ ተልኳል ({sent_notice['time']}) — "
        f"ርዕስ: {sent_notice['subject']} | ሁኔታ: {sent_notice.get('smtp_status', 'saved')}"
    )
    if sent_notice.get("mailto_url"):
        st.link_button("በኢሜይል መተግበሪያ ክፈት (Open Mail App)", sent_notice["mailto_url"])
    if n_col2.button("ዝጋ", key="dismiss_sent_notice_btn", width="stretch"):
        st.session_state["last_email_sent_notice"] = None
        st.rerun()

if is_uploaded_source and not owner_active:
    st.warning(f"⚠️ ፋይል ተሰቅሏል: {source_label} ({len(view_df):,} ረድፎች — በዚህ session ብቻ)")

# ---------- User-Only CSV Upload Section (hidden in Owner mode) ----------
if PUBLIC_UPLOAD and not owner_active:
    with st.expander("📤 CSV ፋይል ይጫኑ (Upload CSV - Users)", expanded=False):
        user_csv = st.file_uploader(
            "የገበያ CSV ፋይል ይምረጡ",
            type="csv",
            key=f"users_csv_uploader_{st.session_state['uploader_nonce']}",
        )
        u_col1, u_col2 = st.columns([1.4, 1])
        if u_col1.button("⬆️ ፋይሉን አስገባ (Upload CSV)", key="users_upload_btn", width="stretch"):
            if user_csv is None:
                st.error("እባክዎ መጀመሪያ CSV ፋይል ይምረጡ።")
            else:
                try:
                    parsed_user_df = adapt_and_normalize(pd.read_csv(user_csv))
                    st.session_state["user_upload_data"] = parsed_user_df
                    st.session_state["user_upload_name"] = user_csv.name
                    st.success(f"ተጭኗል: {user_csv.name}")
                    st.rerun()
                except Exception:
                    st.error("ፋይሉን ማንበብ አልተቻለም (Could not parse CSV).")
        if st.session_state.get("user_upload_data") is not None:
            if u_col2.button("🗑️ አጽዳ (Clear)", key="users_clear_btn", width="stretch"):
                st.session_state["user_upload_data"] = None
                st.session_state["user_upload_name"] = ""
                st.session_state["uploader_nonce"] += 1
                st.rerun()

with st.expander("የመገናኛ መረጃ (Contact details)", expanded=False):
    cc1, cc2, cc3 = st.columns(3)
    contact_email = cc1.text_input("ኢሜይል", value="prome68wube@gmail.com")
    contact_phone = cc2.text_input("ስልክ", value="+251926203758")
    contact_org = cc3.text_input("ድርጅት", value="Ethiopian Agri Market Analytics")

act1, act2, act3 = st.columns([1.2, 1.2, 1.6])
sel_market_am = MARKET_AM.get(sel_market_en, sel_market_en)
sel_product_am = PRODUCT_AM.get(sel_product_en, sel_product_en)

with act1:
    with st.popover("✉️ ኢሜይል ይላኩ (Email)", width="stretch"):
        market_options = ["__custom__"] + sorted(MARKET_AM.keys())
        product_options = ["__custom__"] + sorted(PRODUCT_AM.keys())

        default_mkt_idx = market_options.index(sel_market_en) if sel_market_en in market_options else 0
        default_prod_idx = product_options.index(sel_product_en) if sel_product_en in product_options else 0

        with st.form("email_form", clear_on_submit=True):
            sender_email = st.text_input("የእርስዎ ኢሜይል", placeholder="name@example.com")

            m_col1, m_col2 = st.columns(2)
            market_choice = m_col1.selectbox(
                "ገበያ ይምረጡ (Dropdown)",
                market_options,
                index=default_mkt_idx,
                format_func=lambda x: "ሌላ / በነጻ ጻፍ (Custom)" if x == "__custom__" else market_label(x),
            )
            market_custom = m_col2.text_input("ወይም ገበያ ይጻፉ (AM/EN)", value=sel_market_am)

            p_col1, p_col2 = st.columns(2)
            product_choice = p_col1.selectbox(
                "ምርት ይምረጡ (Dropdown)",
                product_options,
                index=default_prod_idx,
                format_func=lambda x: "ሌላ / በነጻ ጻፍ (Custom)" if x == "__custom__" else product_label(x),
            )
            product_custom = p_col2.text_input("ወይም ምርት ይጻፉ (AM/EN)", value=sel_product_am)

            subject = st.text_input("ርዕስ", value=f"የገበያ ጥያቄ፦ {market_custom} - {product_custom}")
            message = st.text_area("መልዕክት", height=90, placeholder="ጥያቄዎን እዚህ ይጻፉ...")
            submitted = st.form_submit_button("አስቀምጥና ላክ")

        if submitted:
            chosen_market = (
                market_custom.strip()
                if (market_choice == "__custom__" or market_custom.strip())
                else market_choice
            )
            chosen_product = (
                product_custom.strip()
                if (product_choice == "__custom__" or product_custom.strip())
                else product_choice
            )
            mkt_en_out = to_english_market(chosen_market)
            prod_en_out = to_english_product(chosen_product)

            if not sender_email.strip() or "@" not in sender_email:
                st.error("ትክክለኛ ኢሜይል ያስገቡ።")
            elif not message.strip():
                st.error("መልዕክት ያስገቡ።")
            else:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                payload = {
                    "time": now_str,
                    "from": sender_email.strip(),
                    "market_am": chosen_market,
                    "market_en": mkt_en_out,
                    "product_am": chosen_product,
                    "product_en": prod_en_out,
                    "subject": subject.strip(),
                    "message": message.strip(),
                    "smtp_status": "saved",
                }
                msg_id = db_insert_message(payload)
                body_text = (
                    f"From: {sender_email.strip()}\nMarket (EN): {mkt_en_out}\n"
                    f"Product (EN): {prod_en_out}\n\n{message.strip()}"
                )
                sent_ok, smtp_msg = send_smtp_email(
                    to_addr=contact_email.strip(),
                    subject=subject.strip(),
                    body=body_text,
                    reply_to=sender_email.strip(),
                )
                db_update_smtp_status(msg_id, smtp_msg)
                mailto_url = (
                    f"mailto:{urllib.parse.quote(contact_email)}"
                    f"?subject={urllib.parse.quote(subject.strip())}"
                    f"&body={urllib.parse.quote(body_text)}"
                )
                st.session_state["last_email_sent_notice"] = {
                    "time": now_str,
                    "subject": subject.strip(),
                    "smtp_status": smtp_msg if sent_ok else f"Saved in DB ({smtp_msg})",
                    "mailto_url": mailto_url,
                }
                st.rerun()

with act2:
    render_template_download()

with act3:
    if is_uploaded_source and not owner_active and st.button("🔄 ወደ ነባሪ ዳታ ተመለስ", width="stretch"):
        st.session_state["uploader_nonce"] += 1
        st.session_state["user_upload_data"] = None
        st.session_state["user_upload_name"] = ""
        st.rerun()

# Owner-only notification banner, inbox, and reply box
if owner_active:
    if msg_count > 0:
        latest_owner = msg_list[-1]
        if unread_count > 0:
            st.markdown(
                f'<div class="owner-alert-card">'
                f'<strong>🔴 የባለቤት የኢሜይል ማሳወቂያ (Email sent alert):</strong> '
                f'{unread_count} ያልታየ መልዕክት (ጠቅላላ {msg_count}) — የመጨረሻው ከ '
                f'<code>{html.escape(latest_owner["from"])}</code>: '
                f'{html.escape(latest_owner["subject"])}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with st.expander(
            f"📥 የገቡ የኢሜይል መልዕክቶችና መልስ መስጫ ({msg_count} | {unread_count} unread)",
            expanded=unread_count > 0,
        ):
            ctrl1, ctrl2 = st.columns([1, 1])
            if ctrl1.button("ሁሉንም እንደተነበበ ምልክት አድርግ", key="mark_all_read_btn", width="stretch"):
                db_mark_all_read()
                st.rerun()
            if ctrl2.button("ሁሉንም መልዕክቶች አጽዳ", key="clear_all_emails_btn", width="stretch"):
                db_clear_all()
                st.rerun()

            for item in reversed(msg_list):
                mid = item["id"]
                is_unread = not item.get("is_read")
                status_badge = "🔴 NEW" if is_unread else "✅ Read"
                st.markdown(
                    f"**#{mid} [{status_badge}] | ከ:** `{html.escape(item['from'])}` — *{html.escape(item['time'])}*  \n"
                    f"**ገበያ/ምርት:** {html.escape(item['market_am'])} ({html.escape(item['market_en'])}) / "
                    f"{html.escape(item['product_am'])} ({html.escape(item['product_en'])})  \n"
                    f"**ርዕስ:** {html.escape(item['subject'])}  \n"
                    f"**ሁኔታ:** `{html.escape(item.get('smtp_status', 'saved'))}`  \n"
                    f"**መልዕክት:** {html.escape(item['message'])}"
                )
                reply_key = f"reply_text_{mid}"
                default_reply = replies_map.get(mid, {}).get("reply", "")
                reply_text = st.text_area("መልስ ይጻፉ (Reply)", value=default_reply, key=reply_key, height=70)
                r_col1, r_col2, r_col3 = st.columns([1.2, 1.4, 1])
                if r_col1.button("መልስ አስቀምጥና ላክ (SMTP)", key=f"save_reply_{mid}"):
                    clean_reply = reply_text.strip()
                    if not clean_reply:
                        st.error("መልስ ይጻፉ።")
                    else:
                        ok_r, status_r = send_smtp_email(
                            to_addr=item["from"],
                            subject=f"Re: {item['subject']}",
                            body=clean_reply,
                            reply_to=contact_email.strip(),
                        )
                        db_save_reply(mid, clean_reply, status_r)
                        st.success(f"መልስ ተቀምጧል ({status_r})." if ok_r else f"መልስ በDB ተቀምጧል ({status_r}).")
                        st.rerun()
                reply_mailto = (
                    f"mailto:{urllib.parse.quote(item['from'])}"
                    f"?subject={urllib.parse.quote('Re: ' + item['subject'])}"
                    f"&body={urllib.parse.quote(reply_text.strip())}"
                )
                r_col2.link_button("በኢሜይል መልስ ላክ", reply_mailto)
                if r_col3.button("ተነቧል", key=f"mark_read_{mid}"):
                    db_mark_read(mid)
                    st.rerun()
                if mid in replies_map:
                    rep = replies_map[mid]
                    st.caption(
                        f"የተቀመጠ መልስ ({rep['time']} | {rep['smtp_status']}): {rep['reply']}"
                    )
                st.divider()
    else:
        st.info("📭 አዲስ የኢሜይል መልዕክት የለም (Owner inbox is empty).")

k1, k2, k3, k4 = st.columns(4)
k1.metric("ጥምረቶች", f"{len(view_df):,}")
k2.metric("ገበያዎች", f"{view_df['market'].nunique()}")
k3.metric("ምርቶች", f"{view_df['product'].nunique()}")
k4.metric("አማካይ የዋጋ ለውጥ", level_label(view_df["price_volatility"].mean()))

choice = st.radio("ክፍል ይምረጡ", VIEWS, horizontal=True, label_visibility="collapsed")

if choice == VIEWS[0]:
    pair_rows = df[(df["product"] == sel_product_en) & (df["market"] == sel_market_en)]
    if pair_rows.empty:
        st.info("ለዚህ ምርትና ገበያ መረጃ የለም።")
    else:
        row = pair_rows.iloc[0]
        cl = int(row["cluster"])
        sel_label = GROUP_LABEL.get(cl, f"ቡድን {cl}")
        seg_avg = df[df["cluster"] == cl][FEATURES].mean()
        st.subheader(f"{product_label(sel_product_en)} በ{market_label(sel_market_en)}")
        st.markdown(f'<div class="advice-card"><strong>ምክር (Advice):</strong> {GROUP_ADVICE.get(cl, "")}</div>', unsafe_allow_html=True)
        chart_df = view_df.groupby("group_label", as_index=False)["price_volatility"].mean()
        bars = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("price_volatility:Q", title="Mean price volatility"),
                y=alt.Y("group_label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=600)),
                color=alt.condition(
                    alt.FieldEqualPredicate(field="group_label", equal=sel_label),
                    alt.value("#d97706"),
                    alt.value("#2e7d52"),
                ),
            )
            .properties(height=60 + 45 * len(chart_df))
        )
        st.altair_chart(bars, width="stretch")
        comp = pd.DataFrame(
            {
                "ይህ ገበያ": [f"{row[f]:.0f} ኪ.ሜ" if f == "dist_addis_km" and pd.notna(row[f]) else level_label(row[f]) for f in FEATURES],
                "የቡድኑ አማካይ": [f"{seg_avg[f]:.0f} ኪ.ሜ" if f == "dist_addis_km" and pd.notna(seg_avg[f]) else level_label(seg_avg[f]) for f in FEATURES],
            },
            index=[FEATURE_AM[f] for f in FEATURES],
        )
        st.dataframe(comp, width="stretch")
elif choice == VIEWS[1]:
    c1, c2 = st.columns(2)
    with c1:
        counts = view_df["group_en"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.pie(counts.values, autopct="%1.0f%%", startangle=140, colors=PALETTE[: len(counts)], wedgeprops=dict(width=0.45, edgecolor="white"))
        ax.legend(counts.index, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        for idx, (g_name, g) in enumerate(view_df.groupby("group_en")):
            ax.scatter(g["dist_addis_km"], g["price_volatility"], label=g_name, alpha=0.8, s=28, color=PALETTE[idx % len(PALETTE)])
        ax.set_xlabel("Distance from Addis Ababa (km)")
        ax.set_ylabel("Mean price volatility")
        ax.legend(fontsize=7)
        st.pyplot(fig)
        plt.close(fig)
else:
    st.dataframe(view_df, width="stretch")
    st.download_button(
        "መረጃውን አውርድ",
        view_df.to_csv(index=False).encode("utf-8"),
        "filtered_market_groups.csv",
        "text/csv",
    )

st.markdown(
    f'<div class="surface-card">'
    f'<strong>{html.escape(contact_org)}</strong> &nbsp;|&nbsp; '
    f'{html.escape(contact_email)} &nbsp;|&nbsp; {html.escape(contact_phone)}</div>',
    unsafe_allow_html=True,
)
