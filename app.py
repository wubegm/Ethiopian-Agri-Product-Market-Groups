import html
import json
import os
import sqlite3
import urllib.parse
import urllib.request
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

PRODUCT_AM = {
    "Bananas": "ሙዝ",
    "Maize (white)": "ነጭ በቆሎ",
    "Coffee": "ቡና",
    "Teff (white)": "ነጭ ጤፍ",
    "Wheat": "ስንዴ",
    "Barley": "ገብስ",
    "Onions": "ሽንኩርት",
    "Tomatoes": "ቲማቲም",
    "Potatoes": "ድንች",
}
MARKET_AM = {
    "Abi Adi": "ዓቢይ ዓዲ",
    "Shashemene": "ሻሸመኔ",
    "Hawassa": "ሐዋሳ",
    "Mekele": "መቀሌ",
    "Adama": "አዳማ",
    "Bahir Dar": "ባሕር ዳር",
    "Dire Dawa": "ድሬ ዳዋ",
    "Gondar": "ጎንደር",
    "Jimma": "ጅማ",
    "Harar": "ሐረር",
}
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
AM_TO_PRODUCT = {v.strip(): k for k, v in PRODUCT_AM.items()}
AM_TO_MARKET = {v.strip(): k for k, v in MARKET_AM.items()}

ETHIOPIA_CITY_ALIASES = {
    "addis ababa": "Addis Ababa",
    "አዲስ አበባ": "Addis Ababa",
    "finfinne": "Addis Ababa",
    "hawassa": "Hawassa",
    "ሐዋሳ": "Hawassa",
    "ሃዋሳ": "Hawassa",
    "shashemene": "Shashemene",
    "ሻሸመኔ": "Shashemene",
    "adama": "Adama",
    "አዳማ": "Adama",
    "nazret": "Adama",
    "bahir dar": "Bahir Dar",
    "ባሕር ዳር": "Bahir Dar",
    "ባህር ዳር": "Bahir Dar",
    "gondar": "Gondar",
    "ጎንደር": "Gondar",
    "mekele": "Mekele",
    "መቀሌ": "Mekele",
    "dire dawa": "Dire Dawa",
    "ድሬ ዳዋ": "Dire Dawa",
    "jimma": "Jimma",
    "ጅማ": "Jimma",
    "harar": "Harar",
    "ሐረር": "Harar",
    "dessie": "Dessie",
    "ደሴ": "Dessie",
    "arba minch": "Arba Minch",
    "አርባ ምንጭ": "Arba Minch",
    "jijiga": "Jijiga",
    "ጅጅጋ": "Jijiga",
    "sodo": "Sodo",
    "ሶዶ": "Sodo",
    "wolaita": "Wolaita",
    "ወላይታ": "Wolaita",
    "nekemte": "Nekemte",
    "ነቀምቴ": "Nekemte",
    "axum": "Axum",
    "አክሱም": "Axum",
    "gambeella": "Gambela",
    "ጋምቤላ": "Gambela",
    "assosa": "Assosa",
    "አሶሳ": "Assosa",
}

GROUP_LABEL = {
    0: "ከአዲስ አበባ ርቀው ያሉ የእህል ገበያዎች (Distant grain markets)",
    1: "ከአዲስ አበባ ቅርብ የእህል ገበያዎች (Near-market grain markets)",
    2: "በዝናብ ለውጥ የሚነኩ ገበያዎች (Markets hit by rain changes)",
    3: "ዋጋ በፍጥነት የሚቀየርባቸው ገበያዎች (Fast-changing prices)",
    4: "በደረቅ ወቅት የሚቸገሩ ገበያዎች (Dry-season markets)",
}
GROUP_ADVICE = {
    0: "ዋጋው ብዙም አይቀየርም። የትራንስፖርት ወጪ ከፍተኛ ነው።",
    1: "ዋጋው የተረጋጋ ነው። ለመሸጥ ምቹ ነው።",
    2: "ዝናቡ ያልተረጋጋ ነው። ብዙ አክሲዮን አትያዙ፤ ቀድመው ይሽጡ።",
    3: "ዋጋው በፍጥነት ይቀያየራል። በትንሽ መጠን ይሽጡና በየሳምንቱ ይከታተሉ።",
    4: "ዝናቡ ከተለመደው ያነሰ ነው። በድርቅ ወቅት አቅርቦቱን ይከታተሉ።",
}
VIEWS = [
    "የገበያ ሁኔታ ለማወቅ (Market condition)",
    "ለተንታኞች (For analysts)",
    "ሙሉ መረጃ በሰንጠረዥ (All table data)",
]

for k, v in {
    "owner": False,
    "owner_pwd_nonce": 0,
    "owner_auth_error": "",
    "last_email_sent_notice": None,
    "uploader_nonce": 0,
    "user_upload_data": None,
    "user_upload_name": "",
    "selected_msg_id": None,
    "inbox_expanded": False,
    "scroll_to_msg_id": None,
}.items():
    st.session_state.setdefault(k, v)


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
                time TEXT NOT NULL, sender TEXT NOT NULL,
                market_am TEXT NOT NULL, market_en TEXT NOT NULL,
                product_am TEXT NOT NULL, product_en TEXT NOT NULL,
                subject TEXT NOT NULL, message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                smtp_status TEXT NOT NULL DEFAULT 'pending'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS email_replies (
                msg_id INTEGER PRIMARY KEY, time TEXT NOT NULL,
                reply TEXT NOT NULL, smtp_status TEXT NOT NULL DEFAULT 'saved'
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


def db_fetch_messages():
    with _db_conn() as conn:
        rows = conn.execute("SELECT * FROM email_messages ORDER BY id ASC").fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["from"] = item.get("sender") or item.get("from") or ""
        item["subject"] = item.get("subject") or ""
        item["message"] = item.get("message") or ""
        result.append(item)
    return result


def db_fetch_replies():
    with _db_conn() as conn:
        rows = conn.execute("SELECT * FROM email_replies").fetchall()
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
                time = excluded.time, reply = excluded.reply, smtp_status = excluded.smtp_status
            """,
            (msg_id, now_str, reply_text, smtp_status),
        )
        conn.execute("UPDATE email_messages SET is_read = 1 WHERE id = ?", (msg_id,))


def db_clear_all():
    with _db_conn() as conn:
        conn.execute("DELETE FROM email_replies")
        conn.execute("DELETE FROM email_messages")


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
        return False, "RESEND_API_KEY አልተዋቀረም (Saved to DB only)."
    payload = {"from": from_addr, "to": [to_addr], "subject": subject, "text": body}
    if reply_to:
        payload["reply_to"] = reply_to
    try:
        resend.api_key = api_key
        res = resend.Emails.send(payload)
        msg_id = res.get("id", "") if isinstance(res, dict) else getattr(res, "id", "")
        return True, f"Sent via Resend ({msg_id})" if msg_id else "Sent via Resend"
    except Exception as exc:
        return False, f"Resend error: {exc}"


def _extract_query_terms(data: pd.DataFrame, query_text: str) -> tuple[list[str], list[str], list[str], list[str]]:
    q = (query_text or "").strip().lower()
    matched_markets: list[str] = []
    matched_products: list[str] = []
    matched_regions: list[str] = []
    mentioned_places: list[str] = []

    for alias, canon in ETHIOPIA_CITY_ALIASES.items():
        if alias in q and canon not in mentioned_places:
            mentioned_places.append(canon)

    if "market" in data.columns:
        for val in data["market"].dropna().astype(str).unique():
            en_low = val.lower()
            am_low = MARKET_AM.get(val, "").lower()
            if (en_low and en_low in q) or (am_low and am_low in q) or (val in mentioned_places):
                matched_markets.append(val)

    for am_name, en_name in AM_TO_MARKET.items():
        if am_name.lower() in q and en_name not in matched_markets:
            matched_markets.append(en_name)

    if "product" in data.columns:
        for val in data["product"].dropna().astype(str).unique():
            en_low = val.lower()
            am_low = PRODUCT_AM.get(val, "").lower()
            if (en_low and en_low in q) or (am_low and am_low in q):
                matched_products.append(val)

    for am_name, en_name in AM_TO_PRODUCT.items():
        if am_name.lower() in q and en_name not in matched_products:
            matched_products.append(en_name)

    if any(tok in q for tok in ["በቆሎ", "ቦቆሎ", "maize", "corn"]) and "product" in data.columns:
        for candidate in data["product"].dropna().astype(str).unique():
            if any(k in candidate.lower() for k in ["maize", "corn"]) and candidate not in matched_products:
                matched_products.append(candidate)

    if "region" in data.columns:
        for val in data["region"].dropna().astype(str).unique():
            if val.lower() in q or REGION_AM.get(val, "").lower() in q:
                matched_regions.append(val)

    return matched_markets, matched_products, matched_regions, mentioned_places


def build_market_context(data: pd.DataFrame, query_text: str, limit: int = 20) -> str:
    if data is None or data.empty:
        return ""

    markets, products, regions, places = _extract_query_terms(data, query_text)
    sub = data.copy()

    exact_market_found = bool(markets)
    if markets and "market" in sub.columns:
        m_df = sub[sub["market"].isin(markets)]
        if not m_df.empty:
            sub = m_df
    if products and "product" in sub.columns:
        p_df = sub[sub["product"].isin(products)]
        if not p_df.empty:
            sub = p_df
    if regions and "region" in sub.columns:
        r_df = sub[sub["region"].isin(regions)]
        if not r_df.empty:
            sub = r_df

    cols = [
        c
        for c in ["market", "product", "region", "price_etb", *FEATURES, "group_label"]
        if c in sub.columns
    ]
    summary_lines = [
        f"total_rows_in_view={len(data)}",
        f"mentioned_places={places or ['none_detected']}",
        f"exact_market_match_in_csv={exact_market_found}",
        f"matched_markets={markets or ['all']}",
        f"matched_products={products or ['all']}",
        f"matched_regions={regions or ['all']}",
    ]
    if "price_etb" in sub.columns:
        valid_prices = pd.to_numeric(sub["price_etb"], errors="coerce").dropna()
        if not valid_prices.empty:
            summary_lines.append(
                f"price_etb_summary: min={valid_prices.min():.2f}, median={valid_prices.median():.2f}, max={valid_prices.max():.2f}, count={len(valid_prices)}"
            )
        else:
            summary_lines.append("price_etb_summary: no numeric prices recorded in matched rows")

    rows_csv = sub[cols].head(limit).to_csv(index=False)
    return "\n".join(summary_lines) + "\n\nCSV_ROWS:\n" + rows_csv


def format_csv_fallback_summary(data: pd.DataFrame, query_text: str) -> str:
    markets, products, regions, places = _extract_query_terms(data, query_text)
    parts = [
        "በአሁኑ ጊዜ የቀጥታ (live) የዛሬ የገበያ ዋጋ ምንጭ ስላልተያያዘ እና/ወይም AI ቁልፍ ስላልተዋቀረ የቅጽበታዊ ዋጋ መስጠት አይቻልም።"
    ]
    if places and not markets:
        parts.append(f"ለተጠቀሰው ቦታ ({', '.join(places)}) በተጫነው ፋይል ውስጥ ቀጥተኛ የገበያ ረድፍ አልተገኘም።")
    if products:
        parts.append(f"የተለዩ ምርቶች: {', '.join(products)}።")
    if regions:
        parts.append(f"የተለዩ ክልሎች: {', '.join(regions)}።")
    parts.append("ዝርዝር የዋጋ ለውጥ እና ርቀት ለማየት ከታች ያለውን ሰንጠረዥ ወይም የገበያ መረጃ ማዕከልን ያማክሩ።")
    return " ".join(parts)


def answer_market_question_ai(data: pd.DataFrame, question: str) -> str:
    q = (question or "").strip()
    if not q:
        return "እባክዎ ጥያቄዎን ያስገቡ።"

    context_csv = build_market_context(data, q)
    api_key = _secret_or_env("GEMINI_API_KEY")

    if not api_key or not context_csv:
        return format_csv_fallback_summary(data, q)

    prompt = (
        "You are an Ethiopian agricultural market assistant. Reply in concise, natural Amharic ONLY. "
        "NEVER dump raw CSV rows or code blocks. "
        "The user may ask about ANY market, product, or region in Ethiopia. "
        "Use ONLY verified CSV_ROWS/summary values for metrics; if price_etb is missing or the exact market/product "
        "is absent, say that clearly in one sentence and state that live today's price requires an external live feed.\n\n"
        f"Question: {q}\n\n{context_csv}"
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={urllib.parse.quote(api_key)}"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        parts = payload["candidates"][0]["content"]["parts"]
        text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
        return text or format_csv_fallback_summary(data, q)
    except Exception:
        return format_csv_fallback_summary(data, q)


def focus_inbox_message(msg_id: int):
    st.session_state["selected_msg_id"] = msg_id
    st.session_state["inbox_expanded"] = True
    st.session_state["scroll_to_msg_id"] = msg_id
    db_mark_read(msg_id)


st.markdown(
    """
    <style>
        .hero-banner {
            background: linear-gradient(125deg, #14532d 0%, #1b5e3a 52%, #2f855a 100%);
            color: #ffffff !important;
            padding: 1rem 1.35rem;
            border-radius: 14px;
            margin-bottom: 0.9rem;
        }
        .hero-banner h1 {
            font-size: 1.2rem !important;
            line-height: 1.35 !important;
            font-weight: 700 !important;
            margin: 0 0 0.25rem 0 !important;
            color: #ffffff !important;
        }
        .hero-banner p {
            font-size: 0.9rem !important;
            line-height: 1.4 !important;
            margin: 0 !important;
            color: #e6f6ec !important;
        }
        .summary-card {
            background: #ffffff;
            border: 1px solid #cfe0d4;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
            box-shadow: 0 2px 8px rgba(20, 34, 25, 0.04);
        }
        .summary-label {
            font-size: 0.85rem !important;
            color: #4b5563 !important;
            margin-bottom: 0.15rem !important;
        }
        .summary-value {
            font-size: 0.95rem !important;
            font-weight: 700 !important;
            color: #142219 !important;
        }
        .st-key-top_notif_btn {
            position: fixed !important;
            top: 3.4rem !important;
            right: 1.25rem !important;
            z-index: 1000050 !important;
            width: auto !important;
        }
        .st-key-top_notif_btn > button {
            border-radius: 999px !important;
            padding: 0.4rem 0.95rem !important;
            font-weight: 700 !important;
        }
        .st-key-top_notif_btn.notif-alert > button {
            background-color: #dc2626 !important;
            color: #fff !important;
        }
        .st-key-top_notif_btn.notif-idle > button {
            background-color: #334155 !important;
            color: #fff !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _lookup_en(val, am_to_en, en_to_am):
    s = "" if pd.isna(val) else str(val).strip()
    if s in en_to_am:
        return s
    if s in am_to_en:
        return am_to_en[s]
    if "(" in s and ")" in s:
        inside = s.split("(", 1)[1].split(")", 1)[0].strip()
        if inside in en_to_am or inside in am_to_en:
            return am_to_en.get(inside, inside)
    return s


def product_label(name):
    en = _lookup_en(name, AM_TO_PRODUCT, PRODUCT_AM)
    return f"{PRODUCT_AM[en]} ({en})" if en in PRODUCT_AM else en


def market_label(name):
    en = _lookup_en(name, AM_TO_MARKET, MARKET_AM)
    return f"{MARKET_AM[en]} ({en})" if en in MARKET_AM else en


def _clean_num(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.strip().str.lower().replace({t: np.nan for t in MISSING_TOKENS})
    return pd.to_numeric(cleaned, errors="coerce")


def fill_missing_features(data: pd.DataFrame, reference_df: pd.DataFrame | None = None) -> pd.DataFrame:
    data = data.copy()
    for col in [*FEATURES, "price_etb"]:
        if col in data.columns:
            data[col] = _clean_num(data[col])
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
            ref_med = ref_vals.median()
            if pd.notna(ref_med):
                data[col] = data[col].fillna(float(ref_med))
        data[col] = data[col].fillna(defaults[col])
    return data


def adapt_and_normalize(data: pd.DataFrame, reference_df: pd.DataFrame | None = None) -> pd.DataFrame:
    data = data.rename(columns={
        "market_name": "market", "product_name": "product",
        "region_name": "region", "product_category": "category",
    }).copy()
    if "market" in data.columns:
        data["market"] = data["market"].apply(lambda v: _lookup_en(v, AM_TO_MARKET, MARKET_AM))
    if "product" in data.columns:
        data["product"] = data["product"].apply(lambda v: _lookup_en(v, AM_TO_PRODUCT, PRODUCT_AM))
    return fill_missing_features(data, reference_df=reference_df)


def render_owner_auth():
    if st.session_state.get("owner"):
        st.sidebar.success("የባለቤት (Owner)")
        if st.sidebar.button("ይውጡ(loguot)", key="logout_owner_btn"):
            st.session_state["owner"] = False
            st.rerun()
        return True
    pwd_key = f"owner_pwd_input_{st.session_state['owner_pwd_nonce']}"
    with st.sidebar.form("owner_login_form"):
        pwd = st.text_input("Owner password", type="password", key=pwd_key)
        if st.form_submit_button("ይግቡ(login)", width="stretch"):
            expected = _secret_or_env("OWNER_PASSWORD")
            if expected and pwd == expected:
                st.session_state["owner"] = True
                st.session_state["owner_auth_error"] = ""
                st.session_state["owner_pwd_nonce"] += 1
                st.rerun()
            else:
                st.session_state["owner_auth_error"] = "የተሳሳተ የይለፍ ቃል (Invalid Password)።"
    if st.session_state.get("owner_auth_error"):
        st.sidebar.error(st.session_state["owner_auth_error"])
    return False


@st.cache_data(show_spinner=False)
def load_default(path):
    return adapt_and_normalize(pd.read_csv(path, dtype=str))


@st.cache_data(show_spinner=False)
def add_clusters(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    valid = data[FEATURES].dropna()
    cluster = pd.Series(-1, index=data.index, dtype=int)
    n = min(5, len(valid))
    if n >= 2:
        labels = AgglomerativeClustering(n_clusters=n, linkage="ward").fit_predict(StandardScaler().fit_transform(valid))
        cluster.loc[valid.index] = labels
    elif len(valid) == 1:
        cluster.loc[valid.index] = 0
    data["cluster"] = cluster
    return data


st.sidebar.header("ፋይል (File)")
owner_active = render_owner_auth()

df, source_label = None, None
if PUBLIC_UPLOAD and st.session_state.get("user_upload_data") is not None:
    df = st.session_state["user_upload_data"].copy()
    source_label = st.session_state.get("user_upload_name") or "uploaded.csv"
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
    st.error(f"የጎደሉ አምዶች: {missing_cols}")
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

msg_list = db_fetch_messages()
replies_map = db_fetch_replies()
msg_count = len(msg_list)
unread_count = sum(1 for m in msg_list if not m.get("is_read"))

if owner_active:
    if msg_count == 0:
        btn_label = "✉️ መልዕክት የለም (0)"
        state_cls = "notif-idle"
        latest = None
    elif unread_count > 0:
        latest = msg_list[-1]
        preview = (latest.get("message", ""))[:32] + ("..." if len(latest.get("message", "")) > 32 else "")
        btn_label = f"✉️ ማሳወቂያ: {preview} ({unread_count})"
        state_cls = "notif-alert"
    else:
        latest = msg_list[-1]
        btn_label = f"✉️ ሁሉም ተነብበዋል ({msg_count})"
        state_cls = "notif-idle"

    clicked_notif = st.button(btn_label, key="top_notif_btn")
    components.html(
        f"""
        <script>
          const wrap = window.parent.document.querySelector('.st-key-top_notif_btn');
          if (wrap) {{
            wrap.classList.remove('notif-alert', 'notif-idle');
            wrap.classList.add('{state_cls}');
          }}
        </script>
        """,
        height=0,
    )
    if clicked_notif and latest is not None:
        focus_inbox_message(latest["id"])
        st.rerun()

st.markdown(
    """
    <div class="hero-banner">
        <h1>የኢትዮጵያ የግብርና ምርት ገበያ ምድብ | Ethiopian Agri-Product Market Groups</h1>
        <p>የዋጋ ለውጥን፣ የዝናብ መዛባትን እና ከአዲስ አበባ ያለውን ርቀት በመተንተን የገበያ ቡድኖችን ያወዳድሩ።</p>
    </div>
    """,
    unsafe_allow_html=True,
)

contact_org = _secret_or_env("CONTACT_ORG", "የገበያ መረጃ ማዕከል (Market Insights)")
contact_email = _secret_or_env("CONTACT_EMAIL", "Regist2023doc@gmail.com")
contact_phone = _secret_or_env("CONTACT_PHONE", "+251 926203758")

with st.expander("📞 የመገናኛ መረጃ (Contact details)", expanded=False):
    st.markdown(
        f"**ድርጅት (Organization):** {html.escape(contact_org)}  \n"
        f"**ኢሜይል (Email):** `{html.escape(contact_email)}`  \n"
        f"**ስልክ ቁጥር (Phone):** {html.escape(contact_phone)}"
    )

tpl_bytes = open(TEMPLATE_FILE, "rb").read() if os.path.exists(TEMPLATE_FILE) else TEMPLATE_SAMPLE_CSV.encode("utf-8")
st.download_button("📄 ቴምፕሌት ያውርዱ)", tpl_bytes, file_name="template.csv", mime="text/csv", width="stretch")

if PUBLIC_UPLOAD and not owner_active:
    with st.expander("📤ፋይል ይጫኑ (XX ወይም ባዶ ቢሆን ሲስተሙ ይሞላል)", expanded=False):
        user_csv = st.file_uploader("የገበያ csv መረጃ ይምረጡ", type="csv", key=f"users_csv_{st.session_state['uploader_nonce']}")
        if st.button("⬆️ ፋይሉን ያስገቡ", key="users_upload_btn", width="stretch") and user_csv is not None:
            parsed = adapt_and_normalize(pd.read_csv(user_csv, dtype=str), reference_df=df)
            st.session_state["user_upload_data"] = parsed
            st.session_state["user_upload_name"] = user_csv.name
            st.rerun()

    sent_notice = st.session_state.get("last_email_sent_notice")
    if sent_notice:
        n_col1, n_col2 = st.columns([5, 1])
        n_col1.success(
            f"✅ መልዕክትዎ ተልኳል፤ እናመሰግናለን! አባክዎ በላኩት ኢሜይል መልስ ይጠብቁ "
            f"(Message is Sent; thank you! Please wait for a reply to the email you sent.) "
            f"({sent_notice['time']}) — ርዕስ: {sent_notice['subject']}"
        )
        if sent_notice.get("mailto_url"):
            st.link_button("በኢሜይል መተግበሪያ ይክፈቱ", sent_notice["mailto_url"])
        if n_col2.button("ይዝጉ", key="dismiss_sent_notice_btn", width="stretch"):
            st.session_state["last_email_sent_notice"] = None
            st.rerun()

    with st.expander("✉️ ለመረጃ ማዕከል ይላኩ", expanded=False):
        with st.form("user_inquiry_form", clear_on_submit=True):
            sender_email = st.text_input("የእርስዎ ኢሜይል (Your email)")
            inquiry_subject = st.text_input("ርዕስ (Subject)", value=f"የገበያ ጥያቄ :- {sel_market_en} - {sel_product_en}")
            inquiry_body = st.text_area("መልዕክት (Message)", height=100)
            submitted = st.form_submit_button("መልዕክት ይላኩ", width="stretch")
        if submitted:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            clean_sender = (sender_email or "").strip()
            clean_subject = (inquiry_subject or "Market inquiry").strip()
            clean_body = (inquiry_body or "").strip()

            ai_reply = answer_market_question_ai(view_df, f"{clean_subject} {clean_body}")
            email_body_to_sender = (
                f"ሰላም፣ ጥያቄዎን ተቀብለናል።\n\n"
                f"የAI ፈጣን ምላሽ:\n{ai_reply}\n\n"
                f"የላኩት ጥያቄ:\n{clean_body}"
            )
            if "@" in clean_sender:
                _, resend_status = send_resend_email(
                    to_addr=clean_sender,
                    subject=f"Re: {clean_subject}",
                    body=email_body_to_sender,
                    reply_to=contact_email,
                )
            else:
                resend_status = "no_sender_email"

            new_id = db_insert_message(
                {
                    "time": now_str,
                    "from": clean_sender or "anonymous@user.local",
                    "market_am": market_label(sel_market_en),
                    "market_en": sel_market_en,
                    "product_am": product_label(sel_product_en),
                    "product_en": sel_product_en,
                    "subject": clean_subject,
                    "message": clean_body,
                    "smtp_status": resend_status,
                }
            )
            db_save_reply(msg_id=new_id, reply_text=ai_reply, smtp_status=resend_status)

            mailto_url = (
                f"mailto:{urllib.parse.quote(contact_email)}"
                f"?subject={urllib.parse.quote(clean_subject)}"
                f"&body={urllib.parse.quote(clean_body)}"
            )
            st.session_state["last_email_sent_notice"] = {
                "time": now_str,
                "subject": clean_subject,
                "mailto_url": mailto_url,
            }
            st.rerun()

if owner_active:
    resend_ready = bool(_secret_or_env("RESEND_API_KEY"))
    with st.expander(f"📥የኢሜይል መልዕክቶችና መልስ መስጫ ({msg_count} | {unread_count} unread)", expanded=st.session_state["inbox_expanded"]):
        if msg_count == 0:
            st.info("እስካሁን በ inbox_store.db ውስጥ የተቀመጠ መልዕክት የለም።")
        else:
            c1, c2 = st.columns(2)
            if c1.button("ሁሉንም እንደተነበበ ምልክት ያድርጉ", width="stretch"):
                db_mark_all_read()
                st.rerun()
            if c2.button("ሁሉንም መልዕክቶች ያጽዱ", width="stretch"):
                db_clear_all()
                st.rerun()
            for m in reversed(msg_list):
                mid = m["id"]
                badge = "🔴 NEW" if not m.get("is_read") else "✅ Read"
                st.markdown(f'<div id="msg-{mid}"></div>', unsafe_allow_html=True)
                st.markdown(f"**#{mid} [{badge}] | ከ:** `{html.escape(m['from'])}` — {html.escape(m['subject'])}  \n{html.escape(m['message'])}")
                existing = replies_map.get(mid)
                reply_text = st.text_area("መልስ ይጻፉ", value=existing["reply"] if existing else "", key=f"reply_{mid}")
                reply_subject = f"Re: {m['subject']}"
                mailto_href = f"mailto:{urllib.parse.quote(m['from'])}?subject={urllib.parse.quote(reply_subject)}&body={urllib.parse.quote(reply_text or '')}"
                b1, b2 = st.columns([1.4, 1.0])
                label = "መልስ ይላኩ (Resend)" if resend_ready else "መልስ ያስቀምጡ (Resend ቁልፍ የለም)"
                if b1.button(label, key=f"send_{mid}", width="stretch"):
                    ok, status_msg = send_resend_email(m["from"], reply_subject, reply_text, _secret_or_env("RESEND_FROM", "onboarding@resend.dev"))
                    db_save_reply(mid, reply_text, status_msg)
                    st.rerun()
                b2.link_button("መልስ ይላኩ", mailto_href, width="stretch")

selected_row = view_df[(view_df["product"] == sel_product_en) & (view_df["market"] == sel_market_en)]
row_ref = selected_row.iloc[0] if not selected_row.empty else view_df.iloc[0]
cluster_id = int(row_ref.get("cluster", -1))

m1, m2, m3, m4 = st.columns(4)
m1.markdown(f'<div class="summary-card"><div class="summary-label">የተመረጠ ምርት</div><div class="summary-value">{html.escape(product_label(sel_product_en))}</div></div>', unsafe_allow_html=True)
m2.markdown(f'<div class="summary-card"><div class="summary-label">የተመረጠ ገበያ</div><div class="summary-value">{html.escape(market_label(sel_market_en))}</div></div>', unsafe_allow_html=True)
m3.markdown(f'<div class="summary-card"><div class="summary-label">የዋጋ ለውጥ (Volatility)</div><div class="summary-value">{float(row_ref["price_volatility"]):.3f}</div></div>', unsafe_allow_html=True)
m4.markdown(f'<div class="summary-card"><div class="summary-label">ከአዲስ አበባ ርቀት</div><div class="summary-value">{float(row_ref["dist_addis_km"]):.0f} km</div></div>', unsafe_allow_html=True)

st.info(f"**ቡድን:** {GROUP_LABEL.get(cluster_id, 'ያልተመደበ')} — {GROUP_ADVICE.get(cluster_id, '')}")

with st.expander("🤖 AI የገበያ ጥያቄ መልስ (ከየትኛውም ገበያና ምርት ይጠይቁ)", expanded=False):
    ai_q = st.text_input(
        "ጥያቄዎን ያስገቡ",
        value="",
        placeholder="ለምሳሌ፡ በጎንደር የጤፍ ሁኔታ ምንድነው? ወይም በሐዋሳ የበቆሎ ዋጋ ስንት ነው?",
        key="ai_market_question_input",
    )
    if st.button("AI ይመልስ", key="ask_market_ai_btn", width="stretch"):
        st.markdown(answer_market_question_ai(view_df, ai_q))

tab_view = st.radio("እይታ ይምረጡ", VIEWS, horizontal=True)
if tab_view == VIEWS[0]:
    prod_df = view_df[view_df["product"] == sel_product_en].copy()
    chart = (
        alt.Chart(prod_df)
        .mark_bar()
        .encode(
            x=alt.X("market:N", title="ገበያ (Market)"),
            y=alt.Y("price_volatility:Q", title="የዋጋ ለውጥ (Volatility)"),
            color=alt.Color("group_label:N", title="ቡድን"),
            tooltip=["market", "region", "price_volatility", "dist_addis_km"],
        )
        .properties(height=340)
    )
    st.altair_chart(chart, use_container_width=True)
elif tab_view == VIEWS[1]:
    fig, ax = plt.subplots(figsize=(8, 4))
    sc = ax.scatter(view_df["dist_addis_km"], view_df["price_volatility"], c=view_df["cluster"], cmap="tab10", alpha=0.75)
    ax.set_xlabel("Distance from Addis Ababa (km)")
    ax.set_ylabel("Price Volatility")
    plt.colorbar(sc, ax=ax, label="Cluster")
    st.pyplot(fig)
else:
    st.dataframe(view_df, use_container_width=True)
