from __future__ import annotations

import hmac
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from flask_cors import CORS
from requests.adapters import HTTPAdapter
from sklearn.linear_model import Ridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _load_dotenv() -> None:
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception as exc:
        logger.warning("Failed to load .env: %s", exc)


_load_dotenv()

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
CORS(app)

DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "")
CRON_SECRET = os.environ.get("CRON_SECRET", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

MYT = timezone(timedelta(hours=8))
CACHE_TTL_SECONDS = 300  # 5-minute cache for individual stock data
UNIVERSE_TTL_SECONDS = 3600  # 1-hour cache for Bursa full stock directory

# Shared HTTP session with connection pooling for fast Yahoo Finance chart queries
_http_session = requests.Session()
_http_session.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
)
_adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
_http_session.mount("https://", _adapter)
_http_session.mount("http://", _adapter)

FALLBACK_WATCHLIST: list[dict[str, Any]] = [
    {"symbol": "^KLSE", "name": "FTSE Bursa Malaysia KLCI", "sector": "大盘指数", "pe_ratio": None, "dividend_yield": None, "klse_vol": 999999999},
    {"symbol": "1155.KL", "name": "Maybank", "sector": "银行金融", "pe_ratio": None, "dividend_yield": None, "klse_vol": 10000000},
    {"symbol": "1295.KL", "name": "Public Bank", "sector": "银行金融", "pe_ratio": None, "dividend_yield": None, "klse_vol": 9000000},
    {"symbol": "1023.KL", "name": "CIMB Group", "sector": "银行金融", "pe_ratio": None, "dividend_yield": None, "klse_vol": 8500000},
    {"symbol": "5347.KL", "name": "Tenaga Nasional", "sector": "公用事业", "pe_ratio": None, "dividend_yield": None, "klse_vol": 8000000},
    {"symbol": "6742.KL", "name": "YTL Power", "sector": "能源基建", "pe_ratio": None, "dividend_yield": None, "klse_vol": 7500000},
    {"symbol": "5398.KL", "name": "Gamuda", "sector": "建筑工程", "pe_ratio": None, "dividend_yield": None, "klse_vol": 7000000},
    {"symbol": "0166.KL", "name": "Inari Amertron", "sector": "半导体", "pe_ratio": None, "dividend_yield": None, "klse_vol": 6500000},
    {"symbol": "8869.KL", "name": "Press Metal", "sector": "工业金属", "pe_ratio": None, "dividend_yield": None, "klse_vol": 6000000},
]

SYMBOL_META: dict[str, dict[str, Any]] = {
    item["symbol"]: {
        "name": item["name"],
        "sector": item["sector"],
        "pe_ratio": item.get("pe_ratio"),
        "dividend_yield": item.get("dividend_yield"),
    }
    for item in FALLBACK_WATCHLIST
}

_cache_lock = threading.Lock()
_stock_cache: dict[str, tuple[float, dict[str, Any]]] = {}

_universe_lock = threading.Lock()
_universe_cache: tuple[float, list[dict[str, Any]]] | None = None

_scan_lock = threading.Lock()
_scan_state: dict[str, Any] = {
    "is_running": False,
    "scanned": 0,
    "total": 0,
    "universe_total": 0,
    "results": {},  # symbol -> summary dict
    "errors_count": 0,
    "last_started": 0.0,
}

JOURNAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trade_journal.json")
DAILY_STATS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily_pnl_history.json")
MODEL_PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_params.json")
OPT_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optimization_log.json")

_DEFAULT_MODEL_PARAMS: dict[str, Any] = {
    "version": 1,
    "updated_at": None,
    "min_samples_required": 20,
    "last_tuned_closed_count": 0,
    "prob_scale": 1.0,
    "prob_bias": 0.0,
    "drift_scale": 1.0,
    "peak_day_offset": 0,
    "news_weight": 18.0,
    "quant_prob_weight": 0.38,
    "bt_win_weight": 0.14,
    "last_closed_win_rate": None,
}
_model_params_cache: dict[str, Any] | None = None


def _load_model_params() -> dict[str, Any]:
    global _model_params_cache
    if _model_params_cache is not None:
        return dict(_model_params_cache)
    params = dict(_DEFAULT_MODEL_PARAMS)
    if os.path.exists(MODEL_PARAMS_FILE):
        try:
            with open(MODEL_PARAMS_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                params.update(loaded)
        except Exception as exc:
            logger.warning("Failed to load model_params.json: %s", exc)
    _model_params_cache = dict(params)
    return params


def _save_model_params(params: dict[str, Any]) -> None:
    global _model_params_cache
    _model_params_cache = dict(params)
    with open(MODEL_PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)


def _load_opt_log() -> list[dict[str, Any]]:
    if not os.path.exists(OPT_LOG_FILE):
        return []
    try:
        with open(OPT_LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def auto_calibrate_prediction_params() -> dict[str, Any]:
    """Self-calibrate probability, drift, and peak-day parameters from settled closed trades."""
    params = _load_model_params()
    logs = _load_opt_log()
    records = _load_journal_unlocked()
    closed = [r for r in records if r.get("status") == "CLOSED" and r.get("sell_price") is not None]
    n_closed = len(closed)
    min_req = int(params.get("min_samples_required", 20))
    last_tuned = int(params.get("last_tuned_closed_count", 0))

    if n_closed < min_req or (n_closed - last_tuned) < 10:
        return {
            "status": "collecting",
            "closed_count": n_closed,
            "min_samples_required": min_req,
            "params": params,
            "recent_logs": logs[-5:],
        }

    wins = sum(1 for r in closed if float(r["sell_price"]) > float(r["buy_price"]))
    actual_win_rate = round(wins / n_closed * 100.0, 1)
    rets = [((float(r["sell_price"]) - float(r["buy_price"])) / max(float(r["buy_price"]), 1e-6) * 100.0) for r in closed]
    avg_actual_ret = round(sum(rets) / len(rets), 2)

    prob_samples = [float(r["prob_up_7d"]) for r in closed if r.get("prob_up_7d") is not None]
    avg_pred_prob = round(sum(prob_samples) / len(prob_samples), 1) if prob_samples else None

    timing_biases = [
        int(r.get("peak_day_actual") or 0) - int(r.get("predicted_up_days") or 4)
        for r in closed
        if r.get("peak_day_actual") is not None
    ]
    avg_timing_bias = round(sum(timing_biases) / len(timing_biases), 2) if timing_biases else 0.0

    prev_wr = params.get("last_closed_win_rate")
    now_str = datetime.now(MYT).strftime("%Y-%m-%d %H:%M:%S MYT")

    # Rollback guard: if accuracy dropped > 5% since last calibration, revert to previous snapshot
    if prev_wr is not None and actual_win_rate < float(prev_wr) - 5.0 and logs:
        for prev_entry in reversed(logs):
            snap = prev_entry.get("prev_params")
            if isinstance(snap, dict):
                restored = dict(snap)
                restored["last_tuned_closed_count"] = n_closed
                restored["updated_at"] = now_str
                _save_model_params(restored)
                logs.append({
                    "timestamp": now_str,
                    "action": "ROLLED_BACK",
                    "closed_count": n_closed,
                    "actual_win_rate": actual_win_rate,
                    "reason": f"胜率从 {prev_wr}% 降至 {actual_win_rate}%，自动回滚至 v{restored.get('version', 1)}",
                })
                with open(OPT_LOG_FILE, "w", encoding="utf-8") as f:
                    json.dump(logs[-30:], f, ensure_ascii=False, indent=2)
                return {"status": "rolled_back", "closed_count": n_closed, "min_samples_required": min_req, "params": restored, "recent_logs": logs[-5:]}

    prev_snapshot = dict(params)
    changes: list[str] = []

    if avg_pred_prob is not None and abs(actual_win_rate - avg_pred_prob) >= 6.0:
        step = max(-6.0, min(6.0, (actual_win_rate - avg_pred_prob) * 0.25))
        new_bias = round(max(-15.0, min(10.0, float(params.get("prob_bias", 0.0)) + step)), 2)
        if new_bias != params.get("prob_bias"):
            changes.append(f"概率修正 {params.get('prob_bias', 0.0):+.1f}% → {new_bias:+.1f}%")
            params["prob_bias"] = new_bias

    if avg_actual_ret < 0.5:
        new_drift = round(max(0.5, float(params.get("drift_scale", 1.0)) - 0.08), 2)
        if new_drift != params.get("drift_scale"):
            changes.append(f"涨幅系数 {params.get('drift_scale', 1.0)} → {new_drift}")
            params["drift_scale"] = new_drift
    elif avg_actual_ret > 3.0:
        new_drift = round(min(1.4, float(params.get("drift_scale", 1.0)) + 0.05), 2)
        if new_drift != params.get("drift_scale"):
            changes.append(f"涨幅系数 {params.get('drift_scale', 1.0)} → {new_drift}")
            params["drift_scale"] = new_drift

    if avg_timing_bias <= -1.2:
        new_off = max(-2, int(params.get("peak_day_offset", 0)) - 1)
        if new_off != params.get("peak_day_offset"):
            changes.append(f"天数偏移 {params.get('peak_day_offset', 0)} → {new_off}")
            params["peak_day_offset"] = new_off
    elif avg_timing_bias >= 1.2:
        new_off = min(2, int(params.get("peak_day_offset", 0)) + 1)
        if new_off != params.get("peak_day_offset"):
            changes.append(f"天数偏移 {params.get('peak_day_offset', 0)} → {new_off}")
            params["peak_day_offset"] = new_off

    params["version"] = int(params.get("version", 1)) + 1
    params["updated_at"] = now_str
    params["last_tuned_closed_count"] = n_closed
    params["last_closed_win_rate"] = actual_win_rate
    _save_model_params(params)

    logs.append({
        "timestamp": now_str,
        "action": "CALIBRATED" if changes else "VERIFIED",
        "version": params["version"],
        "closed_count": n_closed,
        "actual_win_rate": actual_win_rate,
        "avg_actual_ret": avg_actual_ret,
        "changes": changes or ["当前参数表现稳定，无需大幅调整"],
        "prev_params": prev_snapshot,
    })
    with open(OPT_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs[-30:], f, ensure_ascii=False, indent=2)
    logger.info("Auto-calibration v%d (%d closed trades, win rate %.1f%%): %s", params["version"], n_closed, actual_win_rate, "; ".join(changes or ["stable"]))
    return {"status": "calibrated", "closed_count": n_closed, "min_samples_required": min_req, "params": params, "recent_logs": logs[-5:]}


def build_ai_calibration_feedback() -> str:
    """Build concise historical accuracy feedback string for Gemini AI prompts."""
    records = _load_journal_unlocked()
    closed = [r for r in records if r.get("status") == "CLOSED" and r.get("sell_price") is not None]
    if len(closed) < 5:
        return ""
    wins = sum(1 for r in closed if float(r["sell_price"]) > float(r["buy_price"]))
    wr = round(wins / len(closed) * 100.0, 1)
    rets = [((float(r["sell_price"]) - float(r["buy_price"])) / max(float(r["buy_price"]), 1e-6) * 100.0) for r in closed]
    avg_ret = round(sum(rets) / len(rets), 2)
    return (
        f"Historical Calibration Feedback ({len(closed)} matured Top-10 picks): "
        f"realized win rate={wr}%, avg realized return={avg_ret:+.2f}%. "
        "Keep probabilities realistic (avoid >80% unless multiple strong catalysts align)."
    )
_journal_lock = threading.Lock()

NEWS_TTL_SECONDS = 600  # 10-minute cache for news feeds
_news_lock = threading.Lock()
_market_news_cache: tuple[float, dict[str, Any]] | None = None
_stock_news_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

_POS_KEYWORDS = {
    "surge", "jump", "rally", "gain", "rise", "soar", "beat", "profit", "growth",
    "dividend", "upgrade", "buy", "outperform", "expand", "expansion", "contract",
    "win", "record", "bullish", "strong", "rebound", "boost", "inflow", "inclusion",
    "higher", "positive", "recovery", "award", "secure", "partnership", "breakout",
}
_NEG_KEYWORDS = {
    "drop", "fall", "plunge", "slump", "loss", "miss", "downgrade", "sell", "cut",
    "weak", "decline", "warning", "probe", "lawsuit", "default", "bearish", "outflow",
    "risk", "tariff", "delay", "suspend", "lower", "negative", "drag", "concern",
    "fine", "penalty", "retreat", "pressure", "shortfall", "deficit",
}


_POS_PHRASES = (
    "return to profit", "back in the black", "beat expectations", "beats estimates",
    "record profit", "record revenue", "contract win", "wins contract", "secures contract",
    "bags contract", "higher dividend", "special dividend", "narrow loss", "narrowed loss",
    "raises target", "upgrades to buy", "stronger earnings", "profit surge", "profit jump",
)
_NEG_PHRASES = (
    "profit drop", "profit drops", "profit fall", "profit falls", "profit slump",
    "earnings drop", "earnings fall", "miss expectations", "misses estimates",
    "widens loss", "widened loss", "slips into red", "cuts dividend", "downgrades to sell",
    "not expected to rise", "probe into", "faces lawsuit", "trading suspended",
)


def _score_headline_sentiment(title: str) -> float:
    """Return sentiment score in [-1.0, +1.0] using financial N-gram phrases + keyword weighting."""
    low = title.lower()
    phrase_score = 0.0
    for p in _POS_PHRASES:
        if p in low:
            phrase_score += 0.65
    for p in _NEG_PHRASES:
        if p in low:
            phrase_score -= 0.65

    words = re.findall(r"[a-z]+", low)
    if not words:
        return float(max(-1.0, min(1.0, phrase_score)))

    pos = sum(1 for w in words if w in _POS_KEYWORDS)
    neg = sum(1 for w in words if w in _NEG_KEYWORDS)
    word_score = (pos - neg) / max(1, pos + neg) if (pos or neg) else 0.0

    # If a strong negative/positive financial phrase matched, let phrase dominate over raw word bag
    if phrase_score != 0.0:
        combined = 0.70 * max(-1.0, min(1.0, phrase_score)) + 0.30 * word_score
    else:
        combined = word_score
    return float(max(-1.0, min(1.0, combined)))


def _fetch_google_news_rss(query: str, limit: int = 40) -> list[dict[str, Any]]:
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-MY&gl=MY&ceid=MY:en"
    items: list[dict[str, Any]] = []
    try:
        resp = _http_session.get(url, timeout=8)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        for el in root.findall(".//item")[:limit]:
            title = (el.findtext("title") or "").strip()
            link = (el.findtext("link") or "").strip()
            pub_date = (el.findtext("pubDate") or "").strip()
            source_el = el.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else "Market News"
            if not title:
                continue
            score = _score_headline_sentiment(title)
            tag = "利好" if score > 0.1 else ("利空" if score < -0.1 else "中性")
            items.append(
                {
                    "title": title,
                    "link": link,
                    "pub_date": pub_date[:16],
                    "source": source,
                    "score": round(score, 2),
                    "tag": tag,
                }
            )
    except Exception as exc:
        logger.warning("News RSS fetch failed for %s: %s", query, exc)
    return items


def get_market_news_context(force: bool = False) -> dict[str, Any]:
    """Fetch and score macro Bursa Malaysia market news (cached 10 minutes)."""
    global _market_news_cache
    now_ts = time.time()
    with _news_lock:
        if not force and _market_news_cache and (now_ts - _market_news_cache[0]) < NEWS_TTL_SECONDS:
            return _market_news_cache[1]

    headlines = _fetch_google_news_rss("Bursa Malaysia OR KLSE stock", limit=80)
    scored = [h["score"] for h in headlines if h["score"] != 0]
    macro_score = float(np.mean(scored)) if scored else 0.0
    macro_score_100 = round(macro_score * 100.0, 1)
    label = "偏多" if macro_score > 0.08 else ("偏空" if macro_score < -0.08 else "中性")

    ctx = {
        "macro_score": round(macro_score, 3),
        "macro_score_100": macro_score_100,
        "macro_label": label,
        "headline_count": len(headlines),
        "headlines": headlines,
        "updated_at_myt": datetime.now(MYT).strftime("%H:%M MYT"),
    }
    with _news_lock:
        _market_news_cache = (now_ts, ctx)
    return ctx


def get_stock_news_sentiment(
    symbol: str,
    name: str,
    sector: str,
    fetch_specific: bool = False,
) -> dict[str, Any]:
    """Combine macro Bursa news with stock/sector matched headlines."""
    ctx = get_market_news_context()
    macro_score = float(ctx["macro_score"])

    code_num = symbol.replace(".KL", "").strip()
    name_tokens = [tok.lower() for tok in re.split(r"[\s\-/&]+", name) if len(tok) >= 3]
    sector_tokens = [tok.lower() for tok in re.split(r"[\s\-/&]+", sector) if len(tok) >= 4]

    matched: list[dict[str, Any]] = []
    for h in ctx["headlines"]:
        t_low = h["title"].lower()
        if (code_num.isdigit() and code_num in t_low) or any(tok in t_low for tok in name_tokens[:2]):
            matched.append(h)

    if fetch_specific and not symbol.startswith("^"):
        now_ts = time.time()
        with _news_lock:
            cached = _stock_news_cache.get(symbol)
        if cached and (now_ts - cached[0]) < NEWS_TTL_SECONDS:
            specific = cached[1]
        else:
            q_name = name_tokens[0] if name_tokens else code_num
            specific = _fetch_google_news_rss(f"{q_name} Bursa Malaysia", limit=6)
            with _news_lock:
                _stock_news_cache[symbol] = (now_ts, specific)
        seen_titles = {m["title"] for m in matched}
        for s_item in specific:
            if s_item["title"] not in seen_titles:
                matched.append(s_item)
                seen_titles.add(s_item["title"])

    # Also match sector headlines lightly if no company-specific news found
    if not matched and sector_tokens:
        for h in ctx["headlines"]:
            t_low = h["title"].lower()
            if any(tok in t_low for tok in sector_tokens[:2]):
                matched.append(h)
                if len(matched) >= 4:
                    break

    if matched:
        stock_scores = [m["score"] for m in matched]
        stock_sent = float(np.mean(stock_scores))
        combined = 0.80 * stock_sent + 0.20 * macro_score
    else:
        combined = macro_score

    combined_100 = round(combined * 100.0, 1)
    label = "利好" if combined > 0.08 else ("利空" if combined < -0.08 else "中性")

    return {
        "score": round(combined, 3),
        "score_100": combined_100,
        "label": label,
        "macro_score_100": ctx["macro_score_100"],
        "macro_label": ctx["macro_label"],
        "matched_count": len(matched),
        "ai_powered": False,
        "ai_reason": "",
        "headlines": (matched if matched else ctx["headlines"])[:5],
    }


def batch_analyze_news_with_gemini(
    candidates_news: dict[str, dict[str, Any]],
    calibration_feedback: str = "",
) -> dict[str, dict[str, Any]]:
    """Use Gemini AI to judge BUY/HOLD/SELL, 7-day up probability, and expected return % from quant analysis + news."""
    api_key = os.environ.get("GEMINI_API_KEY", "") or GEMINI_API_KEY
    if not api_key or not candidates_news:
        return {}

    lines: list[str] = []
    for sym, info in candidates_news.items():
        titles = [h["title"] for h in (info.get("headlines") or [])[:4]]
        q = info.get("quant") or {}
        q_str = (
            f"price={q.get('price', '--')}, today={q.get('change_pct', '--')}%, "
            f"vol_ratio={q.get('volume_ratio', '--')}x, ret5d={q.get('ret_5d', '--')}%, "
            f"ret20d={q.get('ret_20d', '--')}%, rsi14={q.get('rsi_14', '--')}, "
            f"quant_prob_up_7d={q.get('prob_up_7d', '--')}%, quant_exp_ret_7d={q.get('exp_ret_7d', '--')}%, "
            f"bt_win={q.get('bt_win_rate', '--')}%, quant_days={q.get('predicted_up_days', '--')}d"
        )
        news_str = " | ".join(titles) if titles else "No recent company headlines"
        lines.append(f"- {sym} ({info.get('name', sym)}) [{q_str}] News: {news_str}")
    if not lines:
        return {}

    fb_block = f"{calibration_feedback}\n" if calibration_feedback else ""
    prompt = (
        "You are an autonomous Bursa Malaysia AI portfolio manager. All market data has been fetched and "
        "quantitatively analyzed above. Now review each candidate's quantitative metrics, today's move (today%), "
        "volume ratio, AND recent news headlines to make the final BUY/HOLD/SELL decision and forecast.\n"
        f"{fb_block}"
        "Important rules:\n"
        "1. Do NOT recommend BUY on stocks falling today (today < 0%) with weak volume, or stocks with negative news.\n"
        "2. Anchor your forecast realistically near quant_prob_up_7d and quant_exp_ret_7d, adjusting for news & setup.\n"
        "Return ONLY valid JSON mapping each symbol to an object with:\n"
        '  "action": "BUY" | "HOLD" | "SELL";\n'
        '  "prob_up_7d": number (5.0 to 92.0) — your judged 7-day upside probability %;\n'
        '  "expected_return_7d": number (-20.0 to +25.0) — your judged 7-day expected return % (positive for gains, negative for drops);\n'
        '  "predicted_up_days": integer (2 to 7) — optimal holding/upside trading days;\n'
        '  "today_dir": "UP" | "DOWN" — pre-market/intraday judgment for TODAY\'s direction;\n'
        '  "today_prob_up": number (10.0 to 90.0) — probability % that TODAY closes higher;\n'
        '  "today_exp_ret": number (-8.0 to +8.0) — expected % move for TODAY;\n'
        '  "score": integer (-100 to +100) — news & catalyst conviction score;\n'
        '  "reason": concise Chinese summary <= 16 chars.\n\n'
        "Analyzed Candidates:\n" + "\n".join(lines)
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    for model_name in ("gemini-4-hydrogen", "gemini-3.5-flash-lite"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = None
            for attempt, delay in enumerate((3, 6, 0), start=1):
                resp = _http_session.post(url, json=payload, timeout=90)
                if resp.status_code not in (429, 500, 502, 503, 504):
                    break
                if delay > 0:
                    logger.warning("Gemini model %s returned HTTP %s (attempt %d/3), retrying in %ds...", model_name, resp.status_code, attempt, delay)
                    time.sleep(delay)
            if resp is None or resp.status_code != 200:
                code = resp.status_code if resp is not None else "None"
                logger.warning("Gemini API (%s) failed with HTTP %s.", model_name, code)
                continue
            data = resp.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            if not text:
                continue
            parsed = json.loads(text)
            out: dict[str, dict[str, Any]] = {}
            if isinstance(parsed, dict):
                for sym, val in parsed.items():
                    if isinstance(val, dict) and "score" in val:
                        s_val = float(max(-100.0, min(100.0, float(val["score"]))))
                        act = str(val.get("action", "HOLD")).strip().upper()
                        if act not in ("BUY", "HOLD", "SELL"):
                            act = "BUY" if s_val >= 15 else ("SELL" if s_val <= -15 else "HOLD")
                        q_ctx = (candidates_news.get(sym) or {}).get("quant") or {}
                        base_p7 = float(q_ctx.get("prob_up_7d", 50.0) or 50.0)
                        base_ret = float(q_ctx.get("exp_ret_7d", 0.0) or 0.0)
                        base_days = int(q_ctx.get("predicted_up_days", 4) or 4)
                        p7_val = float(val.get("prob_up_7d", base_p7))
                        ret_val = float(val.get("expected_return_7d", base_ret))
                        days_val = int(round(float(val.get("predicted_up_days", base_days))))
                        t_prob = float(val.get("today_prob_up", 55.0 if act == "BUY" else (42.0 if act == "SELL" else 50.0)))
                        t_prob = round(max(10.0, min(90.0, t_prob)), 1)
                        # Ensure direction and probability never contradict each other
                        t_dir = "UP" if t_prob >= 50.0 else "DOWN"
                        t_ret = float(val.get("today_exp_ret", 0.5 if t_dir == "UP" else -0.5))
                        t_ret = round(max(-8.0, min(8.0, t_ret)), 2)
                        out[sym] = {
                            "action": act,
                            "prob_up_7d": round(max(5.0, min(92.0, p7_val)), 1),
                            "expected_return_7d": round(max(-20.0, min(25.0, ret_val)), 2),
                            "predicted_up_days": max(2, min(7, days_val)),
                            "today_dir": t_dir,
                            "today_prob_up": t_prob,
                            "today_exp_ret": t_ret,
                            "score": round(s_val / 100.0, 3),
                            "score_100": round(s_val, 1),
                            "reason": str(val.get("reason", ""))[:30],
                        }
            logger.info("Gemini AI (%s) trade & return judgment succeeded for %d stocks.", model_name, len(out))
            return out
        except Exception as exc:
            logger.warning("Gemini batch news analysis (%s) failed: %s", model_name, exc)
    return {}


def deep_analyze_custom_stocks_with_gemini(
    custom_items: dict[str, dict[str, Any]],
    macro_news_ctx: dict[str, Any],
    calibration_feedback: str = "",
) -> dict[str, dict[str, Any]]:
    """Deeply analyze user custom stocks using Bursa macro news, company headlines, and quant setup,
    including how many trading days the up/down move is expected to sustain."""
    api_key = os.environ.get("GEMINI_API_KEY", "") or GEMINI_API_KEY
    if not api_key or not custom_items:
        return {}

    macro_titles = [h.get("title", "") for h in (macro_news_ctx.get("headlines") or [])[:8] if h.get("title")]
    macro_block = (
        f"Bursa Macro Sentiment: {macro_news_ctx.get('macro_label', '中性')} "
        f"({macro_news_ctx.get('macro_score_100', 0)})\n"
        "Macro Market Headlines:\n- " + "\n- ".join(macro_titles)
        if macro_titles
        else "Macro Market Headlines: None available"
    )

    stock_blocks: list[str] = []
    for sym, info in custom_items.items():
        titles = [h["title"] for h in (info.get("headlines") or [])[:6]]
        q = info.get("quant") or {}
        q_str = (
            f"price={q.get('price', '--')}, today={q.get('change_pct', '--')}%, "
            f"vol_ratio={q.get('volume_ratio', '--')}x, ret5d={q.get('ret_5d', '--')}%, "
            f"ret20d={q.get('ret_20d', '--')}%, rsi14={q.get('rsi_14', '--')}, "
            f"quant_prob_up_7d={q.get('prob_up_7d', '--')}%, quant_exp_ret_7d={q.get('exp_ret_7d', '--')}%, "
            f"bt_win={q.get('bt_win_rate', '--')}%, quant_days={q.get('predicted_up_days', '--')}d"
        )
        news_str = " | ".join(titles) if titles else "No recent company-specific headlines"
        stock_blocks.append(f"- {sym} ({info.get('name', sym)}) [{q_str}]\n  Company News: {news_str}")

    fb_block = f"{calibration_feedback}\n" if calibration_feedback else ""
    prompt = (
        "You are a senior Bursa Malaysia equity strategist. Perform a DEEP analysis on each user-tracked stock below, "
        "combining the macro Bursa market news, the stock's specific news headlines, and its quantitative technical trend.\n"
        "Do NOT only predict today's direction — explicitly determine how many trading days (1 to 10) the up or down move "
        "is expected to sustain based on the news catalysts and market environment.\n"
        f"{fb_block}"
        "Important consistency rule: today_dir MUST match sustain_dir (if sustain_dir is \"涨\", today_dir MUST be \"UP\" and sustain_exp_ret > 0; if sustain_dir is \"跌\", today_dir MUST be \"DOWN\" and sustain_exp_ret < 0).\n\n"
        f"{macro_block}\n\n"
        "User Watchlist Stocks:\n" + "\n".join(stock_blocks) + "\n\n"
        "Return ONLY valid JSON mapping each symbol to an object with:\n"
        '  "today_dir": "UP" | "DOWN" (pre-market/today direction);\n'
        '  "today_prob_up": number (10.0 to 90.0, probability % today closes higher);\n'
        '  "today_exp_ret": number (-8.0 to +8.0, expected % move today);\n'
        '  "sustain_dir": "涨" | "跌" (primary multi-day trend direction driven by news & setup);\n'
        '  "sustain_days": integer (1 to 10, how many trading days this up/down move is expected to last);\n'
        '  "sustain_exp_ret": number (-25.0 to +30.0, expected cumulative % move over sustain_days);\n'
        '  "action": "加仓/买入" | "继续持有" | "逢高减仓" | "观望";\n'
        '  "deep_summary": concise Chinese analysis (<= 70 chars) citing the key market/company news reason and why the move lasts sustain_days days.\n'
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.15,
            "responseMimeType": "application/json",
        },
    }

    for model_name in ("gemini-4-hydrogen", "gemini-3.5-flash-lite"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = None
            for attempt, delay in enumerate((3, 6, 0), start=1):
                resp = _http_session.post(url, json=payload, timeout=90)
                if resp.status_code not in (429, 500, 502, 503, 504):
                    break
                if delay > 0:
                    logger.warning("Gemini deep custom (%s) HTTP %s (attempt %d/3), retrying in %ds...", model_name, resp.status_code, attempt, delay)
                    time.sleep(delay)
            if resp is None or resp.status_code != 200:
                continue
            data = resp.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            if not text:
                continue
            parsed = json.loads(text)
            out: dict[str, dict[str, Any]] = {}
            if isinstance(parsed, dict):
                for sym, val in parsed.items():
                    if not isinstance(val, dict):
                        continue
                    t_prob = round(max(10.0, min(90.0, float(val.get("today_prob_up", 50.0)))), 1)
                    t_dir = str(val.get("today_dir", "UP" if t_prob >= 50.0 else "DOWN")).strip().upper()
                    if t_dir not in ("UP", "DOWN"):
                        t_dir = "UP" if t_prob >= 50.0 else "DOWN"
                    t_ret = round(max(-8.0, min(8.0, float(val.get("today_exp_ret", 0.5 if t_dir == "UP" else -0.5)))), 2)
                    if t_dir == "UP" and t_ret < 0:
                        t_ret = abs(t_ret)
                    elif t_dir == "DOWN" and t_ret > 0:
                        t_ret = -abs(t_ret)
                    # Keep multi-day sustain_dir strictly aligned with today_dir so UI never contradicts itself
                    s_dir = "涨" if t_dir == "UP" else "跌"
                    s_days = max(1, min(10, int(round(float(val.get("sustain_days", 3))))))
                    s_ret = round(max(-25.0, min(30.0, float(val.get("sustain_exp_ret", 2.0 if s_dir == "涨" else -2.0)))), 2)
                    if s_dir == "涨" and s_ret <= 0:
                        s_ret = round(max(1.0, abs(s_ret)), 2)
                    elif s_dir == "跌" and s_ret >= 0:
                        s_ret = round(-max(1.0, abs(s_ret)), 2)
                    act = str(val.get("action", "继续持有" if s_dir == "涨" else "观望")).strip()
                    out[sym] = {
                        "today_dir": t_dir,
                        "today_prob_up": t_prob,
                        "today_exp_ret": t_ret,
                        "sustain_dir": s_dir,
                        "sustain_days": s_days,
                        "sustain_exp_ret": s_ret,
                        "action": act[:12],
                        "deep_summary": str(val.get("deep_summary", ""))[:100],
                        "model": model_name,
                    }
            if out:
                logger.info("Gemini AI (%s) deep custom analysis succeeded for %d user stocks.", model_name, len(out))
                return out
        except Exception as exc:
            logger.warning("Gemini deep custom analysis (%s) failed: %s", model_name, exc)
    return {}


def normalize_symbol(raw_symbol: str) -> str:
    """Normalize user-entered Bursa Malaysia ticker symbol."""
    sym = raw_symbol.strip().upper()
    if not sym:
        return ""
    if sym.startswith("^") or sym.endswith(".KL"):
        return sym
    if sym.isdigit() and len(sym) == 4:
        return f"{sym}.KL"
    return f"{sym}.KL"


def get_bursa_market_status(now_myt: datetime | None = None) -> dict[str, Any]:
    """Return Bursa Malaysia trading session status in MYT (UTC+8)."""
    now = now_myt or datetime.now(MYT)
    weekday = now.weekday()
    hhmm = now.hour * 100 + now.minute

    if weekday >= 5:
        status = "休市 (周末)"
        is_open = False
    elif 900 <= hhmm < 1230:
        status = "交易中 (早盘 09:00-12:30 MYT)"
        is_open = True
    elif 1230 <= hhmm < 1430:
        status = "午间休市 (12:30-14:30 MYT)"
        is_open = False
    elif 1430 <= hhmm <= 1700:
        status = "交易中 (午盘 14:30-17:00 MYT)"
        is_open = True
    else:
        status = "盘后休市 (交易时段 09:00-12:30, 14:30-17:00 MYT)"
        is_open = False

    return {
        "status_text": status,
        "is_open": is_open,
        "server_time_myt": now.strftime("%Y-%m-%d %H:%M:%S MYT"),
        "delay_note": "免费行情数据源通常存在约 15 分钟延迟",
    }


def _safe_float(val: Any, decimals: int = 4) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, decimals)
    except (TypeError, ValueError):
        return None


def _parse_number(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("%", "").strip()
    if not cleaned or cleaned in ("-", "N/A", "nan"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def get_bursa_universe(force: bool = False) -> list[dict[str, Any]]:
    """Fetch full Bursa Malaysia listed stocks directory (~1,100+ stocks) from KLSE Screener."""
    global _universe_cache
    now_ts = time.time()
    with _universe_lock:
        if not force and _universe_cache and (now_ts - _universe_cache[0]) < UNIVERSE_TTL_SECONDS:
            return _universe_cache[1]

    universe: list[dict[str, Any]] = [FALLBACK_WATCHLIST[0]]  # Always include ^KLSE benchmark
    try:
        resp = _http_session.get("https://www.klsescreener.com/v2/screener/quote_results", timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        rows = soup.select("table tr.list")

        parsed_items: list[dict[str, Any]] = []
        seen = {"^KLSE"}
        for row in rows:
            tds = row.find_all("td")
            if len(tds) < 13:
                continue
            name_raw = tds[0].get_text(" ", strip=True)
            code_raw = tds[1].get_text(" ", strip=True)
            sector_raw = tds[2].get_text(" ", strip=True)
            vol_raw = _parse_number(tds[7].get_text(" ", strip=True)) or 0.0
            pe_raw = _parse_number(tds[11].get_text(" ", strip=True))
            dy_raw = _parse_number(tds[12].get_text(" ", strip=True))

            if not code_raw or not code_raw.isdigit():
                continue
            sym = f"{code_raw.zfill(4)}.KL"
            if sym in seen:
                continue
            seen.add(sym)

            # Clean sector label (take first segment before comma)
            sector = sector_raw.split(",")[0].strip() if sector_raw else "马股标的"
            name_clean = name_raw.replace("[s]", "").strip()

            item = {
                "symbol": sym,
                "name": name_clean or sym,
                "sector": sector,
                "pe_ratio": _safe_float(pe_raw, 2) if (pe_raw is not None and pe_raw > 0) else None,
                "dividend_yield": _safe_float(dy_raw, 2) if (dy_raw is not None and dy_raw > 0) else None,
                "klse_vol": vol_raw,
            }
            parsed_items.append(item)
            SYMBOL_META[sym] = {
                "name": item["name"],
                "sector": item["sector"],
                "pe_ratio": item["pe_ratio"],
                "dividend_yield": item["dividend_yield"],
            }

        # Sort by trading volume descending so most active/liquid stocks are scanned first
        parsed_items.sort(key=lambda x: x["klse_vol"], reverse=True)
        universe.extend(parsed_items)
        logger.info("Loaded full Bursa Malaysia universe: %d listed instruments.", len(universe))
    except Exception as exc:
        logger.warning("Failed to fetch full Bursa universe, using fallback list: %s", exc)
        universe = list(FALLBACK_WATCHLIST)

    with _universe_lock:
        _universe_cache = (now_ts, universe)
    return universe


def _compute_rsi(series: pd.Series, period: int = 14) -> float:
    if len(series) < period + 1:
        return 50.0
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    last_gain = float(gain.iloc[-1]) if not pd.isna(gain.iloc[-1]) else 0.0
    last_loss = float(loss.iloc[-1]) if not pd.isna(loss.iloc[-1]) else 0.0
    if last_loss == 0:
        return 75.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def _fetch_chart_via_yahoo_api(symbol: str) -> tuple[pd.DataFrame, dict[str, Any], float]:
    """Fetch 1y daily OHLCV and dividend events directly via pooled Yahoo chart endpoint."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1y&interval=1d&events=div"
    resp = _http_session.get(url, timeout=10)
    if resp.status_code != 200:
        raise ValueError(f"{symbol} HTTP {resp.status_code}")

    data = resp.json()
    chart = data.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"{symbol}: {chart['error'].get('description', 'API error')}")

    results = chart.get("result") or []
    if not results:
        raise ValueError(f"无法获取 {symbol} 的历史行情数据")

    res0 = results[0]
    meta = res0.get("meta") or {}
    timestamps = res0.get("timestamp") or []
    indicators = res0.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0]

    if not timestamps or not quotes.get("close"):
        raise ValueError(f"{symbol} 无有效收盘价数据")

    df = pd.DataFrame(
        {
            "Open": quotes.get("open"),
            "High": quotes.get("high"),
            "Low": quotes.get("low"),
            "Close": quotes.get("close"),
            "Volume": quotes.get("volume"),
        },
        index=pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(MYT),
    )
    df = df.dropna(subset=["Close"]).copy()

    # Sum trailing 12-month dividends & extract ex-dividend dates if available
    div_events = ((res0.get("events") or {}).get("dividends") or {})
    parsed_divs: list[tuple[Any, float]] = []
    for k, ev in div_events.items():
        amt = float(ev.get("amount", 0) or 0)
        if amt <= 0:
            continue
        ts_val = int(ev.get("date") or k)
        dt_val = datetime.fromtimestamp(ts_val, tz=MYT).date()
        parsed_divs.append((dt_val, amt))
    parsed_divs.sort(key=lambda x: x[0])
    trailing_divs = sum(amt for _, amt in parsed_divs)
    meta["_parsed_divs"] = parsed_divs

    return df, meta, trailing_divs


def _fetch_raw_stock(symbol: str, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch 1y daily OHLCV and fundamentals with in-memory cache."""
    now_ts = time.time()
    if not force_refresh:
        with _cache_lock:
            cached = _stock_cache.get(symbol)
            if cached and (now_ts - cached[0]) < CACHE_TTL_SECONDS:
                return cached[1]

    hist_1y, yf_meta, trailing_divs = _fetch_chart_via_yahoo_api(symbol)
    if len(hist_1y) < 15:
        raise ValueError(f"{symbol} 历史交易日数据不足（仅 {len(hist_1y)} 条）。")

    hist_1y["MA5"] = hist_1y["Close"].rolling(window=5).mean()
    hist_1y["MA20"] = hist_1y["Close"].rolling(window=20).mean()
    hist_1y["MA60"] = hist_1y["Close"].rolling(window=60).mean()
    hist = hist_1y.tail(130).copy()

    meta = SYMBOL_META.get(symbol, {})
    display_name = meta.get("name") or yf_meta.get("shortName") or yf_meta.get("longName") or symbol
    sector = meta.get("sector") or "马股标的"

    latest_close = float(hist["Close"].iloc[-1])
    prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else latest_close
    change_pct = ((latest_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    volumes = hist["Volume"].fillna(0).astype(float)
    latest_vol = float(volumes.iloc[-1])
    avg_vol_20 = float(volumes.tail(20).mean()) if len(volumes) >= 5 else latest_vol
    volume_ratio = (latest_vol / avg_vol_20) if avg_vol_20 > 0 else 1.0

    pe_ratio = meta.get("pe_ratio")
    div_yield = meta.get("dividend_yield")
    if div_yield is None and trailing_divs > 0 and latest_close > 0:
        div_yield = round((trailing_divs / latest_close) * 100.0, 2)

    # Compute ex-dividend (除权日) proximity metadata
    today_myt_date = datetime.now(MYT).date()
    parsed_divs = yf_meta.get("_parsed_divs") or []
    past_divs = [(d, a) for d, a in parsed_divs if d <= today_myt_date]
    future_divs = [(d, a) for d, a in parsed_divs if d > today_myt_date]
    days_since_ex: int | None = None
    days_to_ex: int | None = None
    last_ex_date_str: str | None = None
    next_ex_date_str: str | None = None
    last_div_yield_pct = 0.0

    if past_divs:
        last_ex_dt, last_ex_amt = past_divs[-1]
        last_ex_date_str = last_ex_dt.strftime("%Y-%m-%d")
        days_since_ex = (today_myt_date - last_ex_dt).days
        if latest_close > 0:
            last_div_yield_pct = round((last_ex_amt / latest_close) * 100.0, 2)

    if future_divs:
        next_ex_dt, next_ex_amt = future_divs[0]
        next_ex_date_str = next_ex_dt.strftime("%Y-%m-%d")
        days_to_ex = (next_ex_dt - today_myt_date).days
        if latest_close > 0:
            last_div_yield_pct = max(last_div_yield_pct, round((next_ex_amt / latest_close) * 100.0, 2))
    elif len(past_divs) >= 2:
        gaps = [(past_divs[i][0] - past_divs[i - 1][0]).days for i in range(1, len(past_divs))]
        avg_cycle = sum(gaps) / len(gaps)
        if 60 <= avg_cycle <= 380:
            est_next = past_divs[-1][0] + timedelta(days=round(avg_cycle))
            next_ex_date_str = est_next.strftime("%Y-%m-%d")
            days_to_ex = (est_next - today_myt_date).days
    elif len(past_divs) == 1 and days_since_ex is not None and days_since_ex >= 330:
        est_next = past_divs[-1][0] + timedelta(days=365)
        next_ex_date_str = est_next.strftime("%Y-%m-%d")
        days_to_ex = (est_next - today_myt_date).days

    currency = yf_meta.get("currency") or ("pts" if symbol.startswith("^") else "MYR")

    records: list[dict[str, Any]] = []
    for idx, row in hist.iterrows():
        dt_str = idx.strftime("%Y-%m-%d")
        records.append(
            {
                "date": dt_str,
                "open": _safe_float(row["Open"], 4),
                "high": _safe_float(row["High"], 4),
                "low": _safe_float(row["Low"], 4),
                "close": _safe_float(row["Close"], 4),
                "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
                "ma5": _safe_float(row["MA5"], 4),
                "ma20": _safe_float(row["MA20"], 4),
                "ma60": _safe_float(row["MA60"], 4),
            }
        )

    last_bar_date = records[-1]["date"]
    rsi_14 = _compute_rsi(hist["Close"], 14)

    closes_arr = hist["Close"].to_numpy(dtype=float)
    ret_20d = ((closes_arr[-1] - closes_arr[-min(21, len(closes_arr))]) / max(closes_arr[-min(21, len(closes_arr))], 1e-6)) * 100.0
    last_bar = records[-1]
    bar_range = max((last_bar["high"] or latest_close) - (last_bar["low"] or latest_close), 1e-6)
    body_top = max(last_bar["open"] or latest_close, last_bar["close"] or latest_close)
    upper_wick_ratio = round(max(0.0, ((last_bar["high"] or latest_close) - body_top) / bar_range), 2)

    payload = {
        "symbol": symbol,
        "name": display_name,
        "sector": sector,
        "currency": currency,
        "price": round(latest_close, 4),
        "prev_close": round(prev_close, 4),
        "change_pct": round(change_pct, 2),
        "volume": int(latest_vol),
        "avg_vol_20": int(avg_vol_20),
        "volume_ratio": round(volume_ratio, 2),
        "pe_ratio": pe_ratio,
        "dividend_yield": div_yield,
        "ex_div_info": {
            "last_ex_date": last_ex_date_str,
            "days_since_ex": days_since_ex,
            "next_ex_date_est": next_ex_date_str,
            "days_to_ex": days_to_ex,
            "last_div_yield_pct": last_div_yield_pct,
        },
        "rsi_14": round(rsi_14, 1),
        "ret_20d": round(float(ret_20d), 2),
        "upper_wick_ratio": upper_wick_ratio,
        "last_bar_date": last_bar_date,
        "fetched_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M:%S MYT"),
        "history": records,
        "_close_series": closes_arr,
        "_close_series_1y": hist_1y["Close"].to_numpy(dtype=float),
        "_ma5": _safe_float(hist["MA5"].iloc[-1], 4),
        "_ma20": _safe_float(hist["MA20"].iloc[-1], 4),
        "_ma60": _safe_float(hist["MA60"].iloc[-1], 4),
    }

    with _cache_lock:
        _stock_cache[symbol] = (now_ts, payload)

    return payload


def run_forecast_model(
    close_prices: np.ndarray,
    symbol: str,
    horizon_days: int = 30,
    trend_adj_pct: float = 0.0,
    vol_mult: float = 1.0,
    n_paths: int = 200,
    news_sentiment: float = 0.0,
) -> dict[str, Any]:
    """Combine Ridge regression trend extrapolation with Monte Carlo GBM simulation."""
    s0 = float(close_prices[-1])
    log_prices = np.log(np.maximum(close_prices, 1e-6))
    daily_log_returns = np.diff(log_prices)

    hist_sigma = float(np.std(daily_log_returns, ddof=1)) if len(daily_log_returns) > 2 else 0.015
    hist_sigma = max(hist_sigma, 0.004)
    adj_sigma = hist_sigma * max(0.2, min(3.5, vol_mult))

    # Short-term 20-day Ridge slope + Medium-term 45-day Ridge trend
    win_med = min(45, len(log_prices))
    y_med = log_prices[-win_med:]
    x_med = np.arange(win_med, dtype=float).reshape(-1, 1)
    ridge_med = Ridge(alpha=10.0)
    ridge_med.fit(np.hstack([x_med, (x_med / max(win_med, 1)) ** 2]), y_med)
    fut_med = np.arange(win_med, win_med + horizon_days, dtype=float).reshape(-1, 1)
    med_preds = ridge_med.predict(np.hstack([fut_med, (fut_med / max(win_med, 1)) ** 2]))
    med_daily_drift = float((med_preds[-1] - y_med[-1]) / max(horizon_days, 1))

    win_short = min(20, len(log_prices))
    y_short = log_prices[-win_short:]
    x_short = np.arange(win_short, dtype=float).reshape(-1, 1)
    ridge_short = Ridge(alpha=4.0)
    ridge_short.fit(x_short, y_short)
    short_daily_drift = float(ridge_short.coef_[0])

    ridge_daily_drift = float(np.clip(0.65 * short_daily_drift + 0.35 * med_daily_drift, -0.015, 0.015))

    hist_daily_drift = float(np.mean(daily_log_returns[-20:])) if len(daily_log_returns) > 0 else 0.0
    hist_daily_drift = float(np.clip(hist_daily_drift, -0.010, 0.010))

    # Moving average regime alignment boost & overextension bias penalty
    ma5_val = float(np.mean(close_prices[-min(5, len(close_prices)):]))
    ma20_val = float(np.mean(close_prices[-min(20, len(close_prices)):]))
    bias_ma20 = ((s0 - ma20_val) / max(ma20_val, 1e-6)) * 100.0
    ma_boost = 0.0
    if s0 > ma5_val > ma20_val:
        ma_boost = 0.003
    elif s0 < ma5_val < ma20_val:
        ma_boost = -0.003

    # Anti-chasing mean-reversion drag if stretched >8% above MA20
    bias_drag = -max(0.0, bias_ma20 - 8.0) * 0.0008

    news_daily_drift = float(np.clip(news_sentiment, -1.0, 1.0)) * 0.008
    base_daily_drift = (0.60 * ridge_daily_drift + 0.40 * hist_daily_drift) + ma_boost + bias_drag + news_daily_drift
    sandbox_daily_drift = (trend_adj_pct / 100.0) / 252.0

    # Gentle RSI-aware decay so strong trends sustain 75-90% probability while peaking across 2-7 days
    rsi_now = _compute_rsi(pd.Series(close_prices), 14)
    if rsi_now >= 72:
        tau_days = 4.5
    elif rsi_now >= 60:
        tau_days = 6.5
    elif rsi_now >= 45:
        tau_days = 9.0
    else:
        tau_days = 5.5

    t_steps = np.arange(1, horizon_days + 1, dtype=float)
    decay_weights = np.exp(-(t_steps - 1.0) / tau_days)
    daily_drift_curve = (base_daily_drift * decay_weights) + sandbox_daily_drift

    seed = abs(hash((symbol, round(trend_adj_pct, 2), round(vol_mult, 2)))) % (2**32)
    rng = np.random.default_rng(seed)

    shocks = rng.normal(loc=0.0, scale=1.0, size=(n_paths, horizon_days))
    drift_term = daily_drift_curve.reshape(1, -1) - 0.5 * (adj_sigma ** 2)
    step_returns = drift_term + adj_sigma * shocks
    cum_log_returns = np.cumsum(step_returns, axis=1)
    paths = s0 * np.exp(cum_log_returns)

    p10_arr = np.percentile(paths, 10, axis=0)
    p50_arr = np.percentile(paths, 50, axis=0)
    p90_arr = np.percentile(paths, 90, axis=0)

    future_dates: list[str] = []
    cur_dt = datetime.now(MYT).date()
    while len(future_dates) < horizon_days:
        cur_dt += timedelta(days=1)
        if cur_dt.weekday() < 5:
            future_dates.append(cur_dt.strftime("%Y-%m-%d"))

    series = []
    for i in range(horizon_days):
        series.append(
            {
                "date": future_dates[i],
                "median": round(float(p50_arr[i]), 4),
                "p10": round(float(p10_arr[i]), 4),
                "p90": round(float(p90_arr[i]), 4),
            }
        )

    horizons_summary: dict[str, dict[str, Any]] = {}
    for h in (1, 7, 14, 30):
        idx = min(h, horizon_days) - 1
        end_prices = paths[:, idx]
        prob_up = float(np.mean(end_prices > s0) * 100.0)
        med = float(p50_arr[idx])
        p10 = float(p10_arr[idx])
        p75 = float(np.percentile(end_prices, 75))
        p90 = float(p90_arr[idx])
        exp_ret = (med - s0) / s0 * 100.0
        horizons_summary[str(h)] = {
            "days": h,
            "prob_up": round(prob_up, 1),
            "median_price": round(med, 4),
            "expected_return_pct": round(exp_ret, 2),
            "p10_price": round(p10, 4),
            "p75_price": round(p75, 4),
            "p90_price": round(p90, 4),
        }

    # Determine optimal swing exit day within 2..7 days (when P65 reaches target or RSI-adjusted momentum peaks)
    win_7 = min(7, horizon_days)
    p50_7d = p50_arr[:win_7]
    p65_7d = np.percentile(paths[:, :win_7], 65, axis=0)
    raw_peak_idx = int(np.argmax(p50_7d))
    target_7d_ref = max(s0 * 1.02, float(p65_7d[win_7 - 1]) * 0.985)

    # First day in 2..7 where P65 hits target, capped by RSI overboughtness (hotter RSI -> earlier exit)
    hit_indices = [i for i in range(1, win_7) if float(p65_7d[i]) >= target_7d_ref]
    if hit_indices:
        peak_idx = hit_indices[0]
    else:
        peak_idx = raw_peak_idx

    if rsi_now >= 68 and peak_idx >= 3:
        peak_idx = min(peak_idx, 3)
    elif rsi_now >= 60 and peak_idx >= 5:
        peak_idx = min(peak_idx, 4)

    peak_day = peak_idx + 1
    peak_date = future_dates[peak_idx]
    peak_price = round(float(p50_7d[peak_idx]), 4)
    peak_gain_pct = round((peak_price - s0) / s0 * 100.0, 2)

    return {
        "n_paths": n_paths,
        "daily_volatility_pct": round(adj_sigma * 100.0, 2),
        "annualized_volatility_pct": round(adj_sigma * math.sqrt(252) * 100.0, 2),
        "ridge_daily_drift_pct": round(ridge_daily_drift * 100.0, 3),
        "news_daily_drift_pct": round(news_daily_drift * 100.0, 3),
        "peak_day": peak_day,
        "peak_date": peak_date,
        "peak_price": peak_price,
        "peak_gain_pct": peak_gain_pct,
        "series": series,
        "horizons": horizons_summary,
    }


def compute_potential_score(stock_data: dict[str, Any], forecast: dict[str, Any]) -> dict[str, Any]:
    """Compute 0-100 multi-factor potential score."""
    price = stock_data["price"]
    ma5 = stock_data["_ma5"]
    ma20 = stock_data["_ma20"]
    ma60 = stock_data["_ma60"]
    vol_ratio = stock_data["volume_ratio"]
    rsi_14 = stock_data["rsi_14"]
    closes = stock_data["_close_series"]

    ma_score = 0.0
    if ma5 and price > ma5:
        ma_score += 7.0
    if ma20 and price > ma20:
        ma_score += 8.0
    if ma60 and price > ma60:
        ma_score += 5.0
    if ma5 and ma20 and ma5 > ma20:
        ma_score += 5.0

    vol_score = float(np.clip((vol_ratio - 0.5) / 1.7 * 20.0, 2.0, 20.0))

    ret_20d = ((closes[-1] - closes[-min(21, len(closes))]) / closes[-min(21, len(closes))]) * 100.0
    ret_component = float(np.clip((ret_20d + 5.0) / 18.0 * 15.0, 0.0, 15.0))
    if 48 <= rsi_14 <= 68:
        rsi_component = 10.0
    elif 38 <= rsi_14 < 48 or 68 < rsi_14 <= 78:
        rsi_component = 6.5
    else:
        rsi_component = 3.0
    mom_score = ret_component + rsi_component

    h30 = forecast["horizons"]["30"]
    exp_ret_30 = h30["expected_return_pct"]
    prob_up_30 = h30["prob_up"]
    ret_model_pts = float(np.clip((exp_ret_30 + 3.0) / 12.0 * 18.0, 0.0, 18.0))
    prob_pts = float(np.clip((prob_up_30 - 35.0) / 40.0 * 12.0, 0.0, 12.0))
    model_score = ret_model_pts + prob_pts

    total = round(min(100.0, max(0.0, ma_score + vol_score + mom_score + model_score)), 1)

    return {
        "total": total,
        "breakdown": {
            "ma_trend": round(ma_score, 1),
            "volume_surge": round(vol_score, 1),
            "momentum": round(mom_score, 1),
            "model_forecast": round(model_score, 1),
        },
    }


def compute_walk_forward_backtest(closes_1y: np.ndarray, horizon: int = 5) -> dict[str, Any]:
    """Walk-forward backtest over past 1-year daily prices to calibrate signal win-rate."""
    n = len(closes_1y)
    if n < 50:
        return {"bt_win_rate": 50.0, "bt_avg_ret": 0.0, "bt_samples": 0}

    wins = 0
    total = 0
    rets: list[float] = []
    # Step every 4 trading days from day 30 up to n - horizon - 1
    for t in range(30, n - horizon, 4):
        p_t = closes_1y[t]
        ma5_t = float(np.mean(closes_1y[t - 4 : t + 1]))
        ma20_t = float(np.mean(closes_1y[t - 19 : t + 1]))
        slope_20 = (p_t - closes_1y[t - 20]) / max(closes_1y[t - 20], 1e-6)
        # Check if bullish trend condition held at t
        if p_t >= ma5_t and ma5_t >= ma20_t and slope_20 > 0:
            fwd_ret = (closes_1y[t + horizon] - p_t) / max(p_t, 1e-6) * 100.0
            rets.append(float(fwd_ret))
            total += 1
            if fwd_ret > 0:
                wins += 1

    # Bayesian smoothing toward 50% prior (k=6 pseudo-observations) to avoid small-sample overfitting
    smoothed_win = ((wins + 3.0) / (total + 6.0)) * 100.0
    avg_ret = float(np.mean(rets)) if rets else 0.0
    return {
        "bt_win_rate": round(smoothed_win, 1),
        "bt_avg_ret": round(avg_ret, 2),
        "bt_samples": total,
    }


def compute_trade_signals(
    raw: dict[str, Any],
    forecast: dict[str, Any],
    score: dict[str, Any],
    news_info: dict[str, Any] | None = None,
    klse_ret_20d: float = 0.0,
) -> dict[str, Any]:
    """Compute pre-market bullish sell-timing targets and bearish risk signals."""
    price = float(raw["price"])
    rsi_14 = float(raw["rsi_14"])
    ma20 = raw["_ma20"]
    ma5 = raw["_ma5"]
    daily_vol = float(forecast["daily_volatility_pct"]) / 100.0
    news_score = float((news_info or {}).get("score", 0.0))

    closes_1y = raw.get("_close_series_1y", raw["_close_series"])
    bt = compute_walk_forward_backtest(closes_1y, horizon=5)

    ret_20d = float(raw.get("ret_20d", 0.0))
    alpha_20d = round(ret_20d - klse_ret_20d, 2)
    bias_ma20 = round(((price - ma20) / max(ma20, 1e-6)) * 100.0, 2) if ma20 else 0.0
    upper_wick = float(raw.get("upper_wick_ratio", 0.0))

    h1 = forecast["horizons"]["1"]
    h7 = forecast["horizons"]["7"]
    h14 = forecast["horizons"]["14"]

    mp = _load_model_params()
    prob_scale = float(mp.get("prob_scale", 1.0))
    prob_bias = float(mp.get("prob_bias", 0.0))
    drift_scale = float(mp.get("drift_scale", 1.0))
    peak_day_offset = int(mp.get("peak_day_offset", 0))

    prob_up_1d = float(h1["prob_up"])
    prob_down_1d = round(100.0 - prob_up_1d, 1)
    mc_prob_up_7d = float(h7["prob_up"])

    # Ex-dividend (除权日) factor
    ex_info = raw.get("ex_div_info") or {}
    days_to_ex = ex_info.get("days_to_ex")
    days_since_ex = ex_info.get("days_since_ex")
    ex_yield_pct = float(ex_info.get("last_div_yield_pct") or 0.0)
    ex_div_prob_adj = 0.0
    ex_div_status = ""
    if days_to_ex is not None and 2 <= int(days_to_ex) <= 7 and ex_yield_pct >= 0.8:
        ex_div_prob_adj = round(min(4.5, max(1.5, ex_yield_pct * 0.9)), 1)
        ex_div_status = f"除权前{int(days_to_ex)}天(抢权支撑)"
    elif ((days_since_ex is not None and 0 <= int(days_since_ex) <= 2) or (days_to_ex is not None and 0 <= int(days_to_ex) <= 1)) and ex_yield_pct >= 0.5:
        ex_div_prob_adj = round(-min(6.0, max(2.0, ex_yield_pct * 1.2)), 1)
        ex_div_status = "临近/刚过除权日(除权回调风险)"

    # Anti-chasing / overbought penalty to avoid buying at short-term peak (peak_day=0)
    ret_5d = 0.0
    if len(closes_1y) >= 6 and closes_1y[-6] > 0:
        ret_5d = ((float(closes_1y[-1]) - float(closes_1y[-6])) / float(closes_1y[-6])) * 100.0
    overbought_pen = 0.0
    if rsi_14 >= 68.0:
        overbought_pen += min(6.0, (rsi_14 - 66.0) * 0.6)
    if ret_5d >= 8.0:
        overbought_pen += min(5.0, (ret_5d - 7.0) * 0.5)
    if upper_wick >= 0.45:
        overbought_pen += 2.0

    # Calibrate 7-day probability with empirical backtest + ex-dividend + anti-chase + self-calibrated bias/scale
    raw_p7 = (0.72 * mc_prob_up_7d + 0.28 * bt["bt_win_rate"]) * prob_scale + prob_bias + ex_div_prob_adj - overbought_pen
    prob_up_7d = round(min(92.0, max(5.0, raw_p7)), 1)
    prob_down_7d = round(100.0 - prob_up_7d, 1)
    prob_up_14d = float(h14["prob_up"])

    raw_peak_day = int(forecast.get("peak_day", 1))
    predicted_up_days = max(2, min(7, raw_peak_day + peak_day_offset)) if raw_peak_day >= 2 else raw_peak_day
    peak_date = str(forecast.get("peak_date", ""))
    peak_price = float(forecast.get("peak_price", price))

    min_target = price * 1.02
    raw_target = max(min_target, peak_price, float(h7.get("p75_price", h7["p90_price"])))
    scaled_gain = max(0.02, ((raw_target - price) / max(price, 1e-6)) * drift_scale)
    target_sell_price = round(price * (1.0 + scaled_gain), 3)
    target_gain_pct = round((target_sell_price - price) / price * 100.0, 2)

    # Wider noise-resistant stop-loss (3.5% - 6.5%) to avoid premature shakeouts
    stop_pct = min(0.065, max(0.035, daily_vol * 2.5))
    stop_loss_price = round(price * (1.0 - stop_pct), 3)

    if predicted_up_days >= 2:
        sell_timing = (
            f"建议持有约 {predicted_up_days} 个交易日（至 {peak_date} 附近），"
            f"目标 {target_sell_price:.3f} (+{target_gain_pct}%) 自动止盈"
        )
    else:
        sell_timing = f"短线波动：建议观察是否站稳 {price:.3f}，跌破 {stop_loss_price:.3f} 止损"

    reasons: list[str] = []
    if news_score < -0.1:
        reasons.append(f"新闻情绪偏空({round(news_score*100,1)})")
    if ma20 and price < ma20:
        reasons.append("股价位于 MA20 下方")
    if ma5 and ma20 and ma5 < ma20:
        reasons.append("MA5 死叉 MA20")
    if h7["expected_return_pct"] < 0:
        reasons.append(f"7日模型预期 {h7['expected_return_pct']}%")
    if rsi_14 < 42:
        reasons.append(f"动能偏弱(RSI {rsi_14:.0f})")
    elif rsi_14 > 74:
        reasons.append(f"高位超买回调风险(RSI {rsi_14:.0f})")
    bearish_reason = " · ".join(reasons[:2]) if reasons else "短期下行概率占优，建议回避或逢高减仓"

    bullish_rank_score = round(
        prob_up_7d * float(mp.get("quant_prob_weight", 0.38))
        + prob_up_14d * 0.18
        + float(score["total"]) * 0.22
        + bt["bt_win_rate"] * float(mp.get("bt_win_weight", 0.14))
        + news_score * float(mp.get("news_weight", 18.0))
        + float(np.clip(alpha_20d, -10.0, 15.0)) * 0.40
        + ex_div_prob_adj * 0.5
        - overbought_pen * 0.8
        - max(0.0, bias_ma20 - 10.0) * 1.2,
        2,
    )
    bearish_rank_score = round(
        prob_down_7d * 0.42 + prob_down_1d * 0.33 + (100.0 - float(score["total"])) * 0.20 - news_score * 18.0,
        2,
    )

    return {
        "prob_up_1d": prob_up_1d,
        "prob_down_1d": prob_down_1d,
        "prob_up_7d": prob_up_7d,
        "prob_down_7d": prob_down_7d,
        "prob_up_14d": prob_up_14d,
        "bt_win_rate": bt["bt_win_rate"],
        "bt_avg_ret": bt["bt_avg_ret"],
        "bt_samples": bt["bt_samples"],
        "alpha_20d": alpha_20d,
        "bias_ma20": bias_ma20,
        "upper_wick_ratio": upper_wick,
        "ex_div_prob_adj": ex_div_prob_adj,
        "ex_div_status": ex_div_status,
        "predicted_up_days": predicted_up_days,
        "peak_date": peak_date,
        "expected_return_1d": h1["expected_return_pct"],
        "expected_return_7d": h7["expected_return_pct"],
        "p10_price_7d": round(float(h7["p10_price"]), 3),
        "target_sell_price": target_sell_price,
        "target_gain_pct": target_gain_pct,
        "stop_loss_price": stop_loss_price,
        "sell_timing": sell_timing,
        "bearish_reason": bearish_reason,
        "bullish_rank_score": bullish_rank_score,
        "bearish_rank_score": bearish_rank_score,
    }


def _build_summary_item(
    raw: dict[str, Any],
    forecast: dict[str, Any],
    score: dict[str, Any],
    news_info: dict[str, Any] | None = None,
    klse_ret_20d: float = 0.0,
) -> dict[str, Any]:
    h30 = forecast["horizons"]["30"]
    signals = compute_trade_signals(raw, forecast, score, news_info, klse_ret_20d=klse_ret_20d)
    return {
        "symbol": raw["symbol"],
        "name": raw["name"],
        "sector": raw["sector"],
        "currency": raw["currency"],
        "price": raw["price"],
        "change_pct": raw["change_pct"],
        "volume": raw["volume"],
        "avg_vol_20": raw["avg_vol_20"],
        "volume_ratio": raw["volume_ratio"],
        "pe_ratio": raw["pe_ratio"],
        "dividend_yield": raw["dividend_yield"],
        "rsi_14": raw["rsi_14"],
        "last_bar_date": raw["last_bar_date"],
        "fetched_at_myt": raw["fetched_at_myt"],
        "potential_score": score["total"],
        "score_breakdown": score["breakdown"],
        "expected_return_30d": h30["expected_return_pct"],
        "prob_up_30d": h30["prob_up"],
        "news_sentiment": news_info or {"score_100": 0.0, "label": "中性", "matched_count": 0},
        "signals": signals,
    }


def _process_symbol(sym: str, force: bool = False) -> dict[str, Any]:
    raw = _fetch_raw_stock(sym, force_refresh=force)
    news_info = get_stock_news_sentiment(sym, raw["name"], raw["sector"], fetch_specific=False)
    forecast = run_forecast_model(
        raw["_close_series"],
        sym,
        news_sentiment=float(news_info["score"]),
    )
    score = compute_potential_score(raw, forecast)
    return _build_summary_item(raw, forecast, score, news_info)


def _run_background_full_scan(remaining_symbols: list[str], force: bool) -> None:
    """Scan remaining active Bursa Malaysia symbols in background batches."""
    batch_size = 48
    try:
        for i in range(0, len(remaining_symbols), batch_size):
            batch = remaining_symbols[i : i + batch_size]
            batch_results: dict[str, dict[str, Any]] = {}
            batch_errors = 0
            with ThreadPoolExecutor(max_workers=16) as executor:
                future_map = {executor.submit(_process_symbol, sym, force): sym for sym in batch}
                for fut in as_completed(future_map):
                    sym = future_map[fut]
                    try:
                        batch_results[sym] = fut.result()
                    except Exception:
                        batch_errors += 1

            with _scan_lock:
                _scan_state["results"].update(batch_results)
                _scan_state["scanned"] += len(batch)
                _scan_state["errors_count"] += batch_errors
    finally:
        with _scan_lock:
            _scan_state["is_running"] = False
        logger.info("Full-market Bursa scan completed: %d valid stocks.", len(_scan_state["results"]))


def _ensure_full_market_scan(extra_symbols: list[str], force: bool = False) -> None:
    """Start or reuse full-market scan; first 60 active stocks load synchronously (~3s)."""
    now_ts = time.time()
    with _scan_lock:
        is_running = _scan_state["is_running"]
        last_started = _scan_state["last_started"]
        has_results = len(_scan_state["results"]) > 0

    if not force and (is_running or (has_results and (now_ts - last_started) < CACHE_TTL_SECONDS)):
        # Ensure any custom extra_symbols are also scanned if missing
        missing_extras = [s for s in extra_symbols if s not in _scan_state["results"]]
        if missing_extras:
            with ThreadPoolExecutor(max_workers=8) as executor:
                for fut in as_completed({executor.submit(_process_symbol, s, False): s for s in missing_extras}):
                    try:
                        item = fut.result()
                        with _scan_lock:
                            _scan_state["results"][item["symbol"]] = item
                    except Exception:
                        pass
        return

    universe = get_bursa_universe(force=force)
    # Filter to active stocks (klse_vol > 0) or benchmark/extra_symbols so dormant 0-vol stocks don't stall scan
    active_syms = [
        item["symbol"]
        for item in universe
        if item["symbol"] == "^KLSE" or item.get("klse_vol", 0) > 0
    ]
    seen = set(active_syms)
    for es in extra_symbols:
        if es and es not in seen:
            seen.add(es)
            active_syms.insert(1, es)

    initial_batch = active_syms[:60]
    remaining_batch = active_syms[60:]

    with _scan_lock:
        _scan_state["is_running"] = bool(remaining_batch)
        _scan_state["scanned"] = 0
        _scan_state["total"] = len(active_syms)
        _scan_state["universe_total"] = len(universe)
        _scan_state["results"] = {}
        _scan_state["errors_count"] = 0
        _scan_state["last_started"] = now_ts

    # Synchronously scan top 60 most active stocks so UI renders immediately
    init_results: dict[str, dict[str, Any]] = {}
    init_errors = 0
    with ThreadPoolExecutor(max_workers=16) as executor:
        future_map = {executor.submit(_process_symbol, sym, force): sym for sym in initial_batch}
        for fut in as_completed(future_map):
            try:
                item = fut.result()
                init_results[item["symbol"]] = item
            except Exception:
                init_errors += 1

    with _scan_lock:
        _scan_state["results"].update(init_results)
        _scan_state["scanned"] = len(initial_batch)
        _scan_state["errors_count"] += init_errors

    if remaining_batch:
        t = threading.Thread(
            target=_run_background_full_scan,
            args=(remaining_batch, force),
            daemon=True,
        )
        t.start()


def _is_authenticated() -> bool:
    if not DASHBOARD_PASSWORD:
        return True
    if session.get("authenticated") is True:
        return True
    cron_hdr = request.headers.get("X-Cron-Secret", "")
    if CRON_SECRET and cron_hdr and hmac.compare_digest(cron_hdr, CRON_SECRET):
        return True
    return False


@app.before_request
def _require_password_gate() -> Any:
    if not DASHBOARD_PASSWORD:
        return None
    if request.path in ("/login", "/logout", "/api/health"):
        return None
    if _is_authenticated():
        return None
    if request.path.startswith("/api/"):
        return jsonify({"error": "未解锁：请先输入访问密码"}), 401
    return redirect(url_for("login_page"))


@app.route("/login", methods=["GET", "POST"])
def login_page() -> Any:
    if not DASHBOARD_PASSWORD or session.get("authenticated") is True:
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        pw = request.form.get("password", "")
        if pw and hmac.compare_digest(pw, DASHBOARD_PASSWORD):
            session.permanent = False
            session["authenticated"] = True
            return redirect(url_for("index"))
        error = "密码错误，请重新输入。"

    return render_template("login.html", error=error)


@app.route("/logout")
def logout_page() -> Any:
    session.clear()
    return redirect(url_for("login_page"))


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/health")
def health() -> Any:
    return jsonify({"status": "ok", "market": get_bursa_market_status()})


@app.route("/api/scan")
def scan_watchlist() -> Any:
    raw_symbols = request.args.get("symbols", "")
    force = request.args.get("force", "false").lower() == "true"

    extra_symbols: list[str] = []
    if raw_symbols.strip():
        for s in raw_symbols.split(","):
            norm = normalize_symbol(s)
            if norm:
                extra_symbols.append(norm)

    _ensure_full_market_scan(extra_symbols, force=force)

    with _scan_lock:
        all_results = list(_scan_state["results"].values())
        progress = {
            "is_running": _scan_state["is_running"],
            "scanned": _scan_state["scanned"],
            "total": _scan_state["total"],
            "universe_total": _scan_state["universe_total"],
            "valid_count": len(all_results),
        }

    all_results.sort(key=lambda x: x["potential_score"], reverse=True)

    # Filter liquid stocks (price >= 0.05 MYR and 20d avg volume >= 50,000) for Top 10 signals
    liquid_indiv = [
        s
        for s in all_results
        if not s["symbol"].startswith("^") and s["price"] >= 0.05 and s.get("avg_vol_20", 0) >= 50000
    ]
    if len(liquid_indiv) < 20:
        liquid_indiv = [s for s in all_results if not s["symbol"].startswith("^")]

    # Only include 2-7 day bullish stocks in Top 10 Bullish
    bullish_candidates = [
        s
        for s in liquid_indiv
        if 2 <= s["signals"]["predicted_up_days"] <= 7 and s["signals"]["expected_return_7d"] > 0
    ]
    if len(bullish_candidates) < 10:
        bullish_candidates = [
            s for s in liquid_indiv if 2 <= s["signals"]["predicted_up_days"] <= 7
        ]

    top_bullish = sorted(
        bullish_candidates,
        key=lambda x: x["signals"]["bullish_rank_score"],
        reverse=True,
    )[:10]
    top_bearish = sorted(
        liquid_indiv,
        key=lambda x: x["signals"]["bearish_rank_score"],
        reverse=True,
    )[:10]

    # Auto-buy today's Top 10 (1 share each) and auto-evaluate/sell existing holdings once scan completes
    if not progress["is_running"] and top_bullish:
        _auto_record_daily_if_empty(top_bullish)
        bearish_syms = {s["symbol"] for s in top_bearish}
        _auto_evaluate_and_sell(bearish_syms)

    news_ctx = get_market_news_context(force=force)

    return jsonify(
        {
            "market": get_bursa_market_status(),
            "count": len(all_results),
            "scan_progress": progress,
            "news_summary": {
                "macro_score_100": news_ctx["macro_score_100"],
                "macro_label": news_ctx["macro_label"],
                "headline_count": news_ctx["headline_count"],
                "updated_at_myt": news_ctx["updated_at_myt"],
                "headlines": news_ctx["headlines"][:6],
            },
            "stocks": all_results,
            "top_bullish": top_bullish,
            "top_bearish": top_bearish,
            "errors": [],
        }
    )


def _load_journal_unlocked() -> list[dict[str, Any]]:
    if not os.path.exists(JOURNAL_FILE):
        return []
    try:
        with open(JOURNAL_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("Failed to read trade_journal.json: %s", exc)
        return []


def _save_journal_unlocked(records: list[dict[str, Any]]) -> None:
    with open(JOURNAL_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def _record_picks_for_today(picks: list[dict[str, Any]], is_defensive: bool = False) -> int:
    """Record 1 lot (100 shares) per pick for today (MYT), AI-filtered & deduplicated."""
    today_str = datetime.now(MYT).strftime("%Y-%m-%d")
    added = 0
    max_buys = 5 if is_defensive else 10
    with _journal_lock:
        records = _load_journal_unlocked()
        existing_keys = {(r.get("buy_date"), r.get("symbol")) for r in records}
        holding_syms = {r.get("symbol") for r in records if r.get("status") == "HOLDING"}
        klse_now = _get_latest_price("^KLSE")
        for s in picks:
            if added >= max_buys:
                break
            sym = s["symbol"]
            if (today_str, sym) in existing_keys or sym in holding_syms:
                continue
            sig = s.get("signals") or {}
            # AI co-filter: skip auto-buy if AI predicts DOWN today or SELL
            if sig.get("today_dir", "UP") != "UP" or sig.get("ai_action", "HOLD") == "SELL":
                continue
            p7_val = float(sig.get("prob_up_7d") or 0)
            # Minimum 7-day probability gate (>=60% normal, >=65% + positive alpha in defensive mode)
            if p7_val < 60.0:
                continue
            if is_defensive and (p7_val < 65.0 or float(sig.get("alpha_20d") or 0) <= 0.0):
                continue
            b_price = round(float(s["price"]), 4)
            records.append(
                {
                    "id": f"{today_str}_{sym}",
                    "buy_date": today_str,
                    "symbol": sym,
                    "name": s.get("name", sym),
                    "sector": s.get("sector", "马股标的"),
                    "shares": 100,
                    "buy_price": b_price,
                    "target_sell_price": sig.get("target_sell_price"),
                    "stop_loss_price": sig.get("stop_loss_price"),
                    "predicted_up_days": sig.get("predicted_up_days"),
                    "prob_up_7d": sig.get("prob_up_7d"),
                    "klse_buy_price": round(klse_now, 2) if klse_now else None,
                    "max_price_during_hold": b_price,
                    "peak_day_actual": 0,
                    "status": "HOLDING",
                    "sell_date": None,
                    "sell_price": None,
                }
            )
            existing_keys.add((today_str, sym))
            added += 1
        if added > 0:
            _save_journal_unlocked(records)
    return added


def _auto_record_daily_if_empty(top_bullish: list[dict[str, Any]], is_defensive: bool = False) -> None:
    now_myt = datetime.now(MYT)
    if now_myt.weekday() >= 5 or now_myt.hour < 7:
        return  # Never auto-buy on weekends or delayed overnight runs (00:00-06:59 MYT)
    today_str = now_myt.strftime("%Y-%m-%d")
    start_date = str(_load_model_params().get("journal_start_date", "") or "").strip()
    if start_date and today_str < start_date:
        return  # Wait until configured reset start date (e.g. tomorrow) before opening new positions
    with _journal_lock:
        records = _load_journal_unlocked()
        has_today = any(r.get("buy_date") == today_str for r in records)
    if not has_today:
        _record_picks_for_today(top_bullish, is_defensive=is_defensive)


def _count_trading_days(start_dt: Any, end_dt: Any) -> int:
    """Count weekdays (Mon-Fri) elapsed strictly after start_dt up to end_dt."""
    if end_dt <= start_dt:
        return 0
    count = 0
    cur = start_dt + timedelta(days=1)
    while cur <= end_dt:
        if cur.weekday() < 5:
            count += 1
        cur += timedelta(days=1)
    return count


def _auto_evaluate_and_sell(bearish_symbols: set[str] | None = None) -> int:
    """Hold each Top 10 pick for its exact predicted_up_days (trading days) to measure real accuracy."""
    today_dt = datetime.now(MYT).date()
    today_str = today_dt.strftime("%Y-%m-%d")
    closed_now = 0
    updated_high = False
    klse_now = _get_latest_price("^KLSE")

    with _journal_lock:
        records = _load_journal_unlocked()
        for r in records:
            if r.get("status") != "HOLDING":
                continue
            sym = r["symbol"]
            live_price = _get_latest_price(sym)
            if live_price is None:
                continue

            pred_days = max(2, int(r.get("predicted_up_days") or 4))
            try:
                buy_dt = datetime.strptime(r["buy_date"], "%Y-%m-%d").date()
                held_trading_days = _count_trading_days(buy_dt, today_dt)
            except Exception:
                held_trading_days = 0

            # Track peak price & day reached during the holding window
            prev_max = float(r.get("max_price_during_hold") or r.get("buy_price") or live_price)
            if float(live_price) > prev_max:
                r["max_price_during_hold"] = round(float(live_price), 4)
                r["peak_day_actual"] = held_trading_days
                updated_high = True
            elif r.get("max_price_during_hold") is None:
                r["max_price_during_hold"] = round(prev_max, 4)
                r["peak_day_actual"] = r.get("peak_day_actual") or 0
                updated_high = True

            # Strictly hold for the exact predicted number of trading days (>1 day)
            if held_trading_days < pred_days:
                continue

            buy_p = float(r.get("buy_price") or live_price)
            sell_p = round(float(live_price), 4)
            pnl_pct = ((sell_p - buy_p) / buy_p * 100.0) if buy_p > 0 else 0.0
            max_p = float(r.get("max_price_during_hold") or max(buy_p, sell_p))
            tgt_p = r.get("target_sell_price")
            r["hit_target"] = bool(tgt_p and max_p >= float(tgt_p))
            if klse_now and r.get("klse_buy_price"):
                kb = float(r["klse_buy_price"])
                klse_ret = ((klse_now - kb) / kb * 100.0) if kb > 0 else 0.0
                r["klse_sell_price"] = round(klse_now, 2)
                r["klse_ret_pct"] = round(klse_ret, 2)
                r["alpha_pct"] = round(pnl_pct - klse_ret, 2)

            r["status"] = "CLOSED"
            r["sell_date"] = today_str
            r["sell_price"] = sell_p
            r["close_reason"] = f"持有满预测 {pred_days} 个交易日到期卖出"
            closed_now += 1

        if closed_now > 0 or updated_high:
            _save_journal_unlocked(records)

    return closed_now


def _get_latest_price(symbol: str) -> float | None:
    with _scan_lock:
        item = _scan_state["results"].get(symbol)
        if item and item.get("price") is not None:
            return float(item["price"])
    with _cache_lock:
        cached = _stock_cache.get(symbol)
        if cached and cached[1].get("price") is not None:
            return float(cached[1]["price"])
    try:
        raw = _fetch_raw_stock(symbol, force_refresh=False)
        return float(raw["price"])
    except Exception:
        return None


def _get_prev_close(symbol: str) -> float | None:
    with _cache_lock:
        cached = _stock_cache.get(symbol)
        if cached and cached[1].get("prev_close") is not None:
            return float(cached[1]["prev_close"])
    try:
        raw = _fetch_raw_stock(symbol, force_refresh=False)
        return float(raw["prev_close"])
    except Exception:
        return None


def _load_daily_stats_unlocked() -> dict[str, dict[str, Any]]:
    if not os.path.exists(DAILY_STATS_FILE):
        return {}
    try:
        with open(DAILY_STATS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_daily_stats_unlocked(stats: dict[str, dict[str, Any]]) -> None:
    with open(DAILY_STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


@app.route("/api/journal")
def get_journal() -> Any:
    _auto_evaluate_and_sell()
    with _journal_lock:
        records = _load_journal_unlocked()

    today_dt = datetime.now(MYT).date()
    today_str = today_dt.strftime("%Y-%m-%d")
    enriched: list[dict[str, Any]] = []
    total_invested = 0.0
    total_pnl = 0.0
    unrealized_pnl = 0.0
    realized_pnl = 0.0
    today_pnl = 0.0
    today_base_val = 0.0
    holding_count = 0
    closed_count = 0
    win_count = 0
    loss_count = 0

    for r in reversed(records):
        buy_price = float(r.get("buy_price", 0))
        shares = int(r.get("shares", 100))
        status = r.get("status", "HOLDING")
        sym = r["symbol"]

        if status == "CLOSED" and r.get("sell_price") is not None:
            cur_price = float(r["sell_price"])
            closed_count += 1
        else:
            live = _get_latest_price(sym)
            cur_price = live if live is not None else buy_price
            holding_count += 1

        pnl_myr = round((cur_price - buy_price) * shares, 4)
        pnl_pct = round(((cur_price - buy_price) / buy_price * 100.0) if buy_price > 0 else 0.0, 2)

        total_invested += buy_price * shares
        total_pnl += pnl_myr
        if status == "CLOSED":
            realized_pnl += pnl_myr
        else:
            unrealized_pnl += pnl_myr

        if pnl_myr > 0:
            win_count += 1
        elif pnl_myr < 0:
            loss_count += 1

        # Compute today's P&L contribution for positions active today (holding or closed today)
        if status == "HOLDING" or r.get("sell_date") == today_str:
            if r.get("buy_date") == today_str:
                day_ref = buy_price
            else:
                prev_c = _get_prev_close(sym)
                day_ref = prev_c if prev_c is not None else buy_price
            today_pnl += (cur_price - day_ref) * shares
            today_base_val += day_ref * shares

        try:
            buy_dt = datetime.strptime(r["buy_date"], "%Y-%m-%d").date()
            holding_days = max(0, (today_dt - buy_dt).days)
        except Exception:
            holding_days = 0

        enriched.append(
            {
                **r,
                "current_price": round(cur_price, 4),
                "pnl_myr": pnl_myr,
                "pnl_pct": pnl_pct,
                "holding_days": holding_days,
            }
        )

    total_count = len(enriched)
    total_return_pct = round((total_pnl / total_invested * 100.0) if total_invested > 0 else 0.0, 2)
    today_pnl_pct = round((today_pnl / today_base_val * 100.0) if today_base_val > 0 else 0.0, 2)
    win_rate_pct = round((win_count / total_count * 100.0) if total_count > 0 else 0.0, 1)

    # Accuracy & calibration metrics specifically for CLOSED (matured) trades
    closed_list = [x for x in enriched if x.get("status") == "CLOSED"]
    holding_list = [x for x in enriched if x.get("status") != "CLOSED"]
    closed_wins = sum(1 for x in closed_list if x["pnl_myr"] > 0)
    closed_losses = sum(1 for x in closed_list if x["pnl_myr"] < 0)
    closed_win_rate_pct = round((closed_wins / len(closed_list) * 100.0) if closed_list else 0.0, 1)
    holding_wins = sum(1 for x in holding_list if x["pnl_myr"] > 0)
    holding_win_rate_pct = round((holding_wins / len(holding_list) * 100.0) if holding_list else 0.0, 1)

    target_hits = sum(
        1 for x in closed_list
        if x.get("hit_target") or (x.get("target_sell_price") and float(x.get("max_price_during_hold") or x["current_price"]) >= float(x["target_sell_price"]))
    )
    target_hit_rate_pct = round((target_hits / len(closed_list) * 100.0) if closed_list else 0.0, 1)

    timing_errs = [
        abs(int(x.get("peak_day_actual") or x.get("holding_days") or 0) - int(x.get("predicted_up_days") or 4))
        for x in closed_list
    ]
    avg_timing_error_days = round(sum(timing_errs) / len(timing_errs), 1) if timing_errs else None

    alpha_trades = [x for x in closed_list if x.get("alpha_pct") is not None]
    alpha_beats = sum(1 for x in alpha_trades if float(x["alpha_pct"]) > 0)
    alpha_beat_rate_pct = round((alpha_beats / len(alpha_trades) * 100.0), 1) if alpha_trades else None

    # Realistic Bursa Malaysia round-trip fee ~0.40% (0.20% buy + 0.20% sell)
    closed_cost = sum(float(x["buy_price"]) * int(x["shares"]) for x in closed_list)
    closed_fees = round(closed_cost * 0.004, 3)
    closed_net_pnl_myr = round(realized_pnl - closed_fees, 3)

    # Calibration by predicted_up_days
    day_buckets: dict[str, list[dict[str, Any]]] = {"2天": [], "3天": [], "4天": [], "5天": [], "6-7天": []}
    for x in closed_list:
        pd = int(x.get("predicted_up_days") or 4)
        key = "6-7天" if pd >= 6 else f"{max(2, pd)}天"
        day_buckets.setdefault(key, []).append(x)
    calib_by_days = []
    for label, rows in day_buckets.items():
        if not rows:
            continue
        w = sum(1 for r in rows if r["pnl_myr"] > 0)
        th = sum(1 for r in rows if r.get("hit_target") or (r.get("target_sell_price") and float(r.get("max_price_during_hold") or r["current_price"]) >= float(r["target_sell_price"])))
        calib_by_days.append({
            "bucket": label,
            "count": len(rows),
            "wins": w,
            "win_rate_pct": round(w / len(rows) * 100.0, 1),
            "avg_ret_pct": round(sum(r["pnl_pct"] for r in rows) / len(rows), 2),
            "target_hit_pct": round(th / len(rows) * 100.0, 1),
        })

    # Calibration by prob_up_7d
    prob_buckets: dict[str, list[dict[str, Any]]] = {"<60%": [], "60-70%": [], "70-80%": [], "80%+": []}
    for x in closed_list:
        p7 = x.get("prob_up_7d")
        if p7 is None:
            continue
        p7 = float(p7)
        pkey = "80%+" if p7 >= 80 else ("70-80%" if p7 >= 70 else ("60-70%" if p7 >= 60 else "<60%"))
        prob_buckets[pkey].append(x)
    calib_by_prob = []
    for label, rows in prob_buckets.items():
        if not rows:
            continue
        w = sum(1 for r in rows if r["pnl_myr"] > 0)
        calib_by_prob.append({
            "bucket": label,
            "count": len(rows),
            "wins": w,
            "win_rate_pct": round(w / len(rows) * 100.0, 1),
            "avg_ret_pct": round(sum(r["pnl_pct"] for r in rows) / len(rows), 2),
        })

    with _journal_lock:
        daily_map = _load_daily_stats_unlocked()
        if total_count > 0:
            daily_map[today_str] = {
                "date": today_str,
                "holding_count": holding_count,
                "closed_count": closed_count,
                "invested_myr": round(total_invested, 3),
                "daily_pnl_myr": round(today_pnl, 3),
                "daily_pnl_pct": today_pnl_pct,
                "cumulative_pnl_myr": round(total_pnl, 3),
                "cumulative_return_pct": total_return_pct,
                "win_positions": win_count,
                "loss_positions": loss_count,
            }
            _save_daily_stats_unlocked(daily_map)

    daily_stats = sorted(daily_map.values(), key=lambda x: x["date"])

    return jsonify(
        {
            "summary": {
                "total_positions": total_count,
                "holding_count": holding_count,
                "closed_count": closed_count,
                "total_invested_myr": round(total_invested, 3),
                "total_pnl_myr": round(total_pnl, 3),
                "total_return_pct": total_return_pct,
                "today_pnl_myr": round(today_pnl, 3),
                "today_pnl_pct": today_pnl_pct,
                "unrealized_pnl_myr": round(unrealized_pnl, 3),
                "realized_pnl_myr": round(realized_pnl, 3),
                "win_rate_pct": win_rate_pct,
                "win_count": win_count,
                "loss_count": loss_count,
                "closed_wins": closed_wins,
                "closed_losses": closed_losses,
                "closed_win_rate_pct": closed_win_rate_pct,
                "holding_win_rate_pct": holding_win_rate_pct,
                "target_hit_rate_pct": target_hit_rate_pct,
                "avg_timing_error_days": avg_timing_error_days,
                "alpha_beat_rate_pct": alpha_beat_rate_pct,
                "closed_net_pnl_myr": closed_net_pnl_myr,
                "closed_fees_myr": closed_fees,
            },
            "calibration": {
                "by_days": calib_by_days,
                "by_prob": calib_by_prob,
            },
            "daily_stats": daily_stats,
            "records": enriched,
        }
    )


@app.route("/api/journal/record", methods=["POST"])
def record_journal_picks() -> Any:
    body = request.get_json(silent=True) or {}
    symbol = body.get("symbol")

    if symbol:
        norm_sym = normalize_symbol(str(symbol))
        try:
            item = _process_symbol(norm_sym, force=False)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 404
        added = _record_picks_for_today([item])
        return jsonify({"added": added, "message": f"已记录 {norm_sym} 买入 1 股" if added else f"今日已记录过 {norm_sym}"})

    with _scan_lock:
        all_results = list(_scan_state["results"].values())

    liquid_indiv = [
        s
        for s in all_results
        if not s["symbol"].startswith("^") and s["price"] >= 0.05 and s.get("avg_vol_20", 0) >= 50000
    ]
    bullish_candidates = [
        s
        for s in liquid_indiv
        if s["signals"]["predicted_up_days"] >= 2 and s["signals"]["expected_return_7d"] > 0
    ]
    if len(bullish_candidates) < 10:
        bullish_candidates = [s for s in liquid_indiv if s["signals"]["predicted_up_days"] >= 2]
    top_bullish = sorted(bullish_candidates, key=lambda x: x["signals"]["bullish_rank_score"], reverse=True)[:10]

    if not top_bullish:
        return jsonify({"error": "暂无可记录的看涨标的，请先完成行情扫描"}), 400

    added = _record_picks_for_today(top_bullish)
    return jsonify({"added": added, "message": f"已新增 {added} 笔今日 1 股模拟买入记录"})


@app.route("/api/journal/close", methods=["POST"])
def close_journal_position() -> Any:
    body = request.get_json(silent=True) or {}
    pos_id = body.get("id")
    if not pos_id:
        return jsonify({"error": "缺少持仓 ID"}), 400

    today_str = datetime.now(MYT).strftime("%Y-%m-%d")
    with _journal_lock:
        records = _load_journal_unlocked()
        target = next((r for r in records if r.get("id") == pos_id), None)
        if not target:
            return jsonify({"error": "未找到该持仓记录"}), 404
        if target.get("status") == "CLOSED":
            return jsonify({"message": "该持仓已平仓"})

        sell_price = body.get("sell_price")
        if sell_price is None:
            live = _get_latest_price(target["symbol"])
            sell_price = live if live is not None else target["buy_price"]

        target["status"] = "CLOSED"
        target["sell_date"] = today_str
        target["sell_price"] = round(float(sell_price), 4)
        _save_journal_unlocked(records)

    return jsonify({"message": f"已平仓 {target['symbol']}，卖出价 {target['sell_price']}"})


@app.route("/api/journal/clear", methods=["POST"])
def clear_journal() -> Any:
    with _journal_lock:
        _save_journal_unlocked([])
        _save_daily_stats_unlocked({})
    return jsonify({"message": "已清空模拟交易账本与每日盈亏统计"})


@app.route("/api/stock/<symbol>")
def get_stock_detail(symbol: str) -> Any:
    norm_sym = normalize_symbol(symbol)
    if not norm_sym:
        return jsonify({"error": "无效的股票代码"}), 400

    force = request.args.get("force", "false").lower() == "true"
    try:
        trend_adj = float(request.args.get("trend_adj", 0.0))
    except ValueError:
        trend_adj = 0.0
    try:
        vol_mult = float(request.args.get("vol_mult", 1.0))
    except ValueError:
        vol_mult = 1.0

    trend_adj = max(-30.0, min(30.0, trend_adj))
    vol_mult = max(0.3, min(3.0, vol_mult))

    try:
        raw = _fetch_raw_stock(norm_sym, force_refresh=force)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404

    news_info = get_stock_news_sentiment(norm_sym, raw["name"], raw["sector"], fetch_specific=True)
    forecast = run_forecast_model(
        raw["_close_series"],
        norm_sym,
        horizon_days=30,
        trend_adj_pct=trend_adj,
        vol_mult=vol_mult,
        n_paths=200,
        news_sentiment=float(news_info["score"]),
    )
    score = compute_potential_score(raw, forecast)
    summary = _build_summary_item(raw, forecast, score, news_info)

    return jsonify(
        {
            "market": get_bursa_market_status(),
            "stock": summary,
            "news": news_info,
            "history": raw["history"],
            "forecast": forecast,
            "params": {
                "trend_adj": trend_adj,
                "vol_mult": vol_mult,
            },
        }
    )


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5050"))
    app.run(host=host, port=port, debug=False)
