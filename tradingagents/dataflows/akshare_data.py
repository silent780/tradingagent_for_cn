"""AkShare-based financial data fetching functions.

AkShare aggregates data from EastMoney, Sina, and other Chinese financial
data sources. No API key required.

Supported markets:
  - A-share: '600000', '000001', '600000.SH', '000001.SZ', 'sh600000'
  - HK: '00700', '0700.HK'
  - US: 'AAPL' (limited)

Stable API reference (akshare >= 1.14):
  Price   : ak.stock_zh_a_hist(symbol, period, start_date, end_date, adjust)
  Info    : ak.stock_individual_info_em(symbol)
  BalSheet: ak.stock_balance_sheet_by_report_em(symbol)
  CashFlow: ak.stock_cash_flow_sheet_by_report_em(symbol)
  Income  : ak.stock_profit_sheet_by_report_em(symbol)
  Insider : ak.stock_em_holdertrade(symbol)
  News    : ak.stock_news_em(symbol)
"""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime
from io import StringIO
from typing import Annotated

import pandas as pd

try:
    import akshare as ak
    _AKSHARE_AVAILABLE = True
except ImportError:
    ak = None  # type: ignore
    _AKSHARE_AVAILABLE = False


def _check_akshare() -> None:
    if not _AKSHARE_AVAILABLE:
        raise RuntimeError(
            "Optional dependency 'akshare' is not installed. "
            "Install it with:  pip install akshare"
        )


# ---------------------------------------------------------------------------
# Rate limiter — enforces a minimum gap between consecutive AkShare HTTP calls
# ---------------------------------------------------------------------------

_ak_lock = threading.Lock()
_ak_last_call: float = 0.0
# Minimum seconds between two consecutive AkShare API calls.
# Raise this value (e.g. 1.5) if you hit 429 / Too Many Requests.
_AK_MIN_INTERVAL: float = 1.0


def _ak_ratelimit() -> None:
    """Sleep as needed to honour _AK_MIN_INTERVAL between AkShare API calls."""
    global _ak_last_call
    with _ak_lock:
        now = time.monotonic()
        wait = _AK_MIN_INTERVAL - (now - _ak_last_call)
        if wait > 0:
            time.sleep(wait)
        _ak_last_call = time.monotonic()


# ---------------------------------------------------------------------------
# In-process response cache — avoids duplicate network requests within a run
# ---------------------------------------------------------------------------

_ak_cache: dict[str, tuple[str, float]] = {}
_AK_CACHE_TTL: float = 3600.0  # seconds; responses are reused for 1 hour


def _cache_get(key: str) -> str | None:
    entry = _ak_cache.get(key)
    if entry is not None and time.monotonic() - entry[1] < _AK_CACHE_TTL:
        return entry[0]
    return None


def _cache_set(key: str, value: str) -> None:
    _ak_cache[key] = (value, time.monotonic())


# ---------------------------------------------------------------------------
# Symbol helpers
# ---------------------------------------------------------------------------

def _pure_code(symbol: str) -> str:
    """Extract bare 6-digit A-share code from any input format.

    '600000.SH' / 'sh600000' / 'SH600000' / '600000' → '600000'
    """
    s = symbol.upper().strip()
    for suffix in (".SH", ".SZ", ".SS"):
        s = s.replace(suffix, "")
    for prefix in ("SH", "SZ"):
        if s.startswith(prefix) and len(s) > 2:
            s = s[len(prefix):]
    return re.sub(r"\D", "", s)


def _detect_market(symbol: str) -> str:
    """Detect market: 'a_share', 'hk', or 'us'."""
    s = symbol.upper().strip()
    if s.endswith((".SH", ".SZ", ".SS")):
        return "a_share"
    if re.fullmatch(r"(SH|SZ)\d{6}", s):
        return "a_share"
    if re.fullmatch(r"\d{6}", s):
        return "a_share"
    if s.endswith(".HK") or re.fullmatch(r"\d{4,5}", s):
        return "hk"
    return "us"


def _hk_code(symbol: str) -> str:
    s = re.sub(r"\.HK$", "", symbol.upper().strip())
    return re.sub(r"\D", "", s).zfill(5)


def _us_sym(symbol: str) -> str:
    return re.sub(r"\.[A-Z]+$", "", symbol.upper().strip())


def _fmt(date_str: str) -> str:
    """'YYYY-MM-DD' → 'YYYYMMDD'"""
    return date_str.replace("-", "")


# akshare stock_zh_a_hist returns Chinese column names; map to English
_AK_COL_MAP = {
    "日期": "date", "股票代码": "code",
    "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
    "成交量": "volume", "成交额": "amount",
    "振幅": "amplitude", "涨跌幅": "pct_chg", "涨跌额": "change", "换手率": "turnover",
}


# ---------------------------------------------------------------------------
# Core stock price data
# ---------------------------------------------------------------------------

def get_stock_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Fetch adjusted daily OHLCV price data from AkShare."""
    _check_akshare()
    cache_key = f"stock_data:{symbol}:{start_date}:{end_date}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    market = _detect_market(symbol)
    try:
        _ak_ratelimit()
        if market == "a_share":
            code = _pure_code(symbol)
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=_fmt(start_date),
                end_date=_fmt(end_date),
                adjust="qfq",
            )
            if df is None or df.empty:
                return f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
            df = df.rename(columns=_AK_COL_MAP)
            df.columns = [c.lower() for c in df.columns]

        elif market == "hk":
            code = _hk_code(symbol)
            df = ak.stock_hk_daily(symbol=code, adjust="qfq")
            if df is None or df.empty:
                return f"No data found for symbol '{symbol}'"
            df.columns = [c.lower() for c in df.columns]
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]

        else:  # US
            us = _us_sym(symbol)
            df = ak.stock_us_daily(symbol=us, adjust="qfq")
            if df is None or df.empty:
                return f"No data found for symbol '{symbol}'"
            df.columns = [c.lower() for c in df.columns]
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]

        if df.empty:
            return f"No data found for symbol '{symbol}' between {start_date} and {end_date}"

        result = (
            f"# Stock data for {symbol.upper()} from {start_date} to {end_date} [AkShare]\n"
            f"# Total records: {len(df)}\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            + df.to_csv(index=False)
        )
        _cache_set(cache_key, result)
        return result

    except Exception as exc:
        return f"[AkShare] Error fetching stock data for '{symbol}': {exc}"


# ---------------------------------------------------------------------------
# Technical indicators (reuse stockstats with akshare OHLCV as source)
# ---------------------------------------------------------------------------

def get_indicators(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator name (stockstats format)"],
    curr_date: Annotated[str, "The current trading date, YYYY-MM-DD"],
    look_back_days: Annotated[int, "how many calendar days to look back"] = 30,
) -> str:
    """Compute technical indicators via stockstats using AkShare price data as source."""
    _check_akshare()
    try:
        from stockstats import wrap
        from dateutil.relativedelta import relativedelta

        curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        warmup_start = (curr_dt - relativedelta(days=look_back_days + 300)).strftime("%Y-%m-%d")

        raw = get_stock_data(symbol, warmup_start, curr_date)
        if raw.startswith("[AkShare]") or "No data found" in raw:
            return raw

        # Strip comment header lines, parse CSV
        csv_lines = [l for l in raw.splitlines() if l and not l.startswith("#")]
        df = pd.read_csv(StringIO("\n".join(csv_lines)))

        df.columns = [c.lower() for c in df.columns]
        if "vol" in df.columns and "volume" not in df.columns:
            df = df.rename(columns={"vol": "volume"})
        if "money" in df.columns and "amount" not in df.columns:
            df = df.rename(columns={"money": "amount"})

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        ss = wrap(df)
        ss[indicator]  # trigger calculation

        before_str = (curr_dt - relativedelta(days=look_back_days)).strftime("%Y-%m-%d")
        lines = [
            f"{row['date']}: {row.get(indicator, 'N/A')}"
            for _, row in ss.iterrows()
            if before_str <= row["date"] <= curr_date
        ]
        return (
            f"## {indicator} from {before_str} to {curr_date} [AkShare]:\n\n"
            + "\n".join(lines)
        )

    except Exception as exc:
        return f"[AkShare] Error computing indicator '{indicator}' for '{symbol}': {exc}"


# ---------------------------------------------------------------------------
# Fundamental data (A-share) / fallback info page
# ---------------------------------------------------------------------------

def get_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get company fundamentals from AkShare (A-share: EastMoney individual info)."""
    _check_akshare()
    cache_key = f"fundamentals:{ticker}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    market = _detect_market(ticker)
    try:
        if market == "a_share":
            code = _pure_code(ticker)
            _ak_ratelimit()
            df = ak.stock_individual_info_em(symbol=code)
            if df is None or df.empty:
                return f"No fundamentals data found for '{ticker}'"
            lines = [f"{row.iloc[0]}: {row.iloc[1]}" for _, row in df.iterrows()]
            result = (
                f"# Company Fundamentals for {ticker.upper()} [AkShare]\n"
                f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                + "\n".join(lines)
            )
            _cache_set(cache_key, result)
            return result
        else:
            return f"[AkShare] Fundamentals (detailed) supports A-share only. Received: '{ticker}'"
    except Exception as exc:
        return f"[AkShare] Error fetching fundamentals for '{ticker}': {exc}"


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get balance sheet from AkShare (A-share only, EastMoney)."""
    _check_akshare()
    if _detect_market(ticker) != "a_share":
        return f"[AkShare] Balance sheet supports A-share only. Received: '{ticker}'"
    cache_key = f"balance_sheet:{ticker}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        code = _pure_code(ticker)
        _ak_ratelimit()
        df = ak.stock_balance_sheet_by_report_em(symbol=code)
        if df is None or df.empty:
            return f"No balance sheet data found for '{ticker}'"
        result = (
            f"# Balance Sheet for {ticker.upper()} [{freq}] [AkShare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            + df.to_csv(index=False)
        )
        _cache_set(cache_key, result)
        return result
    except Exception as exc:
        return f"[AkShare] Error fetching balance sheet for '{ticker}': {exc}"


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get cash flow statement from AkShare (A-share only, EastMoney)."""
    _check_akshare()
    if _detect_market(ticker) != "a_share":
        return f"[AkShare] Cash flow supports A-share only. Received: '{ticker}'"
    cache_key = f"cashflow:{ticker}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        code = _pure_code(ticker)
        _ak_ratelimit()
        df = ak.stock_cash_flow_sheet_by_report_em(symbol=code)
        if df is None or df.empty:
            return f"No cash flow data found for '{ticker}'"
        result = (
            f"# Cash Flow for {ticker.upper()} [{freq}] [AkShare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            + df.to_csv(index=False)
        )
        _cache_set(cache_key, result)
        return result
    except Exception as exc:
        return f"[AkShare] Error fetching cash flow for '{ticker}': {exc}"


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get income statement from AkShare (A-share only, EastMoney)."""
    _check_akshare()
    if _detect_market(ticker) != "a_share":
        return f"[AkShare] Income statement supports A-share only. Received: '{ticker}'"
    cache_key = f"income:{ticker}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        code = _pure_code(ticker)
        _ak_ratelimit()
        df = ak.stock_profit_sheet_by_report_em(symbol=code)
        if df is None or df.empty:
            return f"No income statement data found for '{ticker}'"
        result = (
            f"# Income Statement for {ticker.upper()} [{freq}] [AkShare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            + df.to_csv(index=False)
        )
        _cache_set(cache_key, result)
        return result
    except Exception as exc:
        return f"[AkShare] Error fetching income statement for '{ticker}': {exc}"


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"],
) -> str:
    """Get major shareholder / insider trade disclosures (A-share only)."""
    _check_akshare()
    if _detect_market(ticker) != "a_share":
        return f"[AkShare] Insider transactions support A-share only. Received: '{ticker}'"
    cache_key = f"insider:{ticker}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        code = _pure_code(ticker)
        _ak_ratelimit()
        df = ak.stock_em_holdertrade(symbol=code)
        if df is None or df.empty:
            return f"No insider transactions data found for '{ticker}'"
        result = (
            f"# Insider Transactions for {ticker.upper()} [AkShare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            + df.to_csv(index=False)
        )
        _cache_set(cache_key, result)
        return result
    except Exception as exc:
        return f"[AkShare] Error fetching insider transactions for '{ticker}': {exc}"


# ---------------------------------------------------------------------------
# News
# ---------------------------------------------------------------------------

def get_news(
    ticker: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Get stock news from EastMoney via AkShare."""
    _check_akshare()
    cache_key = f"news:{ticker}:{start_date}:{end_date}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        code = _pure_code(ticker) if _detect_market(ticker) == "a_share" else ticker.upper()
        _ak_ratelimit()
        df = ak.stock_news_em(symbol=code)
        if df is None or df.empty:
            return f"No news found for '{ticker}'"

        title_col = next((c for c in df.columns if "标题" in c or c.lower() == "title"), None)
        content_col = next((c for c in df.columns if "内容" in c or c.lower() in ("content", "摘要")), None)
        url_col = next((c for c in df.columns if "链接" in c or c.lower() in ("url", "link")), None)
        date_col = next((c for c in df.columns if "时间" in c or "日期" in c or c.lower() in ("datetime", "date")), None)

        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        articles = []
        for _, row in df.iterrows():
            if date_col:
                try:
                    pub = pd.to_datetime(row[date_col]).replace(tzinfo=None)
                    if pub < start_dt or pub > end_dt:
                        continue
                except Exception:
                    pass
            title = row[title_col] if title_col else "N/A"
            content = str(row[content_col])[:300] if content_col else ""
            url = row[url_col] if url_col else ""
            articles.append(f"### {title}\n{content}\nURL: {url}\n")

        if not articles:
            return f"No news found for '{ticker}' between {start_date} and {end_date}"
        result = (
            f"# News for {ticker.upper()} [{start_date} to {end_date}] [AkShare]\n"
            f"# {len(articles)} articles\n\n"
            + "\n".join(articles[:20])
        )
        _cache_set(cache_key, result)
        return result
    except Exception as exc:
        return f"[AkShare] Error fetching news for '{ticker}': {exc}"


def get_global_news(
    curr_date: str,
    look_back_days: int = 7,
    limit: int = 10,
) -> str:
    """Get global financial news from AkShare (Baidu Finance)."""
    _check_akshare()
    cache_key = f"global_news:{curr_date}:{look_back_days}:{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    from datetime import datetime, timedelta
    try:
        end_dt = datetime.strptime(curr_date[:10], "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=look_back_days)
        start_date = start_dt.strftime("%Y-%m-%d")
        end_date = end_dt.strftime("%Y-%m-%d")
        _ak_ratelimit()
        df = ak.news_economic_baidu(date=_fmt(curr_date))
        if df is None or df.empty:
            return "No global news found"
        articles = []
        for _, row in df.head(limit).iterrows():
            title = row.get("title", row.get("标题", "N/A"))
            content = str(row.get("content", row.get("摘要", row.get("body", ""))))[:300]
            articles.append(f"### {title}\n{content}\n")
        result = (
            f"# Global News [{start_date} to {end_date}] [AkShare]\n"
            f"# {len(articles)} articles\n\n"
            + "\n".join(articles)
        )
        _cache_set(cache_key, result)
        return result
    except Exception as exc:
        return f"[AkShare] Error fetching global news: {exc}"
