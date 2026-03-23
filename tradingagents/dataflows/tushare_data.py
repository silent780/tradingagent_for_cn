"""Tushare Pro-based financial data fetching functions.

Tushare Pro provides professional-grade A-share financial data.
Requires a token: set env var TUSHARE_TOKEN or pass via config.

Token registration: https://tushare.pro/

Symbol format:
  - A-share: '600000', '600000.SH', 'sh600000' → normalised to ts_code '600000.SH'
  - US / HK stocks are NOT supported by Tushare Pro natively.

Date format in tushare API: 'YYYYMMDD' (no dashes).
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Annotated, Optional

try:
    import tushare as ts
    _TUSHARE_AVAILABLE = True
except ImportError:  # pragma: no cover
    ts = None  # type: ignore
    _TUSHARE_AVAILABLE = False


def _check_tushare():
    if not _TUSHARE_AVAILABLE:
        raise RuntimeError(
            "Optional dependency 'tushare' is not installed. "
            "Install it with:  pip install tushare"
        )

import pandas as pd

# ---------------------------------------------------------------------------
# Client initialisation (lazy, cached)
# ---------------------------------------------------------------------------

_pro_client = None


def _get_pro():
    """Return an initialised Tushare Pro API client, reading token from env."""
    global _pro_client
    _check_tushare()
    if _pro_client is not None:
        return _pro_client
    token = os.getenv("TUSHARE_TOKEN", "")
    if not token:
        raise EnvironmentError(
            "TUSHARE_TOKEN environment variable is not set. "
            "Register at https://tushare.pro to obtain a token."
        )
    ts.set_token(token)
    _pro_client = ts.pro_api()
    return _pro_client


# ---------------------------------------------------------------------------
# Symbol / date helpers
# ---------------------------------------------------------------------------

def _to_ts_code(symbol: str) -> str:
    """Convert various A-share symbol formats to Tushare ts_code (e.g. '600000.SH')."""
    s = symbol.upper().strip()
    # Already in ts_code format
    if re.fullmatch(r"\d{6}\.(SH|SZ)", s):
        return s
    # Strip prefix
    for prefix in ("SH", "SZ"):
        if s.startswith(prefix) and len(s) > 2:
            s = s[2:]
    # Strip suffix
    for suffix in (".SS", ".SH", ".SZ"):
        s = s.replace(suffix, "")
    code = re.sub(r"\D", "", s)
    if code.startswith("6"):
        return f"{code}.SH"
    return f"{code}.SZ"


def _fmt(date_str: str) -> str:
    """Convert 'YYYY-MM-DD' → 'YYYYMMDD'."""
    return date_str.replace("-", "")


def _is_a_share(symbol: str) -> bool:
    """Return True for A-share symbols (6-digit codes or explicit SH/SZ)."""
    s = symbol.upper().strip()
    if re.fullmatch(r"\d{6}", s):
        return True
    if re.fullmatch(r"\d{6}\.(SH|SZ|SS)", s):
        return True
    if re.fullmatch(r"(SH|SZ)\d{6}", s):
        return True
    return False


# ---------------------------------------------------------------------------
# Core stock price data
# ---------------------------------------------------------------------------

def get_stock_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Fetch OHLCV daily price data via Tushare Pro (A-share only)."""
    if not _is_a_share(symbol):
        return f"[Tushare] Only A-share symbols are supported. Received: '{symbol}'"
    try:
        pro = _get_pro()
        ts_code = _to_ts_code(symbol)
        df = pro.daily(ts_code=ts_code, start_date=_fmt(start_date), end_date=_fmt(end_date))
        if df is None or df.empty:
            return f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
        df = df.sort_values("trade_date").reset_index(drop=True)
        csv_str = df.to_csv(index=False)
        header = (
            f"# Stock data for {ts_code} from {start_date} to {end_date} [Tushare]\n"
            f"# Total records: {len(df)}\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
        return header + csv_str
    except Exception as e:
        return f"[Tushare] Error fetching stock data for '{symbol}': {e}"


# ---------------------------------------------------------------------------
# Technical indicators (built on Tushare OHLCV + stockstats)
# ---------------------------------------------------------------------------

def get_indicators(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator name (stockstats format)"],
    curr_date: Annotated[str, "The current trading date, YYYY-MM-DD"],
    look_back_days: Annotated[int, "how many calendar days to look back"] = 30,
) -> str:
    """Compute technical indicators via stockstats using Tushare price data."""
    if not _is_a_share(symbol):
        return f"[Tushare] Technical indicators only support A-share. Received: '{symbol}'"
    try:
        from stockstats import wrap
        from dateutil.relativedelta import relativedelta

        curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        start_dt = curr_dt - relativedelta(days=look_back_days + 300)

        pro = _get_pro()
        ts_code = _to_ts_code(symbol)
        df = pro.daily(
            ts_code=ts_code,
            start_date=_fmt(start_dt.strftime("%Y-%m-%d")),
            end_date=_fmt(curr_date),
        )
        if df is None or df.empty:
            return f"No price data for '{symbol}' to compute '{indicator}'"

        # Prepare DataFrame for stockstats
        df = df.rename(columns={
            "trade_date": "date",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "vol": "volume",
        })
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        ss = wrap(df)
        ss[indicator]

        before_dt = curr_dt - relativedelta(days=look_back_days)
        result_lines = []
        for _, row in ss.iterrows():
            row_date = row["date"]
            if row_date < before_dt.strftime("%Y-%m-%d"):
                continue
            if row_date > curr_date:
                continue
            val = row.get(indicator, "N/A")
            result_lines.append(f"{row_date}: {val}")

        return (
            f"## {indicator} values from {before_dt.strftime('%Y-%m-%d')} to {curr_date} [Tushare]:\n\n"
            + "\n".join(result_lines)
        )

    except Exception as e:
        return f"[Tushare] Error computing indicator '{indicator}' for '{symbol}': {e}"


# ---------------------------------------------------------------------------
# Fundamental data
# ---------------------------------------------------------------------------

def get_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get company fundamentals (daily basic metrics) from Tushare Pro."""
    if not _is_a_share(ticker):
        return f"[Tushare] Fundamentals only support A-share. Received: '{ticker}'"
    try:
        pro = _get_pro()
        ts_code = _to_ts_code(ticker)
        # Use daily basic (pe, pb, ps, dv, total_mv, etc.)
        trade_date = _fmt(curr_date) if curr_date else ""
        kwargs = dict(ts_code=ts_code)
        if trade_date:
            kwargs["trade_date"] = trade_date
        df = pro.daily_basic(**kwargs)
        if df is None or df.empty:
            return f"No fundamentals data found for '{ticker}'"
        df = df.sort_values("trade_date", ascending=False).head(1)
        lines = []
        for col in df.columns:
            lines.append(f"{col}: {df.iloc[0][col]}")
        header = (
            f"# Company Fundamentals for {ts_code} [Tushare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
        return header + "\n".join(lines)
    except Exception as e:
        return f"[Tushare] Error fetching fundamentals for '{ticker}': {e}"


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get balance sheet from Tushare Pro (A-share only)."""
    if not _is_a_share(ticker):
        return f"[Tushare] Balance sheet only supports A-share. Received: '{ticker}'"
    try:
        pro = _get_pro()
        ts_code = _to_ts_code(ticker)
        report_type = "1" if freq == "annual" else "1,2,3,4,5"
        df = pro.balancesheet(ts_code=ts_code, fields=(
            "ts_code,ann_date,end_date,total_assets,total_liab,total_hldr_eqy_exc_min_int,"
            "money_cap,accounts_receiv,inventories,lt_loan,notes_receiv,goodwill"
        ))
        if df is None or df.empty:
            return f"No balance sheet data found for '{ticker}'"
        csv_str = df.head(8).to_csv(index=False)
        header = (
            f"# Balance Sheet for {ts_code} [{freq}] [Tushare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
        return header + csv_str
    except Exception as e:
        return f"[Tushare] Error fetching balance sheet for '{ticker}': {e}"


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get cash flow statement from Tushare Pro (A-share only)."""
    if not _is_a_share(ticker):
        return f"[Tushare] Cash flow only supports A-share. Received: '{ticker}'"
    try:
        pro = _get_pro()
        ts_code = _to_ts_code(ticker)
        df = pro.cashflow(ts_code=ts_code, fields=(
            "ts_code,ann_date,end_date,net_profit,finan_exp,c_fr_sale_sg,"
            "n_cashflow_act,n_cashflow_inv_act,n_cash_flows_fnc_act,"
            "free_cashflow,cap_expend"
        ))
        if df is None or df.empty:
            return f"No cash flow data found for '{ticker}'"
        csv_str = df.head(8).to_csv(index=False)
        header = (
            f"# Cash Flow for {ts_code} [{freq}] [Tushare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
        return header + csv_str
    except Exception as e:
        return f"[Tushare] Error fetching cash flow for '{ticker}': {e}"


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (YYYY-MM-DD, optional)"] = None,
) -> str:
    """Get income statement from Tushare Pro (A-share only)."""
    if not _is_a_share(ticker):
        return f"[Tushare] Income statement only supports A-share. Received: '{ticker}'"
    try:
        pro = _get_pro()
        ts_code = _to_ts_code(ticker)
        df = pro.income(ts_code=ts_code, fields=(
            "ts_code,ann_date,end_date,revenue,total_revenue,total_cogs,"
            "operate_profit,total_profit,income_tax,n_income,n_income_attr_p,"
            "basic_eps,diluted_eps,ebit,ebitda"
        ))
        if df is None or df.empty:
            return f"No income statement data found for '{ticker}'"
        csv_str = df.head(8).to_csv(index=False)
        header = (
            f"# Income Statement for {ts_code} [{freq}] [Tushare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
        return header + csv_str
    except Exception as e:
        return f"[Tushare] Error fetching income statement for '{ticker}': {e}"


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"],
) -> str:
    """Get insider / major shareholder trades from Tushare Pro (A-share only)."""
    if not _is_a_share(ticker):
        return f"[Tushare] Insider transactions only support A-share. Received: '{ticker}'"
    try:
        pro = _get_pro()
        ts_code = _to_ts_code(ticker)
        df = pro.stk_holdertrade(ts_code=ts_code)
        if df is None or df.empty:
            return f"No insider transactions data found for '{ticker}'"
        csv_str = df.to_csv(index=False)
        header = (
            f"# Insider Transactions for {ts_code} [Tushare]\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
        return header + csv_str
    except Exception as e:
        return f"[Tushare] Error fetching insider transactions for '{ticker}': {e}"


# ---------------------------------------------------------------------------
# News
# ---------------------------------------------------------------------------

def get_news(
    ticker: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Get stock-level news from Tushare Pro (requires 120+ points)."""
    try:
        pro = _get_pro()
        # Tushare news API uses a global news source; filter by keyword / ts_code not available
        # Use the general news endpoint and note that stock-specific filter isn't supported
        df = pro.news(src="sina", start_date=_fmt(start_date) + "000000", end_date=_fmt(end_date) + "235959")
        if df is None or df.empty:
            return f"No news found for the period {start_date} to {end_date} [Tushare]"
        articles = []
        for _, row in df.head(20).iterrows():
            title = row.get("title", "N/A")
            content = row.get("content", "")
            snippet = str(content)[:300] + "..." if len(str(content)) > 300 else str(content)
            pub_time = row.get("datetime", "")
            articles.append(f"### {title}\n[{pub_time}]\n{snippet}\n")
        header = (
            f"# News [{start_date} to {end_date}] (ticker: {ticker}) [Tushare]\n"
            f"# {len(articles)} articles\n\n"
        )
        return header + "\n".join(articles)
    except Exception as e:
        return f"[Tushare] Error fetching news for '{ticker}': {e}"


def get_global_news(
    curr_date: str,
    look_back_days: int = 7,
    limit: int = 10,
) -> str:
    """Get global financial news from Tushare Pro."""
    from datetime import datetime, timedelta
    try:
        end_dt = datetime.strptime(curr_date[:10], "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=look_back_days)
        start_date = start_dt.strftime("%Y%m%d")
        end_date = end_dt.strftime("%Y%m%d")
        pro = _get_pro()
        df = pro.news(src="reuters", start_date=start_date + "000000", end_date=end_date + "235959")
        if df is None or df.empty:
            df = pro.news(src="sina", start_date=start_date + "000000", end_date=end_date + "235959")
        if df is None or df.empty:
            return f"No global news found for the period {start_date} to {end_date} [Tushare]"
        articles = []
        for _, row in df.head(limit).iterrows():
            title = row.get("title", "N/A")
            content = row.get("content", "")
            snippet = str(content)[:300] + "..." if len(str(content)) > 300 else str(content)
            pub_time = row.get("datetime", "")
            articles.append(f"### {title}\n[{pub_time}]\n{snippet}\n")
        header = (
            f"# Global News [{start_date} to {end_date}] [Tushare]\n"
            f"# {len(articles)} articles\n\n"
        )
        return header + "\n".join(articles)
    except Exception as e:
        return f"[Tushare] Error fetching global news: {e}"
