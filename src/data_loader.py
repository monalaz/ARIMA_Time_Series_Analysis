from __future__ import annotations
import pandas as pd
from pathlib import Path
from typing import Dict, List

_CANDIDATES: Dict[str, list[str]] = {
    "date": ["date", "Date", "DATE", "time", "Time", "TIME", "Time Serie", "Time Series"],
    "symbol": ["symbol", "Symbol", "ticker", "Ticker", "Name"],
    "adj_close": ["Adj Close", "adj_close", "adjclose", "AdjClose"],
    "close": ["Close", "close", "last", "Price"],
    "open": ["Open", "open"],
    "high": ["High", "high"],
    "low":  ["Low", "low"],
    "volume": ["Volume", "volume", "Vol."]
}

def _auto_rename(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    cols_lower = {c.lower(): c for c in df.columns}
    for std, cands in _CANDIDATES.items():
        for c in cands:
            if c in df.columns:
                mapping[c] = std
                break
            if c.lower() in cols_lower:
                mapping[cols_lower[c.lower()]] = std
                break
    return df.rename(columns=mapping)

def _melt_wide_forex(df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide forex table (Date + many currency columns) to long (date, symbol, price)."""
    # date kolonunu bul
    date_col = None
    for c in df.columns:
        if c.lower() in [x.lower() for x in _CANDIDATES["date"]]:
            date_col = c
            break
    if date_col is None:
        raise ValueError("Could not detect date column in wide forex table.")
    # sayısal kolonları al
    value_cols: List[str] = []
    for c in df.columns:
        if c == date_col:
            continue
        # coerce numeric
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() > 0.05:   # yeterince sayısal gözlem varsa
            value_cols.append(c)
            df[c] = s
    long = df.melt(id_vars=[date_col], value_vars=value_cols,
                   var_name="symbol", value_name="price")
    long = long.rename(columns={date_col: "date"})
    return long

def load_prices(data_dir: str | Path, prices_file: str) -> pd.DataFrame:
    """Load CSV (stocks or forex). Returns long table with columns: date, symbol, price, [volume?]."""
    p = Path(data_dir) / prices_file
    # ayırıcıyı otomatik algıla
    if p.suffix.lower() == ".xlsx":
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p, sep=None, engine="python")
    # otomatik yeniden adlandır
    df = _auto_rename(df)

    # 1) Eğer zaten (date,symbol,close/adj_close) yapısı varsa:
    if ("date" in df.columns) and ("symbol" in df.columns) and (
        ("adj_close" in df.columns) or ("close" in df.columns) or ("price" in df.columns)
    ):
        if "price" not in df.columns:
            df["price"] = df["adj_close"] if "adj_close" in df.columns else df["close"]
        out = df[["date", "symbol", "price"] + ([c for c in ["volume"] if c in df.columns])].copy()

    # 2) Aksi halde geniş format Forex ise uzun formata çevir:
    else:
        long = _melt_wide_forex(df)
        out = long[["date", "symbol", "price"]].copy()

    # tip & düzen
    out["date"] = pd.to_datetime(out["date"], utc=False)
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    out = out.sort_values(["symbol", "date"]).dropna(subset=["price"])
    return out

def list_tickers(df: pd.DataFrame) -> list[str]:
    return sorted(df["symbol"].unique().tolist())

def slice_ticker(df, ticker: str) -> pd.DataFrame:
    ticker_up = str(ticker).upper()
    cols = ["date", "price"]
    if "volume" in df.columns:
        cols.append("volume")

    tdf = df.loc[df["symbol"] == ticker_up, cols].copy()
    tdf = tdf.set_index("date")
    tdf = tdf[~tdf.index.duplicated(keep="last")]

    tdf = tdf.asfreq("B")
    tdf["price"] = tdf["price"].ffill()
    if "volume" in tdf.columns:
        tdf["volume"] = tdf["volume"].fillna(0)

    return tdf

