# -*- coding: utf-8 -*-
"""
PlanA 市场行情数据服务
- 实时行情：腾讯财经 L1 五档盘口接口 (qt.gtimg.cn)，毫秒级批量获取最新价、买一卖一、涨跌停价、换手率、PE/PB。
- 历史复权日线：腾讯前复权日线接口 (web.ifzq.gtimg.cn)，支持分段重叠无缝复权拼接 + SQLite 本地持久缓存。
"""
from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import json
import re
try:
    import sqlite3
except ImportError:
    from pysqlite3 import dbapi2 as sqlite3  # type: ignore
import time
from typing import Dict, List, Optional, Tuple

import requests

from config import CN_MARKET_HOLIDAYS, CODE_TO_SYMBOL, DATA_DIR, DB_PATH, SYMBOL_META


def normalize_symbol(raw: str) -> str:
    """将 '510300' / 'SH510300' / 'sh510300' 统一转换为 'sh510300' 或 'sz159915' 格式。"""
    s = raw.strip().lower()
    if s in SYMBOL_META:
        return s
    if s in CODE_TO_SYMBOL:
        return CODE_TO_SYMBOL[s]
    if s.startswith(("sh", "sz", "bj")) and len(s) == 8:
        return s
    if len(s) == 6 and s.isdigit():
        # 沪市：6开头股票、5开头ETF/基金、900等；深市：0/3开头股票、15/16/18开头ETF/基金
        if s.startswith(("5", "6", "9", "11")):
            return f"sh{s}"
        if s.startswith(("0", "1", "2", "3")):
            return f"sz{s}"
        if s.startswith(("4", "8")):
            return f"bj{s}"
    return s


def get_cn_now() -> dt.datetime:
    """获取北京时间 (UTC+8)。"""
    tz_cn = dt.timezone(dt.timedelta(hours=8))
    return dt.datetime.now(tz_cn)


def load_all_holidays() -> Dict[str, str]:
    """合并内置国务院节假日表与可选的 data/custom_holidays.json 自定义休市表。"""
    holidays = dict(CN_MARKET_HOLIDAYS)
    custom_path = DATA_DIR / "custom_holidays.json"
    if custom_path.exists():
        try:
            extra = json.loads(custom_path.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                holidays.update({str(k): str(v) for k, v in extra.items()})
        except Exception:
            pass
    return holidays


def is_trading_day(
    now: Optional[dt.datetime] = None,
    benchmark_quote: Optional[Dict[str, object]] = None,
) -> Tuple[bool, str]:
    """
    三重保险判断当日是否为 A 股真实开盘交易日：
    1. 周六、周日一律休市（即使遇到节假日周末调休补班，A 股也绝不开盘！）
    2. 命中官方节假日休市日历（如元旦、春节、五一、国庆等工作日假期）
    3. 实盘盘口时间戳动态校验（永不过期防线）：工作日 09:26 之后，若交易所基准指数最新行情日期仍停留在过去日期，自动判定为今日休市！
    """
    now = now or get_cn_now()
    date_str = now.strftime("%Y-%m-%d")
    hm = now.hour * 100 + now.minute

    if now.weekday() >= 5:
        return False, "周末休市"

    holidays = load_all_holidays()
    if date_str in holidays:
        return False, f"法定节假日休市 ({holidays[date_str]})"

    if benchmark_quote and hm >= 926:
        q_date = str(benchmark_quote.get("trade_date") or "").strip()
        if q_date and q_date != date_str:
            return False, f"A股休市日 (最新交易日为 {q_date})"

    return True, "交易日"


def get_trading_session_status(
    now: Optional[dt.datetime] = None,
    benchmark_quote: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """判断当前 A 股交易时段状态（含周末与法定节假日识别）。"""
    now = now or get_cn_now()
    trading_day_ok, reason = is_trading_day(now, benchmark_quote=benchmark_quote)
    if not trading_day_ok:
        return {
            "is_open": False,
            "is_trading_day": False,
            "phase": reason,
            "badge": "closed",
        }

    hm = now.hour * 100 + now.minute
    if 915 <= hm < 930:
        return {"is_open": True, "is_trading_day": True, "phase": "早盘集合竞价", "badge": "auction"}
    if 930 <= hm <= 1130:
        return {"is_open": True, "is_trading_day": True, "phase": "交易中 (早盘连续竞价)", "badge": "open"}
    if 1130 < hm < 1300:
        return {"is_open": False, "is_trading_day": True, "phase": "午间休市", "badge": "break"}
    if 1300 <= hm < 1500:
        return {"is_open": True, "is_trading_day": True, "phase": "交易中 (午盘连续竞价)", "badge": "open"}
    if hm < 915:
        return {"is_open": False, "is_trading_day": True, "phase": "盘前未开盘", "badge": "closed"}
    return {"is_open": False, "is_trading_day": True, "phase": "今日已收盘", "badge": "closed"}


class MarketDataService:
    def __init__(self, db_path=DB_PATH):
        self.db_path = str(db_path)
        self._session = requests.Session()
        # 国内行情源直连更快，避免本机残留未启动代理导致 ProxyError
        self._session.trust_env = False
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
                "Referer": "https://gu.qq.com/",
            }
        )
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_klines (
                    symbol TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (symbol, trade_date)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_klines_sym_date ON daily_klines(symbol, trade_date)"
            )

    def _http_get(self, url: str, timeout: float = 8.0) -> requests.Response:
        last_exc = None
        for attempt in range(3):
            try:
                resp = self._session.get(url, timeout=timeout)
                if resp.status_code >= 500 and attempt < 2:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
        # 兜底：尝试启用系统环境代理重试一次
        try:
            fallback = requests.Session()
            fallback.trust_env = True
            fallback.headers.update(self._session.headers)
            resp = fallback.get(url, timeout=min(timeout, 2.5))
            resp.raise_for_status()
            return resp
        except Exception:
            raise last_exc

    @staticmethod
    def _safe_float(val: str, default: float = 0.0) -> float:
        try:
            return float(val) if val not in ("", None, "-") else default
        except (ValueError, TypeError):
            return default

    def fetch_realtime_quotes(self, symbols: List[str]) -> Dict[str, Dict[str, object]]:
        """批量拉取 A 股股票与场内 ETF 实时五档行情。"""
        norm_syms = []
        for s in symbols:
            ns = normalize_symbol(s)
            if ns and ns not in norm_syms:
                norm_syms.append(ns)
        if not norm_syms:
            return {}

        results: Dict[str, Dict[str, object]] = {}
        batch_size = 40
        pattern = re.compile(r'v_([a-z0-9]+)="([^"]*)";')

        for i in range(0, len(norm_syms), batch_size):
            chunk = norm_syms[i : i + batch_size]
            url = f"https://qt.gtimg.cn/q={','.join(chunk)}"
            resp = self._http_get(url, timeout=6.0)
            text = resp.content.decode("gbk", errors="ignore")

            for match in pattern.finditer(text):
                sym = match.group(1).lower()
                fields = match.group(2).split("~")
                if len(fields) < 45:
                    continue

                name = fields[1].strip()
                code = fields[2].strip()
                prev_close = self._safe_float(fields[4])
                raw_price = self._safe_float(fields[3])
                open_px = self._safe_float(fields[5])
                vol_lots = self._safe_float(fields[6])
                bid1 = self._safe_float(fields[9])
                bid1_vol = self._safe_float(fields[10])
                ask1 = self._safe_float(fields[19])
                ask1_vol = self._safe_float(fields[20])
                high = self._safe_float(fields[33])
                low = self._safe_float(fields[34])
                pct_chg = self._safe_float(fields[32])
                change = self._safe_float(fields[31])
                amount_wan = self._safe_float(fields[37])
                turnover_rate = self._safe_float(fields[38])
                pe_ttm = self._safe_float(fields[39]) if len(fields) > 39 else 0.0
                pb = self._safe_float(fields[46]) if len(fields) > 46 else 0.0
                limit_up = self._safe_float(fields[47]) if len(fields) > 47 else 0.0
                limit_down = self._safe_float(fields[48]) if len(fields) > 48 else 0.0

                # 盘前集合竞价未撮合或停牌时 price 可能为 0，估值用昨收兜底
                effective_price = raw_price if raw_price > 0 else prev_close
                is_suspended = (raw_price <= 0 and open_px <= 0 and vol_lots <= 0)

                raw_ts = fields[30].strip()
                formatted_ts = raw_ts
                trade_date = get_cn_now().strftime("%Y-%m-%d")
                if len(raw_ts) == 14 and raw_ts.isdigit():
                    trade_date = f"{raw_ts[0:4]}-{raw_ts[4:6]}-{raw_ts[6:8]}"
                    formatted_ts = f"{trade_date} {raw_ts[8:10]}:{raw_ts[10:12]}:{raw_ts[12:14]}"

                meta = SYMBOL_META.get(sym, {})
                results[sym] = {
                    "symbol": sym,
                    "code": code,
                    "name": meta.get("name", name) or name,
                    "sector": meta.get("sector", "A股标的"),
                    "t_plus": meta.get("t_plus", 1),
                    "price": round(effective_price, 4),
                    "prev_close": round(prev_close, 4),
                    "open": round(open_px if open_px > 0 else effective_price, 4),
                    "high": round(high if high > 0 else effective_price, 4),
                    "low": round(low if low > 0 else effective_price, 4),
                    "bid1": round(bid1, 4),
                    "bid1_vol": int(bid1_vol),
                    "ask1": round(ask1, 4),
                    "ask1_vol": int(ask1_vol),
                    "pct_chg": round(pct_chg, 2),
                    "change": round(change, 4),
                    "volume_lots": int(vol_lots),
                    "amount_wan": round(amount_wan, 2),
                    "turnover_rate": round(turnover_rate, 2),
                    "pe_ttm": round(pe_ttm, 2),
                    "pb": round(pb, 2),
                    "limit_up": round(limit_up, 4),
                    "limit_down": round(limit_down, 4),
                    "timestamp": formatted_ts,
                    "trade_date": trade_date,
                    "is_suspended": is_suspended,
                }
        return results

    def _fetch_kline_window(self, symbol: str, start_date: str, end_date: str) -> List[Dict[str, object]]:
        """拉取单段腾讯前复权日线（上限 640 根）。"""
        try:
            span_days = (dt.date.fromisoformat(end_date) - dt.date.fromisoformat(start_date)).days
            bar_limit = min(640, max(40, span_days + 10))
        except Exception:
            bar_limit = 640
        url = (
            f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
            f"?param={symbol},day,{start_date},{end_date},{bar_limit},qfq"
        )
        resp = self._http_get(url, timeout=10.0)
        payload = resp.json()
        sym_data = (payload.get("data") or {}).get(symbol) or {}
        raw_rows = sym_data.get("qfqday") or sym_data.get("day") or []

        bars = []
        for row in raw_rows:
            if len(row) < 6:
                continue
            try:
                bars.append(
                    {
                        "trade_date": str(row[0]),
                        "open": float(row[1]),
                        "close": float(row[2]),
                        "high": float(row[3]),
                        "low": float(row[4]),
                        "volume": float(row[5]),
                    }
                )
            except (ValueError, TypeError):
                continue
        return bars

    @staticmethod
    def _build_sync_windows(
        start_date: str, end_date: str, step_days: int = 700, overlap_days: int = 20
    ) -> List[Tuple[str, str]]:
        """将任意起止日期拆分为约 2 年一段（每段 < 520 交易日，安全低于腾讯 640 根上限）并带重叠对齐窗。"""
        start_d = dt.date.fromisoformat(start_date) - dt.timedelta(days=15)
        end_d = dt.date.fromisoformat(end_date)
        if start_d >= end_d:
            return [(start_d.isoformat(), end_d.isoformat())]
        windows: List[Tuple[str, str]] = []
        cursor = start_d
        while cursor <= end_d:
            w_end = min(end_d, cursor + dt.timedelta(days=step_days))
            windows.append((cursor.isoformat(), w_end.isoformat()))
            if w_end >= end_d:
                break
            cursor = w_end - dt.timedelta(days=overlap_days)
        return windows

    def sync_historical_klines(
        self,
        symbol: str,
        start_date: str = "2019-01-01",
        end_date: Optional[str] = None,
        force_full: bool = False,
    ) -> List[Dict[str, object]]:
        """
        同步并返回指定标的的前复权日 K 线。
        采用分段重叠反向比例拼接，确保跨年度分红送股复权连续无跳空，并缓存至本地 SQLite。
        """
        symbol = normalize_symbol(symbol)
        end_date = end_date or get_cn_now().strftime("%Y-%m-%d")

        with self._conn() as conn:
            row = conn.execute(
                "SELECT MIN(trade_date) AS min_d, MAX(trade_date) AS max_d, COUNT(*) AS cnt "
                "FROM daily_klines WHERE symbol = ?",
                (symbol,),
            ).fetchone()

        has_history = row and row["cnt"] > 200 and row["min_d"] <= "2019-06-01"
        if has_history and not force_full:
            # 若本地已更新至上一交易日或今日，优先尝试增量拉取最近35天；遇上游偶发5xx自动回退本地缓存
            recent_start = (
                dt.date.fromisoformat(row["max_d"]) - dt.timedelta(days=30)
            ).isoformat()
            try:
                recent_bars = self._fetch_kline_window(symbol, recent_start, end_date)
            except Exception as exc:
                print(f"[MarketData] {symbol} 增量日线暂用本地缓存 ({row['max_d']}): {exc}")
                return self.get_cached_klines(symbol, start_date, end_date)
            if recent_bars:
                overlap_bar = recent_bars[0]
                with self._conn() as conn:
                    old_bar = conn.execute(
                        "SELECT close FROM daily_klines WHERE symbol=? AND trade_date=?",
                        (symbol, overlap_bar["trade_date"]),
                    ).fetchone()
                if old_bar and old_bar["close"] > 0:
                    ratio = overlap_bar["close"] / old_bar["close"]
                    if abs(ratio - 1.0) > 0.003:
                        # 近期发生了分红除权！全量刷新历史前复权序列
                        return self.sync_historical_klines(
                            symbol, start_date=start_date, end_date=end_date, force_full=True
                        )
                self._save_bars(symbol, recent_bars)
            return self.get_cached_klines(symbol, start_date, end_date)

        # 全量动态分段拉取（每段约2年，段间重叠20天用于无缝复权对齐，永久避免2027+超出640根上限）
        windows = self._build_sync_windows(start_date, end_date)
        chunks: List[List[Dict[str, object]]] = []
        for w_start, w_end in windows:
            bars = self._fetch_kline_window(symbol, w_start, w_end)
            if bars:
                chunks.append(bars)

        if not chunks:
            return []

        # 从最新一段向历史段反向拼接：通过重叠日期校验并对齐前复权因子
        merged: Dict[str, Dict[str, object]] = {
            b["trade_date"]: dict(b) for b in chunks[-1]
        }
        for idx in range(len(chunks) - 2, -1, -1):
            older_chunk = chunks[idx]
            adj_factor = 1.0
            for b in reversed(older_chunk):
                d = b["trade_date"]
                if d in merged and b["close"] > 0:
                    adj_factor = merged[d]["close"] / b["close"]
                    break
            for b in older_chunk:
                d = b["trade_date"]
                if d not in merged:
                    merged[d] = {
                        "trade_date": d,
                        "open": round(b["open"] * adj_factor, 4),
                        "high": round(b["high"] * adj_factor, 4),
                        "low": round(b["low"] * adj_factor, 4),
                        "close": round(b["close"] * adj_factor, 4),
                        "volume": b["volume"],
                    }

        ordered_bars = [merged[k] for k in sorted(merged.keys()) if k >= start_date]
        with self._conn() as conn:
            conn.execute("DELETE FROM daily_klines WHERE symbol = ?", (symbol,))
        self._save_bars(symbol, ordered_bars)
        return ordered_bars

    def _save_bars(self, symbol: str, bars: List[Dict[str, object]]) -> None:
        if not bars:
            return
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO daily_klines
                (symbol, trade_date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        symbol,
                        b["trade_date"],
                        b["open"],
                        b["high"],
                        b["low"],
                        b["close"],
                        b["volume"],
                    )
                    for b in bars
                ],
            )

    def get_cached_klines(
        self, symbol: str, start_date: str = "2019-01-01", end_date: str = "2099-12-31"
    ) -> List[Dict[str, object]]:
        symbol = normalize_symbol(symbol)
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT trade_date, open, high, low, close, volume
                FROM daily_klines
                WHERE symbol = ? AND trade_date >= ? AND trade_date <= ?
                ORDER BY trade_date ASC
                """,
                (symbol, start_date, end_date),
            ).fetchall()
        return [dict(r) for r in rows]

    def sync_universe(self, symbols: List[str], start_date: str = "2019-01-01") -> Dict[str, int]:
        """批量同步整个股票/ETF 池的历史复权日线。"""
        counts: Dict[str, int] = {}
        for sym in symbols:
            bars = self.sync_historical_klines(sym, start_date=start_date)
            counts[sym] = len(bars)
        return counts
