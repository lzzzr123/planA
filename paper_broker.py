# -*- coding: utf-8 -*-
"""
PlanA 真实 A 股模拟撮合与账本引擎 (PaperBroker)
严格还原：
1. T+1 交收锁仓机制（支持跨境/黄金/国债 ETF T+0 当日回转）
2. 100股（1手）整数倍申报约束（清仓零股除外）
3. 真实费率（个股最低 5 元佣金、卖出单边 0.05% 印花税、双边过户费；ETF 免印花税）
4. 涨停封死买不进、跌停封死卖不出，优先按实时卖一价(Ask1)/买一价(Bid1)撮合还原盘口价差
"""
from __future__ import annotations

from contextlib import contextmanager
try:
    import sqlite3
except ImportError:
    from pysqlite3 import dbapi2 as sqlite3  # type: ignore
from typing import Dict, List, Optional

from config import ACCOUNT_CONFIGS, DB_PATH, SYMBOL_META
from market_data import get_cn_now, normalize_symbol


class OrderRejectedError(ValueError):
    """订单不符合 A 股真实交易规则时抛出的拒单异常。"""


class PaperBroker:
    def __init__(self, db_path=DB_PATH):
        self.db_path = str(db_path)
        self._init_db()
        self.ensure_accounts()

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
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    subtitle TEXT NOT NULL,
                    strategy_key TEXT NOT NULL,
                    initial_cash REAL NOT NULL,
                    cash REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    account_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    t_plus INTEGER NOT NULL DEFAULT 1,
                    total_qty INTEGER NOT NULL,
                    locked_qty INTEGER NOT NULL DEFAULT 0,
                    lock_date TEXT NOT NULL DEFAULT '',
                    avg_cost REAL NOT NULL,
                    highest_price REAL NOT NULL,
                    stop_loss_price REAL NOT NULL DEFAULT 0.0,
                    entry_date TEXT NOT NULL,
                    entry_reason TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (account_id, symbol)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id TEXT NOT NULL,
                    trade_time TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    fill_price REAL NOT NULL,
                    gross_amount REAL NOT NULL,
                    commission REAL NOT NULL,
                    stamp_duty REAL NOT NULL,
                    transfer_fee REAL NOT NULL,
                    total_fee REAL NOT NULL,
                    net_cash_effect REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id TEXT NOT NULL,
                    snap_time TEXT NOT NULL,
                    snap_date TEXT NOT NULL,
                    total_equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    return_pct REAL NOT NULL,
                    drawdown_pct REAL NOT NULL
                )
                """
            )

    def ensure_accounts(self) -> None:
        now_str = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            for acct_id, cfg in ACCOUNT_CONFIGS.items():
                row = conn.execute(
                    "SELECT account_id FROM accounts WHERE account_id = ?", (acct_id,)
                ).fetchone()
                if not row:
                    init_cash = float(cfg["initial_cash"])
                    conn.execute(
                        """
                        INSERT INTO accounts
                        (account_id, name, subtitle, strategy_key, initial_cash, cash, peak_equity, max_drawdown_pct, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0.0, ?)
                        """,
                        (
                            acct_id,
                            cfg["name"],
                            cfg["subtitle"],
                            cfg["strategy_key"],
                            init_cash,
                            init_cash,
                            init_cash,
                            now_str,
                        ),
                    )

    def reset_account(self, account_id: str) -> None:
        """重置指定模拟账户到初始本金状态。"""
        if account_id not in ACCOUNT_CONFIGS:
            raise ValueError(f"未知账户: {account_id}")
        cfg = ACCOUNT_CONFIGS[account_id]
        init_cash = float(cfg["initial_cash"])
        now_str = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute("DELETE FROM positions WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM orders WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM equity_snapshots WHERE account_id = ?", (account_id,))
            conn.execute(
                """
                UPDATE accounts
                SET cash = ?, peak_equity = ?, max_drawdown_pct = 0.0, created_at = ?
                WHERE account_id = ?
                """,
                (init_cash, init_cash, now_str, account_id),
            )

    def calc_fees(self, account_id: str, side: str, gross_amount: float) -> Dict[str, float]:
        cfg = ACCOUNT_CONFIGS[account_id]
        raw_comm = gross_amount * float(cfg["commission_rate"])
        commission = max(float(cfg["min_commission"]), raw_comm) if gross_amount > 0 else 0.0
        stamp_duty = (
            gross_amount * float(cfg["stamp_duty_sell"]) if side.upper() == "SELL" else 0.0
        )
        transfer_fee = gross_amount * float(cfg["transfer_fee_rate"])
        total_fee = round(commission + stamp_duty + transfer_fee, 2)
        return {
            "commission": round(commission, 2),
            "stamp_duty": round(stamp_duty, 2),
            "transfer_fee": round(transfer_fee, 2),
            "total_fee": total_fee,
        }

    @staticmethod
    def _available_qty(pos_row: sqlite3.Row, current_trade_date: str) -> int:
        total_qty = int(pos_row["total_qty"])
        if int(pos_row["t_plus"]) == 0:
            return total_qty
        if str(pos_row["lock_date"]) == current_trade_date:
            return max(0, total_qty - int(pos_row["locked_qty"]))
        return total_qty

    def place_order(
        self,
        account_id: str,
        symbol: str,
        side: str,
        qty: int,
        quote: Dict[str, object],
        source: str = "AI量化调仓",
        reason: str = "",
        stop_loss_price: float = 0.0,
    ) -> Dict[str, object]:
        """
        按实时行情在虚拟账户中执行真实 A 股规则撮合。
        """
        if account_id not in ACCOUNT_CONFIGS:
            raise OrderRejectedError(f"账户不存在: {account_id}")

        cfg = ACCOUNT_CONFIGS[account_id]
        symbol = normalize_symbol(symbol)
        side = side.upper().strip()
        if side not in ("BUY", "SELL"):
            raise OrderRejectedError("交易方向必须为 BUY 或 SELL")
        qty = int(qty)
        if qty <= 0:
            raise OrderRejectedError("委托股数必须大于 0")

        if quote.get("is_suspended"):
            raise OrderRejectedError(f"{quote.get('name', symbol)} 当前停牌或无有效行情，无法撮合")

        last_px = float(quote.get("price") or 0.0)
        if last_px <= 0:
            raise OrderRejectedError(f"{symbol} 行情价格无效")

        ask1 = float(quote.get("ask1") or 0.0)
        bid1 = float(quote.get("bid1") or 0.0)
        limit_up = float(quote.get("limit_up") or 0.0)
        limit_down = float(quote.get("limit_down") or 0.0)
        slippage = float(cfg["slippage_bps"]) / 10000.0

        now_cn = get_cn_now()
        trade_time = now_cn.strftime("%Y-%m-%d %H:%M:%S")
        trade_date = str(quote.get("trade_date") or now_cn.strftime("%Y-%m-%d"))

        meta = SYMBOL_META.get(symbol, {})
        code = str(quote.get("code") or meta.get("code") or symbol[-6:])
        name = str(quote.get("name") or meta.get("name") or symbol)
        sector = str(quote.get("sector") or meta.get("sector") or "A股标的")
        t_plus = int(quote.get("t_plus") if quote.get("t_plus") is not None else meta.get("t_plus", 1))
        lot_size = int(cfg["lot_size"])

        with self._conn() as conn:
            acct = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            pos = conn.execute(
                "SELECT * FROM positions WHERE account_id = ? AND symbol = ?",
                (account_id, symbol),
            ).fetchone()

            if side == "BUY":
                if qty % lot_size != 0:
                    raise OrderRejectedError(f"A股买入必须为 {lot_size} 股（1手）整数倍，当前申报 {qty} 股")
                # 涨停封死判定：达到涨停价且卖一盘口无挂单
                if limit_up > 0 and last_px >= limit_up - 1e-4 and ask1 <= 0:
                    raise OrderRejectedError(f"{name}({code}) 当前涨停封死无卖盘，无法买入")

                fill_price = ask1 if ask1 > 0 else round(last_px * (1.0 + slippage), 4)
                if limit_up > 0:
                    fill_price = min(fill_price, limit_up)

                gross = round(fill_price * qty, 2)
                fees = self.calc_fees(account_id, "BUY", gross)
                total_cost = round(gross + fees["total_fee"], 2)
                cash = float(acct["cash"])
                if total_cost > cash + 1e-6:
                    raise OrderRejectedError(
                        f"可用资金不足：买入 {name} 需 ¥{total_cost:,.2f}（含手续费¥{fees['total_fee']:.2f}），当前可用 ¥{cash:,.2f}"
                    )

                new_cash = round(cash - total_cost, 2)
                if pos:
                    old_qty = int(pos["total_qty"])
                    new_qty = old_qty + qty
                    # 计入买入手续费后的真实持仓保本成本价
                    new_avg_cost = (float(pos["avg_cost"]) * old_qty + total_cost) / new_qty
                    prev_locked = (
                        int(pos["locked_qty"]) if str(pos["lock_date"]) == trade_date else 0
                    )
                    new_locked = (prev_locked + qty) if t_plus == 1 else 0
                    highest_px = max(float(pos["highest_price"]), fill_price)
                    sl_px = stop_loss_price if stop_loss_price > 0 else float(pos["stop_loss_price"])
                    conn.execute(
                        """
                        UPDATE positions
                        SET total_qty = ?, locked_qty = ?, lock_date = ?, avg_cost = ?,
                            highest_price = ?, stop_loss_price = ?
                        WHERE account_id = ? AND symbol = ?
                        """,
                        (
                            new_qty,
                            new_locked,
                            trade_date if t_plus == 1 else "",
                            round(new_avg_cost, 4),
                            round(highest_px, 4),
                            round(sl_px, 4),
                            account_id,
                            symbol,
                        ),
                    )
                else:
                    new_avg_cost = total_cost / qty
                    new_locked = qty if t_plus == 1 else 0
                    conn.execute(
                        """
                        INSERT INTO positions
                        (account_id, symbol, code, name, sector, t_plus, total_qty, locked_qty, lock_date,
                         avg_cost, highest_price, stop_loss_price, entry_date, entry_reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            account_id,
                            symbol,
                            code,
                            name,
                            sector,
                            t_plus,
                            qty,
                            new_locked,
                            trade_date if t_plus == 1 else "",
                            round(new_avg_cost, 4),
                            round(fill_price, 4),
                            round(stop_loss_price, 4),
                            trade_date,
                            reason,
                        ),
                    )

                conn.execute(
                    "UPDATE accounts SET cash = ? WHERE account_id = ?", (new_cash, account_id)
                )
                net_cash_effect = -total_cost
                realized_pnl = 0.0

            else:  # SELL
                if not pos or int(pos["total_qty"]) <= 0:
                    raise OrderRejectedError(f"当前未持有 {name}({code})，无法卖出")

                total_qty = int(pos["total_qty"])
                avail_qty = self._available_qty(pos, trade_date)
                if qty > avail_qty:
                    locked = total_qty - avail_qty
                    raise OrderRejectedError(
                        f"触发 A 股 T+1 限制：{name} 总持仓 {total_qty} 股，今日新买锁定 {locked} 股需下一交易日可卖，当前可用 {avail_qty} 股"
                    )
                if qty != avail_qty and qty % lot_size != 0:
                    raise OrderRejectedError(
                        f"卖出非清仓单须为 {lot_size} 股整数倍，当前申报 {qty} 股"
                    )
                if limit_down > 0 and last_px <= limit_down + 1e-4 and bid1 <= 0:
                    raise OrderRejectedError(f"{name}({code}) 当前跌停封死无买盘，无法卖出")

                fill_price = bid1 if bid1 > 0 else round(last_px * (1.0 - slippage), 4)
                if limit_down > 0:
                    fill_price = max(fill_price, limit_down)

                gross = round(fill_price * qty, 2)
                fees = self.calc_fees(account_id, "SELL", gross)
                net_proceeds = round(gross - fees["total_fee"], 2)
                realized_pnl = round(net_proceeds - float(pos["avg_cost"]) * qty, 2)
                new_cash = round(float(acct["cash"]) + net_proceeds, 2)

                rem_qty = total_qty - qty
                if rem_qty <= 0:
                    conn.execute(
                        "DELETE FROM positions WHERE account_id = ? AND symbol = ?",
                        (account_id, symbol),
                    )
                else:
                    # 卖出只扣减已解锁可用股数，当日锁仓股数保持不变
                    prev_locked = (
                        int(pos["locked_qty"]) if str(pos["lock_date"]) == trade_date else 0
                    )
                    conn.execute(
                        """
                        UPDATE positions
                        SET total_qty = ?, locked_qty = ?
                        WHERE account_id = ? AND symbol = ?
                        """,
                        (rem_qty, min(rem_qty, prev_locked), account_id, symbol),
                    )

                conn.execute(
                    "UPDATE accounts SET cash = ? WHERE account_id = ?", (new_cash, account_id)
                )
                net_cash_effect = net_proceeds

            cur = conn.execute(
                """
                INSERT INTO orders
                (account_id, trade_time, trade_date, symbol, code, name, side, qty, fill_price,
                 gross_amount, commission, stamp_duty, transfer_fee, total_fee,
                 net_cash_effect, realized_pnl, source, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    trade_time,
                    trade_date,
                    symbol,
                    code,
                    name,
                    side,
                    qty,
                    round(fill_price, 4),
                    gross,
                    fees["commission"],
                    fees["stamp_duty"],
                    fees["transfer_fee"],
                    fees["total_fee"],
                    net_cash_effect,
                    realized_pnl,
                    source,
                    reason,
                ),
            )
            order_id = cur.lastrowid

        return {
            "order_id": order_id,
            "account_id": account_id,
            "symbol": symbol,
            "code": code,
            "name": name,
            "side": side,
            "qty": qty,
            "fill_price": round(fill_price, 4),
            "gross_amount": gross,
            "fees": fees,
            "realized_pnl": realized_pnl,
            "trade_time": trade_time,
            "reason": reason,
        }

    def get_account_valuation(
        self,
        account_id: str,
        quotes: Dict[str, Dict[str, object]],
        record_snapshot: bool = False,
    ) -> Dict[str, object]:
        """根据最新实时行情计算账户净值、每只持仓浮盈浮亏、T+1可用股数及风险状态。"""
        now_cn = get_cn_now()
        today_str = now_cn.strftime("%Y-%m-%d")

        with self._conn() as conn:
            acct = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            pos_rows = conn.execute(
                "SELECT * FROM positions WHERE account_id = ? ORDER BY entry_date ASC, symbol ASC",
                (account_id,),
            ).fetchall()
            order_rows = conn.execute(
                "SELECT * FROM orders WHERE account_id = ? ORDER BY order_id DESC LIMIT 60",
                (account_id,),
            ).fetchall()
            fee_stats = conn.execute(
                """
                SELECT COALESCE(SUM(total_fee), 0) AS sum_fee,
                       COALESCE(SUM(CASE WHEN side='SELL' THEN realized_pnl ELSE 0 END), 0) AS sum_realized,
                       COUNT(*) AS order_cnt
                FROM orders WHERE account_id = ?
                """,
                (account_id,),
            ).fetchone()

            cash = float(acct["cash"])
            initial_cash = float(acct["initial_cash"])
            market_value = 0.0
            unrealized_pnl_total = 0.0
            today_pnl_total = 0.0
            positions_view: List[Dict[str, object]] = []

            for p in pos_rows:
                sym = str(p["symbol"])
                q = quotes.get(sym, {})
                trade_date = str(q.get("trade_date") or today_str)
                cur_px = float(q.get("price") or p["avg_cost"])
                prev_close = float(q.get("prev_close") or cur_px)
                qty = int(p["total_qty"])
                avail_qty = self._available_qty(p, trade_date)
                avg_cost = float(p["avg_cost"])

                # 更新持仓期间最高价（用于移动止损跟踪）
                highest_px = max(float(p["highest_price"]), cur_px)
                if highest_px > float(p["highest_price"]) + 1e-4:
                    conn.execute(
                        "UPDATE positions SET highest_price = ? WHERE account_id = ? AND symbol = ?",
                        (round(highest_px, 4), account_id, sym),
                    )

                mv = round(cur_px * qty, 2)
                cost_amt = round(avg_cost * qty, 2)
                unreal_pnl = round(mv - cost_amt, 2)
                unreal_pct = round((cur_px / avg_cost - 1.0) * 100.0, 2) if avg_cost > 0 else 0.0

                # 今日盈亏：若今日新买入按成交成本对比现价，若隔夜老仓按昨收对比现价
                old_qty = avail_qty if int(p["t_plus"]) == 1 else (
                    0 if str(p["entry_date"]) == trade_date else qty
                )
                new_qty = qty - old_qty
                today_pnl = round(
                    old_qty * (cur_px - prev_close) + new_qty * (cur_px - avg_cost), 2
                )

                sl_px = float(p["stop_loss_price"])
                stop_triggered = (sl_px > 0 and cur_px <= sl_px)

                market_value += mv
                unrealized_pnl_total += unreal_pnl
                today_pnl_total += today_pnl

                positions_view.append(
                    {
                        "symbol": sym,
                        "code": p["code"],
                        "name": p["name"],
                        "sector": p["sector"],
                        "t_plus": int(p["t_plus"]),
                        "total_qty": qty,
                        "available_qty": avail_qty,
                        "locked_qty": qty - avail_qty,
                        "avg_cost": round(avg_cost, 4),
                        "current_price": round(cur_px, 4),
                        "pct_chg_today": float(q.get("pct_chg") or 0.0),
                        "market_value": mv,
                        "unrealized_pnl": unreal_pnl,
                        "unrealized_pct": unreal_pct,
                        "today_pnl": today_pnl,
                        "highest_price": round(highest_px, 4),
                        "stop_loss_price": round(sl_px, 4),
                        "stop_distance_pct": round((cur_px / sl_px - 1.0) * 100.0, 2)
                        if sl_px > 0
                        else None,
                        "stop_triggered": stop_triggered,
                        "entry_date": p["entry_date"],
                        "entry_reason": p["entry_reason"],
                    }
                )

            total_equity = round(cash + market_value, 2)
            for item in positions_view:
                item["weight_pct"] = (
                    round(item["market_value"] / total_equity * 100.0, 1)
                    if total_equity > 0
                    else 0.0
                )

            total_pnl = round(total_equity - initial_cash, 2)
            total_return_pct = (
                round((total_equity / initial_cash - 1.0) * 100.0, 2) if initial_cash > 0 else 0.0
            )
            peak_equity = max(float(acct["peak_equity"]), total_equity)
            cur_dd_pct = (
                round((1.0 - total_equity / peak_equity) * 100.0, 2) if peak_equity > 0 else 0.0
            )
            max_dd_pct = max(float(acct["max_drawdown_pct"]), cur_dd_pct)

            if peak_equity > float(acct["peak_equity"]) or max_dd_pct > float(
                acct["max_drawdown_pct"]
            ):
                conn.execute(
                    "UPDATE accounts SET peak_equity = ?, max_drawdown_pct = ? WHERE account_id = ?",
                    (peak_equity, max_dd_pct, account_id),
                )

            if record_snapshot:
                last_snap = conn.execute(
                    "SELECT snap_time, total_equity FROM equity_snapshots "
                    "WHERE account_id = ? ORDER BY id DESC LIMIT 1",
                    (account_id,),
                ).fetchone()
                snap_time = now_cn.strftime("%Y-%m-%d %H:%M:%S")
                if (
                    not last_snap
                    or abs(float(last_snap["total_equity"]) - total_equity) >= 0.5
                    or last_snap["snap_time"][:13] != snap_time[:13]
                ):
                    conn.execute(
                        """
                        INSERT INTO equity_snapshots
                        (account_id, snap_time, snap_date, total_equity, cash, market_value, return_pct, drawdown_pct)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            account_id,
                            snap_time,
                            today_str,
                            total_equity,
                            cash,
                            round(market_value, 2),
                            total_return_pct,
                            cur_dd_pct,
                        ),
                    )

            snaps = conn.execute(
                "SELECT snap_time, total_equity, return_pct, drawdown_pct "
                "FROM equity_snapshots WHERE account_id = ? ORDER BY id ASC LIMIT 500",
                (account_id,),
            ).fetchall()

        cfg = ACCOUNT_CONFIGS[account_id]
        return {
            "account_id": account_id,
            "name": acct["name"],
            "subtitle": acct["subtitle"],
            "strategy_key": acct["strategy_key"],
            "fee_rule_summary": (
                f"佣金万{cfg['commission_rate']*10000:.1f}(最低¥{cfg['min_commission']:.0f}) | "
                f"卖出印花税{cfg['stamp_duty_sell']*100:.2f}%"
            ),
            "initial_cash": initial_cash,
            "cash": round(cash, 2),
            "market_value": round(market_value, 2),
            "total_equity": total_equity,
            "position_ratio_pct": round(market_value / total_equity * 100.0, 1)
            if total_equity > 0
            else 0.0,
            "total_pnl": total_pnl,
            "total_return_pct": total_return_pct,
            "today_pnl": round(today_pnl_total, 2),
            "unrealized_pnl": round(unrealized_pnl_total, 2),
            "realized_pnl": round(float(fee_stats["sum_realized"]), 2),
            "total_fees_paid": round(float(fee_stats["sum_fee"]), 2),
            "order_count": int(fee_stats["order_cnt"]),
            "current_drawdown_pct": cur_dd_pct,
            "max_drawdown_pct": max_dd_pct,
            "positions": positions_view,
            "recent_orders": [dict(r) for r in order_rows],
            "snapshots": [dict(s) for s in snaps],
        }
