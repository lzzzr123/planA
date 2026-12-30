# -*- coding: utf-8 -*-
"""
PlanA 云端/本地双轨 AI 量化可视化看板与全自动操盘手守护服务 (基于 Tornado)
核心特性：
- 后台线程池非阻塞执行 60 秒 AI 自动操盘心跳（绝不阻塞 Web 看盘接口）
- 交易时段每 60 秒自动巡检持仓：创新高自动上移移动止损线，跌破止损线立即纪律斩仓并推送告警
- 09:38 早盘与 14:42 尾盘按与回测严格一致的调仓周期 (rebalance_days) + 风控应急条件执行调仓
- 15:05 收盘后自动同步日线并运行严格 Walk-Forward + IC 引导模型自矫正
- 原生支持云端 API 令牌鉴权 (PLAN_A_API_TOKEN)、/api/health 健康检查、/api/cron/tick 定时调度与飞书/钉钉/企微/Telegram 实时推送
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import threading
import traceback
from pathlib import Path
from typing import Dict, List

import tornado.ioloop
import tornado.web

from calibrator import QuantCalibrator
from config import (
    ACCOUNT_CONFIGS,
    API_TOKEN,
    BENCHMARK_SYMBOL,
    CRON_SECRET,
    DATA_DIR,
    ETF_UNIVERSE,
    SERVER_HOST,
    SERVER_PORT,
    STOCK_UNIVERSE,
)
from market_data import (
    MarketDataService,
    get_cn_now,
    get_trading_session_status,
    is_trading_day,
    normalize_symbol,
)
from notifier import CloudNotifier
from paper_broker import OrderRejectedError, PaperBroker
from strategies import (
    check_rebalance_due,
    execute_ai_rebalance,
    generate_live_signals,
    load_model_params,
    patrol_intraday_stops_and_trailing,
    run_backtest,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
BT_CACHE_PATH = DATA_DIR / "backtest_cache.json"

ACCOUNT_REBAL_FIELD = {
    "acct_etf_30k": "last_etf_rebalance_date",
    "acct_stock_150k": "last_stock_rebalance_date",
}


class QuantAppContext:
    def __init__(self):
        self.mds = MarketDataService()
        self.broker = PaperBroker()
        self.calibrator = QuantCalibrator()
        self.notifier = CloudNotifier()
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="plana-bg")
        self._autopilot_lock = threading.Lock()
        self.universe_symbols: List[str] = list(
            dict.fromkeys(
                [BENCHMARK_SYMBOL]
                + [x["symbol"] for x in ETF_UNIVERSE]
                + [x["symbol"] for x in STOCK_UNIVERSE]
            )
        )
        self.klines_cache: Dict[str, List[Dict[str, object]]] = {}
        self.backtest_cache: Dict[str, object] = {}
        self.last_quotes: Dict[str, Dict[str, object]] = {}
        self.reload_local_caches()

    def reload_local_caches(self) -> None:
        self.klines_cache = {
            sym: self.mds.get_cached_klines(sym, "2019-01-01")
            for sym in self.universe_symbols
        }
        if BT_CACHE_PATH.exists():
            try:
                self.backtest_cache = json.loads(BT_CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.backtest_cache = {}

    def ensure_initialized(self) -> None:
        bench_bars = self.klines_cache.get(BENCHMARK_SYMBOL, [])
        if len(bench_bars) < 200:
            print("[PlanA] 首次启动正在同步 2019-至今 前复权日线数据...", flush=True)
            self.mds.sync_universe(self.universe_symbols, start_date="2019-01-01")
            self.klines_cache = {
                sym: self.mds.get_cached_klines(sym, "2019-01-01")
                for sym in self.universe_symbols
            }

        if not self.backtest_cache:
            print("[PlanA] 正在生成双账户 2019-至今 样本内外历史回测报告...", flush=True)
            self.compute_and_save_backtests()

        quotes = self.refresh_quotes()
        now_cn = get_cn_now()
        trading_ok, _ = is_trading_day(now_cn, quotes.get(BENCHMARK_SYMBOL))
        if not trading_ok:
            return

        today_str = now_cn.strftime("%Y-%m-%d")
        for acct_id in ACCOUNT_CONFIGS:
            val = self.broker.get_account_valuation(acct_id, quotes, record_snapshot=False)
            if val["order_count"] == 0 and quotes:
                print(f"[PlanA] 正在为 {val['name']} 执行首次 AI 信号模拟建仓...", flush=True)
                res = execute_ai_rebalance(acct_id, self.broker, self.klines_cache, quotes)
                field = ACCOUNT_REBAL_FIELD.get(acct_id)
                if field:
                    self.calibrator.update_autopilot_settings(**{field: today_str})
                self.calibrator.log_event(
                    "INIT_BUILD",
                    f"首次启动自动建仓成交 {len(res['executed_orders'])} 笔 ({res['model_version']})",
                    acct_id,
                )

    def compute_and_save_backtests(self) -> Dict[str, object]:
        bt_res = {}
        for acct_id in ACCOUNT_CONFIGS:
            bt_res[acct_id] = run_backtest(acct_id, self.klines_cache)
        BT_CACHE_PATH.write_text(
            json.dumps(bt_res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.backtest_cache = bt_res
        return bt_res

    def get_all_tracked_symbols(self) -> List[str]:
        extra = []
        with self.broker._conn() as conn:
            rows = conn.execute("SELECT DISTINCT symbol FROM positions").fetchall()
            for r in rows:
                extra.append(str(r["symbol"]))
        return list(dict.fromkeys(self.universe_symbols + extra))

    def refresh_quotes(self) -> Dict[str, Dict[str, object]]:
        syms = self.get_all_tracked_symbols()
        try:
            fresh = self.mds.fetch_realtime_quotes(syms)
            if fresh:
                self.last_quotes.update(fresh)
        except Exception as exc:
            print(f"[PlanA] 实时行情刷新警告 (使用最近缓存兜底): {exc}", flush=True)
            if not self.last_quotes:
                for sym, bars in self.klines_cache.items():
                    if bars:
                        b = bars[-1]
                        prev_c = bars[-2]["close"] if len(bars) > 1 else b["close"]
                        self.last_quotes[sym] = {
                            "symbol": sym,
                            "code": sym[-6:],
                            "name": sym,
                            "price": b["close"],
                            "prev_close": prev_c,
                            "open": b["open"],
                            "high": b["high"],
                            "low": b["low"],
                            "bid1": b["close"],
                            "ask1": b["close"],
                            "pct_chg": round((b["close"] / prev_c - 1.0) * 100.0, 2)
                            if prev_c > 0
                            else 0.0,
                            "trade_date": b["trade_date"],
                            "is_suspended": False,
                        }
        return self.last_quotes

    def _run_scheduled_rebalance_window(
        self,
        quotes: Dict[str, Dict[str, object]],
        settings: Dict[str, object],
        today_str: str,
        event_type: str,
        source_label: str,
        force_cadence: bool = False,
    ) -> Dict[str, object]:
        summary: Dict[str, object] = {}
        notify_lines: List[str] = []
        for acct_id in ACCOUNT_CONFIGS:
            rebal_field = ACCOUNT_REBAL_FIELD.get(acct_id, "")
            last_rebal = str(settings.get(rebal_field) or "") if rebal_field else ""
            is_due, due_reason, _ = check_rebalance_due(
                acct_id, self.broker, self.klines_cache, quotes, last_rebalance_date=last_rebal
            )
            if not is_due and not force_cadence:
                self.calibrator.log_event(
                    "REBALANCE_SKIPPED",
                    f"{source_label}跳过：{due_reason}",
                    acct_id,
                )
                summary[acct_id] = {"skipped": True, "reason": due_reason}
                continue

            res = execute_ai_rebalance(
                acct_id,
                self.broker,
                self.klines_cache,
                quotes,
                source_label=source_label,
            )
            if rebal_field:
                self.calibrator.update_autopilot_settings(**{rebal_field: today_str})
            cnt = len(res["executed_orders"])
            self.calibrator.log_event(
                event_type,
                f"{source_label}完成（{due_reason}）：成交 {cnt} 笔委托 ({res['model_version']})",
                acct_id,
                {"orders": res["executed_orders"], "skipped": res["skipped_notes"]},
            )
            summary[acct_id] = {"skipped": False, "orders": cnt, "reason": due_reason}
            if cnt > 0:
                acct_name = res["valuation"]["name"]
                order_desc = "\n".join(
                    f"  - [{o['side']}] {o['name']}({o['code']}) {o['qty']}股 @ ¥{o['fill_price']}"
                    for o in res["executed_orders"]
                )
                notify_lines.append(
                    f"【{acct_name}】成交 {cnt} 笔（{due_reason}）\n{order_desc}"
                )

        if notify_lines:
            self.notifier.send(
                f"PlanA {source_label}成交提醒",
                "\n\n".join(notify_lines),
                level="TRADE",
            )
        return summary

    def autopilot_tick(self) -> None:
        """每 60 秒触发的非阻塞 AI 操盘心跳调度器（将耗时 IO/回测丢入后台线程池）。"""
        if self._autopilot_lock.locked():
            return
        self.executor.submit(self.run_autopilot_cycle)

    def run_autopilot_cycle(self, force_action: str = "") -> Dict[str, object]:
        """线程安全的 AI 操盘守护执行体，可供内置定时器或 /api/cron/tick 外部调度调用。"""
        if not self._autopilot_lock.acquire(blocking=False):
            return {"ok": True, "skipped": True, "reason": "上一轮巡检仍在执行中"}
        try:
            settings = self.calibrator.get_autopilot_settings()
            if not settings["enabled"] and not force_action:
                return {"ok": True, "skipped": True, "reason": "AI自动操盘总开关已暂停"}

            now_cn = get_cn_now()
            day_ok, day_reason = is_trading_day(now_cn)
            if not day_ok and not force_action:
                return {"ok": True, "skipped": True, "reason": day_reason}

            today_str = now_cn.strftime("%Y-%m-%d")
            time_str = now_cn.strftime("%Y-%m-%d %H:%M:%S")
            hm = now_cn.hour * 100 + now_cn.minute
            in_trading = (930 <= hm <= 1130) or (1300 <= hm <= 1500)
            result: Dict[str, object] = {"ok": True, "time": time_str, "actions": []}

            if in_trading or force_action in ("patrol", "rebalance"):
                quotes = self.refresh_quotes()
                live_day_ok, live_reason = is_trading_day(now_cn, quotes.get(BENCHMARK_SYMBOL))
                if not live_day_ok and not force_action:
                    return {"ok": True, "skipped": True, "reason": live_reason}
                self.calibrator.update_autopilot_settings(last_patrol_time=time_str)

                # 1. 每分钟盘中移动止损与破位斩仓巡检
                if (settings["intraday_stop_patrol"] or force_action == "patrol") and quotes:
                    actions = patrol_intraday_stops_and_trailing(self.broker, quotes)
                    stop_alerts: List[str] = []
                    for act in actions:
                        self.calibrator.log_event(
                            act["type"], act["detail"], act["account_id"], act
                        )
                        if act["type"] in ("STOP_LOSS_SELL", "TRAILING_UP"):
                            stop_alerts.append(f"- [{act['type']}] {act['detail']}")
                    if stop_alerts:
                        self.notifier.send(
                            "PlanA 盘中风控止损/移动止盈触发",
                            "\n".join(stop_alerts),
                            level="ALERT",
                        )
                    result["actions"].append({"patrol_count": len(actions)})

                # 2. 早盘确认窗口 (09:38-09:48) 自动调仓（遵循 rebalance_days 周期 + 应急破位）
                if force_action == "rebalance" or (
                    settings["auto_rebalance"]
                    and 938 <= hm <= 948
                    and settings["last_morning_run"] != today_str
                ):
                    if not force_action:
                        self.calibrator.update_autopilot_settings(last_morning_run=today_str)
                    rebal_info = self._run_scheduled_rebalance_window(
                        quotes,
                        settings,
                        today_str,
                        "MORNING_REBALANCE",
                        "AI早盘自动操盘",
                        force_cadence=(force_action == "rebalance"),
                    )
                    result["actions"].append({"morning_rebalance": rebal_info})

                # 3. 尾盘黄金决断窗口 (14:42-14:52) 自动调仓
                if (
                    not force_action
                    and settings["auto_rebalance"]
                    and 1442 <= hm <= 1452
                    and settings["last_afternoon_run"] != today_str
                ):
                    self.calibrator.update_autopilot_settings(last_afternoon_run=today_str)
                    rebal_info = self._run_scheduled_rebalance_window(
                        quotes,
                        settings,
                        today_str,
                        "AFTERNOON_REBALANCE",
                        "AI尾盘黄金窗操盘",
                        force_cadence=False,
                    )
                    result["actions"].append({"afternoon_rebalance": rebal_info})

            # 4. 收盘后 (15:05-15:40) 自动同步日线并执行 Walk-Forward 模型参数自矫正
            if force_action == "calibrate" or (
                settings["auto_calibrate"]
                and 1505 <= hm <= 1540
                and settings["last_calibration_date"] != today_str
            ):
                quotes = self.refresh_quotes()
                if not force_action and not is_trading_day(now_cn, quotes.get(BENCHMARK_SYMBOL))[0]:
                    return result
                self.mds.sync_universe(self.universe_symbols, start_date="2019-01-01")
                self.klines_cache = {
                    sym: self.mds.get_cached_klines(sym, "2019-01-01")
                    for sym in self.universe_symbols
                }
                cal_res = self.calibrator.run_calibration(
                    self.klines_cache, broker=self.broker, apply_changes=True
                )
                self.reload_local_caches()
                result["actions"].append({"calibration": cal_res["summary"]})
                self.notifier.send(
                    f"PlanA 盘后模型校准完成 ({cal_res['new_version']})",
                    cal_res["summary"],
                    level="UPGRADE" if cal_res["upgraded"] else "INFO",
                )
            return result
        except Exception as exc:
            print(f"[PlanA Autopilot] 巡检异常: {exc}", flush=True)
            traceback.print_exc()
            return {"ok": False, "error": str(exc)}
        finally:
            self._autopilot_lock.release()


class BaseJsonHandler(tornado.web.RequestHandler):
    def initialize(self, ctx: QuantAppContext):
        self.ctx = ctx

    def set_default_headers(self):
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")

    def get_json_body(self) -> dict:
        if not self.request.body:
            return {}
        return json.loads(self.request.body.decode("utf-8"))

    def write_json(self, data: dict, status: int = 200):
        self.set_status(status)
        self.write(json.dumps(data, ensure_ascii=False))

    def _extract_bearer_or_header(self, header_name: str) -> str:
        val = (self.request.headers.get(header_name) or "").strip()
        if val:
            return val
        auth = (self.request.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return ""

    def require_api_auth(self) -> bool:
        """若环境变量设置了 PLAN_A_API_TOKEN，则对所有写操作接口强制校验密钥。"""
        if not API_TOKEN:
            return True
        provided = self._extract_bearer_or_header("X-API-Token")
        if provided and hmac.compare_digest(provided, API_TOKEN):
            return True
        self.write_json(
            {"ok": False, "error": "需要有效的云端访问密钥 (X-API-Token)"}, status=401
        )
        return False

    def require_cron_auth(self) -> bool:
        """校验 /api/cron/tick 定时触发密钥（支持 X-Cron-Secret 或 X-API-Token）。"""
        if not CRON_SECRET:
            return True
        provided = (
            self._extract_bearer_or_header("X-Cron-Secret")
            or self._extract_bearer_or_header("X-API-Token")
        )
        if provided and hmac.compare_digest(provided, CRON_SECRET):
            return True
        self.write_json({"ok": False, "error": "无效的定时任务鉴权密钥"}, status=401)
        return False


class HealthHandler(BaseJsonHandler):
    def get(self):
        mdl = load_model_params()
        settings = self.ctx.calibrator.get_autopilot_settings()
        self.write_json(
            {
                "ok": True,
                "service": "PlanA Quant Cloud",
                "model_version": mdl.get("version", "v2.0.0"),
                "server_time": get_cn_now().strftime("%Y-%m-%d %H:%M:%S"),
                "autopilot_enabled": settings["enabled"],
                "last_patrol_time": settings["last_patrol_time"],
                "auth_required": bool(API_TOKEN),
                "notifier": self.ctx.notifier.status_summary(),
            }
        )


class DashboardApiHandler(BaseJsonHandler):
    def get(self):
        try:
            quotes = self.ctx.refresh_quotes()
            bench_q = quotes.get(BENCHMARK_SYMBOL, {})
            session = get_trading_session_status(benchmark_quote=bench_q)
            accounts_data = {}
            signals_data = {}

            for acct_id in ACCOUNT_CONFIGS:
                val = self.ctx.broker.get_account_valuation(
                    acct_id, quotes, record_snapshot=True
                )
                accounts_data[acct_id] = val
                held_set = {str(p["symbol"]) for p in val["positions"]}
                signals_data[acct_id] = generate_live_signals(
                    acct_id,
                    self.ctx.klines_cache,
                    quotes,
                    val["total_equity"],
                    val["current_drawdown_pct"],
                    held_symbols=held_set,
                )

            autopilot_info = self.ctx.calibrator.get_recent_logs(limit=35)
            self.write_json(
                {
                    "ok": True,
                    "server_time": get_cn_now().strftime("%Y-%m-%d %H:%M:%S"),
                    "session": session,
                    "benchmark_quote": bench_q,
                    "accounts": accounts_data,
                    "signals": signals_data,
                    "backtests": self.ctx.backtest_cache,
                    "autopilot": autopilot_info,
                    "cloud": {
                        "auth_required": bool(API_TOKEN),
                        "notifier": self.ctx.notifier.status_summary(),
                    },
                }
            )
        except Exception as exc:
            traceback.print_exc()
            self.write_json({"ok": False, "error": str(exc)}, status=500)


class AutopilotToggleHandler(BaseJsonHandler):
    def post(self):
        if not self.require_api_auth():
            return
        try:
            body = self.get_json_body()
            updated = self.ctx.calibrator.update_autopilot_settings(**body)
            self.ctx.calibrator.log_event(
                "SETTINGS_CHANGE",
                f"更新 AI 自动操盘手开关: 总开关={'开启' if updated['enabled'] else '暂停'}",
            )
            self.write_json({"ok": True, "settings": updated})
        except Exception as exc:
            self.write_json({"ok": False, "error": str(exc)}, status=400)


class CalibrateModelHandler(BaseJsonHandler):
    async def post(self):
        if not self.require_api_auth():
            return
        try:
            loop = tornado.ioloop.IOLoop.current()

            def _do_calibrate():
                res = self.ctx.calibrator.run_calibration(
                    self.ctx.klines_cache, broker=self.ctx.broker, apply_changes=True
                )
                if res["upgraded"]:
                    self.ctx.reload_local_caches()
                return res

            res = await loop.run_in_executor(self.ctx.executor, _do_calibrate)
            self.write_json({"ok": True, "calibration": res})
        except Exception as exc:
            traceback.print_exc()
            self.write_json({"ok": False, "error": str(exc)}, status=500)


class CronTickHandler(BaseJsonHandler):
    """供 Google Cloud Scheduler / 云主机 Cron / GitHub Actions 定时触发巡检与盘后校准。"""

    async def post(self):
        if not self.require_cron_auth():
            return
        try:
            body = self.get_json_body()
            action = str(body.get("action") or "").strip().lower()
            if action not in ("", "autopilot", "patrol", "rebalance", "calibrate"):
                self.write_json({"ok": False, "error": f"不支持的 action: {action}"}, status=400)
                return
            force_act = "" if action in ("", "autopilot") else action
            loop = tornado.ioloop.IOLoop.current()
            res = await loop.run_in_executor(
                self.ctx.executor, self.ctx.run_autopilot_cycle, force_act
            )
            self.write_json(res)
        except Exception as exc:
            traceback.print_exc()
            self.write_json({"ok": False, "error": str(exc)}, status=500)


class TestNotifyHandler(BaseJsonHandler):
    async def post(self):
        if not self.require_api_auth():
            return
        loop = tornado.ioloop.IOLoop.current()
        res = await loop.run_in_executor(
            self.ctx.executor,
            self.ctx.notifier.send,
            "PlanA 云端实时告警通道连通性测试",
            "恭喜！您的飞书/钉钉/企业微信/Telegram 实时监控告警通道已配置成功，盘中止损、自动调仓与盘后模型进化将第一时间推送。",
            "TEST",
        )
        self.write_json(res, status=200 if res.get("ok") else 400)


class QuoteLookupHandler(BaseJsonHandler):
    def get(self):
        raw_code = self.get_argument("code", "").strip()
        if not raw_code:
            self.write_json({"ok": False, "error": "请输入股票或ETF代码"}, status=400)
            return
        sym = normalize_symbol(raw_code)
        try:
            q_map = self.ctx.mds.fetch_realtime_quotes([sym])
            if sym not in q_map:
                self.write_json(
                    {"ok": False, "error": f"未查询到代码 {raw_code} ({sym}) 的有效A股行情"},
                    status=404,
                )
                return
            self.ctx.last_quotes[sym] = q_map[sym]
            self.write_json({"ok": True, "quote": q_map[sym]})
        except Exception as exc:
            self.write_json({"ok": False, "error": str(exc)}, status=500)


class ManualOrderHandler(BaseJsonHandler):
    def post(self):
        if not self.require_api_auth():
            return
        try:
            body = self.get_json_body()
            account_id = str(body.get("account_id", "acct_etf_30k"))
            raw_symbol = str(body.get("symbol", "")).strip()
            side = str(body.get("side", "BUY")).upper()
            qty = int(body.get("qty", 0))
            stop_loss = float(body.get("stop_loss_price") or 0.0)
            reason = str(body.get("reason") or "手动虚拟委托下单").strip()

            sym = normalize_symbol(raw_symbol)
            q_map = self.ctx.mds.fetch_realtime_quotes([sym])
            quote = q_map.get(sym) or self.ctx.last_quotes.get(sym)
            if not quote:
                self.write_json({"ok": False, "error": f"无法获取 {raw_symbol} 实时行情"}, status=400)
                return
            self.ctx.last_quotes[sym] = quote

            order_res = self.ctx.broker.place_order(
                account_id=account_id,
                symbol=sym,
                side=side,
                qty=qty,
                quote=quote,
                source="手动模拟下单",
                reason=reason,
                stop_loss_price=stop_loss,
            )
            self.write_json({"ok": True, "order": order_res})
        except OrderRejectedError as rej:
            self.write_json({"ok": False, "error": str(rej)}, status=400)
        except Exception as exc:
            traceback.print_exc()
            self.write_json({"ok": False, "error": f"下单异常: {exc}"}, status=500)


class RebalanceHandler(BaseJsonHandler):
    def post(self):
        if not self.require_api_auth():
            return
        try:
            body = self.get_json_body()
            target = body.get("account_id", "ALL")
            quotes = self.ctx.refresh_quotes()
            today_str = get_cn_now().strftime("%Y-%m-%d")
            target_ids = list(ACCOUNT_CONFIGS.keys()) if target == "ALL" else [str(target)]
            results = {}
            for acct_id in target_ids:
                res = execute_ai_rebalance(
                    acct_id, self.ctx.broker, self.ctx.klines_cache, quotes
                )
                results[acct_id] = res
                field = ACCOUNT_REBAL_FIELD.get(acct_id)
                if field:
                    self.ctx.calibrator.update_autopilot_settings(**{field: today_str})
                self.ctx.calibrator.log_event(
                    "MANUAL_TRIGGER_AI",
                    f"触发 AI 调仓：成交 {len(res['executed_orders'])} 笔 ({res['model_version']})",
                    acct_id,
                )
            self.write_json({"ok": True, "results": results})
        except Exception as exc:
            traceback.print_exc()
            self.write_json({"ok": False, "error": str(exc)}, status=500)


class ResetAccountHandler(BaseJsonHandler):
    def post(self):
        if not self.require_api_auth():
            return
        try:
            body = self.get_json_body()
            acct_id = str(body.get("account_id", ""))
            auto_rebuild = bool(body.get("auto_rebuild", False))
            self.ctx.broker.reset_account(acct_id)
            rebuild_res = None
            if auto_rebuild:
                quotes = self.ctx.refresh_quotes()
                rebuild_res = execute_ai_rebalance(
                    acct_id, self.ctx.broker, self.ctx.klines_cache, quotes
                )
                field = ACCOUNT_REBAL_FIELD.get(acct_id)
                if field:
                    self.ctx.calibrator.update_autopilot_settings(
                        **{field: get_cn_now().strftime("%Y-%m-%d")}
                    )
            self.ctx.calibrator.log_event("ACCOUNT_RESET", f"重置模拟账户 {acct_id}", acct_id)
            self.write_json({"ok": True, "account_id": acct_id, "rebuild": rebuild_res})
        except Exception as exc:
            self.write_json({"ok": False, "error": str(exc)}, status=400)


class RefreshBacktestHandler(BaseJsonHandler):
    async def post(self):
        if not self.require_api_auth():
            return
        try:
            loop = tornado.ioloop.IOLoop.current()

            def _do_refresh():
                self.ctx.mds.sync_universe(self.ctx.universe_symbols, start_date="2019-01-01")
                self.ctx.klines_cache = {
                    sym: self.ctx.mds.get_cached_klines(sym, "2019-01-01")
                    for sym in self.ctx.universe_symbols
                }
                return self.ctx.compute_and_save_backtests()

            bt = await loop.run_in_executor(self.ctx.executor, _do_refresh)
            self.write_json({"ok": True, "backtests": bt})
        except Exception as exc:
            traceback.print_exc()
            self.write_json({"ok": False, "error": str(exc)}, status=500)


class IndexPageHandler(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        html_path = STATIC_DIR / "index.html"
        self.write(html_path.read_text(encoding="utf-8"))


def make_app(ctx: QuantAppContext) -> tornado.web.Application:
    return tornado.web.Application(
        [
            (r"/", IndexPageHandler),
            (r"/api/health", HealthHandler, {"ctx": ctx}),
            (r"/api/dashboard", DashboardApiHandler, {"ctx": ctx}),
            (r"/api/autopilot/toggle", AutopilotToggleHandler, {"ctx": ctx}),
            (r"/api/calibrate", CalibrateModelHandler, {"ctx": ctx}),
            (r"/api/cron/tick", CronTickHandler, {"ctx": ctx}),
            (r"/api/notify/test", TestNotifyHandler, {"ctx": ctx}),
            (r"/api/quote", QuoteLookupHandler, {"ctx": ctx}),
            (r"/api/order", ManualOrderHandler, {"ctx": ctx}),
            (r"/api/rebalance", RebalanceHandler, {"ctx": ctx}),
            (r"/api/reset_account", ResetAccountHandler, {"ctx": ctx}),
            (r"/api/refresh_backtest", RefreshBacktestHandler, {"ctx": ctx}),
            (
                r"/static/(.*)",
                tornado.web.StaticFileHandler,
                {"path": str(STATIC_DIR)},
            ),
        ]
    )


def main():
    ctx = QuantAppContext()
    ctx.ensure_initialized()
    app = make_app(ctx)
    app.listen(SERVER_PORT, address=SERVER_HOST)

    # 启动每 60 秒一次的非阻塞 AI 盘中自动盯盘与模型自矫正守护定时器
    patrol_timer = tornado.ioloop.PeriodicCallback(ctx.autopilot_tick, 60_000)
    patrol_timer.start()

    print("=" * 68, flush=True)
    print("  PlanA v2.0 双轨 AI 量化实时模拟看板 + 云端非阻塞操盘守护已启动！", flush=True)
    print(f"  监听地址: http://{SERVER_HOST}:{SERVER_PORT}", flush=True)
    print(
        f"  云端安全鉴权: {'已开启 (PLAN_A_API_TOKEN)' if API_TOKEN else '未开启 (本地模式)'} | "
        f"实时告警推送: {ctx.notifier.detect_channel()}",
        flush=True,
    )
    print("=" * 68, flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
