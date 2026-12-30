# -*- coding: utf-8 -*-
"""
PlanA Google Cloud Firestore Enterprise 持久化桥接与 Firebase Auth Admin SDK 校验模块
- 在 Cloud Run 环境下使用应用默认凭据 (ADC) 连接命名 Firestore Enterprise 数据库 (plana-quant-db)
- 启动冷启时自动从 Firestore 恢复账户现金、持仓、成交流水、操盘手开关与模型版本，彻底解决 Serverless 重启丢状态问题
- 每次核心写操作后即时写穿 (Write-Through) 同步到 Firestore
- 使用 Firebase Admin SDK 校验前端 Google Sign-In 的 Firebase ID Token（零自定义密码/JWT）
"""
from __future__ import annotations

import json
import os
import traceback
from typing import Dict, Optional, Tuple

from config import (
    FIREBASE_PROJECT_ID,
    FIRESTORE_DATABASE_ID,
    OWNER_EMAIL,
)
from market_data import get_cn_now
from strategies import load_model_params, save_model_params

try:
    import firebase_admin
    from firebase_admin import auth as fb_auth
    from firebase_admin import firestore as fb_firestore
except Exception:
    firebase_admin = None
    fb_auth = None
    fb_firestore = None


class CloudFirebaseStore:
    def __init__(
        self,
        project_id: str = FIREBASE_PROJECT_ID,
        database_id: str = FIRESTORE_DATABASE_ID,
        enable_firestore: Optional[bool] = None,
    ):
        self.project_id = project_id.strip()
        self.database_id = database_id.strip()
        # 默认在 Cloud Run (K_SERVICE) 或显式设置 PLAN_A_USE_FIRESTORE=1 时启用 Firestore 持久化
        if enable_firestore is None:
            enable_firestore = bool(
                (os.environ.get("K_SERVICE") or os.environ.get("PLAN_A_USE_FIRESTORE") == "1")
                and self.project_id
                and self.database_id
            )
        self.auth_enabled = bool(
            (os.environ.get("K_SERVICE") or os.environ.get("PLAN_A_REQUIRE_FIREBASE_AUTH") == "1")
            and self.project_id
            and firebase_admin is not None
        )
        self.firestore_enabled = False
        self._app = None
        self._db = None

        if firebase_admin is not None and self.project_id and (enable_firestore or self.auth_enabled):
            try:
                try:
                    self._app = firebase_admin.get_app()
                except ValueError:
                    self._app = firebase_admin.initialize_app(
                        options={"projectId": self.project_id}
                    )
                if enable_firestore and fb_firestore is not None:
                    self._db = fb_firestore.client(app=self._app, database_id=self.database_id)
                    self.firestore_enabled = True
                    print(
                        f"[PlanA CloudStore] 已连接 Firestore Enterprise: "
                        f"{self.project_id}/{self.database_id}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[PlanA CloudStore] Firebase 初始化降级到本地模式: {exc}", flush=True)
                self.firestore_enabled = False

    def status_summary(self) -> Dict[str, object]:
        return {
            "firebase_project": self.project_id,
            "firestore_database": self.database_id,
            "firestore_active": self.firestore_enabled,
            "firebase_auth_required": self.auth_enabled,
            "owner_restricted": bool(OWNER_EMAIL),
        }

    def verify_id_token(self, id_token: str) -> Tuple[bool, Optional[Dict[str, object]], str]:
        """通过 Firebase Admin SDK 校验前端 Google Sign-In ID Token。"""
        if not self.auth_enabled:
            return True, {"uid": "local", "email": "local"}, ""
        if not id_token:
            return False, None, "请先点击右上角「Google 登录」后再执行操盘或参数修改"
        if fb_auth is None or self._app is None:
            return False, None, "Firebase Auth Admin SDK 未就绪"
        try:
            decoded = fb_auth.verify_id_token(id_token, app=self._app, check_revoked=False)
            email = str(decoded.get("email") or "").lower()
            verified = bool(decoded.get("email_verified", False))
            if OWNER_EMAIL:
                if not verified or email != OWNER_EMAIL:
                    return (
                        False,
                        decoded,
                        f"当前登录账号 ({email or 'unknown'}) 无操盘写权限，请使用项目拥有者 Google 账号登录",
                    )
            return True, decoded, ""
        except Exception as exc:
            return False, None, f"Google 登录凭据无效或已过期，请重新登录 ({exc})"

    # ==========================================================================
    # 启动冷启恢复：Firestore -> 本地 SQLite + model_params.json
    # ==========================================================================
    def hydrate_from_firestore(self, broker, calibrator) -> bool:
        if not self.firestore_enabled or self._db is None:
            return False
        try:
            meta_doc = self._db.collection("plana_state").document("meta").get()
            if not meta_doc.exists:
                print("[PlanA CloudStore] Firestore 首次冷启，正在将初始双账户账本写入云端...", flush=True)
                self.sync_all_to_firestore(broker, calibrator)
                return True

            # 1. 恢复 model_params.json
            mp_doc = self._db.collection("plana_state").document("model_params").get()
            if mp_doc.exists:
                mp_data = mp_doc.to_dict() or {}
                if "etf_core_satellite" in mp_data and "stock_trend_swing" in mp_data:
                    save_model_params(mp_data)

            # 2. 恢复 autopilot_settings
            ap_doc = self._db.collection("plana_state").document("autopilot_settings").get()
            if ap_doc.exists:
                ap_data = ap_doc.to_dict() or {}
                ap_data.pop("updated_at", None)
                calibrator.update_autopilot_settings(**ap_data)

            # 3. 恢复 accounts & positions
            acct_docs = list(self._db.collection("plana_accounts").stream())
            if acct_docs:
                with broker._conn() as conn:
                    for doc in acct_docs:
                        a = doc.to_dict() or {}
                        aid = str(a.get("account_id") or doc.id)
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO accounts
                            (account_id, name, subtitle, strategy_key, initial_cash, cash, peak_equity, max_drawdown_pct, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                aid,
                                str(a.get("name", aid)),
                                str(a.get("subtitle", "")),
                                str(a.get("strategy_key", "")),
                                float(a.get("initial_cash", 0.0)),
                                float(a.get("cash", 0.0)),
                                float(a.get("peak_equity", 0.0)),
                                float(a.get("max_drawdown_pct", 0.0)),
                                str(a.get("created_at", "")),
                            ),
                        )

                    pos_docs = list(self._db.collection("plana_positions").stream())
                    conn.execute("DELETE FROM positions")
                    for doc in pos_docs:
                        p = doc.to_dict() or {}
                        if int(p.get("total_qty", 0)) <= 0:
                            continue
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO positions
                            (account_id, symbol, code, name, sector, t_plus, total_qty, locked_qty, lock_date,
                             avg_cost, highest_price, stop_loss_price, entry_date, entry_reason)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                str(p["account_id"]),
                                str(p["symbol"]),
                                str(p.get("code", "")),
                                str(p.get("name", "")),
                                str(p.get("sector", "")),
                                int(p.get("t_plus", 1)),
                                int(p["total_qty"]),
                                int(p.get("locked_qty", 0)),
                                str(p.get("lock_date", "")),
                                float(p["avg_cost"]),
                                float(p.get("highest_price", p["avg_cost"])),
                                float(p.get("stop_loss_price", 0.0)),
                                str(p.get("entry_date", "")),
                                str(p.get("entry_reason", "")),
                            ),
                        )

                    ord_docs = list(self._db.collection("plana_orders").stream())
                    if ord_docs:
                        orders_sorted = sorted(
                            [d.to_dict() or {} for d in ord_docs],
                            key=lambda x: int(x.get("order_id", 0)),
                        )
                        conn.execute("DELETE FROM orders")
                        for o in orders_sorted:
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO orders
                                (order_id, account_id, trade_time, trade_date, symbol, code, name, side, qty,
                                 fill_price, gross_amount, commission, stamp_duty, transfer_fee, total_fee,
                                 net_cash_effect, realized_pnl, source, reason)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    int(o["order_id"]),
                                    str(o["account_id"]),
                                    str(o["trade_time"]),
                                    str(o["trade_date"]),
                                    str(o["symbol"]),
                                    str(o.get("code", "")),
                                    str(o.get("name", "")),
                                    str(o["side"]),
                                    int(o["qty"]),
                                    float(o["fill_price"]),
                                    float(o.get("gross_amount", 0.0)),
                                    float(o.get("commission", 0.0)),
                                    float(o.get("stamp_duty", 0.0)),
                                    float(o.get("transfer_fee", 0.0)),
                                    float(o.get("total_fee", 0.0)),
                                    float(o.get("net_cash_effect", 0.0)),
                                    float(o.get("realized_pnl", 0.0)),
                                    str(o.get("source", "")),
                                    str(o.get("reason", "")),
                                ),
                            )

            # 4. 恢复最近操盘日志与校准记录
            logs_doc = self._db.collection("plana_state").document("recent_logs").get()
            if logs_doc.exists:
                payload = logs_doc.to_dict() or {}
                with calibrator._conn() as conn:
                    op_logs = payload.get("operator_logs") or []
                    if op_logs:
                        conn.execute("DELETE FROM autopilot_logs")
                        for l in sorted(op_logs, key=lambda x: int(x.get("id", 0))):
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO autopilot_logs
                                (id, log_time, event_type, account_id, summary, details_json)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    int(l["id"]),
                                    str(l["log_time"]),
                                    str(l["event_type"]),
                                    str(l.get("account_id", "ALL")),
                                    str(l["summary"]),
                                    str(l.get("details_json", "{}")),
                                ),
                            )
                    cal_logs = payload.get("calibration_logs") or []
                    if cal_logs:
                        conn.execute("DELETE FROM calibration_logs")
                        for c in sorted(cal_logs, key=lambda x: int(x.get("id", 0))):
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO calibration_logs
                                (id, cal_time, old_version, new_version, upgraded, factor_ic_json,
                                 old_params_json, new_params_json, summary)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    int(c["id"]),
                                    str(c["cal_time"]),
                                    str(c["old_version"]),
                                    str(c["new_version"]),
                                    int(c.get("upgraded", 0)),
                                    str(c.get("factor_ic_json", "{}")),
                                    str(c.get("old_params_json", "{}")),
                                    str(c.get("new_params_json", "{}")),
                                    str(c["summary"]),
                                ),
                            )

            print("[PlanA CloudStore] 已成功从 Firestore 恢复双账户账本、持仓、日志与模型参数", flush=True)
            return True
        except Exception as exc:
            print(f"[PlanA CloudStore] 从 Firestore 恢复失败 (继续使用本地数据): {exc}", flush=True)
            traceback.print_exc()
            return False

    # ==========================================================================
    # 写穿持久化：本地 SQLite + model_params.json -> Firestore
    # ==========================================================================
    def sync_all_to_firestore(self, broker, calibrator) -> bool:
        if not self.firestore_enabled or self._db is None:
            return False
        try:
            now_s = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
            batch = self._db.batch()

            # 1. model_params & autopilot_settings & meta
            mp = load_model_params()
            mp["updated_at"] = str(mp.get("updated_at") or now_s)
            batch.set(self._db.collection("plana_state").document("model_params"), mp)

            ap = calibrator.get_autopilot_settings()
            ap["updated_at"] = now_s
            batch.set(self._db.collection("plana_state").document("autopilot_settings"), ap)

            batch.set(
                self._db.collection("plana_state").document("meta"),
                {"updated_at": now_s, "model_version": mp.get("version", "v2.0.0")},
            )

            # 2. accounts, positions, recent orders
            with broker._conn() as conn:
                accts = [dict(r) for r in conn.execute("SELECT * FROM accounts").fetchall()]
                positions = [dict(r) for r in conn.execute("SELECT * FROM positions").fetchall()]
                orders = [
                    dict(r)
                    for r in conn.execute("SELECT * FROM orders ORDER BY order_id DESC LIMIT 120").fetchall()
                ]

            for a in accts:
                batch.set(self._db.collection("plana_accounts").document(str(a["account_id"])), a)

            # 同步当前持仓，并清理已清仓的旧持仓文档
            active_pos_ids = set()
            for p in positions:
                pid = f"{p['account_id']}__{p['symbol']}"
                active_pos_ids.add(pid)
                batch.set(self._db.collection("plana_positions").document(pid), p)
            for old_doc in self._db.collection("plana_positions").list_documents():
                if old_doc.id not in active_pos_ids:
                    batch.delete(old_doc)

            for o in orders:
                batch.set(self._db.collection("plana_orders").document(str(o["order_id"])), o)

            # 3. 打包最近 50 条操盘日志与 20 条校准记录（节省 Firestore 写入额度）
            with calibrator._conn() as conn:
                op_rows = [
                    dict(r)
                    for r in conn.execute("SELECT * FROM autopilot_logs ORDER BY id DESC LIMIT 50").fetchall()
                ]
                cal_rows = [
                    dict(r)
                    for r in conn.execute("SELECT * FROM calibration_logs ORDER BY id DESC LIMIT 20").fetchall()
                ]
            batch.set(
                self._db.collection("plana_state").document("recent_logs"),
                {
                    "updated_at": now_s,
                    "operator_logs": op_rows,
                    "calibration_logs": cal_rows,
                },
            )

            batch.commit()
            return True
        except Exception as exc:
            print(f"[PlanA CloudStore] 同步写入 Firestore 失败: {exc}", flush=True)
            return False
