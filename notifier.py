# -*- coding: utf-8 -*-
"""
PlanA 云端实时告警与复盘推送模块 (Notifier)
零额外依赖，原生支持：
- 飞书群机器人 Webhook (open.feishu.cn / open.larksuite.com)
- 钉钉群机器人 Webhook (oapi.dingtalk.com)
- 企业微信群机器人 Webhook (qyapi.weixin.qq.com)
- Telegram Bot (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID)
- 通用 JSON Webhook (发送 {"title", "content", "level", "timestamp"})
"""
from __future__ import annotations

from typing import Dict, Optional
import requests

from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, WEBHOOK_TYPE, WEBHOOK_URL
from market_data import get_cn_now


class CloudNotifier:
    def __init__(
        self,
        webhook_url: Optional[str] = None,
        webhook_type: Optional[str] = None,
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
    ):
        self.webhook_url = (webhook_url if webhook_url is not None else WEBHOOK_URL).strip()
        self.webhook_type = (webhook_type if webhook_type is not None else WEBHOOK_TYPE).strip().lower()
        self.telegram_token = (
            telegram_token if telegram_token is not None else TELEGRAM_BOT_TOKEN
        ).strip()
        self.telegram_chat_id = (
            telegram_chat_id if telegram_chat_id is not None else TELEGRAM_CHAT_ID
        ).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.webhook_url) or bool(self.telegram_token and self.telegram_chat_id)

    def detect_channel(self) -> str:
        if self.webhook_url:
            if self.webhook_type and self.webhook_type != "auto":
                return self.webhook_type
            url_l = self.webhook_url.lower()
            if "feishu.cn" in url_l or "larksuite.com" in url_l:
                return "feishu"
            if "dingtalk.com" in url_l:
                return "dingtalk"
            if "weixin.qq.com" in url_l:
                return "wecom"
            return "generic"
        if self.telegram_token and self.telegram_chat_id:
            return "telegram"
        return "none"

    def status_summary(self) -> Dict[str, object]:
        return {
            "configured": self.is_configured,
            "channel": self.detect_channel(),
        }

    def send(self, title: str, content: str, level: str = "INFO") -> Dict[str, object]:
        """发送一条实时推送通知；未配置或网络异常时安全降级，绝不中断交易主流程。"""
        if not self.is_configured:
            return {"ok": False, "skipped": True, "channel": "none", "detail": "未配置推送通道"}

        now_s = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
        full_text = f"[{level}] {title}\n时间: {now_s}\n\n{content}".strip()
        channel = self.detect_channel()

        try:
            if channel == "telegram":
                url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
                resp = requests.post(
                    url,
                    json={
                        "chat_id": self.telegram_chat_id,
                        "text": full_text[:4000],
                        "disable_web_page_preview": True,
                    },
                    timeout=8.0,
                )
                resp.raise_for_status()
                return {"ok": True, "channel": "telegram", "status_code": resp.status_code}

            if channel == "feishu":
                payload = {
                    "msg_type": "text",
                    "content": {"text": full_text[:4000]},
                }
            elif channel == "dingtalk":
                payload = {
                    "msgtype": "markdown",
                    "markdown": {
                        "title": title,
                        "text": f"### [{level}] {title}\n> 时间: `{now_s}`\n\n{content}"[:4000],
                    },
                }
            elif channel == "wecom":
                payload = {
                    "msgtype": "markdown",
                    "markdown": {
                        "content": f"**[{level}] {title}**\n> 时间: {now_s}\n\n{content}"[:4000]
                    },
                }
            else:
                payload = {
                    "title": title,
                    "content": content,
                    "level": level,
                    "timestamp": now_s,
                }

            resp = requests.post(self.webhook_url, json=payload, timeout=8.0)
            resp.raise_for_status()
            return {"ok": True, "channel": channel, "status_code": resp.status_code}
        except Exception as exc:
            print(f"[PlanA Notifier] 推送失败 ({channel}): {exc}", flush=True)
            return {"ok": False, "channel": channel, "error": str(exc)}
