#!/usr/bin/env python3

import os
from dataclasses import dataclass


@dataclass
class ClientConfig:
    # 服务器连接
    host: str = "localhost"  # 服务器地址;走 SSH 隧道时填 localhost(隧道已转发到本地)
    port: int = 8000  # 服务端口(对应 shell 的 M_PORT)
    api_key: str = "EMPTY"  # 鉴权;本地/隧道部署的 vllm 无需校验,占位即可
    base_url_override: str = ""  # 直连云端 API 时填完整 URL(如 DashScope);留空则用 host:port

    # 模型
    model: str = ""  # 模型名或权重路径(对应 shell 的 M_PATH)

    # 请求行为
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout: float = 120.0  # 单次请求超时 (s)
    max_retries: int = 2  # 失败重试次数
    enable_thinking: bool = None  # Qwen 思考开关: None=不干预, True/False=显式设置

    @property
    def base_url(self) -> str:
        """openai SDK 用的根地址:优先用覆盖值,否则由 host:port 拼出。"""
        return self.base_url_override or f"http://{self.host}:{self.port}/v1"

    @classmethod
    def from_env(cls, prefix: str = "INFERENCE_"):
        """从环境变量构造,未设置的字段用默认值。

        识别(以默认前缀 INFERENCE_ 为例):
            INFERENCE_HOST / PORT / API_KEY / BASE_URL(覆盖) / MODEL /
            INFERENCE_TEMPERATURE / MAX_TOKENS / TIMEOUT / MAX_RETRIES / ENABLE_THINKING
        """

        def _get(name, default):
            return os.environ.get(prefix + name, default)

        thinking = os.environ.get(prefix + "ENABLE_THINKING")
        if thinking is not None:
            thinking = thinking.lower() in ("1", "true", "yes", "on")

        return cls(
            host=_get("HOST", cls.host),
            port=int(_get("PORT", cls.port)),
            api_key=_get("API_KEY", cls.api_key),
            base_url_override=_get("BASE_URL", cls.base_url_override),
            model=_get("MODEL", cls.model),
            temperature=float(_get("TEMPERATURE", cls.temperature)),
            max_tokens=int(_get("MAX_TOKENS", cls.max_tokens)),
            timeout=float(_get("TIMEOUT", cls.timeout)),
            max_retries=int(_get("MAX_RETRIES", cls.max_retries)),
            enable_thinking=thinking,
        )
