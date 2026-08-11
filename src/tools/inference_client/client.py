#!/usr/bin/env python3

import time

from openai import OpenAI  # type: ignore

from .config import ClientConfig
from .utils import build_vision_content


class InferenceError(RuntimeError):
    """推理请求失败(重试用尽后仍未成功)。"""


class InferenceClient:
    def __init__(self, config: ClientConfig = None):
        self.config = config or ClientConfig()
        self._client = OpenAI(base_url=self.config.base_url, api_key=self.config.api_key)

    def health_check(self, timeout: float = 5.0) -> bool:
        """快速探测推理服务是否可达"""
        try:
            import urllib.request

            url = self.config.base_url.rstrip("/") + "/models"
            urllib.request.urlopen(url, timeout=timeout)
            return True
        except Exception:
            return False

    def create(self, messages, **overrides) -> str:
        params = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.timeout,
        }
        params.update(overrides)

        if self.config.enable_thinking is not None and "extra_body" not in params:
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.config.enable_thinking}}

        last_err = None
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**params)
                return resp.choices[0].message.content
            except Exception as e:  # openai 各类异常统一兜底后重试
                last_err = e
                if attempt < self.config.max_retries:
                    time.sleep(1.0 * (attempt + 1))  # 线性退避
        raise InferenceError(f"请求失败(已重试 {self.config.max_retries} 次): {last_err}")

    def chat(self, prompt=None, messages=None, system=None, **overrides) -> str:
        """文本对话。传 messages(OpenAI 格式)或 prompt(+可选 system)二选一。

        采样参数(temperature/max_tokens 等)可通过关键字覆盖 config 默认值。
        """
        if messages is None:
            if prompt is None:
                raise ValueError("messages 与 prompt 必须提供其一")
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
        return self.create(messages, **overrides)

    def chat_with_images(self, prompt, images, system=None, **overrides) -> str:
        """图像 + 文本推理。images 为路径/链接/data URL 的可迭代。"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": build_vision_content(prompt, images)})
        return self.create(messages, **overrides)
