# inference_client

调用 vllm(OpenAI 兼容)服务器的**客户端库**,统一给其它工具包提供
**文本 LLM** 与**多模态 VLM** 接口。后端可以是本地 vllm、远程 vllm、
DashScope 等任意 OpenAI 兼容服务。

> 这是**库**,不是可执行脚本——没有 `main()`/CLI,正常用法是被 import。
> 「起 SSH 隧道 / 选解释器」是调用方 `run_*.sh` 的职责,不在本包内。

## 依赖

需要 `openai` + `Pillow`。**项目根 `.venv` 只有 numpy/scipy,不满足**,
请在装了依赖的环境运行(如参考项目的 conda `vllm` 环境):

```bash
pip install -r requirements.txt
```

## 在其它工具包中调用

```python
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))  # tools/ 入 path

from inference_client import InferenceClient, ClientConfig, extract_json

client = InferenceClient(ClientConfig.from_env())          # 读 INFERENCE_* 环境变量

# 文本 LLM
text = client.chat(prompt="用一句话描述这个室内场景", system="你是场景理解助手")

# 多模态 VLM(图像=路径 / http链接 / data URL)
raw  = client.chat_with_images("图中有哪些家具?", ["/path/frame.jpg"])
data = extract_json(raw)                                    # 需要结构化输出时
```

采样参数可在调用时覆盖 config 默认值:`client.chat(prompt=..., temperature=0.0, max_tokens=1024)`。

## 配置(环境变量)

`ClientConfig.from_env()` 识别以下变量(前缀默认 `INFERENCE_`):

| 变量 | 说明 | 默认 |
|------|------|------|
| `INFERENCE_BASE_URL` | 服务根路径 | `http://localhost:8000/v1` |
| `INFERENCE_MODEL` | 模型名 / 权重路径 | (空) |
| `INFERENCE_API_KEY` | 鉴权,本地部署占位即可 | `EMPTY` |
| `INFERENCE_TEMPERATURE` / `INFERENCE_MAX_TOKENS` | 采样参数 | `0.1` / `4096` |
| `INFERENCE_TIMEOUT` / `INFERENCE_MAX_RETRIES` | 超时/重试 | `120` / `2` |
| `INFERENCE_ENABLE_THINKING` | Qwen 思考开关(留空=不干预) | 不设置 |

## 远程服务器 + SSH 隧道(放在调用方的 run 脚本里)

服务在远程(如 `119.45.181.200:8001`)时,调用方 `run_*.sh` 负责建隧道 +
指定解释器,把 `INFERENCE_BASE_URL` 指到本地转发端口。骨架(移植自
`TEST_VLM_EXPL_1.0/scripts/run_vllm_ssh.sh`):

```bash
#!/bin/bash
set -e
export NO_PROXY="localhost,127.0.0.1,$NO_PROXY"

HOST="ubuntu@119.45.181.200"; PORT=8001; PASS="******"
MODEL="/diff/models/Qwen/Qwen3-VL-4B-Instruct"
PY="$HOME/miniconda3/envs/vllm/bin/python"   # 含 openai+Pillow 的解释器

# 建隧道(端口已占用则复用)
if ! ss -tln | grep -q ":${PORT} "; then
    sshpass -p "$PASS" ssh -fN -L ${PORT}:localhost:${PORT} "$HOST"
fi

# 注入配置,跑调用方自己的业务脚本(该脚本 import inference_client)
export INFERENCE_BASE_URL="http://localhost:${PORT}/v1"
export INFERENCE_MODEL="$MODEL"
env http_proxy="" https_proxy="" "$PY" your_tool_main.py "$@"
```
