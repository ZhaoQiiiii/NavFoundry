"""Local (self-hosted) VLM endpoint registry for captioning.

Local OpenAI-compatible servers (e.g. vLLM) usually need no credentials, so
``api_keys`` defaults to an empty list and no ``Authorization`` header is sent.
Populate it only if the local gateway enforces auth.
"""

local_config = {
    "qwen3.5-9B": {
        "url": "http://localhost:8000/v1/chat/completions",
        "model": "Qwen3.5-9B",
        "api_keys": [],
    },
    "Qwen3.6-35B-A3B": {
        "url": "https://s6kvht3cvpqqqckehu3po.apigateway-cn-beijing.volceapi.com/v1/chat/completions",
        "model": "Qwen3.6-35B-A3B",
        "api_keys": [],
    },
}
