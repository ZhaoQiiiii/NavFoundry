"""API (cloud) VLM endpoint registry for captioning.

Each entry maps a logical model name to its HTTP endpoint, the upstream model
id, and a list of API keys. Multiple keys enable round-robin load balancing in
the VLM client (see ``client.vlm_client.VLMClient``).

Keys are read from this config file (not environment variables). Populate
``api_keys`` with one or more credentials per model; an empty list is rejected
for ``api`` endpoints at resolve time.
"""

api_config = {
    "qwen3.5-plus": {
        "url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "model": "qwen3.5-plus",
        "api_keys": [],
    },
    "seed2.0-pro": {
        "url": "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
        "model": "doubao-seed-2-0-pro-260215",
        "api_keys": [],
    },
}
