"""VLM client key rotation tests (no network or model calls)."""

from video2data.shared.tasks.annotation.vlm_caption.vlm_client import VLMClient


def test_round_robin_keys():
    client = VLMClient(url="http://x", model="m", api_keys=["a", "b", "c"])
    picks = [client._next_key() for _ in range(7)]
    assert picks == ["a", "b", "c", "a", "b", "c", "a"]


def test_no_keys_returns_none():
    client = VLMClient(url="http://x", model="m", api_keys=[])
    assert client._next_key() is None
