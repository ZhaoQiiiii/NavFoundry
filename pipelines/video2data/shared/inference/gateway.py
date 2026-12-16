"""Bounded model calls with allowlisted endpoints, env secrets and auditable receipts.

This is a client adapter, not a replacement for server-side quotas or priority
scheduling. It deliberately does not rotate identities to bypass limits.
"""
import copy
import os
import re
import threading
import time
import uuid
from urllib.parse import urlsplit

import requests
from video2data.shared.utils.timing import span
from video2data.shared.contracts import reject_embedded_secrets
from video2data.shared.storage.local import digest


def validate_shared_model(config, require_vision=True):
    reject_embedded_secrets(config)
    p = urlsplit(config["endpoint"])
    if p.scheme not in {"http", "https"} or not p.hostname or p.username or p.password or p.query or p.fragment:
        raise ValueError("invalid_shared_endpoint")
    if not (p.path == "/v1/chat/completions" or re.fullmatch(r"/instances/[a-z0-9-]+/v1/chat/completions",p.path)) or config["endpoint"] not in config.get("allowed_endpoints", []):
        raise ValueError("shared_endpoint_not_allowlisted")
    if p.scheme != "https" and p.hostname not in {"localhost", "127.0.0.1", "::1"} and config.get("allow_insecure_http") is not True:
        raise ValueError("shared_endpoint_requires_https")
    if config.get("mode") != "shared" or config.get("managed_service"):
        raise ValueError("shared_service_must_not_be_managed_locally")
    if not config.get("model") or not config.get("revision"):
        raise ValueError("shared_model_identity_required")
    if require_vision and config.get("supports_vision") is not True:
        raise ValueError("shared_vision_capability_required")
    if config.get("supports_json_schema") is not True:
        raise ValueError("shared_structured_output_required")
    key_env = config.get("api_key_env", "")
    if key_env and not re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", key_env):
        raise ValueError("invalid_credential_environment_name")
    if not key_env and config.get("allow_no_auth") is not True:
        raise ValueError("shared_credential_reference_required")
    for key, default, low, high in (("concurrency", 1, 1, 8), ("max_retries", 2, 0, 5), ("rpm", 30, 1, 6000)):
        value = config.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError("invalid_shared_resource_limit")
    return config


class SharedModelClient:
    def __init__(self, config, require_vision=True):
        self.config = copy.deepcopy(validate_shared_model(config, require_vision))
        self.session = requests.Session()
        self.session.trust_env = False
        self.semaphore = threading.BoundedSemaphore(config.get("concurrency", 1))
        self.lock = threading.Lock()
        self.next_allowed = 0.0
        self.receipts = []

    def post(self, payload, context=None):
        if payload.get("model") != self.config["model"]:
            raise ValueError("shared_request_model_mismatch")
        key_env = self.config.get("api_key_env")
        key = os.environ.get(key_env, "") if key_env else ""
        if key_env and not key:
            raise ValueError("shared_credential_environment_missing")
        overall_started = time.monotonic()
        with span('model.client_concurrency_wait'):
            acquired = self.semaphore.acquire(timeout=self.config.get("queue_timeout_seconds", 60))
        queue_seconds = time.monotonic()-overall_started
        if not acquired:
            raise RuntimeError("shared_local_queue_timeout")
        request_id = str(uuid.uuid4())
        headers = {"Content-Type": "application/json", "X-Request-ID": request_id}
        if key:
            headers["Authorization"] = "Bearer " + key
        started = time.monotonic()
        receipt = {"client_request_id": request_id, "context": copy.deepcopy(context or {}), "input_sha256": digest(payload),
                   "model_requested": self.config["model"], "configured_revision": self.config["revision"],
                   "revision_basis": "deployment_configuration_not_weights_attestation", "attempts": [],
                   "scheduling_scope": "client_limits_only_server_policy_not_verified",
                   "client_queue_seconds":queue_seconds, "rate_limit_seconds":0., "http_seconds":0., "retry_wait_seconds":0.}
        try:
            for attempt in range(self.config.get("max_retries", 2) + 1):
                with self.lock:
                    delay = max(0, self.next_allowed - time.monotonic())
                    self.next_allowed = max(time.monotonic(), self.next_allowed) + 60 / self.config.get("rpm", 30)
                if delay:
                    with span('model.client_rate_limit_wait'):
                        wait_started=time.monotonic();time.sleep(delay)
                        receipt['rate_limit_seconds'] += time.monotonic()-wait_started
                try:
                    http_started=time.monotonic()
                    with span('model.http_including_service_wait'):
                        response = self.session.post(self.config["endpoint"], json=payload, headers=headers,
                            timeout=self.config.get("timeout_seconds", 300), allow_redirects=False)
                except requests.RequestException:
                    receipt["attempts"].append({"attempt": attempt, "error": "transport_error_submission_may_have_reached_service"})
                    # Unknown acceptance: do not silently multiply compute/cost.
                    raise RuntimeError("shared_transport_error") from None
                finally:
                    receipt['http_seconds'] += time.monotonic()-http_started
                receipt["attempts"].append({"attempt": attempt, "status_code": response.status_code})
                if response.status_code in {429, 503} and attempt < self.config.get("max_retries", 2):
                    try:
                        delay = float(response.headers.get("Retry-After", 2 ** attempt))
                    except ValueError:
                        delay = 2 ** attempt
                    with span('model.retry_wait'):
                        wait_started=time.monotonic();time.sleep(min(30, max(0, delay)))
                        receipt['retry_wait_seconds'] += time.monotonic()-wait_started
                    continue
                if response.status_code != 200:
                    code='shared_http_'+str(response.status_code)
                    if response.status_code==400:
                        # Persist only an allowlisted classification, never arbitrary server text.
                        text=response.text[:4096].lower()
                        if 'maximum context length' in text or 'context_length_exceeded' in text:
                            code='shared_context_limit_exceeded'
                    receipt['error_code']=code
                    raise RuntimeError(code)
                try:
                    result = response.json()
                    accepted=self.config.get('accepted_response_models',[self.config['model']])
                    if result.get("model") not in accepted:
                        raise ValueError("shared_response_model_mismatch")
                    if not result["choices"][0]["message"].get("content"):
                        raise ValueError("shared_response_content_empty")
                except (KeyError, IndexError, TypeError, requests.exceptions.JSONDecodeError):
                    raise ValueError("shared_response_invalid") from None
                receipt.update(status="succeeded", server_request_id=response.headers.get("x-request-id") or result.get("id"),
                    backend=response.headers.get('X-MaaS-Backend'),
                    model_returned=result["model"], usage=result.get("usage"), system_fingerprint=result.get("system_fingerprint"))
                return result
            raise RuntimeError("shared_retry_exhausted")
        finally:
            receipt.setdefault("status", "failed")
            receipt["seconds"] = time.monotonic() - overall_started
            with self.lock:
                self.receipts.append(receipt)
            self.semaphore.release()
