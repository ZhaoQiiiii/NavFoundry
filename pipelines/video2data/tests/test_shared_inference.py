import json
import requests
import pytest
from video2data.shared.inference import SharedModelClient, validate_shared_model


def config():
    endpoint="http://127.0.0.1:19090/v1/chat/completions"
    return dict(mode="shared",endpoint=endpoint,allowed_endpoints=[endpoint],model="vision-test",
        revision="test-deployment",supports_vision=True,supports_json_schema=True,api_key_env="TEST_PIPELINE_KEY",rpm=6000,max_retries=1)


def response(status=200,model="vision-test"):
    r=requests.Response();r.status_code=status;r.headers["Retry-After"]="0"
    r._content=json.dumps({"model":model,"choices":[{"message":{"content":"{}"}}],"usage":{"total_tokens":7}}).encode()
    return r


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TEST_PIPELINE_KEY","test-credential-never-log")
    monkeypatch.setattr("video2data.shared.inference.gateway.time.sleep",lambda _:None)
    return SharedModelClient(config())


def test_auth_receipt_context_and_no_proxy(client,monkeypatch):
    calls=[]
    def post(*a,**kw):calls.append(kw);return response()
    monkeypatch.setattr(client.session,"post",post)
    context={"phase":"observation"}
    client.post({"model":"vision-test","messages":[]},context)
    context["phase"]="comparison"
    assert client.receipts[0]["context"]["phase"]=="observation"
    assert "test-credential" not in json.dumps(client.receipts)
    assert calls[0]["allow_redirects"] is False and client.session.trust_env is False


def test_429_bounded_retry(client,monkeypatch):
    results=iter([response(429),response()])
    monkeypatch.setattr(client.session,"post",lambda *a,**k:next(results))
    client.post({"model":"vision-test"})
    assert len(client.receipts[0]["attempts"])==2


@pytest.mark.parametrize("status",[301,401,403,500])
def test_nonretryable_errors_sanitized(client,monkeypatch,status):
    def post(*a,**k):
        r=response(status);r._content=b'private body must not leak';return r
    monkeypatch.setattr(client.session,"post",post)
    with pytest.raises(RuntimeError,match="shared_http_"+str(status)):client.post({"model":"vision-test"})
    assert len(client.receipts[0]["attempts"])==1
    assert "private body" not in json.dumps(client.receipts)


def test_ambiguous_timeout_not_resubmitted(client,monkeypatch):
    calls=[]
    def post(*a,**k):calls.append(1);raise requests.Timeout("private")
    monkeypatch.setattr(client.session,"post",post)
    with pytest.raises(RuntimeError,match="shared_transport_error"):client.post({"model":"vision-test"})
    assert len(calls)==1


def test_wrong_model_fails(client,monkeypatch):
    monkeypatch.setattr(client.session,"post",lambda *a,**k:response(model="other"))
    with pytest.raises(ValueError,match="model_mismatch"):client.post({"model":"vision-test"})

def test_verified_instance_allows_only_explicit_returned_model(monkeypatch):
    monkeypatch.setenv('TEST_PIPELINE_KEY','test-credential-never-log')
    endpoint='https://example.test/instances/deepseek-h20/v1/chat/completions'
    c=SharedModelClient(config()|{'endpoint':endpoint,'allowed_endpoints':[endpoint],
        'accepted_response_models':['deepseek-v4.1-flash-1017-h20']})
    monkeypatch.setattr(c.session,'post',lambda *a,**k:response(model='deepseek-v4.1-flash-1017-h20'))
    c.post({'model':'vision-test'})
    assert c.receipts[-1]['model_returned']=='deepseek-v4.1-flash-1017-h20'
    monkeypatch.setattr(c.session,'post',lambda *a,**k:response(model='unverified-model'))
    with pytest.raises(ValueError,match='model_mismatch'):c.post({'model':'vision-test'})


@pytest.mark.parametrize("change",[{"supports_vision":False},{"allowed_endpoints":[]},{"managed_service":True},{"api_key":"literal"},{"concurrency":100}])
def test_unsafe_config_rejected(change):
    with pytest.raises(ValueError):validate_shared_model(config()|change)


def test_missing_credential_never_calls(client,monkeypatch):
    monkeypatch.delenv("TEST_PIPELINE_KEY")
    with pytest.raises(ValueError,match="environment_missing"):client.post({"model":"vision-test"})


def test_context_limit_classified_without_leaking_body(client,monkeypatch):
    r=response(400)
    r._content=b'{"message":"Requested token count exceeds maximum context length; private detail"}'
    monkeypatch.setattr(client.session,'post',lambda *a,**k:r)
    with pytest.raises(RuntimeError,match='shared_context_limit_exceeded'):
        client.post({'model':'vision-test'})
    receipt=client.receipts[-1]
    assert receipt['error_code']=='shared_context_limit_exceeded'
    assert 'private detail' not in json.dumps(receipt)
    assert all(receipt[k]>=0 for k in ['client_queue_seconds','http_seconds','rate_limit_seconds','seconds'])
