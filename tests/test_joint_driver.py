from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest

from experiments.joint_allocation.driver import completion, native_completion


@contextmanager
def fixture_server(payload):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append({"path": self.path, "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))})
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def task():
    return {"task_id": "fixture", "prompt": "Return 12", "prompt_sha256": "fixture", "expected_integer": 12}


def test_chat_completion_retains_answer_and_actual_token_usage():
    with fixture_server({"choices": [{"message": {"content": "12"}}], "usage": {"completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}}) as (url, requests):
        result = completion(url, task(), 2)
    assert result["correct"] and result["measurement_valid"]
    assert result["output_tokens"] == 2 and result["answer"] == "12"
    assert requests[0]["path"] == "/v1/chat/completions"
    assert requests[0]["body"]["cache_prompt"] is False


def test_incorrect_integer_is_not_mistaken_for_transport_success():
    with fixture_server({"choices": [{"message": {"content": "13"}}], "usage": {"completion_tokens": 2}, "timings": {"cache_n": 0}}) as (url, _):
        result = completion(url, task(), 2)
    assert result["measurement_valid"] and not result["correct"]


def test_missing_usage_remains_unavailable():
    with fixture_server({"choices": [{"message": {"content": "12"}}]}) as (url, _):
        result = completion(url, task(), 2)
    assert result["output_tokens"] is None and not result["measurement_valid"]


@pytest.mark.parametrize("extra", [{}, {"timings": {"cache_n": 5}},
    {"timings": {"cache_n": False}}, {"timings": {"cache_n": 0},
     "usage": {"completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}}}])
def test_unverified_or_reused_prompt_cache_invalidates_measurement(extra):
    payload = {"choices": [{"message": {"content": "12"}}], "usage": {"completion_tokens": 2}}
    payload.update(extra)
    with fixture_server(payload) as (url, _):
        result = completion(url, task(), 2)
    assert result["correct"] and result["output_tokens"] == 2
    assert not result["measurement_valid"]
    assert not result["prompt_cache_disabled_verified"]


def test_resource_attribution_does_not_accept_an_unrelated_remote_server():
    with pytest.raises(ValueError, match="loopback"):
        completion("https://example.com", task(), 2)


@pytest.mark.parametrize("count,evaluated,cache,valid", [(4, 3, 0, True),
    (3, 3, 0, False), (4, 2, 0, False), (4, 3, 1, False), (4, 3, None, False), (True, 3, 0, False)])
def test_native_fixed_workload_requires_actual_lengths_and_no_cache_reuse(count, evaluated, cache, valid):
    native_task = {"task_id": "fixed", "prompt_sha256": "fixture", "tokens": [1, 2, 3], "output_length": 4}
    with fixture_server({"tokens_predicted": count, "tokens_evaluated": evaluated,
                         "timings": {"cache_n": cache}, "content": "fixture"}) as (url, requests):
        result = native_completion(url, native_task, 2)
    assert result["measurement_valid"] is valid
    assert result["correctness_kind"] == "fixed_token_protocol_not_answer_accuracy"
    assert requests[0]["body"]["ignore_eos"] is True
