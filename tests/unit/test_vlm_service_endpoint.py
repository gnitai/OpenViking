# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Where a completion goes when no caller credential is bound.

The per-user gateway accepts only a caller's JWT, so the static key fails there.
``service_api_base`` names the endpoint that key is for. The requests are real
ones, to a local server that records them.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from openviking.models.llm_credentials import bind_llm_credentials, reset_llm_credentials
from openviking.models.vlm.backends.openai_vlm import GATEWAY_FEATURE_TAG
from openviking_cli.utils.config.vlm_config import VLMConfig

_ANSWER = {
    "id": "c1",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "A summary."},
        }
    ],
}


@pytest.fixture
def server():
    """A chat-completions server; ``requests`` holds what reached it."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body))
            payload = json.dumps(_ANSWER).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", requests
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def caller():
    token = bind_llm_credentials("jwt-abc", "project-7", "3122")
    try:
        yield
    finally:
        reset_llm_credentials(token)


def _vlm(base_url, **config):
    return VLMConfig(
        provider="openai", model="m", api_key="sk-service", api_base=f"{base_url}/user", **config
    ).get_vlm_instance()


def test_work_without_a_caller_goes_to_the_service_endpoint(server):
    base_url, requests = server

    _vlm(base_url, service_api_base=f"{base_url}/v1").get_completion("Summarise this")

    [(path, auth, body)] = requests
    assert path == "/v1/chat/completions"
    assert auth == "Bearer sk-service"
    # The service endpoint reads the feature from the metadata, not from `tags`.
    assert body["metadata"] == {"feature_tags": [GATEWAY_FEATURE_TAG]}
    assert "tags" not in body


async def test_so_does_async_work(server):
    base_url, requests = server

    vlm = _vlm(base_url, service_api_base=f"{base_url}/v1")
    await vlm.get_completion_async("Summarise this")
    await vlm.get_vision_completion_async("Describe this", images=["https://example.com/a.png"])

    assert [path for path, _, _ in requests] == ["/v1/chat/completions"] * 2


def test_a_caller_still_pays_through_the_gateway(server, caller):
    base_url, requests = server

    _vlm(base_url, service_api_base=f"{base_url}/v1").get_completion("Summarise this")

    [(path, auth, body)] = requests
    assert path == "/user/chat/completions"
    assert auth == "Bearer jwt-abc"
    assert body["project_id"] == "project-7"
    assert body["tags"] == [GATEWAY_FEATURE_TAG]


def test_without_the_setting_nothing_changes(server):
    base_url, requests = server

    _vlm(base_url).get_completion("Summarise this")

    [(path, auth, body)] = requests
    assert path == "/user/chat/completions"
    assert auth == "Bearer sk-service"
    assert body["tags"] == [GATEWAY_FEATURE_TAG]
