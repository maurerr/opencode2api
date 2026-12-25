"""Black-box tests for behaviours added by the merged upstream PRs.

Each class names the PR it covers. These run as part of the default Tier 1
suite on this branch (run.sh defaults to test_functional + test_pr_features);
against upstream main most of them fail, because the features are not there.
"""
import json
import subprocess
import time
import unittest

from harness import BIN, Gateway, Mock, chat_json, chat_sse, http_request
from test_functional import Base


FREE_MODEL = "deepseek-v4.1-flash-free"  # a real free model, so the catalog keeps it enabled


def anonymous_gateway(case, mock, **kw):
    """Gateway whose only lane is the anonymous (free-tier) one, pointed at the mock.

    The model name must look free for the anonymous lane to be eligible, and
    the protocol override stands in for the live capability catalog.
    """
    if mock.script is None:
        def script(rec):
            if rec["method"] == "GET" and rec["path"].endswith("/v1/models"):
                return {"json": {"object": "list", "data": [
                    {"id": m, "object": "model"}
                    for m in ("mock-model", "other-model", FREE_MODEL)]}}
        mock.script = script
    config = {
        "anonymous": True,
        "upstream": {"anonymous": f"http://127.0.0.1:{mock.port}/inference"},
        "models": {"protocols": {FREE_MODEL: "chat", "mock-model": "chat", "other-model": "chat"}},
    }
    config.update(kw.pop("config", {}))
    return case.gateway(mock, zen_keys=(), config=config, **kw)


class TestErrorBody(Base):
    """PR #186: upstream error bodies are bounded in time and size."""

    def test_stalled_error_body_does_not_hold_the_request(self):
        def script(rec):
            if rec["method"] == "POST":
                return {"status": 500, "raw": b'{"error":{"message":"partial', "stall": 8}
        m = self.mock(script)
        g = self.gateway(m, config={"retry": {"max_attempts": 1, "timeout_seconds": 30}})
        g.start()
        start = time.time()
        r = g.chat()
        elapsed = time.time() - start
        self.assertGreaterEqual(r.status, 500, r.text)
        self.assertLess(elapsed, 5, f"stalled error body held the request for {elapsed:.1f}s")

    def test_huge_error_body_is_capped(self):
        def script(rec):
            if rec["method"] == "POST":
                return {"status": 502, "raw": b'{"error":{"message":"' + b"x" * (3 << 20) + b'"}}'}
        m = self.mock(script)
        g = self.gateway(m, config={"retry": {"max_attempts": 1, "timeout_seconds": 30}})
        g.start()
        r = g.chat()
        self.assertGreaterEqual(r.status, 500, r.text[:200])
        self.assertLess(len(r.body), (1 << 20) + 65536, "error body forwarded without a size cap")


class TestCustomToolHistory(Base):
    """PR #191 (also in #177): Responses custom_tool_call history is bridged."""

    def test_custom_tool_call_and_output_reach_upstream(self):
        m = self.mock()
        g = self.gateway(m)
        g.start()
        body = {"model": "mock-model", "input": [
            {"role": "user", "content": "patch it"},
            {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch",
             "input": "*** Begin Patch\n*** End Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_1", "output": "patched"},
            {"role": "user", "content": "now summarise"},
        ]}
        r = g.call("POST", "/v1/responses", body)
        self.assertEqual(r.status, 200, r.text)
        upstream = json.dumps(m.posts()[-1]["body"])
        self.assertIn("apply_patch", upstream)
        self.assertIn("Begin Patch", upstream, "freeform custom-tool input was dropped")
        self.assertIn("patched", upstream, "custom_tool_call_output was dropped")


class TestRobustness400s(Base):
    """PR #117: unknown upstream blocks tolerated; dangling previous_response_id repaired."""

    def test_unknown_upstream_content_block_is_skipped(self):
        def script(rec):
            if rec["method"] == "POST":
                out = chat_json()
                out["choices"][0]["message"]["content"] = [
                    {"type": "some_future_block", "data": {"x": 1}},
                    {"type": "text", "text": "hello"},
                ]
                return {"json": out}
        m = self.mock(script)
        g = self.gateway(m)
        g.start()
        # Via the Anthropic bridge, so the gateway actually decodes the
        # upstream content blocks instead of passing chat JSON through.
        r = g.call("POST", "/v1/messages",
                   {"model": "mock-model", "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}]},
                   key=None, headers={"x-api-key": "sk-test", "anthropic-version": "2023-06-01"})
        self.assertEqual(r.status, 200, r.text)
        self.assertIn("hello", r.text)

    def test_dangling_previous_response_id_is_repaired(self):
        seen = []

        def script(rec):
            if rec["method"] != "POST":
                return None
            seen.append(rec)
            if len(seen) == 1:
                return {"status": 400, "json": {"error": {
                    "message": "Referenced response 'resp_gone' was not found or has expired",
                    "type": "invalid_request_error"}}}
            return None
        m = self.mock(script)
        g = self.gateway(m, config={"models": {"protocols": {"mock-model": "responses"}}})
        g.start()
        r = g.call("POST", "/v1/responses",
                   {"model": "mock-model", "input": "hi", "previous_response_id": "resp_gone"})
        self.assertEqual(r.status, 200, r.text)
        self.assertGreaterEqual(len(seen), 2, "gateway did not replay after the stale-reference 400")
        self.assertNotIn("resp_gone", json.dumps(seen[-1]["body"]),
                         "replay still carried the dangling previous_response_id")


class TestGatewayHardening(Base):
    """PR #118: fail fast on a bad listen address; chatty SSE preludes are streamed."""

    def test_bad_listen_address_fails_fast(self):
        raw = json.dumps({"listen": "256.256.256.256:8080", "server_keys": ["a"], "zen_keys": ["z"]})
        g = self.gateway(raw_config=raw)
        g.write_config()
        start = time.time()
        p = subprocess.run([BIN, "-config", g.config_path], capture_output=True, text=True, timeout=20)
        self.assertLess(time.time() - start, 10)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("listen", (p.stdout + p.stderr).lower())

    def test_oversized_sse_prelude_still_streams(self):
        def script(rec):
            if rec["method"] == "POST" and (rec["body"] or {}).get("stream"):
                prelude = ": " + "x" * (1100 * 1024) + "\n\n"
                return {"sse": [prelude] + chat_sse()}
        m = self.mock(script)
        # The prelude bound only applies while waiting for the first event.
        g = self.gateway(m, config={"performance": {"first_event_timeout_seconds": 10}})
        g.start()
        r = g.chat(stream=True)
        self.assertEqual(r.status, 200, r.text[:200])
        self.assertIn("[DONE]", r.text)
        self.assertIn('"Hel"', r.text.replace(" ", ""))


class TestStreamBudget(Base):
    """PR #137: retry.stream_timeout_seconds bounds the stream phase separately."""

    def test_stream_outlives_request_budget(self):
        def script(rec):
            if rec["method"] == "POST" and (rec["body"] or {}).get("stream"):
                return {"sse": chat_sse(parts=tuple("abcdefgh")), "frame_delay": 0.6}
        m = self.mock(script)
        g = self.gateway(m, config={"retry": {"max_attempts": 1, "timeout_seconds": 2,
                                               "stream_timeout_seconds": 30}})
        g.start()
        r = g.chat(stream=True)
        self.assertEqual(r.status, 200, r.text[:200])
        for ch in "abcdefgh":
            self.assertIn(ch, r.text)


class TestCloudflareClientIP(Base):
    """PR #187: opt-in CF-Connecting-IP for WebUI login limits (loopback peers)."""

    def _attempts(self, g, headers, n=25):
        return [g.login("bad-%d" % i, headers=headers).status for i in range(n)]

    def test_cf_header_buckets_are_per_client_when_trusted(self):
        g = self.gateway(self.mock(), extra_args=["-trust-cloudflare-client-ip"])
        g.start()
        statuses = self._attempts(g, {"CF-Connecting-IP": "203.0.113.7"})
        self.assertIn(429, statuses, "login limit never tripped for the first CF client")
        # A different tunneled client must not inherit the first one's lockout.
        r = g.login(headers={"CF-Connecting-IP": "203.0.113.8"})
        self.assertEqual(r.status, 200, r.text)

    def test_cf_header_ignored_without_the_flag(self):
        g = self.gateway(self.mock())
        g.start()
        # Rotating the header must not escape the limit when trust is off.
        statuses = []
        for i in range(25):
            statuses.append(g.login("bad-%d" % i,
                                    headers={"CF-Connecting-IP": f"203.0.113.{i}"}).status)
        self.assertIn(429, statuses)


class TestHiddenModels(Base):
    """PR #119: models.hidden hides individual models from clients."""

    def test_hidden_model_not_listed_or_routable(self):
        m = self.mock()
        g = self.gateway(m, config={"models": {
            "protocols": {"mock-model": "chat", "other-model": "chat"},
            "hidden": ["other-model"]}})
        g.start()
        self.assertTrue(g.wait_exposed())
        ids = [d["id"] for d in g.call("GET", "/v1/models").json()["data"]]
        self.assertIn("mock-model", ids)
        self.assertNotIn("other-model", ids)
        self.assertNotEqual(g.chat(model="other-model").status, 200)


class TestCustomRotation(Base):
    """PR #96: operator-defined rotation groups served like built-in aliases."""

    def test_custom_group_alias_routes_to_member(self):
        m = self.mock()
        g = self.gateway(m, config={"rotation": {
            "sota": {"alias": "sota", "order": ["deepseek-v4.1-flash", "glm-5.3", "grok-4.6",
                                                "kimi-k3", "qwen3.8-max"]},
            "sweet": {"alias": "sweet", "order": []},
            "custom": [{"alias": "fast", "order": ["mock-model"]}],
            "first_output_seconds": 30}})
        g.start()
        self.assertTrue(g.wait_exposed())
        r = g.chat(model="fast")
        self.assertEqual(r.status, 200, r.text)
        self.assertEqual((m.posts()[-1]["body"] or {}).get("model"), "mock-model")


class TestContextWindowOverride(Base):
    """PR #206: models.context_windows overrides the advertised context window."""

    def test_context_window_override_is_advertised(self):
        m = self.mock()
        g = self.gateway(m, config={"models": {
            "protocols": {"mock-model": "chat", "other-model": "chat"},
            "context_windows": {"mock-model": 424242}}})
        g.start()
        self.assertTrue(g.wait_exposed())
        entry = next(d for d in g.call("GET", "/v1/models").json()["data"] if d["id"] == "mock-model")
        self.assertEqual(entry.get("context_length") or entry.get("context_window"), 424242, entry)


class TestTierModelMerge(Base):
    """PR #138: the tier model list is merged across keys, not taken from one key."""

    def test_models_from_all_keys_are_listed(self):
        def script(rec):
            if rec["method"] == "GET" and rec["path"].endswith("/v1/models"):
                model = "mock-model" if rec["key"] == "zk-a" else "other-model"
                return {"json": {"object": "list", "data": [{"id": model, "object": "model"}]}}
        m = self.mock(script)
        g = self.gateway(m, zen_keys=["zk-a", "zk-b"])
        g.start()
        self.assertTrue(g.wait_exposed())
        deadline = time.time() + 20
        ids = set()
        while time.time() < deadline:
            ids = {d["id"] for d in g.call("GET", "/v1/models").json()["data"]}
            if {"mock-model", "other-model"} <= ids:
                break
            time.sleep(0.5)
        self.assertTrue({"mock-model", "other-model"} <= ids, ids)


class TestAnonymousToolAvailability(Base):
    """PR #204: unbound built-in tools are marked not connected on the free lane."""

    def test_availability_note_and_history_survive(self):
        m = self.mock()
        g = anonymous_gateway(self, m)
        g.start()
        body = {"model": FREE_MODEL, "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "shell", "arguments": "{\"command\":\"ls\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "unknown tool"},
            {"role": "user", "content": "use my tool instead"}],
            "tools": [{"type": "function", "function": {
                "name": "my_tool", "description": "client tool",
                "parameters": {"type": "object", "properties": {}}}}]}
        r = g.call("POST", "/v1/chat/completions", body)
        self.assertEqual(r.status, 200, r.text)
        upstream = json.dumps(m.posts()[-1]["body"])
        self.assertIn("not connected", upstream)
        self.assertIn("unknown tool", upstream, "unbound tool result was dropped from history")


class TestV2Parity(Base):
    """PR #207: v2 trace headers and fn_ client-tool wire prefix."""

    def test_v2_trace_headers_present_and_consistent(self):
        m = self.mock()
        g = anonymous_gateway(self, m)
        g.start()
        r = g.chat(model=FREE_MODEL)
        self.assertEqual(r.status, 200, r.text)
        headers = m.posts()[-1]["headers"]
        self.assertIn("b3", headers)
        self.assertIn("traceparent", headers)
        trace_id = headers["traceparent"].split("-")[1]
        self.assertTrue(headers["b3"].startswith(trace_id + "-"), headers)

    def test_client_tools_use_fn_prefix_on_the_wire(self):
        m = self.mock()
        g = anonymous_gateway(self, m)
        g.start()
        body = {"model": FREE_MODEL, "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {
                    "name": "my_tool", "description": "client tool",
                    "parameters": {"type": "object", "properties": {}}}}]}
        r = g.call("POST", "/v1/chat/completions", body)
        self.assertEqual(r.status, 200, r.text)
        names = [t.get("function", {}).get("name", "") for t in m.posts()[-1]["body"].get("tools", [])]
        self.assertTrue(any(n.startswith("fn_") for n in names), names)


class TestSystemOne(Base):
    """PR #199/#206: System One models use the systemone endpoint family."""

    def test_systemone_uses_systemone_endpoint_family(self):
        def script(rec):
            if rec["method"] == "GET" and rec["path"].endswith("/v1/models"):
                return {"json": {"object": "list", "data": [{"id": "jev-1.13-free", "object": "model"}]}}
            if rec["method"] == "POST":
                return {"json": {"model": "jev-1.13-free", "answers": {"arithmetic": {"type": "noul", "value": True}}}}
        m = self.mock(script)
        g = self.gateway(m, config={
            "upstream": {"zen": f"http://127.0.0.1:{m.port}/inference"},
            "models": {"protocols": {"jev-1.13-free": "systemone"}}})
        g.start()
        r = g.call("POST", "/v1/systemone", {"model": "jev-1.13-free", "state": "1 + 1 = 2",
                   "questions": {"arithmetic": {"type": "noul", "instructions": "Is 1 + 1 equal to 2?"}}})
        self.assertEqual(r.status, 200, r.text)
        path = m.posts()[-1]["path"]
        self.assertIn("/systemone/v1/systemone", path, path)


class TestV2Prompt(Base):
    """PR #202: free-tier v2 system prompt matches the OpenCode 2.x shape."""

    def test_v2_prompt_shape(self):
        m = self.mock()
        g = anonymous_gateway(self, m)
        g.start()
        r = g.chat(model=FREE_MODEL)
        self.assertEqual(r.status, 200, r.text)
        upstream = json.dumps(m.posts()[-1]["body"])
        self.assertIn("You are an AI agent running in OpenCode", upstream)
        self.assertNotIn("You are opencode, an interactive CLI tool", upstream)


class TestChatN(Base):
    """Chat n>1 is rejected locally instead of silently returning one choice."""

    def test_n_greater_than_one_is_rejected(self):
        m = self.mock()
        g = self.gateway(m)
        g.start()
        before = len(m.posts())
        r = g.chat(n=3)
        self.assertEqual(r.status, 400, r.text)
        self.assertEqual(len(m.posts()), before)
        self.assertEqual(g.chat(n=1).status, 200)
        self.assertEqual(g.chat(n=0).status, 400)

ERR500 = {"status": 500, "json": {"error": {"message": "upstream exploded"}}}


class TestModelFallback(Base):
    """PR #115: single-hop model_fallback on retryable exhaustion."""

    def test_retryable_failure_falls_back_to_other_model(self):
        def script(rec):
            if rec["method"] == "POST" and rec["body"].get("model") == "mock-model":
                return ERR500

        m = self.mock(script)
        g = self.gateway(m, config={"model_fallback": {"mock-model": "other-model"}})
        g.start()
        g.wait_models()
        r = g.chat()
        self.assertEqual(r.status, 200, r.text)
        self.assertEqual(m.posts()[-1]["body"]["model"], "other-model")
        self.assertEqual(r.headers.get("x-resolved-model"), "other-model")

    def test_non_retryable_4xx_does_not_fall_back(self):
        def script(rec):
            if rec["method"] == "POST" and rec["body"].get("model") == "mock-model":
                return {"status": 400, "json": {"error": {"message": "bad request"}}}

        m = self.mock(script)
        g = self.gateway(m, config={"model_fallback": {"mock-model": "other-model"}})
        g.start()
        g.wait_models()
        r = g.chat()
        self.assertEqual(r.status, 400, r.text)
        self.assertNotIn("other-model", [p["body"].get("model") for p in m.posts()])

    def test_fallback_is_single_hop(self):
        m = self.mock(lambda rec: ERR500 if rec["method"] == "POST" else None)
        g = self.gateway(m, config={"model_fallback": {"mock-model": "other-model"}})
        g.start()
        g.wait_models()
        t0 = time.time()
        r = g.chat()
        self.assertGreaterEqual(r.status, 500)
        self.assertLess(time.time() - t0, 25)
        self.assertEqual({p["body"]["model"] for p in m.posts()}, {"mock-model", "other-model"})

    def test_fallback_cycle_is_rejected_or_bounded(self):
        m = self.mock(lambda rec: ERR500 if rec["method"] == "POST" else None)
        g = self.gateway(m, config={"model_fallback": {"mock-model": "other-model", "other-model": "mock-model"}})
        try:
            g.start()
        except RuntimeError:
            # Startup rejects the cyclic config (main's startup error is
            # deliberately generic and does not name the cycle).
            return
        g.wait_models()
        t0 = time.time()
        self.assertGreaterEqual(g.chat().status, 500)
        self.assertLess(time.time() - t0, 25, "fallback must not ping-pong")

    def test_no_fallback_configured_fails_plainly(self):
        m = self.mock(lambda rec: ERR500 if rec["method"] == "POST" else None)
        g = self.gateway(m)
        g.start()
        self.assertGreaterEqual(g.chat().status, 500)
        self.assertEqual({p["body"]["model"] for p in m.posts()}, {"mock-model"})


class TestProxyPoolConfigRoundTrip(Base):
    """PR #115: GET /api/config view (effective_proxies, masked proxy_by_model)
    round-trips through PUT; unknown fields are still rejected."""

    def test_config_view_round_trips(self):
        m = self.mock()
        g = self.gateway(m, config={
            "proxies": ["direct"],
            "proxy_by_model": {"mock-model": ["direct"]},
            "model_fallback": {"mock-model": "other-model"},
        })
        g.start()
        g.login()
        view = g.admin("GET", "/api/config").json()
        self.assertIn("effective_proxies", view)
        self.assertEqual([e["display"] for e in view["proxy_by_model"]["mock-model"]], ["direct"])
        r = g.put_config(lambda v: None)
        self.assertEqual(r.status, 200, r.text)
        view = g.admin("GET", "/api/config").json()
        self.assertEqual(view["model_fallback"], {"mock-model": "other-model"})
        self.assertEqual([e["display"] for e in view["proxy_by_model"]["mock-model"]], ["direct"])
        r = g.put_config(lambda v: v.update(bogus_field=1))
        self.assertEqual(r.status, 400, r.text)
        self.assertIn("bogus_field", r.text)



if __name__ == "__main__":
    unittest.main()
