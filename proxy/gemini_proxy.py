#!/usr/bin/env python3
"""OpenAI Chat Completions -> Gemini native generateContent translation proxy.

Runs on the box host (needs the box-secret stand-in in GEMINI_API_KEY and the
host egress proxy in https_proxy). Listens on a unix socket for the bridge
container on the kit egress network, plus 127.0.0.1:4001 for host-side calls.
The stand-in is swapped for the real key by the box egress only in the ?key=
URL parameter to generativelanguage.googleapis.com.
"""
import json
import os
import socket
import socketserver
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ.get("GPROXY_MODEL", "gemini-flash-lite-latest")
# Judge requests (kit asks for claude-opus-5-5*) always route to JUDGE_MODEL
# so cross-model comparisons vary only the agent model, not the grader.
JUDGE_MODEL = os.environ.get("GPROXY_JUDGE_MODEL", "gemini-3.5-flash-lite")
KEY = os.environ.get("GEMINI_API_KEY", "")
LOG = os.environ.get("GPROXY_LOG", "gproxy.log")
STATS = {
    "requests": 0, "errors": 0, "rate_limited": 0, "retries": 0,
    "upstream_errors": 0, "waited_s": 0,
    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    "started_at": time.time(),
}
LOCK = threading.Lock()
# Gemini 3.x requires the thoughtSignature from a functionCall part to be
# replayed with it in later turns. OpenAI format has no field for it, so keep
# a server-side map from our generated tool_call id to the signature.
THOUGHT_SIGS = {}


def log(msg):
    with LOCK:
        with open(LOG, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def bump(**kw):
    with LOCK:
        for k, v in kw.items():
            STATS[k] += v


SCHEMA_KEEP = {"type", "description", "enum", "items", "properties",
               "required", "nullable", "propertyOrdering"}


def sanitize_schema(s):
    if not isinstance(s, dict):
        return {"type": "object", "properties": {}}
    if "anyOf" in s or "oneOf" in s:
        opts = s.get("anyOf") or s.get("oneOf") or []
        for o in opts:
            if isinstance(o, dict) and o.get("type") != "null":
                merged = dict(o)
                if "description" in s:
                    merged.setdefault("description", s["description"])
                return sanitize_schema(merged)
        return {"type": "string"}
    out = {}
    for k, v in s.items():
        if k not in SCHEMA_KEEP:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: sanitize_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out[k] = sanitize_schema(v)
        elif k == "type" and isinstance(v, list):
            types = [t for t in v if t != "null"]
            out[k] = types[0] if types else "string"
            if "null" in v:
                out["nullable"] = True
        else:
            out[k] = v
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    return out


def content_parts(content):
    parts = []
    if isinstance(content, str):
        if content:
            parts.append({"text": content})
    elif isinstance(content, list):
        for p in content:
            if not isinstance(p, dict):
                continue
            t = p.get("type")
            if t == "text" and p.get("text"):
                parts.append({"text": p["text"]})
            elif t == "image_url":
                url = (p.get("image_url") or {}).get("url", "")
                if url.startswith("data:") and ";base64," in url:
                    mime, data = url[5:].split(";base64,", 1)
                    parts.append({"inlineData": {"mimeType": mime, "data": data}})
                else:
                    parts.append({"text": f"[image: {url[:200]}]"})
    return parts


def to_gemini(body):
    messages = body.get("messages") or []
    system_texts = []
    contents = []
    id_to_name = {}
    for m in messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if tc.get("id") and fn.get("name"):
                    id_to_name[tc["id"]] = fn["name"]
    for m in messages:
        role = m.get("role")
        if role == "system":
            txt = m.get("content")
            if isinstance(txt, str) and txt:
                system_texts.append(txt)
            else:
                for p in content_parts(txt):
                    if "text" in p:
                        system_texts.append(p["text"])
        elif role == "user":
            parts = content_parts(m.get("content"))
            if parts:
                contents.append({"role": "user", "parts": parts})
        elif role == "assistant":
            parts = content_parts(m.get("content"))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or "{}"
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"_raw": args}
                part = {"functionCall": {"name": fn.get("name", ""),
                                         "args": args}}
                sig = THOUGHT_SIGS.get(tc.get("id"))
                if sig:
                    part["thoughtSignature"] = sig
                parts.append(part)
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            name = m.get("name") or id_to_name.get(m.get("tool_call_id"), "tool")
            result = m.get("content")
            if isinstance(result, list):
                result = "\n".join(
                    p.get("text", "") for p in result if isinstance(p, dict))
            contents.append({"role": "user", "parts": [
                {"functionResponse": {"name": name,
                                      "response": {"result": result}}}]})
    req = {"contents": contents}
    if system_texts:
        req["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
    tools = body.get("tools") or []
    decls = []
    for t in tools:
        fn = t.get("function") or {}
        if not fn.get("name"):
            continue
        decl = {"name": fn["name"],
                "parameters": sanitize_schema(fn.get("parameters") or {})}
        if fn.get("description"):
            decl["description"] = fn["description"][:2000]
        decls.append(decl)
    if decls:
        req["tools"] = [{"functionDeclarations": decls}]
        tc = body.get("tool_choice")
        mode = None
        if tc == "none":
            mode = "NONE"
        elif tc == "required":
            mode = "ANY"
        elif isinstance(tc, dict):
            mode = "ANY"
        if mode:
            req["toolConfig"] = {"functionCallingConfig": {"mode": mode}}
    gen = {}
    if body.get("temperature") is not None:
        gen["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        gen["topP"] = body["top_p"]
    max_tok = body.get("max_completion_tokens") or body.get("max_tokens")
    if max_tok:
        gen["maxOutputTokens"] = int(max_tok)
    if gen:
        req["generationConfig"] = gen
    return req


def call_gemini(req, model=None):
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model or MODEL}:generateContent?key={KEY}")
    data = json.dumps(req).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=240) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, {"error": {"message": raw[:500]}}


# --- free-tier rate limiting -------------------------------------------------
# Token bucket over estimated prompt tokens (chars/4 of the Gemini request).
# Capacity is half the per-minute budget so a burst cannot spend a whole
# minute's quota at once; refill is the full per-minute rate. Upstream calls
# are serialized so the bucket accounting is exact and bursts cannot stack.
TPM = int(os.environ.get("GPROXY_TPM", "120000"))
UPSTREAM_LOCK = threading.Lock()


class TokenBucket:
    def __init__(self, per_min):
        self.capacity = max(1000, per_min // 2)
        self.tokens = float(self.capacity)
        self.rate = per_min / 60.0
        self.updated = time.time()
        self.lock = threading.Lock()

    def acquire(self, n):
        n = min(n, self.capacity)
        waited = 0.0
        while True:
            with self.lock:
                now = time.time()
                self.tokens = min(
                    self.capacity,
                    self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= n:
                    self.tokens -= n
                    return waited
                deficit = n - self.tokens
            sleep = min(30.0, deficit / self.rate)
            time.sleep(sleep)
            waited += sleep


BUCKET = TokenBucket(TPM)


def _retry_delay(gresp):
    """Seconds from a Gemini RetryInfo detail, if present."""
    details = ((gresp.get("error") or {}).get("details") or [])
    for d in details:
        raw = d.get("retryDelay") if isinstance(d, dict) else None
        if isinstance(raw, str) and raw.endswith("s"):
            try:
                return float(raw[:-1])
            except ValueError:
                pass
    return None


def call_gemini_limited(req, model=None):
    """Rate-limited upstream call with backoff on 429/503/500.

    Retrying here means the harness sees one slow success instead of a
    retry storm against the free-tier per-minute quota.
    """
    est = max(1, len(json.dumps(req)) // 4)
    with UPSTREAM_LOCK:
        waited = BUCKET.acquire(est)
        if waited:
            bump(waited_s=int(waited))
            log(f"RATEWAIT {waited:.0f}s est_prompt={est}")
        status, gresp = call_gemini(req, model)
        attempt = 0
        while status in (429, 503, 500) and attempt < 6:
            attempt += 1
            bump(retries=1, upstream_errors=1,
                 rate_limited=1 if status == 429 else 0)
            hinted = _retry_delay(gresp)
            if status == 429:
                wait = hinted or min(120.0, 15.0 * 2 ** (attempt - 1))
            else:
                wait = hinted or min(80.0, 5.0 * 2 ** (attempt - 1))
            wait = max(2.0, min(wait, 180.0))
            msg = ((gresp.get("error") or {}).get("message") or "")[:160]
            log(f"RETRY status={status} attempt={attempt} wait={wait:.0f}s "
                f"msg={msg}")
            time.sleep(wait)
            bump(waited_s=int(wait))
            # The retry resends the same prompt; charge the bucket again so
            # sustained retries stay inside the per-minute budget.
            BUCKET.acquire(est)
            status, gresp = call_gemini(req, model)
        return status, gresp


def to_openai(gresp, req_model):
    cand = (gresp.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text_bits = []
    tool_calls = []
    for p in parts:
        if "text" in p:
            text_bits.append(p["text"])
        elif "functionCall" in p:
            fc = p["functionCall"]
            call_id = "call_" + uuid.uuid4().hex[:24]
            if p.get("thoughtSignature"):
                with LOCK:
                    THOUGHT_SIGS[call_id] = p["thoughtSignature"]
            tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": fc.get("name", ""),
                             "arguments": json.dumps(fc.get("args") or {})},
            })
    usage = gresp.get("usageMetadata") or {}
    finish = cand.get("finishReason") or "STOP"
    if tool_calls:
        finish_reason = "tool_calls"
    elif finish == "MAX_TOKENS":
        finish_reason = "length"
    else:
        finish_reason = "stop"
    message = {"role": "assistant", "content": "".join(text_bits) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req_model or MODEL,
        "choices": [{"index": 0, "message": message,
                     "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": usage.get("promptTokenCount", 0),
            "completion_tokens": usage.get("candidatesTokenCount", 0),
            "total_tokens": usage.get("totalTokenCount", 0),
            "prompt_tokens_details": {
                "cached_tokens": usage.get("cachedContentTokenCount", 0)},
        },
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send_json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send_json(200, {"object": "list", "data": [
                {"id": MODEL, "object": "model", "owned_by": "google"},
                {"id": "google-cloud/gemini-3.8-flash", "object": "model",
                 "owned_by": "google"},
                {"id": "claude-opus-5-5", "object": "model",
                 "owned_by": "google"},
                {"id": "claude-opus-5-5-judge", "object": "model",
                 "owned_by": "google"},
            ]})
        elif self.path.startswith("/stats"):
            with LOCK:
                snap = dict(STATS)
            snap["model"] = MODEL
            snap["judge_model"] = JUDGE_MODEL
            snap["bucket_tokens"] = round(BUCKET.tokens)
            snap["bucket_capacity"] = BUCKET.capacity
            snap["uptime_s"] = round(time.time() - snap.pop("started_at"), 1)
            self._send_json(200, snap)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send_json(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode())
        except json.JSONDecodeError:
            self._send_json(400, {"error": {"message": "bad json"}})
            return
        bump(requests=1)
        t0 = time.time()
        req = to_gemini(body)
        req_model = (body.get("model") or "").lower()
        upstream = JUDGE_MODEL if ("judge" in req_model or "claude" in req_model) else MODEL
        status, gresp = call_gemini_limited(req, upstream)
        dt = time.time() - t0
        if status != 200:
            bump(errors=1)
            msg = ((gresp.get("error") or {}).get("message")
                   or json.dumps(gresp)[:300])
            log(f"ERR status={status} dt={dt:.1f}s msg={msg[:200]}")
            self._send_json(status if status in (400, 401, 403, 404, 429)
                            else 502,
                            {"error": {"message": msg, "type": "upstream"}})
            return
        out = to_openai(gresp, body.get("model"))
        u = out["usage"]
        bump(prompt_tokens=u["prompt_tokens"],
             completion_tokens=u["completion_tokens"],
             total_tokens=u["total_tokens"])
        n_tools = len(out["choices"][0]["message"].get("tool_calls") or [])
        log(f"OK model={body.get('model')} dt={dt:.1f}s in={u['prompt_tokens']} "
            f"out={u['completion_tokens']} tool_calls={n_tools} "
            f"finish={out['choices'][0]['finish_reason']}")
        if body.get("stream"):
            self._send_stream(out)
        else:
            self._send_json(200, out)

    def _send_stream(self, out):
        msg = out["choices"][0]["message"]
        base = {"id": out["id"], "object": "chat.completion.chunk",
                "created": out["created"], "model": out["model"]}
        chunks = []
        chunks.append({**base, "choices": [{"index": 0, "delta": {
            "role": "assistant", "content": msg.get("content") or ""},
            "finish_reason": None}]})
        for i, tc in enumerate(msg.get("tool_calls") or []):
            chunks.append({**base, "choices": [{"index": 0, "delta": {
                "tool_calls": [{"index": i, "id": tc["id"],
                                "type": "function",
                                "function": tc["function"]}]},
                "finish_reason": None}]})
        chunks.append({**base, "choices": [{"index": 0, "delta": {},
                                            "finish_reason":
                                            out["choices"][0]["finish_reason"]}],
                       "usage": out["usage"]})
        payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
        payload += "data: [DONE]\n\n"
        data = payload.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    port = int(os.environ.get("GPROXY_PORT", "4000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    log(f"gproxy up model={MODEL} tcp=0.0.0.0:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
