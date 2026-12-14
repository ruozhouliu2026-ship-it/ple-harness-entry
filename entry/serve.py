# Copyright 2026 Ruofan Liu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Plan -> work -> verify -> repair harness for PLE, with a completion guard.

Design (see DESIGN.md in the project repo):
- Evidence first: the system prompt makes the model inventory the task
  folder and tie requirements to source files before computing.
- Unit-aware calculation ledger: the `calc` tool evaluates arithmetic in a
  sandbox and records name/value/unit/note; the ledger is replayed into the
  conversation so contradictions surface before they reach a deliverable.
- Completion guard: a final answer is accepted only after every deliverable
  path named in the instruction exists and is non-empty in the task
  container. Otherwise the model is told what is missing and keeps working
  (bounded nudges), because a run that never produces the artifact scores 0.
- Turn/time governor: wrap-up prompt near the deadline, tool_choice=none
  during wrap-up, bounded retries on transient model errors.
- Task MCP servers: their tools are exposed directly as functions.

Model access is OpenAI Chat Completions via MODEL_BASE_URL / MODEL_API_KEY /
MODEL_NAME injected by the evaluator (google-cloud model declared in
submission.yaml). No keys live in this entry.
"""

import ast
import asyncio
import json
import math
import os
import re
import time

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in ("claude", "glm")) else "high"
)
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
WRAP_UP_SEC = 240
# Per-task budget cap (tightened 2026-12-12: 50 turns/900s): stop after MAX_TURNS model
# calls or MAX_SOLVE_SEC seconds of solving, whichever comes first.
MAX_TURNS = int(os.environ.get("MAX_TURNS", "50"))
MAX_SOLVE_SEC = int(os.environ.get("MAX_SOLVE_SEC", "900"))
MAX_GUARD_NUDGES = 3
MAX_SELFCHECK_ROUNDS = int(os.environ.get("SELFCHECK_ROUNDS", "3"))
RESULT_CHARS = 8_000
RETRY_WAITS = (5, 15, 30, 60)
# Estimated prompt-token budget per model call. Full-history resend makes
# prompt size grow quadratically and burns free-tier per-minute quota;
# trim_context() stubs older turns to stay under this cap.
PROMPT_TOKEN_BUDGET = int(os.environ.get("PROMPT_TOKEN_BUDGET", "24000"))

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools act inside it, and bash starts in {workdir}.

Work in four phases:
1. PLAN: inventory the task folder (bash ls/find), read the instruction and every file it points to, and list the deliverables with their exact paths and formats before computing anything. Tie each requirement to the file or callout it came from; re-read sources instead of trusting memory.
2. WORK: compute with code, not by hand. Use the calc tool for every quantity that enters a deliverable, recording name, unit and source note, so the ledger can be checked. Write each deliverable exactly where and in the format the task asks.
3. VERIFY: re-open each deliverable, check values against the ledger and the task's limits, and confirm file paths and formats match the instruction exactly. If the task folder ships a checker, validator or test script, run it and fix every failure it reports. If there is no checker, write and run your own check of the hard constraints (collisions, connectivity, clearances, totals, format rules) before finishing; a deliverable that merely exists but breaks a hard constraint scores 0.
4. REPAIR: fix anything verification flags, then verify again.

When everything is verified, reply without calling a tool: a short summary of each deliverable, where it is, and the key results with units."""


def tool(tool_name, description, required, **params):
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": params,
                "required": required,
            },
        },
    }


TOOLS = [
    tool("bash", "Run a bash command (120 s limit) in the task container "
                 "and return its exit code and output.",
         ["command"], command={"type": "string"}),
    tool("read_file", "Read a text file from the task container.",
         ["path"], path={"type": "string"}),
    tool("write_file", "Create or overwrite a file; parent folders are created.",
         ["path", "content"],
         path={"type": "string"}, content={"type": "string"}),
    tool("calc",
         "Evaluate an arithmetic expression (numbers, + - * / ** %, "
         "parentheses, math functions like sqrt) and record it in the "
         "calculation ledger under `name` with its `unit` and a source "
         "`note`. Use for every quantity that enters a deliverable.",
         ["expr", "name", "unit"],
         expr={"type": "string"}, name={"type": "string"},
         unit={"type": "string"}, note={"type": "string"}),
]

# --- calculation ledger -----------------------------------------------------

_SAFE_FUNCS = {k: getattr(math, k) for k in
               ("sqrt", "log", "log10", "exp", "sin", "cos", "tan",
                "asin", "acos", "atan", "atan2", "ceil", "floor", "fabs")}
_SAFE_NAMES = {"pi": math.pi, "e": math.e, **_SAFE_FUNCS}


def safe_eval(expr):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name)
                    and node.func.id in _SAFE_FUNCS):
                raise ValueError("only math functions may be called")
        elif isinstance(node, ast.Name):
            if node.id not in _SAFE_NAMES:
                raise ValueError(f"unknown name {node.id!r}")
        elif not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp,
                                   ast.Constant, ast.Load,
                                   ast.Add, ast.Sub, ast.Mult, ast.Div,
                                   ast.FloorDiv, ast.Mod, ast.Pow,
                                   ast.UAdd, ast.USub)):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
    return eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, _SAFE_NAMES)


class Ledger:
    def __init__(self):
        self.entries = {}  # name -> (value, unit, note)

    def record(self, expr, name, unit, note=""):
        value = safe_eval(expr)
        prev = self.entries.get(name)
        self.entries[name] = (value, unit, note)
        msg = f"{name} = {value!r} {unit}"
        if prev and prev[0] != value:
            msg += f"  [ledger update: was {prev[0]!r} {prev[1]}]"
        if note:
            msg += f"  ({note})"
        return msg

    def summary(self):
        if not self.entries:
            return ""
        lines = [f"- {n} = {v!r} {u}" + (f" ({note})" if note else "")
                 for n, (v, u, note) in self.entries.items()]
        return "Calculation ledger so far:\n" + "\n".join(lines)


# --- completion guard -------------------------------------------------------

_PATH_RE = re.compile(
    r"(?:/app|/workspace|[\w.-]+(?:/[\w.-]+)*)/[\w.-]+\."
    r"(?:txt|md|csv|xlsx|xls|docx|pdf|png|jpg|jpeg|svg|dxf|dwg|json|ya?ml|"
    r"html|py|ipynb)\b|`([\w./-]+\."
    r"(?:txt|md|csv|xlsx|xls|docx|pdf|png|jpg|jpeg|svg|dxf|dwg|json|ya?ml|"
    r"html|py|ipynb))`")


def deliverable_paths(instruction, workdir):
    """Candidate deliverable paths named in the instruction (best effort)."""
    found = []
    for m in _PATH_RE.finditer(instruction):
        path = m.group(0).strip("`")
        if path.startswith(("http://", "https://")):
            continue
        if not path.startswith("/"):
            path = os.path.join(workdir, path)
        if path not in found:
            found.append(path)
    return found[:20]


async def missing_deliverables(session, paths):
    missing = []
    for path in paths:
        try:
            r = await session.exec(f"test -s {json.dumps(path)}", timeout_sec=30)
            if r["exit_code"] != 0:
                missing.append(path)
        except taskbridge.TaskError:
            missing.append(path)
    return missing



# --- self-check -------------------------------------------------------------
# Before accepting a final answer, run checks inside the task container:
# any checker/validator/test script the task ships, plus sanity runs of the
# deliverables themselves. Failures go back to the model for repair (bounded
# rounds). This catches gate-type failures (collisions, connectivity, broken
# formats) that a file-exists guard cannot see.

_CHECKER_FIND = (
    "find {workdir} -maxdepth 4 -type f \\( -iname '*check*.py' "
    "-o -iname '*valid*.py' -o -iname '*verify*.py' "
    "-o -iname 'test_*.py' -o -iname '*_test.py' \\) "
    "2>/dev/null | grep -v -E 'site-packages|__pycache__' | head -5"
)


async def _run_check(session, label, command, timeout_sec=100):
    try:
        r = await session.exec(command, timeout_sec=timeout_sec)
    except taskbridge.TaskError as exc:
        return f"{label}: could not run ({exc})"
    if r["exit_code"] == 0:
        return None
    out = (r["output"] or "")[-2000:]
    return f"{label} FAILED (exit {r['exit_code']}):\n{out}"


def _run_py(path, workdir=None):
    cd = f"cd {json.dumps(workdir)} && " if workdir else ""
    return (f"{cd}timeout 80 python3 {json.dumps(path)} "
            f"> /tmp/selfcheck.out 2>&1; ec=$?; "
            f"tail -40 /tmp/selfcheck.out; exit $ec")


async def self_check(session, paths):
    """Run task checkers and deliverable sanity checks.

    Returns a failure report string, or None when everything passes (or
    there is nothing runnable to check).
    """
    failures = []
    deliverables = set(paths)
    try:
        r = await session.exec(
            _CHECKER_FIND.format(workdir=json.dumps(session.workdir)),
            timeout_sec=30)
        checkers = [ln.strip() for ln in (r["output"] or "").splitlines()
                    if ln.strip() and ln.strip() not in deliverables]
    except taskbridge.TaskError:
        checkers = []
    for checker in checkers[:3]:
        fail = await _run_check(session, f"task checker {checker}",
                                _run_py(checker, session.workdir))
        if fail:
            failures.append(fail)
    for path in paths:
        lower = path.lower()
        if lower.endswith(".py"):
            fail = await _run_check(session, f"deliverable {path}",
                                    _run_py(path))
        elif lower.endswith(".json"):
            fail = await _run_check(
                session, f"deliverable {path}",
                "python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "
                + json.dumps(path))
        elif lower.endswith(".zip"):
            fail = await _run_check(
                session, f"deliverable {path}",
                "python3 -c 'import sys,zipfile; "
                "z=zipfile.ZipFile(sys.argv[1]); "
                "sys.exit(1 if z.testzip() or not z.namelist() else 0)' "
                + json.dumps(path))
        else:
            continue
        if fail:
            failures.append(fail)
    return "\n\n".join(failures) if failures else None


# --- MCP tools --------------------------------------------------------------

async def connect_mcp(session):
    """Expose task MCP tools directly as functions. Returns (tools, dispatch)."""
    tools, dispatch = [], {}
    for spec in session.mcp_servers:
        try:
            mcp = taskbridge.MCPClient(session, spec["url"])
            await mcp.initialize()
            listed = await mcp.list_tools()
        except Exception as exc:  # MCP is optional; never block the task
            await session.log(f"MCP server {spec.get('name')} unavailable: {exc}")
            continue
        for t in listed:
            name = t["name"]
            if name in dispatch or name in {x["function"]["name"] for x in TOOLS}:
                name = f"{spec.get('name', 'mcp')}_{name}"
            schema = t.get("inputSchema") or {"type": "object", "properties": {}}
            tools.append({"type": "function", "function": {
                "name": name,
                "description": t.get("description", ""),
                "parameters": schema,
            }})
            dispatch[name] = (mcp, t["name"])
    return tools, dispatch


def clip(text):
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return f"{text[:half]}\n[... {len(text) - RESULT_CHARS} chars cut ...]\n{text[-half:]}"


# --- context trimming -------------------------------------------------------
# The conversation is resent in full every turn, so without trimming prompt
# tokens grow quadratically with turn count. Keep system + instruction and
# the most recent turns intact; stub older tool results and assistant turns
# (message order and tool_call/tool pairing are preserved, so replay stays
# valid). Only if stubbing is not enough are the oldest turn groups dropped.

def _est_tokens(messages):
    return sum(len(json.dumps(m, default=str)) for m in messages) // 4


def _stub_text(text, head, tail):
    if len(text) <= head + tail + 80:
        return text
    cut = len(text) - head - tail
    return (text[:head] + f"\n[... trimmed {cut} chars ...]\n"
            + (text[-tail:] if tail else ""))


def _shrink_message(m, level):
    role = m.get("role")
    if role == "tool" and isinstance(m.get("content"), str):
        m["content"] = _stub_text(m["content"],
                                  400 if level == 1 else 120,
                                  100 if level == 1 else 0)
    elif role == "assistant":
        if isinstance(m.get("content"), str):
            m["content"] = _stub_text(m["content"],
                                      500 if level == 1 else 150, 0)
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or ""
            if len(args) > 400:
                fn["arguments"] = json.dumps(
                    {"_trimmed": f"{len(args)} chars of arguments",
                     "_head": args[:200]})
    elif role == "user" and isinstance(m.get("content"), str) and level == 2:
        m["content"] = _stub_text(m["content"], 300, 0)


def trim_context(messages):
    if _est_tokens(messages) <= PROMPT_TOKEN_BUDGET:
        return
    for keep_recent, level in ((10, 1), (6, 1), (6, 2), (3, 2), (1, 2)):
        body = messages[2:]
        for m in body[:max(0, len(body) - keep_recent)]:
            _shrink_message(m, level)
        if _est_tokens(messages) <= PROMPT_TOKEN_BUDGET:
            return
    # Last resort: drop oldest turn groups (assistant + its tool results),
    # always keeping system, instruction and the last few messages.
    while len(messages) > 8 and _est_tokens(messages) > PROMPT_TOKEN_BUDGET:
        del messages[2]
        while len(messages) > 8 and messages[2].get("role") == "tool":
            del messages[2]


async def run_tool(session, ledger, dispatch, fn):
    name = fn["name"]
    try:
        args = json.loads(fn["arguments"] or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return f"error: arguments are not a JSON object ({exc}); send the call again"
    try:
        if name == "bash":
            r = await session.exec(args["command"])
            return clip(f"exit code {r['exit_code']}\n{r['output']}")
        if name == "read_file":
            return clip((await session.read_file(args["path"])).decode(
                "utf-8", "replace"))
        if name == "write_file":
            n = await session.write_file(args["path"], args["content"])
            return f"wrote {n} bytes to {args['path']}"
        if name == "calc":
            return ledger.record(args["expr"], args["name"], args["unit"],
                                 args.get("note", ""))
        if name in dispatch:
            mcp, tool_name = dispatch[name]
            result = await mcp.call_tool(tool_name, args)
            return clip(json.dumps(result, default=str))
        return f"error: there is no tool named {name}"
    except (taskbridge.TaskError, KeyError, ValueError, SyntaxError) as exc:
        return f"error: {type(exc).__name__}: {exc}"


async def solve(session):
    ledger = Ledger()
    mcp_tools, dispatch = await connect_mcp(session)
    tools = TOOLS + mcp_tools
    paths = deliverable_paths(session.instruction, session.workdir)
    messages = [
        {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
        {"role": "user", "content": session.instruction},
    ]
    guard_nudges = 0
    selfcheck_rounds = 0
    last_ledger = ""
    waits = iter(RETRY_WAITS)
    started = time.monotonic()
    turns = 0
    cap_warned = False
    while True:
        turns += 1
        elapsed = time.monotonic() - started
        cap_hit = turns > MAX_TURNS or elapsed > MAX_SOLVE_SEC
        left = session.time_left()
        wrap_up = cap_hit or (left is not None and left < WRAP_UP_SEC)
        if cap_hit:
            await session.log(
                f"budget cap hit: turn {turns}/{MAX_TURNS}, "
                f"{int(elapsed)}s/{MAX_SOLVE_SEC}s; wrapping up")
        elif not cap_warned and (turns >= MAX_TURNS - 5
                                 or elapsed > MAX_SOLVE_SEC - 150):
            cap_warned = True
            await session.log(
                f"budget cap near: turn {turns}/{MAX_TURNS}, "
                f"{int(elapsed)}s/{MAX_SOLVE_SEC}s")
            messages.append({"role": "user", "content":
                "Budget notice: your turn/time budget for this task is "
                "almost exhausted. Finish the deliverables now: write any "
                "missing files, run one quick check, then reply with your "
                "summary. Do not start new analysis."})
        if wrap_up and messages[-1].get("content") != "Time is almost up. Stop and reply with your summary.":
            messages.append({"role": "user", "content":
                             "Time is almost up. Stop and reply with your summary."})
        trim_context(messages)
        try:
            reply = await asyncio.wait_for(
                client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=tools,
                    tool_choice="none" if wrap_up else "auto",
                    reasoning_effort=EFFORT,
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                ),
                None if wrap_up else max(60.0, min(
                    left - WRAP_UP_SEC if left is not None else 1e9,
                    MAX_SOLVE_SEC - elapsed + 120)),
            )
        except asyncio.TimeoutError:
            continue
        except openai.APIError as exc:
            status = getattr(exc, "status_code", None)
            wait = next(waits, None)
            if wait is None or not (status is None or status in (408, 409, 429)
                                    or status >= 500):
                raise
            await session.log(f"model call failed ({str(exc)[:200]}); again in {wait} s")
            await asyncio.sleep(wait)
            continue
        waits = iter(RETRY_WAITS)
        if reply.usage:
            details = getattr(reply.usage, "prompt_tokens_details", None)
            await session.usage(MODEL, reply.usage.prompt_tokens,
                                reply.usage.completion_tokens,
                                getattr(details, "cached_tokens", 0) or 0)
        message = reply.choices[0].message
        if message.content:
            session.final_message = message.content
        turn = message.model_dump(exclude_none=True)
        if wrap_up:
            return session.final_message
        if not message.tool_calls:
            # Completion guard: verify deliverables before accepting done.
            missing = await missing_deliverables(session, paths) if paths else []
            if missing and guard_nudges < MAX_GUARD_NUDGES:
                guard_nudges += 1
                messages.append(turn)
                messages.append({"role": "user", "content":
                    "Completion guard: these deliverables named in the task "
                    "do not exist yet or are empty: " + ", ".join(missing) +
                    ". Create them exactly as specified, verify them, then "
                    "reply with your summary."})
                continue
            if not missing and selfcheck_rounds < MAX_SELFCHECK_ROUNDS:
                left_now = session.time_left()
                near_cap = (turns >= MAX_TURNS - 5
                            or time.monotonic() - started > MAX_SOLVE_SEC - 240)
                if not near_cap and (left_now is None or left_now > 600):
                    report = await self_check(session, paths)
                    await session.log(
                        f"self-check round {selfcheck_rounds + 1}: "
                        f"{'FAILED' if report else 'passed'}")
                    if report:
                        selfcheck_rounds += 1
                        messages.append(turn)
                        messages.append({"role": "user", "content":
                            "Self-check before finishing FAILED. Fix the "
                            "problems below, re-run the checks yourself to "
                            "confirm they pass, then reply with your "
                            "summary.\n\n" + clip(report)})
                        continue
            return session.final_message or "done"
        messages.append(turn)
        for call in turn["tool_calls"]:
            await session.log(
                f"{call['function']['name']} {call['function']['arguments'][:200]}")
            content = await run_tool(session, ledger, dispatch, call["function"])
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": content})
        summary = ledger.summary()
        if summary and summary != last_ledger:
            last_ledger = summary
            messages[-1]["content"] += "\n" + summary
        if left is not None:
            messages[-1]["content"] += f"\n[{int(session.time_left() // 60)} minutes left]"


if __name__ == "__main__":
    taskbridge.run(solve)
