#!/usr/bin/env python3
"""Kaggle PLE dev full run driver on Simular box. Phases: prepare | batch <req_budget>"""
import json, os, pathlib, subprocess, sys, time, urllib.request

WS = pathlib.Path("/workspace")
FR = WS / "fullrun"; FR.mkdir(exist_ok=True)
STATE = FR / "state.json"
TASKS = """data-hall-mep-routing fire-test-validation-memo data-hall-mep-routing-offset
eor-review-corrections foundation-strategy landscape-sheet-revision data-center-site-model
engineers-estimate-check footing-settlement-verification solar-supplemental-review
solar-witness-test-package frame-extension-method fire-solve-convergence les-mesh-resolution
mv-conveyance-study data-hall-device-takeoff division-26-specifications heat-rejection-life-cycle-cost
cooling-water-flush-plan wind-diaphragm-shear seismic-diaphragm-shear roof-deck-design
fill-compaction-acceptance shoring-design-verification emergency-spillway-check
pre-application-capacity-response permission-to-operate-memo backfeed-energization-reply
lv-cable-sizing""".split()

def log(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)

def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {"done": {}, "prebuild": {}}
def save(s): STATE.write_text(json.dumps(s, indent=1))

def sh(cmd, timeout=3600, env_extra=None):
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env["PATH"]
    env["NO_PROXY"] = env["no_proxy"] = "geminibridge,localhost,127.0.0.1"
    env.pop("ALL_PROXY", None); env.pop("all_proxy", None)
    if env_extra: env.update(env_extra)
    log("RUN", cmd[:160])
    r = subprocess.run(["sg", "docker", "-c", cmd], timeout=timeout, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = "\n".join(r.stdout.splitlines()[-15:])
    log("exit", r.returncode, "\n", tail)
    return r.returncode, r.stdout

def stats():
    try:
        with urllib.request.urlopen("http://127.0.0.1:4001/stats", timeout=5) as f:
            return json.loads(f.read())
    except Exception as e:
        return {"error": str(e)}

def prepare():
    s = load()
    sh("docker builder prune -af; docker container prune -f; docker system df", 600)
    # download all dev tasks to /workspace/task-dl
    code = (
        "from huggingface_hub import snapshot_download; import os;"
        "snapshot_download(repo_id='google/physical-engineerings-last-exam',repo_type='dataset',"
        "local_dir='/workspace/task-dl',token=os.environ.get('HF_TOKEN'),"
        "allow_patterns=['tasks/**'],max_workers=2); print('DL_ALL_DONE')"
    )
    rc, _ = sh(f"cd /workspace/ple && uv run python -c \"{code}\"", 3600)
    log("download rc", rc)
    # pre-pull base images
    froms = set()
    for t in TASKS:
        df = WS / "task-dl/tasks" / t / "environment/Dockerfile"
        if df.exists():
            for line in df.read_text(errors="ignore").splitlines():
                if line.strip().upper().startswith("FROM "):
                    img = line.split()[1]
                    if "$" not in img and img != "scratch":
                        froms.add(img)
    log("base images", sorted(froms))
    for img in sorted(froms):
        sh(f"docker pull {img}", 900)
    # prebuild task images (light first by env size)
    def envsize(t):
        d = WS / "task-dl/tasks" / t / "environment"
        return sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) if d.exists() else 0
    for t in sorted(TASKS, key=envsize):
        if s["prebuild"].get(t) == "ok":
            continue
        if not (WS / "task-dl/tasks" / t).exists():
            s["prebuild"][t] = "missing"; save(s); continue
        rc, _ = sh(f"python3 /workspace/prebuild_task.py /workspace/task-dl/tasks/{t}", 3600)
        s["prebuild"][t] = "ok" if rc == 0 else f"fail{rc}"
        save(s)
        sh("docker builder prune -f >/dev/null 2>&1; df -h / | tail -1; free -m | head -2 | tail -1", 300)
    log("PREPARE_DONE", json.dumps(s["prebuild"]))

def batch(budget):
    s = load()
    # start poller
    if subprocess.run(["pgrep", "-f", "verifier-bridge-poller"], capture_output=True).returncode != 0:
        subprocess.Popen(["sg","docker","-c","python3 /workspace/verifier-bridge-poller.py"],
                         stdout=open(FR / "poller.log", "a"), stderr=subprocess.STDOUT)
        log("poller started")
    base = stats(); log("stats base", base)
    used = 0
    order = (FR/"order.txt").read_text().split() if (FR/"order.txt").exists() else TASKS
    for t in order:
        if t in s["done"]:
            continue
        if used >= budget:
            log("budget reached", used); break
        out = FR / "runs" / t
        import shutil; shutil.rmtree(out, ignore_errors=True)
        prc, _ = sh(f"python3 /workspace/prebuild_task.py /workspace/task-dl/tasks/{t}", 3600)
        s["prebuild"][t] = "ok" if prc == 0 else f"fail{prc}"; save(s)
        t0 = time.time(); st0 = stats()
        cmd = (f"cd /workspace/ple && timeout 2700 uv run python eval/run.py ../ple-harness-entry "
               f"--tasks {t} --trials 1 --attempts 1 --no-export "
               f"--env-file /workspace/local.env --tasks-dir /workspace/task-dl/tasks --out {out}")
        try:
            rc, _ = sh(cmd, 2900)
        except subprocess.TimeoutExpired:
            rc = -99; log("task timeout", t)
        st1 = stats()
        rec = {"rc": rc, "seconds": round(time.time() - t0),
               "req_delta": (st1.get("requests", 0) - st0.get("requests", 0)),
               "prompt_delta": (st1.get("prompt_tokens", 0) - st0.get("prompt_tokens", 0)),
               "completion_delta": (st1.get("completion_tokens", 0) - st0.get("completion_tokens", 0)),
               "errors_delta": (st1.get("errors", 0) - st0.get("errors", 0)),
               "rl_delta": (st1.get("rate_limited", 0) - st0.get("rate_limited", 0))}
        rj = out / "results.json"
        if rj.exists():
            try:
                d = json.loads(rj.read_text())
                rec["score"] = d.get("score"); rec["complete"] = d.get("complete")
                if d.get("tasks"): rec["status"] = d["tasks"][0].get("status")
            except Exception as e:
                rec["results_err"] = str(e)
        s["done"][t] = rec; save(s)
        used += max(rec["req_delta"], 0)
        log("TASK_DONE", t, json.dumps(rec), "used", used, "/", budget)
        sh("docker container prune -f >/dev/null 2>&1; df -h / | tail -1", 300)
    log("BATCH_DONE used", used, "done", len(s["done"]), "/", len(TASKS), "stats", stats())

if __name__ == "__main__":
    if sys.argv[1] == "prepare": prepare()
    elif sys.argv[1] == "batch": batch(int(sys.argv[2]))
