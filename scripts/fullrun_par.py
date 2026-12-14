#!/usr/bin/env python3
"""Parallel-2 lane driver: fullrun_par.py <lane 0|1> <max_tasks> <global_req_cap>
Remaining tasks (order.txt minus state.json done) split by index parity.
Own state file per lane; global proxy request cap guards quota day."""
import json, os, pathlib, subprocess, sys, time, urllib.request, shutil

WS = pathlib.Path('/workspace')
FR = WS / 'fullrun'
LANE = int(sys.argv[1]); MAXT = int(sys.argv[2]); REQCAP = int(sys.argv[3])
STATE = FR / f'state_lane{LANE}.json'

def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime()), f'lane{LANE}', *a, flush=True)

def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {'done': {}, 'prebuild': {}}
def save(s): STATE.write_text(json.dumps(s, indent=1))

def sh(cmd, timeout=3600):
    env = dict(os.environ)
    env['PATH'] = os.path.expanduser('~/.local/bin') + ':' + env['PATH']
    env['NO_PROXY'] = env['no_proxy'] = 'geminibridge,localhost,127.0.0.1'
    env.pop('ALL_PROXY', None); env.pop('all_proxy', None)
    log('RUN', cmd[:160])
    r = subprocess.run(['sudo', '-E', 'bash', '-c', cmd], timeout=timeout, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = '\n'.join(r.stdout.splitlines()[-15:])
    log('exit', r.returncode, '\n', tail)
    return r.returncode, r.stdout

def stats():
    try:
        with urllib.request.urlopen('http://127.0.0.1:4001/stats', timeout=5) as f:
            return json.loads(f.read())
    except Exception as e:
        return {'error': str(e)}

def main():
    if subprocess.run(['pgrep', '-f', 'verifier-bridge-poller'], capture_output=True).returncode != 0:
        subprocess.Popen(['sudo', '-E', 'bash', '-c', 'python3 /workspace/verifier-bridge-poller.py'],
                         stdout=open(FR / 'poller.log', 'a'), stderr=subprocess.STDOUT)
        log('poller started')
    main_state = json.loads((FR / 'state.json').read_text())
    order = (FR / 'order.txt').read_text().split()
    remaining = [t for t in order if t not in main_state['done']]
    mine = remaining[LANE::2]
    s = load()
    log('remaining', len(remaining), 'mine', mine, 'stats', stats())
    done_now = 0
    for t in mine:
        if t in s['done']:
            continue
        if done_now >= MAXT:
            log('max tasks reached'); break
        if stats().get('requests', 0) >= REQCAP:
            log('global req cap reached', stats()); break
        out = FR / 'runs' / t
        shutil.rmtree(out, ignore_errors=True)
        prc, _ = sh(f'flock /tmp/prebuild.lock python3 /workspace/prebuild_task.py /workspace/task-dl/tasks/{t}', 3600)
        s['prebuild'][t] = 'ok' if prc == 0 else f'fail{prc}'; save(s)
        t0 = time.time(); st0 = stats()
        cmd = (f'cd /workspace/ple && timeout 2700 uv run python eval/run.py ../ple-harness-entry '
               f'--tasks {t} --trials 1 --attempts 1 --no-export '
               f'--env-file /workspace/local.env --tasks-dir /workspace/task-dl/tasks --out {out}')
        try:
            rc, _ = sh(cmd, 2900)
        except subprocess.TimeoutExpired:
            rc = -99; log('task timeout', t)
        st1 = stats()
        rec = {'rc': rc, 'seconds': round(time.time() - t0),
               'req_delta_shared': st1.get('requests', 0) - st0.get('requests', 0),
               'prompt_delta_shared': st1.get('prompt_tokens', 0) - st0.get('prompt_tokens', 0),
               'completion_delta_shared': st1.get('completion_tokens', 0) - st0.get('completion_tokens', 0),
               'errors_delta': st1.get('errors', 0) - st0.get('errors', 0),
               'rl_delta': st1.get('rate_limited', 0) - st0.get('rate_limited', 0)}
        rj = out / 'results.json'
        if rj.exists():
            try:
                d = json.loads(rj.read_text())
                rec['score'] = d.get('score'); rec['complete'] = d.get('complete')
                if d.get('tasks'): rec['status'] = d['tasks'][0].get('status')
            except Exception as e:
                rec['results_err'] = str(e)
        s['done'][t] = rec; save(s); done_now += 1
        log('TASK_DONE', t, json.dumps(rec), 'done_now', done_now, 'stats', stats())
        sh('docker container prune -f >/dev/null 2>&1; df -h / | tail -1; free -m | head -2 | tail -1', 300)
    log('LANE_DONE', 'done_now', done_now, 'lane_done_total', len(s['done']), 'stats', stats())

if __name__ == '__main__':
    main()
