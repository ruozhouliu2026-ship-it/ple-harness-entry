import hashlib, pathlib, subprocess, sys
task = pathlib.Path(sys.argv[1])
env_dir = task / 'environment'
files = sorted((p.relative_to(env_dir).as_posix(), p) for p in env_dir.rglob('*') if p.is_file() and not p.is_symlink())
listing = ''.join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}\n" for rel, p in files if '__pycache__' not in rel.split('/'))
tag = f"plebench-task-{task.name}:{hashlib.sha256(listing.encode()).hexdigest()[:20]}"
print('TAG', tag, flush=True)
cmd = ['docker','build','--builder','default','-t',tag,str(env_dir)]
r = subprocess.run(cmd)
print('BUILD_EXIT', r.returncode, flush=True)
