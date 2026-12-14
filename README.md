# PLE dev-set pilot on GitHub Actions

Runs one public dev task of the PLE (Physical-Engineering's Last Exam)
benchmark on a free GitHub-hosted runner, to validate cold image build,
disk headroom, and the model-proxy wiring before batching the remaining
dev tasks.

Layout:

- `entry/` — the harness entry (plan-verify-guard, 50 turns / 15 min cap)
- `proxy/gemini_proxy.py` — OpenAI Chat Completions to Gemini native
  translation proxy with free-tier rate limiting; serves the harness and
  the rubric judge on port 4000
- `scripts/` — task image prebuild + the box full-run drivers/state
- `.github/workflows/pilot.yml` — manual dispatch, one task per run

## Required repository secrets

Settings -> Secrets and variables -> Actions -> New repository secret:

- `GEMINI_API_KEY` — the Gemini API key used by the proxy
- `HF_TOKEN` — Hugging Face read token with access to the gated dataset
  `google/physical-engineerings-last-exam`

## Run

Actions -> ple-pilot -> Run workflow. `mode=build-only` downloads the
task and cold-builds its image (disk/build validation, needs only
`HF_TOKEN`). `mode=full` also starts the proxy and runs + grades the
task, uploading `runs/`, `stats.json`, and `gproxy.log` as an artifact.
