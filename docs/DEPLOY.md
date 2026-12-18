# Deploying the hackwatch app

The app is read-only. It computes every number from the run logs you point it at, on each change of those files.

## Local (default)
    python3 -m hackwatch.app --runs runs --steps 50 --port 8000
Open http://127.0.0.1:8000/. It binds to localhost only.

## What it will and will not show
- Only runs that logged `--steps` steps count. Runs still training appear in the progress panel, not in statistics.
- Below 6 complete control runs and 3 complete hack runs it shows "waiting", with no statistics.
- A runs directory flagged SIMULATION is refused unless you pass `--allow-synthetic` (then a DEMO banner is shown).
- Runs with a different step grid or signals are excluded and listed, not silently used.
- The Provenance panel lists each file's size and sha256, the combined data hash, git commit, Python and TRL/torch
  versions. Verify with `sha256sum runs/*/*.jsonl`.
- `/api/data` returns the same numbers the page shows; a test compares them with the CLI evaluation.

## Sharing it on a network
Binding to anything but localhost requires `HACKWATCH_TOKEN` (HTTP Basic auth, any username):

    HACKWATCH_TOKEN='choose-a-long-random-value' python3 -m hackwatch.app --runs runs --steps 50 --host 0.0.0.0

Basic auth over plain HTTP is readable on the network. Put it behind HTTPS (a reverse proxy or your cloud
provider's TLS) before exposing it beyond a trusted network. Do not expose unpublished results publicly without
your guide's agreement. Do not put credentials in the repo.

## Docker (written, not built or tested in the authoring environment: Docker was not installed there)
    docker build -t hackwatch .
    docker run --rm -p 8000:8000 -e HACKWATCH_TOKEN=... -e HACKWATCH_STEPS=50 -v "$PWD/runs:/runs:ro" hackwatch

## Static snapshot
`python3 -m hackwatch.dashboard --runs runs --out dashboard` writes one self-contained HTML file with the same views,
without live updates or the progress panel.

## Saving data for gradient-based analyses (e.g. a Grift-style detector)
`hackwatch/train_grpo.py` can write, per run:
- `--dump-full PATH`: every completion with its full prompt and text, loophole-hit flag, key and gold (about 30 MB per 120-step run).
- `--save-every N`: the policy every N optimizer steps to `OUT/models/<arm>/seed<k>/step<N>` (1.9 GB each, fp32; a 120-step run at N = 10 is about 23 GB).
Rollouts logged as batch n came from the policy after n-1 updates, so pair them with the checkpoint at step n-1.
Smoke-tested: 4 steps, checkpoints reload, differ between steps, and generate coherent text. Both flags are off by default.
