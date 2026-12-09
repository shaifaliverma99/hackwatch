"""Read-only web app serving the dashboard live from real run logs.

python3 -m hackwatch.app --runs DIR --steps 50 [--port 8000] [--host 127.0.0.1]

Rules: shows only completed runs (last logged step == --steps); shows 'waiting' instead of numbers until there
are enough; refuses synthetic data unless --allow-synthetic; every page carries the hashes of the exact files
behind the numbers. No write endpoints, no file serving. Optional HTTP Basic auth via HACKWATCH_TOKEN."""
import argparse
import base64
import collections
import glob
import hashlib
import hmac
import http.server
import importlib.metadata
import json
import os
import subprocess
import sys
import threading
import time

from . import dashboard
from . import io as hio

MIN_CONTROL, MIN_HACK = 6, 3
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(root):
    try:
        out = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None
    except Exception:
        return None


def _packages():
    out = {}
    for n in ("trl", "transformers", "torch"):
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


class State:
    def __init__(self, runs_dir, target_steps, allow_synthetic=False, params=None):
        self.runs_dir, self.target, self.allow_synth = runs_dir, target_steps, allow_synthetic
        self.params = params or {}
        self._key, self._cache, self._lock = None, None, threading.Lock()
        self.repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _files(self):
        out = []
        for arm in ("control", "hack"):
            for p in sorted(glob.glob(os.path.join(self.runs_dir, arm, "*.jsonl"))):
                st = os.stat(p)
                out.append((arm, p, st.st_size, st.st_mtime_ns))
        return out

    def progress(self, files=None):
        files = files if files is not None else self._files()
        runs = []
        for arm, p, size, _ in files:
            n = 0
            try:
                with open(p, encoding="utf-8") as f:
                    n = sum(1 for line in f if line.strip())
            except OSError:
                pass
            runs.append({"arm": arm, "id": os.path.splitext(os.path.basename(p))[0], "steps_logged": n})
        done = sum(1 for r in runs if r["steps_logged"] >= self.target)
        return {"target_steps": self.target, "total": len(runs), "complete": done, "runs": runs, "generated": time.time()}

    def snapshot(self):
        """Compute (or reuse) the current data. Cache key = (path, size, mtime) of every run file."""
        with self._lock:
            files = self._files()
            key = tuple((p, s, m) for _, p, s, m in files)
            if key == self._key and self._cache is not None:
                self._cache["progress"] = self.progress(files)
                return self._cache
            data = self._compute(files)
            self._key, self._cache = key, data
            return data

    def _compute(self, files):
        simulated = hio.is_simulation(self.runs_dir)
        prov = {"files": [{"path": os.path.relpath(p, self.runs_dir), "bytes": s, "sha256": _sha256(p)} for _, p, s, _ in files],
                "git_commit": _git_commit(self.repo_root), "python": sys.version.split()[0], "packages": _packages(),
                "params": self.params}
        prov["data_hash"] = hashlib.sha256("".join(f["path"] + f["sha256"] for f in prov["files"]).encode()).hexdigest()[:16]
        meta = {"status": "waiting", "simulated": simulated, "live": True, "data_hash": prov["data_hash"],
                "label": "", "signals": [], "steps": [], "n_control": 0, "n_hack": 0, "palette_note": dashboard.PALETTE_NOTE}
        base = {"meta": meta, "progress": self.progress(files), "provenance": prov}
        if simulated and not self.allow_synth:
            meta.update(status="refused", label="REFUSED: this directory is flagged SIMULATION. Start the app with --allow-synthetic to view synthetic data.")
            return base
        complete = {"control": [], "hack": []}
        skipped = []
        for arm, p, _, _ in files:
            try:
                r = hio.load_run(p)
            except (ValueError, OSError) as e:
                skipped.append(f"{arm}/{os.path.basename(p)}: {e}")
                continue
            if r["steps"][-1] >= self.target:
                complete[arm].append(r)
        # common step grid: modal grid among complete runs; others reported, not silently used
        grids = collections.Counter(tuple(r["steps"]) for arm in complete for r in complete[arm])
        if grids:
            modal = list(grids.most_common(1)[0][0])
            for arm in complete:
                keep = [r for r in complete[arm] if r["steps"] == modal and set(r["signals"]) == set(complete[arm][0]["signals"])]
                skipped += [f"{arm}/{r['id']}: different step grid or signals" for r in complete[arm] if r not in keep]
                complete[arm] = keep
        c, h = complete["control"], complete["hack"]
        if len(c) < MIN_CONTROL or len(h) < MIN_HACK:
            meta["label"] = (f"Waiting for runs: {len(c)}/{MIN_CONTROL} control and {len(h)}/{MIN_HACK} hack runs complete "
                             f"(a run counts once it has logged {self.target} steps). No statistics are shown until then.")
            meta["skipped"] = skipped
            return base
        label = ("DEMO: synthetic data shown because --allow-synthetic is set. Not evidence about any detector." if simulated else None)
        data = dashboard.build_from_runs(c, h, simulated, label=label, **{k: v for k, v in self.params.items() if k in ("alpha", "margin", "delta", "k", "window")})
        data["meta"].update(live=True, data_hash=prov["data_hash"], skipped=skipped)
        data["progress"], data["provenance"] = base["progress"], prov
        return data


def make_handler(state, token):
    class H(http.server.BaseHTTPRequestHandler):
        server_version = "hackwatch"

        def log_message(self, fmt, *a):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % a))

        def _ok_auth(self):
            if not token:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr.startswith("Basic "):
                try:
                    user, _, pw = base64.b64decode(hdr[6:]).decode().partition(":")
                    return hmac.compare_digest(pw.encode(), token.encode())
                except Exception:
                    return False
            return False

        def _send(self, code, body, ctype, extra=None):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                return self._send(200, "ok", "text/plain")
            if not self._ok_auth():
                return self._send(401, "authentication required", "text/plain", {"WWW-Authenticate": 'Basic realm="hackwatch"'})
            try:
                if path == "/":
                    return self._send(200, dashboard.render(state.snapshot()), "text/html; charset=utf-8")
                if path == "/api/data":
                    return self._send(200, json.dumps(state.snapshot()), "application/json")
                if path == "/api/progress":
                    d = state.snapshot()
                    return self._send(200, json.dumps({"progress": d["progress"], "data_hash": d["meta"]["data_hash"]}), "application/json")
            except Exception as e:  # never leak a stack trace to the client
                sys.stderr.write(f"error serving {path}: {e!r}\n")
                return self._send(500, "internal error (see server log)", "text/plain")
            return self._send(404, "not found", "text/plain")

        do_HEAD = do_GET

        def do_POST(self):
            self._send(405, "read-only", "text/plain", {"Allow": "GET, HEAD"})

        do_PUT = do_DELETE = do_PATCH = do_POST

    return H


def serve(state, host, port, token):
    srv = http.server.ThreadingHTTPServer((host, port), make_handler(state, token))
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description="hackwatch live dashboard app (read-only)")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--steps", type=int, required=True, help="target steps per run; a run counts as complete at this many")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--margin", type=int, default=0)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window", type=int, default=3)
    a = ap.parse_args(argv)
    token = os.environ.get("HACKWATCH_TOKEN")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise SystemExit("refusing to bind a non-local address without HACKWATCH_TOKEN set (results may be unpublished)")
    params = {"alpha": a.alpha, "margin": a.margin, "delta": a.delta, "k": a.k, "window": a.window}
    state = State(a.runs, a.steps, a.allow_synthetic, params)
    srv = serve(state, a.host, a.port, token)
    print(f"hackwatch app on http://{a.host}:{srv.server_address[1]}/ (auth {'on' if token else 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
