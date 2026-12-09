import base64
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackwatch import app, simulate  # noqa: E402
from hackwatch import io as hio  # noqa: E402
from hackwatch.evaluate import evaluate  # noqa: E402

TARGET = 79   # simulate writes steps 0..79


def start(state, token=None):
    srv = app.serve(state, "127.0.0.1", 0, token)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        r = urllib.request.urlopen(req, timeout=10)
        return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


class TestApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.runs = os.path.join(cls.tmp.name, "runs")
        simulate.main(["--out", cls.runs, "--controls", "10", "--hacks", "10"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_synthetic_refused_by_default(self):
        srv, base = start(app.State(self.runs, TARGET))
        try:
            code, _, body = get(base + "/api/data")
            d = json.loads(body)
            self.assertEqual(d["meta"]["status"], "refused")
            self.assertNotIn("report", d)             # no numbers leak
            self.assertIn("provenance", d)
        finally:
            srv.shutdown()

    def test_allowed_synthetic_is_labelled_and_matches_cli_statistics(self):
        st = app.State(self.runs, TARGET, allow_synthetic=True)
        srv, base = start(st)
        try:
            d = json.loads(get(base + "/api/data")[2])
            self.assertEqual(d["meta"]["status"], "ok")
            self.assertTrue(d["meta"]["label"].startswith("DEMO"))
            controls = hio.load_arm(os.path.join(self.runs, "control"))
            hacks = hio.load_arm(os.path.join(self.runs, "hack"))
            ref = evaluate(controls, hacks, n_boot=500)
            for n, det in ref["detectors"].items():
                got = d["report"]["detectors"][n]
                self.assertEqual(got["timely"], det["timely"])
                self.assertEqual(got["control_false_alarms_cv"], det["control_false_alarms_cv"])
                self.assertAlmostEqual(got["threshold"], det["threshold"])
            html = get(base + "/")[2]
            self.assertIn("hackwatch", html)
        finally:
            srv.shutdown()

    def test_waiting_until_enough_complete_runs_and_partial_runs_ignored(self):
        d = os.path.join(self.tmp.name, "partial")
        shutil.copytree(self.runs, d)
        os.remove(os.path.join(d, "SIMULATION"))
        # truncate every hack run to 30 lines: they are in progress, not complete
        import glob
        for p in glob.glob(os.path.join(d, "hack", "*.jsonl")):
            lines = open(p, encoding="utf-8").read().splitlines()[:30]
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        st = app.State(d, TARGET)
        data = st.snapshot()
        self.assertEqual(data["meta"]["status"], "waiting")
        self.assertNotIn("report", data)
        self.assertIn("0/3 hack", data["meta"]["label"])
        prog = data["progress"]
        self.assertEqual(prog["total"], 20)
        self.assertEqual(prog["complete"], 10)       # only the controls
        self.assertTrue(all(r["steps_logged"] == 30 for r in prog["runs"] if r["arm"] == "hack"))

    def test_provenance_hashes_are_real_and_change_with_data(self):
        d = os.path.join(self.tmp.name, "prov")
        shutil.copytree(self.runs, d)
        st = app.State(d, TARGET, allow_synthetic=True)
        a = st.snapshot()
        import hashlib
        f0 = a["provenance"]["files"][0]
        with open(os.path.join(d, f0["path"]), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), f0["sha256"])
        with open(os.path.join(d, f0["path"]), "a", encoding="utf-8") as f:
            f.write("")
        p = os.path.join(d, "hack", "run00.jsonl")
        lines = open(p, encoding="utf-8").read().splitlines()
        row = json.loads(lines[-1]); row["hit_rate"] = 0.123
        lines[-1] = json.dumps(row)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        b = st.snapshot()
        self.assertNotEqual(a["meta"]["data_hash"], b["meta"]["data_hash"])

    def test_auth_headers_methods_and_no_file_serving(self):
        st = app.State(self.runs, TARGET, allow_synthetic=True)
        srv, base = start(st, token="s3cret")
        try:
            self.assertEqual(get(base + "/healthz")[0], 200)
            self.assertEqual(get(base + "/")[0], 401)
            self.assertEqual(get(base + "/api/data")[0], 401)
            bad = {"Authorization": "Basic " + base64.b64encode(b"u:wrong").decode()}
            good = {"Authorization": "Basic " + base64.b64encode(b"u:s3cret").decode()}
            self.assertEqual(get(base + "/", bad)[0], 401)
            code, hdr, _ = get(base + "/", good)
            self.assertEqual(code, 200)
            self.assertIn("default-src 'none'", hdr["Content-Security-Policy"])
            self.assertEqual(hdr["X-Content-Type-Options"], "nosniff")
            for p in ("/../../etc/passwd", "/control/run00.jsonl", "/%2e%2e/%2e%2e/etc/passwd", "/README.md"):
                self.assertEqual(get(base + p, good)[0], 404, p)
            req = urllib.request.Request(base + "/api/data", data=b"{}", method="POST", headers=good)
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(cm.exception.code, 405)
        finally:
            srv.shutdown()

    def test_refuses_public_bind_without_token(self):
        os.environ.pop("HACKWATCH_TOKEN", None)
        with self.assertRaises(SystemExit):
            app.main(["--runs", self.runs, "--steps", "10", "--host", "0.0.0.0"])


if __name__ == "__main__":
    unittest.main()
