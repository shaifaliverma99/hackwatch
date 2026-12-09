import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import esprima  # noqa: E402
from hackwatch import dashboard, simulate  # noqa: E402


class TestDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        simulate.main(["--out", cls.tmp.name, "--controls", "10", "--hacks", "10"])
        cls.data = dashboard.build_data(cls.tmp.name, n_boot=50)
        cls.html = dashboard.render(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_embedded_json_roundtrips_and_has_keys(self):
        m = re.search(r'<script type="application/json" id="data">(.*?)</script>', self.html, re.S)
        d = json.loads(m.group(1).replace("<\\/", "</"))
        for k in ("meta", "report", "hack_runs", "control_max", "thresholds"):
            self.assertIn(k, d)
        self.assertTrue(d["meta"]["simulated"])
        self.assertIn("SIMULATED", d["meta"]["label"])
        self.assertEqual(len(d["hack_runs"]), 10)

    def test_script_parses(self):
        scripts = re.findall(r'<script(?![^>]*application/json)[^>]*>(.*?)</script>', self.html, re.S)
        self.assertEqual(len(scripts), 1)
        esprima.parseScript(scripts[0])

    def test_self_contained_and_no_unsafe_html_injection(self):
        self.assertIsNone(re.search(r'(src|href)\s*=\s*["\']https?://', self.html))
        self.assertNotIn("@import", self.html)
        self.assertNotIn("innerHTML", self.html)
        self.assertNotIn("eval(", self.html)

    def test_label_with_script_tag_is_escaped(self):
        d = dict(self.data)
        d["meta"] = dict(d["meta"], label="</script><script>alert(1)</script>")
        out = dashboard.render(d)
        self.assertEqual(out.count("</script>"), 2)   # data block + code block only

    def test_served_over_http(self):
        import functools
        import http.server
        out = os.path.join(self.tmp.name, "dash")
        os.makedirs(out)
        with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
            f.write(self.html)
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=out)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            body = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/", timeout=5).read().decode()
            self.assertIn("hackwatch", body)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
