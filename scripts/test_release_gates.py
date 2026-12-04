"""Weight-free tests of the release gate runner against Swift Testing v0 records."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest


run_gates = runpy.run_path(str(Path(__file__).with_name("release-gates.py")))["run_gates"]
SUITE = "AetherTextTests.Qwen35GateTests"


def records(name, event, symbol):
    test_id = f"{SUITE}/{name}()/Qwen35GateTests.swift:67:6"
    return [
        {"kind": "test", "payload": {"kind": "function", "id": test_id, "name": name + "()"}, "version": 0},
        {"kind": "event", "payload": {
            "kind": event, "testID": test_id, "messages": [{"symbol": symbol, "text": f"fixture {symbol}"}],
        }, "version": 0},
    ]


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        resources.enter_context(redirect_stdout(StringIO()))
        resources.enter_context(redirect_stderr(StringIO()))
        work = resources.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(work).resolve()
        self.plan = self.root / "plan.json"
        self.report = self.root / "report.json"
        bundle = self.root / "bundle" / ".aether"
        bundle.mkdir(parents=True)
        (bundle / "aether.json").write_text("{}")
        (self.root / "reference.json").write_text("{}")
        self.fixtures = {"AETHER_QWEN35_BUNDLE": "bundle", "AETHER_QWEN35_REFERENCE": "reference.json"}

    def invoke(self, gate, events, exit_code=0):
        self.plan.write_text(json.dumps({"gates": [gate], "fixtures": self.fixtures}))

        def runner(command, *, cwd, env):
            self.assertEqual(env["AETHER_GATES"], "1")
            self.assertEqual(env["AETHER_QWEN35_BUNDLE"], str(self.root / "bundle"))
            filter_ = command[command.index("--filter") + 1]
            self.assertRegex(f"{SUITE}/parity()", filter_)
            stream = Path(command[command.index("--event-stream-output-path") + 1])
            stream.write_text("".join(json.dumps(event) + "\n" for event in events))
            return SimpleNamespace(returncode=exit_code)

        code = run_gates(self.root, self.plan, self.report, {"AETHER_CI_KEEP_COMPILE_CACHE": "1"}, run=runner)
        return code, json.loads(self.report.read_text())

    def test_suite_passes_if_parity_runs_and_optional_diagnostic_is_skipped(self):
        events = records("parity", "testEnded", "pass") + records("diagnostic", "testSkipped", "skip")
        code, report = self.invoke(SUITE, events)
        self.assertEqual(code, 0)
        self.assertEqual(report["selected"][0]["status"], "passed")
        self.assertEqual(report["suites"][SUITE], [
            {"test": "diagnostic()", "status": "skipped", "reason": "fixture skip"},
            {"test": "parity()", "status": "passed", "reason": ""},
        ])

    def test_required_test_skips_fails_or_disappears(self):
        for event, symbol, exit_code, status in [
            ("testSkipped", "skip", 0, "skipped"),
            ("testEnded", "fail", 1, "failed"),
            ("testStarted", "default", 0, "failed"),
            (None, None, 0, "not run"),
        ]:
            with self.subTest(event=event, symbol=symbol):
                events = records("parity", event, symbol) if event else []
                code, report = self.invoke(SUITE + "/parity", events, exit_code)
                self.assertEqual(code, 1)
                self.assertEqual(report["selected"][0]["status"], status)

    def test_missing_fixture_stops_before_taking_the_lease(self):
        self.fixtures["AETHER_QWEN35_REFERENCE"] = "absent.json"
        self.plan.write_text(json.dumps({"gates": [SUITE], "fixtures": self.fixtures}))
        code = run_gates(self.root, self.plan, self.report, {}, run=lambda *a, **k: self.fail("started Swift"))
        report = json.loads(self.report.read_text())
        self.assertEqual(code, 1)
        self.assertIsNone(report["runnerExit"])
        self.assertEqual(report["selected"][0]["status"], "not run")
        self.assertTrue(any("AETHER_QWEN35_REFERENCE" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
