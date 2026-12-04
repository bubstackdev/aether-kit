#!/usr/bin/env python3
"""Run real-model Swift tests under the GPU lease and report what actually ran."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parent.parent
SELECTOR = re.compile(r"\w+\.\w+(?:/\w+)?", re.ASCII)
FIXTURE_KEY = re.compile(r"AETHER_[A-Z0-9_]+")
QWEN_BUNDLE = ("AETHER_QWEN35_BUNDLE", ".aether/aether.json")
VLM_FIXTURES = (
    ("AETHER_VLM_BUNDLE", ".aether/aether.json"),
    ("AETHER_VLM_PICTURES", ""),
    ("AETHER_VLM_REFERENCE", ""),
)
REQUIRED_FIXTURES = {
    "AetherTextTests.Qwen35GateTests": (QWEN_BUNDLE, ("AETHER_QWEN35_REFERENCE", "")),
    "AetherTextTests.Qwen35ScheduleGateTests": (QWEN_BUNDLE, ("AETHER_QWEN35_CHAT", "")),
    "AetherTextTests.Qwen35ReuseGateTests": (QWEN_BUNDLE, ("AETHER_QWEN35_CHAT", "")),
    "AetherTextTests.DescriberGateTests": VLM_FIXTURES,
    "AetherTextTests.DescriberRetentionGateTests": VLM_FIXTURES,
}
LEASE = [str(REPO / "scripts/gpu-lease"), "--"]


def read_plan(path, env):
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict) or plan.keys() - {"gates", "fixtures"}:
        raise ValueError("a release gate plan is an object with gates and optional fixtures")
    gates = plan.get("gates")
    if not isinstance(gates, list) or not gates or any(
        not isinstance(gate, str) or not SELECTOR.fullmatch(gate) for gate in gates
    ):
        raise ValueError("gates must list one or more Target.Suite or Target.Suite/testName selectors")
    if len(set(gates)) != len(gates):
        raise ValueError("the plan lists a gate more than once")

    fixtures = plan.get("fixtures", {})
    if not isinstance(fixtures, dict) or any(
        not FIXTURE_KEY.fullmatch(key) or not isinstance(value, str) or not value
        for key, value in fixtures.items()
    ):
        raise ValueError("fixtures must map AETHER_* variables to paths")

    problems = []
    for key, value in fixtures.items():
        fixture = (path.parent / value).resolve()
        env[key] = str(fixture)
        if not fixture.exists():
            problems.append(f"{key} does not exist: {fixture}")

    suites = {gate.split("/")[0] for gate in gates}
    for suite in sorted(suites):
        for key, child in REQUIRED_FIXTURES.get(suite, ()):
            value = env.get(key)
            if not value:
                problems.append(f"{suite} requires {key}")
            elif (child or key not in fixtures) and not (REPO / value / child).exists():
                problems.append(f"{suite} cannot find {key}: {Path(value) / child}")

    if "AetherTextTests.DescriberRetentionGateTests" in suites and env.get("AETHER_VLM_RETENTION") != "1":
        problems.append("DescriberRetentionGateTests requires AETHER_VLM_RETENTION=1")
    for test in ("metalAcrossRequests", "logitsByCallSize"):
        if f"AetherTextTests.Qwen35GateTests/{test}" in gates and env.get("AETHER_QWEN35_RETENTION") != "1":
            problems.append(f"Qwen35GateTests/{test} requires AETHER_QWEN35_RETENTION=1")
    if "AetherVideoTests.MiniMaxH3ProfileGateTests" in suites:
        for key in ("AETHER_H3_GATE_RENDER", "AETHER_H3_GATE_RECORD"):
            if not env.get(key):
                problems.append(f"MiniMaxH3ProfileGateTests requires {key}")
    return gates, sorted(set(problems))


def test_filter(gates):
    if not gates:
        return "GateTests"
    return "|".join(
        "^" + re.escape(gate) + (r"\(" if "/" in gate else "/")
        for gate in gates
    )


def read_results(stream):
    """Read Swift Testing's version 0 event stream, using function results to detect skipped suites."""
    tests = {}
    events = {}
    for line in stream:
        record = json.loads(line)
        if record["version"] != 0:
            raise ValueError(f"unsupported Swift Testing stream version {record['version']}")
        payload = record["payload"]
        if record["kind"] == "test" and payload["kind"] == "function":
            tests[payload["id"]] = payload["name"]
        elif record["kind"] == "event" and "testID" in payload:
            events.setdefault(payload["testID"], []).append(payload)

    results = {}
    for test_id, name in tests.items():
        suite = test_id.split("/")[0]
        result = {"test": name, "status": "not run", "reason": "no completion event"}
        for event in events.get(test_id, []):
            kind = event["kind"]
            if kind not in {"testEnded", "testSkipped", "testCancelled"}:
                continue
            messages = event.get("messages", [])
            symbols = {message["symbol"] for message in messages}
            reason = " ".join(message["text"] for message in messages)
            if kind == "testSkipped":
                comments = " ".join(event.get("_comments", []))
                result.update(status="skipped", reason=comments or reason or "disabled by a test condition")
            elif kind == "testCancelled":
                result.update(status="not run", reason=reason or "cancelled")
            elif "fail" in symbols:
                result.update(status="failed", reason=reason)
            elif symbols & {"pass", "passWithKnownIssue"}:
                result.update(status="passed", reason="")
        results.setdefault(suite, []).append(result)

    return {suite: sorted(cases, key=lambda case: case["test"]) for suite, cases in sorted(results.items())}


def selection_results(gates, suites):
    selected = []
    for gate in gates:
        suite, _, function = gate.partition("/")
        cases = [
            case for case in suites.get(suite, [])
            if not function or case["test"].partition("(")[0] == function
        ]
        statuses = {case["status"] for case in cases}
        if statuses & {"failed", "not run"}:
            status, reason = "failed", "one or more selected tests failed or did not finish"
        elif "passed" in statuses:
            status, reason = "passed", ""
        elif cases:
            status, reason = "skipped", "every selected test was skipped"
        else:
            status, reason = "not run", "selector matched no test results"
        selected.append({"gate": gate, "status": status, "reason": reason})
    return selected


def run_gates(scratch, plan, report, env, *, run=subprocess.run):
    env = dict(env)
    report.parent.mkdir(parents=True, exist_ok=True)
    summary = {"selected": [], "suites": {}, "runnerExit": None, "errors": []}
    gates = []
    try:
        gates, problems = read_plan(plan, env) if plan else ([], [])
        summary["errors"].extend(problems)
        if not problems:
            env["AETHER_GATES"] = "1"
            with tempfile.TemporaryDirectory(prefix="aether-gate-events-") as work:
                events = Path(work) / "events.jsonl"
                cmd = LEASE + [
                    "swift", "test", "--scratch-path", str(scratch), "--skip-build", "--no-parallel",
                    "--filter", test_filter(gates), "--event-stream-output-path", str(events), "--event-stream-version", "0",
                ]
                try:
                    summary["runnerExit"] = run(cmd, cwd=REPO, env=env).returncode
                    if summary["runnerExit"] != 0:
                        summary["errors"].append(f"Swift gate command exited with {summary['runnerExit']}")
                    with events.open() as stream:
                        summary["suites"] = read_results(stream)
                finally:
                    if env.get("AETHER_CI_KEEP_COMPILE_CACHE") != "1":
                        cmd = LEASE + [
                            str(REPO / "scripts/coreai-cache"), "prune", "--bucket", "swiftpm-testing-helper",
                            "--bucket", "com.apple.dt.xctest.tool", "--yes",
                        ]
                        if run(cmd, cwd=REPO, env=env).returncode:
                            print("warning: Core AI cache prune failed", file=sys.stderr)
        if not problems and not summary["suites"]:
            summary["errors"].append("Swift Testing reported no gate tests")
    except (OSError, ValueError, KeyError) as error:
        summary["errors"].append(str(error))
    summary["selected"] = selection_results(gates, summary["suites"])
    if summary["errors"] and summary["runnerExit"] is None:
        for result in summary["selected"]:
            result["reason"] = "gate run could not start; see errors"

    for suite, cases in summary["suites"].items():
        counts = Counter(case["status"] for case in cases)
        print(f"{suite}  " + ", ".join(f"{count} {status}" for status, count in sorted(counts.items())))
        for case in cases:
            if case["status"] != "passed":
                print(f"  {case['test']}  {case['status']}  {case['reason']}")
    for result in summary["selected"]:
        if result["status"] != "passed":
            print(f"required gate {result['gate']}  {result['status']}  {result['reason']}", file=sys.stderr)
    for error in summary["errors"]:
        print(f"error: {error}", file=sys.stderr)
    report.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Gate report: {report}")
    failed = any(case["status"] in {"failed", "not run"} for cases in summary["suites"].values() for case in cases)
    return int(failed or bool(summary["errors"]) or any(gate["status"] != "passed" for gate in summary["selected"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path(".build-ci"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    return run_gates(scratch, args.plan, args.report or scratch / "release-gates.json", os.environ)


if __name__ == "__main__":
    sys.exit(main())
