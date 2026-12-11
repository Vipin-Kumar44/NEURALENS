"""Command line interface."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from .pipeline import run_pipeline
from .sandbox import DockerSandbox, UnsafeLocalRunner
from .synth import generate_repo


def _runner(kind: str, image: str, timeout: int):
    if kind == "docker":
        sb = DockerSandbox(image=image, timeout=timeout)
        if not sb.is_available():
            raise SystemExit("Docker is not available - refusing to run repository code outside a sandbox "
                             "(fail-closed). Start Docker, or for TRUSTED code use --runner local-unsafe.")
        return sb
    return UnsafeLocalRunner(timeout=timeout, acknowledge_untrusted_risk=True)


def _finish(report: dict, out: str, model_out: str = None) -> int:
    model = report.pop("_model", None)
    if model is not None and model_out:
        model.save(model_out)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"status: {report['status']}  (report -> {out})")
    for r in report["audit"]:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['name']} {r['detail']}")
    if report["status"] == "ok":
        m = report["test_metrics"]
        print(f"test recall of regressions : {m['recall']:.3f}  ({m['missed']} missed of {m['positives']})")
        print(f"tests selected             : {m['selection_rate']:.1%}  (reduction {m['reduction']:.1%})")
        print(f"regression commits caught  : {m['commit_recall']:.3f}")
    return 0 if report["status"] == "ok" else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="neuralens", description="Repository Evolution Intelligence")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("analyze", "demo"):
        p = sub.add_parser(name)
        if name == "analyze":
            p.add_argument("repo")
        else:
            p.add_argument("--commits", type=int, default=80)
            p.add_argument("--seed", type=int, default=7)
        p.add_argument("--runner", choices=["docker", "local-unsafe"], default="docker")
        p.add_argument("--image", default="neuralens-sandbox:latest")
        p.add_argument("--timeout", type=int, default=120)
        p.add_argument("--max-commits", type=int, default=None)
        p.add_argument("--target-recall", type=float, default=0.95)
        p.add_argument("--out", default="neuralens_report.json")
        p.add_argument("--model-out", default="neuralens_model.json")
    sub.add_parser("sandbox-check")
    args = ap.parse_args(argv)

    if args.cmd == "sandbox-check":
        ok = DockerSandbox().is_available()
        print("docker sandbox available" if ok else "docker sandbox NOT available")
        return 0 if ok else 1
    if args.runner == "local-unsafe":
        os.environ["NEURALENS_ALLOW_UNSAFE"] = "1" if args.cmd == "demo" else os.environ.get("NEURALENS_ALLOW_UNSAFE", "")
    runner = _runner(args.runner, args.image, args.timeout)
    if args.cmd == "analyze":
        report = run_pipeline(args.repo, runner, args.max_commits, args.target_recall)
    else:
        with tempfile.TemporaryDirectory(prefix="neuralens-demo-") as tmp:
            repo = os.path.join(tmp, "repo")
            generate_repo(repo, n_commits=args.commits, seed=args.seed)
            report = run_pipeline(repo, runner, args.max_commits, args.target_recall)
    return _finish(report, args.out, args.model_out)


if __name__ == "__main__":
    sys.exit(main())
