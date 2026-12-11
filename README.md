# NEURALENS - Repository Evolution Intelligence

Predicts whether a code change may alter existing behaviour, so a regression suite can run only the tests that
matter - while keeping the risk of *missed* regressions under an explicit, calibrated bound.

Stack: Python, Git, Docker.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Repo parsing | `parsing.py` | AST facts per file, import graph, test-to-source dependency distance |
| Git history mining | `gitmining.py` | commits, numstat, fix detection, co-change, safe `git archive` export |
| Feature extraction | `features.py` | 17 features; history features use only commits strictly before the one being scored |
| Labelling | `dataset.py` | runs the suite at every commit; label = test passed at parent and fails now |
| Model | `model.py` | class-weighted logistic regression (numpy, JSON-serialisable, no pickle) |
| Risk control | `selector.py` | conformal-style threshold on calibration positives; unknown/erroring => run the test |
| Sandbox | `sandbox.py` | Docker: no network, read-only FS + mount, caps dropped, non-root, mem/CPU/PID limits, timeout |
| Leakage auditor | `auditor.py` | 9 checks; a failed audit blocks training and evaluation |

### Fail-closed behaviour
* Docker missing / timeout / OOM / odd exit code / unparsable output -> run is an *error*; the commit is skipped
  and the label chain is broken (no labels are invented). Repository code never silently runs on the host.
* Selector: no model, non-finite score or feature error -> the test is **run**.
* Calibration with too few positives -> threshold 0 -> run everything.
* Audit failure -> report status `blocked-by-audit`, no model is trained.

### The 9 leakage checks
temporal_order, commit_disjoint, unique_samples, feature_names, feature_causality, label_proxy,
finite_features, class_coverage, calibration_isolated.

## Quick start
```bash
pip install -e .[dev]
pytest                                   # 247 tests
docker build -t neuralens-sandbox -f docker/sandbox.Dockerfile .
neuralens sandbox-check
neuralens analyze /path/to/repo          # sandboxed (Docker)
neuralens demo --runner local-unsafe --commits 240   # synthetic TRUSTED repo, runs on host
```
`local-unsafe` exists only for the generated demo repo; it needs an explicit flag and `NEURALENS_ALLOW_UNSAFE=1`.

## Demo result (synthetic repo, 240 commits, target recall 0.95; `examples/demo_report.json`)
Chronological 60/20/20 split. On the held-out test period: 37 of 37 regressing (commit, test) pairs caught,
all 9 audit checks passed, ~6.8% of tests selected (~93% fewer executed).
This is a synthetic benchmark with a clean dependency structure - it demonstrates the mechanics, not
real-world performance. Run `analyze` on real repositories for real numbers.
