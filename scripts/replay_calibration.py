"""How often is ``canitoolcall replay`` right? Runs the corpus through it without the expected parses.

    uv run python scripts/replay_calibration.py sglang

Each fixture is replayed as a capture, from its token ids when it has them.
The conclusion is then set against the verdict the normal checks give the same
parses. Prints the counts used in docs/replay.md and every correct parse that
was blamed on the parser or the model (exit 1 if there is one). Needs the
engine environment and the prefetched tokenizers.
"""

from __future__ import annotations

import argparse
from collections import Counter

from canitoolcall.adapters import adapter_class, engine_python
from canitoolcall.checks import case_status, run_checks
from canitoolcall.fixtures import load_families, load_fixtures, repo_root
from canitoolcall.replay import REPLAY_ENGINES, Reply, Request, replay_capture
from canitoolcall.results import ParseResult, Status
from canitoolcall.runner import WorkerClient


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", choices=REPLAY_ENGINES)
    engine = ap.parse_args().engine
    families, adapter = load_families(), adapter_class(engine)()
    counts: Counter[tuple[str, str]] = Counter()
    blamed: list[str] = []
    wrong_text: list[str] = []
    with WorkerClient(engine, engine_python(engine, repo_root()), {"HF_HUB_OFFLINE": "1"}) as client:
        version = client.hello()["version"]
        for fx in load_fixtures():
            family = families[fx.family]
            ref = family.reference_for(fx.reference_model)
            if ref is None or fx.finish or fx.assumes or not adapter.supports(fx.family, fx.reference_model):
                counts["not replayed", ""] += 1
                continue
            reply = text = None
            if fx.output_token_ids:
                reply = Reply(ParseResult(), False, fx.output_token_ids, "length" if fx.truncated else "stop", None)
            else:
                text = fx.raw_output
            request = Request(fx.tools, fx.thinking)
            report = replay_capture(client, family, ref, request, text=text, reply=reply, truncated=fx.truncated)
            if report.raw_output != fx.raw_output:
                wrong_text.append(fx.id)
            conclusion = report.conclusion
            if reply is not None and conclusion == "setup":  # the placeholder reply above always differs
                conclusion = "none"
            if fx.truncated:
                kind = "cut off"
            elif fx.expected is None:
                kind = "malformed"
            else:
                status = case_status(run_checks(fx, family, report.observation))
                kind = "wrong parse" if status is Status.FAIL else "correct parse"
                if kind == "correct parse" and conclusion not in ("none", "unclear"):
                    blamed.append(fx.id)
            counts[kind, conclusion] += 1
    print(f"{engine} {version}")
    for (kind, conclusion), n in sorted(counts.items()):
        print(f"  {kind:14} {conclusion:17} {n}")
    print(f"  correct parses blamed: {blamed or 'none'}")
    print(f"  token ids decoded to other text: {wrong_text or 'none'}")
    return 1 if blamed or wrong_text else 0


if __name__ == "__main__":
    raise SystemExit(main())
