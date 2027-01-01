"""Command-line interface: ``canitoolcall {run,compare,replay,probe,matrix,lookup,mcp,validate,engines}``.

* ``run --engine E``        offline suite: replay fixtures through engine E's parsers
* ``compare BASE HEAD``    what changed between two runs, e.g. before an engine upgrade
* ``replay --engine E``     is it the parser or the model? Replays one captured reply
* ``probe --base-url --model``  live check of an OpenAI-compatible endpoint
* ``matrix``               build the static matrix site from ``results/*.json``
* ``lookup NAME``          does family or model NAME parse on an engine? (reads matrix.json)
* ``mcp``                  stdio MCP server: lookup, list_families, list_engines, probe (needs canitoolcall[mcp])
* ``validate [PATH...]``   validate fixtures and family.json against the spec
* ``engines``              list known engines and the interpreter each would use

Exit codes: 0 success; 1 conformance failures (run/probe), breaking changes
(compare), any conclusion but "no problem found" (replay) or invalid fixtures
(validate); 2 usage or harness error, or runs that
cannot be compared.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from canitoolcall import __version__

if TYPE_CHECKING:
    from canitoolcall.runner import WorkerError

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_ERROR = 2

DEFAULT_API_KEY_ENV = "CANITOOLCALL_API_KEY"
"""Default ``--api-key-env``: tool-specific, so an exported OPENAI_API_KEY is never sent by accident."""


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse tree (exposed for tests and docs)."""
    from canitoolcall.adapters import ENGINES

    p = argparse.ArgumentParser(
        prog="canitoolcall",
        description="Conformance suite for tool-call and reasoning parsers across inference engines.",
    )
    p.add_argument("--version", action="version", version=f"canitoolcall {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    r = sub.add_parser("run", help="replay fixtures through an engine's parsers (offline)")
    r.add_argument(
        "--engine",
        required=True,
        type=_engine_arg,
        metavar="ENGINE",
        help=f"one of {', '.join(sorted(ENGINES))}, or an adapter spec package.module:Class",
    )
    r.add_argument(
        "--fixtures",
        nargs="*",
        type=Path,
        default=[],
        metavar="PATH",
        help="fixture files/dirs (default: the fixtures root)",
    )
    r.add_argument("--family", action="append", default=[], metavar="SLUG", help="only this family (repeatable)")
    r.add_argument(
        "--strategy",
        action="append",
        default=[],
        metavar="ID",
        help="chunking strategy id, e.g. one, token, rand:1:8 (repeatable; default set if omitted)",
    )
    r.add_argument(
        "--python",
        type=Path,
        default=None,
        help="engine interpreter (default: $CANITOOLCALL_<ENGINE>_PYTHON or .venvs/<engine>)",
    )
    r.add_argument("--out", type=Path, default=Path("results"), help="results directory (default: results/)")
    r.add_argument(
        "--observed",
        choices=["all", "failures", "none"],
        default="failures",
        help="which cases keep the observed parses in the results file",
    )
    r.add_argument("--timeout", type=float, default=120.0, help="per-fixture worker timeout in seconds")
    r.add_argument("--tag", action="append", default=[], metavar="TAG", help="only fixtures with this tag (repeatable)")
    r.add_argument(
        "--id", action="append", default=[], metavar="PATTERN", help="only fixture ids matching this glob (repeatable)"
    )
    r.add_argument("--jobs", "-j", type=_positive_int, default=1, help="worker processes to run in parallel")
    r.add_argument(
        "--env",
        action="append",
        default=[],
        type=_env_arg,
        metavar="KEY=VALUE",
        help="extra environment for the worker, e.g. HF_HUB_OFFLINE=1 (repeatable)",
    )
    r.add_argument("--no-validate", action="store_true", help="skip validating the fixtures against the spec")
    r.add_argument(
        "--track",
        choices=("release", "development"),
        help="engine source track to record (default: release if the engine is its adapter's pin, else unknown "
        "unless the version is a .dev build); use development for PR overlays and unreleased source",
    )

    cp = sub.add_parser("compare", help="what changed between two runs, e.g. before an engine upgrade")
    cp.add_argument("base", type=Path, help="results file (.json or .json.gz) or directory from before")
    cp.add_argument("head", type=Path, help="results file or directory from after; directories are paired by engine")
    cp.add_argument("--engine", action="append", default=[], metavar="ENGINE", help="only this engine (repeatable)")
    cp.add_argument("--family", action="append", default=[], metavar="SLUG", help="only this family (repeatable)")
    cp.add_argument(
        "--model", action="append", default=[], metavar="REPO", help="only fixtures listing this model (repeatable)"
    )
    cp.add_argument(
        "--fail-on",
        choices=("breaking", "any", "never"),
        default="breaking",
        help="exit 1 when a fixture regressed or lost its verdict (breaking, the default), on any change, or never",
    )
    cp.add_argument("--json", action="store_true", help="print the comparison as JSON")

    rp = sub.add_parser("replay", help="is it the parser or the model? (replays one captured reply offline)")
    rp.add_argument(
        "--engine", required=True, type=_engine_arg, metavar="ENGINE", help="vllm or sglang (set up from a checkout)"
    )
    rp.add_argument(
        "--response",
        type=Path,
        metavar="FILE",
        help="saved chat-completions reply, JSON or stream; needs token ids unless --text is given",
    )
    rp.add_argument("--request", type=Path, metavar="FILE", help="the JSON body you sent (tools, thinking, model)")
    rp.add_argument("--text", type=Path, metavar="FILE", help="raw model text, special tokens included")
    rp.add_argument("--tools", type=Path, metavar="FILE", help="JSON list of tools, instead of --request")
    rp.add_argument("--model", metavar="REPO", help="Hugging Face ID, if the request names something else")
    rp.add_argument("--family", metavar="SLUG", help="format family, for a model we do not list")
    rp.add_argument("--revision", metavar="SHA", help="tokenizer revision, for a model without a pin")
    rp.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="whether the request turned thinking on or off (default: as in --request, else the template's default)",
    )
    rp.add_argument("--truncated", action="store_true", help="the reply hit its token limit")
    rp.add_argument("--server-version", metavar="VERSION", help="your server's version, to warn if it differs")
    rp.add_argument("--python", type=Path, default=None, help="engine interpreter (default: as for run)")
    rp.add_argument("--timeout", type=float, default=120.0, help="seconds for one replay (default: 120)")
    rp.add_argument(
        "--env", action="append", default=[], type=_env_arg, metavar="KEY=VALUE", help="extra worker environment"
    )
    rp.add_argument("--json", action="store_true", help="print the full report, including the captured text")

    pr = sub.add_parser("probe", help="check a live OpenAI-compatible endpoint")
    pr.add_argument(
        "--base-url",
        required=True,
        type=_base_url_arg,
        help="http(s) URL of the API root, e.g. http://localhost:8000/v1",
    )
    pr.add_argument("--model", required=True, help="model name to send in each request")
    pr.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        metavar="VAR",
        help=(
            f"environment variable holding the API key (default: {DEFAULT_API_KEY_ENV}; unset means no key). "
            "Keys are never passed on the command line; pass --api-key-env OPENAI_API_KEY explicitly to send that key"
        ),
    )
    pr.add_argument(
        "--allow-insecure",
        action="store_true",
        help="allow sending an API key over plain http:// to a non-loopback host",
    )
    pr.add_argument(
        "--api",
        choices=("chat", "responses", "both"),  # probe.API_MODES (imported lazily)
        default="chat",
        help="API to probe: /chat/completions (default), /responses (OpenAI Responses API), or both",
    )
    pr.add_argument("--no-stream", action="store_true", help="skip the streaming variants")
    pr.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="seconds to wait for data (default 60); a whole reply may take twice that",
    )
    pr.add_argument(
        "--concurrency",
        type=_positive_int,
        default=None,
        help="parallel requests (default: 1 for a server on this machine, otherwise 4)",
    )
    output = pr.add_mutually_exclusive_group()
    output.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        help="also write detailed local JSON including replies ('-' writes JSON to stdout and the table to stderr)",
    )
    output.add_argument(
        "--summary-json",
        type=Path,
        metavar="PATH",
        help="write only scenario outcomes and counts for sharing ('-' writes JSON to stdout)",
    )

    lk = sub.add_parser("lookup", help="does family X parse on engine Y? (reads the published matrix.json)")
    lk.add_argument("name", help="family slug, family name or model name (e.g. qwen3-hermes, Qwen/Qwen3.5-9B)")
    lk.add_argument("--engine", default=None, help="only this engine (vllm, sglang, ...)")
    lk.add_argument(
        "--matrix",
        default=None,
        metavar="PATH_OR_URL",
        help="matrix.json to read (default: the published https://redd34.github.io/canitoolcall/matrix.json)",
    )
    lk.add_argument(
        "--json",
        action="store_true",
        help="print the answer as JSON. The exit code is 0 whenever the lookup works, even if the status is "
        "fail: scripts should read the status from this output",
    )

    mc = sub.add_parser("mcp", help="run a stdio MCP server (needs the 'mcp' extra: pip install canitoolcall[mcp])")
    mc.add_argument(
        "--matrix",
        default=None,
        metavar="PATH_OR_URL",
        help="matrix.json the lookup tools read (default: the published one); callers cannot change it",
    )
    mc.add_argument(
        "--lookup-only",
        action="store_true",
        help="register only lookup, list_families and list_engines, disabling probe even on loopback",
    )
    mc.add_argument(
        "--allow-base-url",
        action="append",
        default=[],
        metavar="URL",
        help=(
            "base URL (scheme, host, port, path prefix) the probe tool may target besides loopback "
            "(repeatable). By default only loopback is reachable; private/link-local/metadata addresses "
            "are refused after DNS resolution unless the URL is an allowlisted IP literal"
        ),
    )
    mc.add_argument(
        "--allow-api-key-env",
        action="append",
        default=[],
        metavar="VAR=URL",
        help=(
            "environment variable whose value the probe tool may send as an API key, ONLY to this exact base URL "
            "(repeatable; the URL is also allowed as a target). No key is ever sent by default"
        ),
    )

    m = sub.add_parser("matrix", help="build the static matrix site from results files")
    m.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="directory of <engine>-<version>.json[.gz] results files (default: results/)",
    )
    m.add_argument("--out", type=Path, default=Path("site/_build"), help="output directory (default: site/_build)")
    m.add_argument(
        "--templates", type=Path, default=None, help="Jinja template directory (default: the bundled templates)"
    )
    m.add_argument(
        "--fixtures",
        type=Path,
        default=None,
        help=(
            "fixture corpus for drill-down pages (default: $CANITOOLCALL_FIXTURES, else the checkout's "
            "fixtures/, else the corpus bundled with the package)"
        ),
    )
    m.add_argument(
        "--site-url",
        default=None,
        help="absolute URL the site will be published at; adds canonical and preview links, a sitemap.xml "
        "and a 404.html that links pages of retired versions to the listed one",
    )
    m.add_argument(
        "--attempts",
        type=Path,
        default=None,
        help=(
            "the latest nightly attempt (written by scripts/validate_nightly.py --attempt-out): when each engine "
            "was last attempted and how that went. It never changes when an engine was last tested"
        ),
    )

    v = sub.add_parser("validate", help="validate fixtures against the spec")
    v.add_argument("paths", nargs="*", type=Path, help="fixture files/dirs (default: the fixtures root)")

    sub.add_parser("engines", help="list known engines and their interpreters")
    return p


def _engine_arg(value: str) -> str:
    from canitoolcall.adapters import ENGINES, engine_name, is_adapter_spec

    if is_adapter_spec(value):
        return value
    if name := engine_name(value):
        return name
    raise argparse.ArgumentTypeError(f"unknown engine {value!r} (choose from {', '.join(sorted(ENGINES))})")


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def _base_url_arg(value: str) -> str:
    from canitoolcall.probe import check_base_url

    try:
        return check_base_url(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _env_arg(value: str) -> tuple[str, str]:
    key, sep, val = value.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    return key, val


def _check_out_dir(out: Path) -> None:
    """Fail before a long replay, not after it, when ``out`` cannot hold the results. Creates nothing."""
    existing = next(p for p in (out, *out.absolute().parents) if p.exists() or p.is_symlink())
    if not existing.is_dir() or not os.access(existing, os.W_OK | os.X_OK):
        raise ValueError(f"cannot write to --out {out}: {existing} is not a writable directory")


def cmd_run(args: argparse.Namespace) -> int:
    from canitoolcall.chunking import parse_strategies
    from canitoolcall.matrix import unsupported_reasons
    from canitoolcall.runner import FixtureValidationError, RunConfig, WorkerError, run

    try:
        cfg = RunConfig(
            engine=args.engine,
            fixtures=tuple(args.fixtures),
            families=tuple(args.family),
            strategies=parse_strategies(args.strategy),
            python=args.python,
            out_dir=args.out,
            include_observed=args.observed,
            timeout_s=args.timeout,
            env=dict(args.env),
            tags=tuple(args.tag),
            ids=tuple(args.id),
            jobs=args.jobs,
            validate=not args.no_validate,
            track=args.track,
        )
        _check_out_dir(cfg.out_dir)
        results = run(cfg)
    except WorkerError as e:
        return _worker_failed("run", args.engine, e)
    except (FixtureValidationError, ValueError, OSError) as e:
        print(f"canitoolcall run: {e}", file=sys.stderr)
        return EXIT_ERROR
    try:
        path = results.write(results.output_path(cfg.out_dir))
    except OSError as e:
        print(f"canitoolcall run: cannot write the results: {e}", file=sys.stderr)
        return EXIT_ERROR
    summary = results.summary()
    totals = summary["totals"]
    print(f"{results.engine.name} {results.engine.version}: {len(results.cases)} case(s) -> {path}")
    for fam, counts in summary["by_family"].items():
        print(f"  {fam:14} " + "  ".join(f"{k}={v}" for k, v in counts.items() if v))
    print("  total          " + "  ".join(f"{k}={v}" for k, v in totals.items()))
    if totals["unsupported"] == len(results.cases):
        main = unsupported_reasons(results.cases)[0]
        print(
            f"canitoolcall run: no parser verdict: all {len(results.cases)} case(s) are unsupported, "
            f"{main['count']} of them because: {main['reason'] or main['code']}",
            file=sys.stderr,
        )
    return EXIT_FAILURES if totals["fail"] or totals["error"] else EXIT_OK


def _worker_failed(command: str, engine: str, e: WorkerError) -> int:
    if e.unavailable:
        from canitoolcall.adapters import PYTHON_ENV, is_adapter_spec

        hint = (
            ""
            if is_adapter_spec(engine)
            else f": run `bash scripts/engines/{engine}.sh` or set "
            f"{PYTHON_ENV.format(ENGINE=engine.upper())} to an interpreter that has it"
        )
        print(f"canitoolcall {command}: {engine} is not set up{hint}", file=sys.stderr)
        print(f"  ({str(e).strip().splitlines()[-1]})", file=sys.stderr)
    else:
        print(f"canitoolcall {command}: {e}", file=sys.stderr)
    return EXIT_ERROR


def cmd_replay(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from canitoolcall import replay as rp
    from canitoolcall.adapters import adapter_class, engine_python, is_adapter_spec
    from canitoolcall.fixtures import repo_root
    from canitoolcall.lookup import clean
    from canitoolcall.runner import WorkerClient, WorkerError

    try:
        if args.engine not in rp.REPLAY_ENGINES and not is_adapter_spec(args.engine):
            raise rp.ReplayError(f"--engine {args.engine} is not supported yet; use {' or '.join(rp.REPLAY_ENGINES)}")
        if args.response is None and args.text is None:
            raise rp.ReplayError("pass the captured reply with --response, or the raw model text with --text")
        if (args.request is None) == (args.tools is None):
            raise rp.ReplayError("pass the tools the model was offered with either --request or --tools")
        if args.request is not None:
            request = rp.read_request(rp.read_json(args.request))
        else:
            request = rp.Request(rp.read_tools(rp.read_json(args.tools)))
        if args.thinking is not None:
            request = replace(request, thinking=args.thinking)
        reply = rp.read_reply(args.response.read_text(encoding="utf-8")) if args.response is not None else None
        model = args.model or request.model or (reply.model if reply is not None else None)
        if not model:
            raise rp.ReplayError("pass the model's Hugging Face ID with --model")
        family, ref = rp.resolve_model(str(model), args.family, args.revision)
        support = adapter_class(args.engine)().supports(family.slug, ref.repo)
        if not support:
            raise rp.ReplayError(f"{args.engine} cannot replay {ref.repo}: {support.reason}")
        python = args.python or engine_python(args.engine, repo_root())
        with WorkerClient(args.engine, python, dict(args.env), args.timeout) as client:
            report = rp.replay_capture(
                client,
                family,
                ref,
                request,
                text=args.text.read_text(encoding="utf-8") if args.text is not None else None,
                reply=reply,
                truncated=args.truncated,
                server_version=args.server_version,
            )
    except WorkerError as e:
        if e.unavailable:
            return _worker_failed("replay", args.engine, e)
        lines = str(e).strip().splitlines()
        if lines[0].startswith("Traceback"):  # say what went wrong, not where in the worker
            at = [i for i, line in enumerate(lines) if line[:1].strip() and i]
            lines = lines[at[0] :] if at else lines[-1:]
        print(f"canitoolcall replay: {clean(' '.join(line.strip() for line in lines[:3]))}", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, ValueError) as e:
        print(f"canitoolcall replay: {clean(e)}", file=sys.stderr)
        return EXIT_ERROR
    # ASCII only: the captured text may hold control characters or lone surrogates.
    print(json.dumps(report.to_dict(), indent=2) if args.json else rp.render_text(report))
    return EXIT_OK if report.conclusion == "none" else EXIT_FAILURES


def cmd_compare(args: argparse.Namespace) -> int:
    from canitoolcall.adapters import engine_name
    from canitoolcall.compare import compare_runs, load_runs, pair_runs, render_text, report

    try:
        engines = {engine_name(e) or e for e in args.engine}
        pairs = pair_runs(load_runs(args.base), load_runs(args.head), engines)
        found = [compare_runs(b, h, families=args.family, models=args.model) for b, h in pairs]
    except (OSError, ValueError) as e:
        print(f"canitoolcall compare: {e}", file=sys.stderr)
        return EXIT_ERROR
    print(
        json.dumps(report(found), indent=2, ensure_ascii=False) if args.json else "\n\n".join(map(render_text, found))
    )
    failed = {"breaking": any(c.breaking for c in found), "any": any(c.changes for c in found), "never": False}
    return EXIT_FAILURES if failed[args.fail_on] else EXIT_OK


def cmd_probe(args: argparse.Namespace) -> int:
    from canitoolcall.probe import (
        API_MODES,
        ProbeRequestError,
        check_api_key,
        check_reachable,
        insecure_key_transport,
        probe,
        safe_url,
    )

    api_key = os.environ.get(args.api_key_env) or None
    if api_key and insecure_key_transport(args.base_url) and not args.allow_insecure:
        print(
            f"canitoolcall probe: refusing to send the key in ${args.api_key_env} over plain http to "
            f"{safe_url(args.base_url)}; use https, unset the variable, or pass --allow-insecure",
            file=sys.stderr,
        )
        return EXIT_ERROR
    try:
        check_api_key(api_key)
    except ValueError as e:
        print(f"canitoolcall probe: ${args.api_key_env}: {e}", file=sys.stderr)
        return EXIT_ERROR
    try:
        check_reachable(args.base_url, timeout_s=min(args.timeout, 10.0))
    except ProbeRequestError as e:
        print(f"canitoolcall probe: {e}", file=sys.stderr)
        return EXIT_ERROR
    report = probe(
        args.base_url,
        args.model,
        api_key=api_key,
        stream_modes=(False,) if args.no_stream else (False, True),
        timeout_s=args.timeout,
        concurrency=args.concurrency,
        apis=API_MODES[args.api],
    )
    destination = args.summary_json or args.json
    to_stdout = str(destination) == "-"
    data = report.to_dict() if destination is not None else {}
    if args.summary_json is not None:
        from canitoolcall.probe_summary import summary_report

        try:
            data = summary_report(data)
        except ValueError as e:
            print(f"canitoolcall probe: {e}", file=sys.stderr)
            return EXIT_ERROR
        text = "summary: " + ", ".join(f"{n} {status}" for status, n in data["summary"].items())
    else:
        text = report.render_text()
    # A reply can hold characters that the output encoding lacks (cp1252 on Windows) or lone surrogates.
    terminal = sys.stderr if to_stdout else sys.stdout
    encoding = terminal.encoding or "utf-8"
    print(text.encode(encoding, "backslashreplace").decode(encoding), file=terminal)
    if destination is not None:
        blob = json.dumps(data, indent=2) + "\n"
        if to_stdout:
            sys.stdout.write(blob)
        else:
            try:
                destination.write_text(blob, encoding="utf-8")
            except OSError:
                print("canitoolcall probe: cannot write JSON report. Check the path and permissions.", file=sys.stderr)
                return EXIT_ERROR
    return EXIT_FAILURES if any(o.status in ("fail", "error") for o in report.outcomes) else EXIT_OK


def cmd_matrix(args: argparse.Namespace) -> int:
    from canitoolcall.matrix import load_attempt, no_results_hint, render_site, results_files

    if args.results.is_dir() and not results_files(args.results):
        print(f"canitoolcall matrix: {no_results_hint(args.results)}", file=sys.stderr)
        return EXIT_ERROR
    try:
        attempt = load_attempt(args.attempts) if args.attempts is not None else None
        index = render_site(
            args.results,
            args.out,
            args.templates,
            fixtures_dir=args.fixtures,
            site_url=args.site_url,
            attempt=attempt,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"canitoolcall matrix: {e}", file=sys.stderr)
        return EXIT_ERROR
    print(f"wrote {index}")
    return EXIT_OK


def cmd_lookup(args: argparse.Namespace) -> int:
    from canitoolcall.lookup import DEFAULT_MATRIX, LookupFailure, format_table, load_matrix, lookup, page_base

    source = args.matrix or DEFAULT_MATRIX
    try:
        data = load_matrix(source)  # rejects a malformed URL before page_base sees it
        result = lookup(data, args.name, args.engine, page_base(source))
    except LookupFailure as e:
        print(f"canitoolcall lookup: {e}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2) if args.json else format_table(result))
    return EXIT_OK


def cmd_mcp(args: argparse.Namespace) -> int:
    import importlib.util

    if importlib.util.find_spec("mcp") is None:
        print(
            "canitoolcall mcp: the MCP server needs the optional extra: pip install 'canitoolcall[mcp]'",
            file=sys.stderr,
        )
        return EXIT_ERROR
    from canitoolcall.mcp_server import ProbePolicy, serve

    if args.lookup_only and (args.allow_base_url or args.allow_api_key_env):
        print(
            "canitoolcall mcp: --lookup-only cannot be combined with --allow-base-url or --allow-api-key-env",
            file=sys.stderr,
        )
        return EXIT_ERROR
    try:
        policy = ProbePolicy.parse(args.allow_base_url, args.allow_api_key_env)
    except ValueError as e:
        print(f"canitoolcall mcp: {e}", file=sys.stderr)
        return EXIT_ERROR
    serve(args.matrix, policy, lookup_only=args.lookup_only)
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    from canitoolcall.fixtures import iter_fixture_files, validate

    paths = args.paths or None
    missing = [p for p in paths or [] if not p.exists()]
    if missing:
        print(f"canitoolcall validate: no such path: {', '.join(map(str, missing))}", file=sys.stderr)
        return EXIT_ERROR
    files = list(iter_fixture_files(paths))
    issues = validate(paths)
    for issue in issues:
        print(issue, file=sys.stderr)
    print(f"{len(files)} file(s) checked, {len(issues)} issue(s)")
    return EXIT_FAILURES if issues else EXIT_OK


def cmd_engines(args: argparse.Namespace) -> int:
    from canitoolcall.adapters import ENGINES, adapter_class, engine_setup

    print(f"{'ENGINE':13} {'STATUS':13} {'PINNED':42} PYTHON")
    for name in sorted(ENGINES):
        cls = adapter_class(name)
        setup = engine_setup(name)
        status = "ready" if setup.configured else "not set up"
        python = str(setup.python) if setup.configured else f"(run scripts/engines/{name}.sh)"
        print(f"{name:13} {status:13} {cls.pinned_version:42} {python}")
    return EXIT_OK


COMMANDS = {
    "run": cmd_run,
    "compare": cmd_compare,
    "replay": cmd_replay,
    "probe": cmd_probe,
    "matrix": cmd_matrix,
    "lookup": cmd_lookup,
    "mcp": cmd_mcp,
    "validate": cmd_validate,
    "engines": cmd_engines,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point."""
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except NotImplementedError as e:
        print(f"canitoolcall {args.command}: not implemented yet ({e or 'stub'})", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
