"""``canitoolcall mcp``: a stdio MCP server for the matrix lookup and the live probe.

Needs the optional extra (``pip install canitoolcall[mcp]``, the official ``mcp``
SDK). The tool bodies below are plain functions that import nothing outside the
core install; only :func:`build_server` and :func:`serve` import ``mcp``.

Tools: ``lookup``, ``list_families``, ``list_engines`` (all read ``matrix.json``,
chosen once at startup with ``--matrix``, never by the caller) and ``probe``
(sends requests only to endpoints the OPERATOR allowed at startup; see :class:`ProbePolicy`).
With ``--lookup-only`` the server never registers ``probe``.
"""

from __future__ import annotations

import asyncio
import http.client
import ipaddress
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from canitoolcall.lookup import DEFAULT_MATRIX, LookupFailure, clean, load_matrix, page_base
from canitoolcall.lookup import lookup as lookup_matrix
from canitoolcall.probe_redaction import redact_report

MAX_TIMEOUT_S = 120.0
MAX_CONCURRENCY = 8
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
"""Total bytes read from one endpoint response (JSON body or the whole SSE stream)."""
MAX_ERROR_DETAIL = 200
"""Bytes of an HTTP error body (or other error detail) returned to the caller."""
MIN_KEY_LEN = 8
MAX_PROBE_S = 300.0
"""Wall-clock cap on one probe call: requests still running are cut off and the rest are not sent."""
MAX_PARALLEL_PROBES = 2
"""Probe calls that may run at once; a call beyond this is refused, not queued."""

MCP_MISSING_HINT = "the MCP server needs the optional extra: pip install 'canitoolcall[mcp]'"


def _scrub_source(message: str, source: str) -> str:
    """``message`` with the operator's matrix source shown without userinfo, query or fragment."""
    from canitoolcall.probe import safe_url

    if not source.lower().startswith(("http://", "https://")):
        return message
    p = urlsplit(source)
    try:
        shown = safe_url(source)
    except ValueError:
        shown = "<matrix url>"
    for secret in (p.username, p.password, p.query, p.fragment):
        if secret:
            message = message.replace(secret, "***")
    for raw in (source, clean(source)):
        message = message.replace(raw, shown)
    return message


def _load(source: str) -> dict[str, Any]:
    try:
        return load_matrix(source)
    except LookupFailure as e:
        raise ValueError(_scrub_source(str(e), source)) from None


def tool_lookup(source: str, name: str, engine: str | None = None) -> dict[str, Any]:
    """Same answer as ``canitoolcall lookup NAME --engine E --json``; raises ``ValueError`` on a bad question."""
    try:
        return lookup_matrix(load_matrix(source), name, engine or None, page_base(source))
    except LookupFailure as e:
        raise ValueError(_scrub_source(str(e), source)) from None


def tool_list_families(source: str) -> dict[str, Any]:
    data = _load(source)
    info = data.get("family_info") or {}
    return {
        "schema_version": data["schema_version"],
        "families": [
            {"slug": slug, "name": info.get(slug, {}).get("name"), "models": info.get(slug, {}).get("models", [])}
            for slug in data["families"]
        ],
    }


def tool_list_engines(source: str) -> dict[str, Any]:
    data = _load(source)
    versions: dict[str, set[str]] = {}
    for e in data["engines"]:
        versions.setdefault(str(e["name"]), set()).add(str(e["version"]))
    return {
        "schema_version": data["schema_version"],
        "engines": [{"name": n, "versions": sorted(v)} for n, v in sorted(versions.items())],
    }


DENIED = "target not allowed by server configuration"
"""The only thing a tool caller learns about a refused target or key: no resolved IPs, no hints."""

_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_METADATA = frozenset(ipaddress.ip_address(a) for a in ("169.254.169.254", "fd00:ec2::254"))


def _normalize(url: str) -> tuple[str, str, int, str]:
    """(scheme, host, port, path) with the default port made explicit and no trailing slash."""
    from canitoolcall.probe import check_url_path

    check_url_path(url)
    p = urlsplit(url)
    port = p.port if p.port is not None else (443 if p.scheme == "https" else 80)
    return p.scheme, (p.hostname or "").rstrip(".").lower(), port, p.path.rstrip("/")


def _covers(allowed: str, requested: str, *, exact: bool = False) -> bool:
    """Same scheme, host and port, and ``requested``'s path equals or sits under ``allowed``'s."""
    a, r = _normalize(allowed), _normalize(requested)
    if a[:3] != r[:3]:
        return False
    return a[3] == r[3] if exact else r[3] == a[3] or r[3].startswith(a[3] + "/")


def _is_loopback_host(host: str) -> bool:
    host = host.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


_GLOBAL_V6 = ipaddress.ip_network("2000::/3")
_TRANSLATION_V6 = tuple(
    ipaddress.ip_network(n)
    for n in (
        "::/96",  # IPv4-compatible (deprecated)
        "64:ff9b::/96",  # NAT64
        "64:ff9b:1::/48",  # local-use NAT64
        "2002::/16",  # 6to4
        "2001::/32",  # Teredo
    )
)


def _unsafe_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Not public unicast: private, loopback, link-local, site-local, CGNAT, multicast, unspecified, reserved,
    metadata, or an IPv6 translation address. A mapped address is judged as its IPv4 address; 6to4, Teredo,
    NAT64 and IPv4-compatible (::/96) addresses embed an IPv4 address we do not try to vet, so they are refused."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:  # a mapped address is just its IPv4 address
            return _unsafe_address(ip.ipv4_mapped)
        if ip not in _GLOBAL_V6 or any(ip in net for net in _TRANSLATION_V6):
            return True  # also covers ::/8, fe80::/10, fec0::/10, fc00::/7, ff00::/8
    return (
        not ip.is_global
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_link_local
        or ip.is_loopback
        or ip.is_reserved
        or ip.is_private
        or ip in _METADATA
        or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT)
    )


@dataclass(frozen=True)
class ProbePolicy:
    """What the operator allowed ``probe`` to reach, fixed when the server starts.

    * By default only loopback (127.0.0.0/8, ::1, ``localhost``) and no API key is ever sent.
    * ``allow_base_urls``: base URLs (scheme, host, port and a path prefix) allowed beyond loopback.
    * ``key_bindings``: ``{ENV_VAR: base_url}``; the variable's value is sent only to that base URL, and the
      binding also allows that URL as a target.
    """

    allow_base_urls: tuple[str, ...] = ()
    key_bindings: dict[str, str] = field(default_factory=dict)

    @classmethod
    def parse(cls, allow_base_urls: Iterable[str] = (), allow_api_key_envs: Iterable[str] = ()) -> ProbePolicy:
        """Build from ``--allow-base-url URL`` and ``--allow-api-key-env VAR=URL`` values; ``ValueError`` if bad."""
        from canitoolcall.probe import check_base_url, insecure_key_transport

        urls = tuple(check_base_url(u) for u in allow_base_urls)
        bindings: dict[str, str] = {}
        for spec in allow_api_key_envs:
            var, sep, url = spec.partition("=")
            var, url = var.strip(), url.strip()
            if not sep or not var or not url:
                raise ValueError(f"--allow-api-key-env must be VAR=BASE_URL (got {var or spec!r})")
            if var in bindings:
                raise ValueError(f"--allow-api-key-env {var} given twice")
            bindings[var] = check_base_url(url)
            if insecure_key_transport(url):
                raise ValueError(
                    f"--allow-api-key-env {var}: a key is never sent over plain http to a non-loopback host; use https"
                )
        return cls(urls, bindings)

    def target_allowed(self, base_url: str) -> bool:
        if _is_loopback_host(urlsplit(base_url).hostname or ""):
            return True
        return any(_covers(u, base_url) for u in (*self.allow_base_urls, *self.key_bindings.values()))

    def key_for(self, api_key_env: str, base_url: str) -> bool:
        """True if ``api_key_env`` is bound to exactly this base URL."""
        bound = self.key_bindings.get(api_key_env)
        return bound is not None and _covers(bound, base_url, exact=True)

    def connector(self, base_url: str) -> Callable[..., socket.socket]:
        """A ``socket.create_connection`` replacement that vets the resolved addresses, then connects to one.

        Loopback targets must resolve only to loopback. Any other target must resolve only to public unicast
        addresses, unless the operator allowlisted that base URL with an IP literal (they named the address).
        Resolving and connecting happen together, so DNS cannot change the answer in between.
        """
        host = urlsplit(base_url).hostname or ""
        loopback = _is_loopback_host(host)
        trusted_literal = _is_ip_literal(host) and any(_covers(u, base_url) for u in self.allow_base_urls)

        def connect(
            address: tuple[str, int], timeout: float | None = socket.getdefaulttimeout(), source_address: Any = None
        ) -> socket.socket:
            name, port = address
            infos = socket.getaddrinfo(name, port, type=socket.SOCK_STREAM)
            ips = [ipaddress.ip_address(str(i[4][0]).split("%")[0]) for i in infos]
            if not ips:
                raise OSError(DENIED)
            if loopback:
                ok = all(ip.is_loopback for ip in ips)
            else:
                ok = trusted_literal or not any(_unsafe_address(ip) for ip in ips)
            if not ok:
                raise OSError(DENIED)
            last: OSError | None = None
            for info in infos:
                try:
                    return socket.create_connection((str(info[4][0]), port), timeout, source_address)
                except OSError as e:
                    last = e
            raise last or OSError(DENIED)

        return connect


def _hostport(base_url: str) -> tuple[str, int]:
    p = urlsplit(base_url)
    return p.hostname or "", p.port if p.port is not None else (443 if p.scheme == "https" else 80)


def _trim_errors(result: dict[str, Any]) -> None:
    """Cap the detail of errored requests (HTTP status line, body snippet, redirect target)."""
    for o in result.get("outcomes", ()):
        d = o.get("detail")
        if o.get("status") == "error" and isinstance(d, str) and len(d.encode("utf-8")) > MAX_ERROR_DETAIL + 16:
            o["detail"] = d.encode("utf-8")[: MAX_ERROR_DETAIL + 16].decode("utf-8", "ignore")


def tool_probe(
    base_url: str,
    model: str,
    api_key_env: str | None = None,
    stream: bool = True,
    timeout_s: float = 60.0,
    concurrency: int | None = None,
    api: str = "chat",
    *,
    policy: ProbePolicy | None = None,
    cancelled: threading.Event | None = None,
) -> dict[str, Any]:
    """Run ``canitoolcall probe --api API`` against ``base_url`` if the operator's ``policy`` allows it; never
    returns the key.

    The policy is checked against ``base_url`` itself, so ``api`` (which only changes the path appended to it)
    cannot widen or narrow what is reachable. Once ``cancelled`` is set no new request starts.

    The key (raw, ``Bearer`` form, base64 and percent-encoded) is removed from every string of the returned
    report, and keys shorter than 8 characters are never sent. Responses are capped at 8 MB and
    ``2 * timeout_s`` seconds each, the whole call at ``MAX_PROBE_S``; error details are cut to status plus
    200 bytes.
    """
    from canitoolcall.probe import (
        API_MODES,
        ProbeRequestError,
        ResponseLimits,
        check_api_key,
        check_base_url,
        guarded_opener,
        insecure_key_transport,
        probe,
    )

    policy = policy or ProbePolicy()
    check_base_url(base_url)  # ValueError with a readable message
    if not model.strip():
        raise ValueError("model must not be empty")
    if not 0 < timeout_s <= MAX_TIMEOUT_S:
        raise ValueError(f"timeout_s must be in (0, {MAX_TIMEOUT_S:g}]")
    if concurrency is not None and not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be in [1, {MAX_CONCURRENCY}]")
    if api not in API_MODES:
        raise ValueError(f"api must be one of {', '.join(API_MODES)}")
    if not policy.target_allowed(base_url):
        raise ValueError(DENIED)
    api_key: str | None = None
    if api_key_env:
        # The caller may only name a variable the operator bound to exactly this base URL (a model cannot ask
        # for AWS_SECRET_ACCESS_KEY, nor send a bound key to another host).
        if not policy.key_for(api_key_env, base_url):
            raise ValueError(DENIED)
        api_key = os.environ.get(api_key_env) or None
        if api_key is not None and len(api_key) < MIN_KEY_LEN:
            raise ValueError(DENIED)  # too short to redact reliably, so never sent
        check_api_key(api_key)  # its message does not quote the key
    if api_key and insecure_key_transport(base_url):
        raise ValueError("refusing to send an API key over plain http to a non-loopback host; use https")
    connect = policy.connector(base_url)
    # One vetted connection up front: a refused or unreachable target fails fast with a generic message.
    try:
        connect(_hostport(base_url), min(timeout_s, 10.0)).close()
    except (OSError, ValueError, http.client.HTTPException):
        raise ValueError(f"cannot reach the target, or {DENIED}") from None
    try:
        report = probe(
            base_url,
            model,
            api_key=api_key,
            stream_modes=(False, True) if stream else (False,),
            timeout_s=timeout_s,
            concurrency=concurrency,
            apis=API_MODES[api],
            opener=guarded_opener(connect),
            limits=ResponseLimits(
                max_bytes=MAX_RESPONSE_BYTES,
                deadline_s=2 * timeout_s,
                error_bytes=MAX_ERROR_DETAIL,
                error_reason=False,
                ends_at=time.monotonic() + MAX_PROBE_S,
                cancelled=cancelled,
            ),
        )
    except (ProbeRequestError, ValueError, http.client.HTTPException):
        raise ValueError("probe failed") from None
    result = report.to_dict()
    result["ok"] = not any(o.status in ("fail", "error") for o in report.outcomes)
    # Trim first, then redact: every cut (here and the probe's own 300-character error snippets) happens before
    # redaction, and redact_report also drops a trailing fragment of the key that a cut left behind.
    _trim_errors(result)
    if api_key:
        # The whole report, not just error strings: a bound endpoint may echo the Authorization header anywhere.
        result = redact_report(result, api_key)
    return result


def build_server(matrix: str | None = None, policy: ProbePolicy | None = None, *, lookup_only: bool = False) -> Any:
    """Build the ``MCPServer``; raises ``ImportError`` (with a hint) if the extra is missing."""
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp_types import ToolAnnotations
    except ImportError as e:
        raise ImportError(MCP_MISSING_HINT) from e

    from canitoolcall import __version__

    source = matrix or DEFAULT_MATRIX
    instructions = (
        "CanIToolCall: does a model family's tool-call/reasoning output parse on an inference engine? "
        "Use lookup for the configured matrix, list_families for model names and list_engines for versions."
    )
    if not lookup_only:
        instructions += " Use probe to test a live OpenAI-compatible server."
    server = MCPServer("canitoolcall", version=__version__, instructions=instructions)

    async def run(fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Our own ValueErrors carry user-safe messages; anything else stays server-side (the SDK hides it).
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except ValueError as e:
            raise ToolError(str(e)) from None

    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=True)

    @server.tool(annotations=read_only)
    async def lookup(name: str, engine: str | None = None) -> dict[str, Any]:
        """Does a model family parse on an engine? `name` is a family slug, family name or model name
        (e.g. "qwen3-hermes" or "Qwen/Qwen3.5-9B"); `engine` optionally limits to one engine and accepts
        aliases such as "llama.cpp", "mlx-lm" or "hf" (engine_alias then says which engine was used).
        Results are keyed by Hugging Face repo ID: `model` is the tested repo a name resolved to, or null
        for a family. matched_by says how the name matched. With `alias`, the repo asked for was not tested:
        its chat template and tokenizer are identical to those of `model`, so report the result as shared.
        Always pass on `note`, which says what the rows do not cover. Part of a model name, an Ollama tag
        ("qwen3:8b"), a quantized build ("...-GGUF", "Q4_K_M") or an unknown model is an error that may list
        candidates or tested relatives; they are not an answer about the model that was asked for.
        Check scope before quoting a verdict. Family rows cover the entire format. For a model row,
        evidence.basis distinguishes direct, shared, mixed or unscored cases. Null evidence means unknown.
        page_scope describes the linked page, which can be broader on older matrices.
        disputed lists parser verdicts left out of status, counts and pass_rate because they may not
        describe a real server, each with a reason and link. Report it with the counts. When its
        headline_withheld is true there is no verdict: status then reads "unsupported", which here
        does not mean the parser is missing.
        unsupported_reasons says why cases were not replayed: a code (missing_parser, unmapped_route,
        unavailable_assets, unsupported_assumption or unknown) with the adapter's recorded reason.
        failing_fixtures lists IDs of failed cases, at most 20 (counts.fail has the total; null is unknown).
        findings links pages on known bugs that some of those failures show, with cause and workaround.
        report_url opens a GitHub issue draft prefilled with the row's public facts; only the user may
        review and submit it."""
        return await run(tool_lookup, source, name, engine)

    @server.tool(annotations=read_only)
    async def list_families() -> dict[str, Any]:
        """List the model families in the matrix with their display names and model repos."""
        return await run(tool_list_families, source)

    @server.tool(annotations=read_only)
    async def list_engines() -> dict[str, Any]:
        """List the engines in the matrix with the versions that were tested."""
        return await run(tool_list_engines, source)

    if lookup_only:
        return server

    probe_policy = policy or ProbePolicy()
    probe_slots = asyncio.Semaphore(MAX_PARALLEL_PROBES)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
    async def probe(
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        stream: bool = True,
        timeout_s: float = 60.0,
        concurrency: int | None = None,
        api: Literal["chat", "responses", "both"] = "chat",
    ) -> dict[str, Any]:
        """Run the canitoolcall live probe. THIS SENDS REQUESTS to `base_url`: the 10 built-in scripted
        scenarios with tool definitions, 11 requests per API because call-id-roundtrip sends inert scripted
        tool results back in a second request, to the OpenAI-compatible server at `base_url`
        (e.g. http://localhost:8000/v1) using `model`. `api` picks the endpoint: "chat" (default) POSTs to
        `base_url`/chat/completions, "responses" to `base_url`/responses (OpenAI Responses API), "both" to
        each. At most 11 requests for one API, 22 for "both"; twice that when `stream` is true (up to 44),
        and the whole call stops after 5 minutes. `concurrency` (1 to 8) defaults to 1 for a loopback server
        and 4 otherwise; raise it for a local server that handles several requests at once. Only call it for
        an endpoint the user named. The server's operator decides which targets are reachable (loopback by
        default); anything else is refused.
        `api_key_env` is the NAME of an environment variable the operator bound to exactly this `base_url`;
        it is sent only as the Authorization header to it, never logged or returned. Omit it for no key.
        Returns per-scenario outcomes, each with its `api`."""
        if probe_slots.locked():
            raise ToolError(f"{MAX_PARALLEL_PROBES} probes are already running; try again when one finishes")
        await probe_slots.acquire()
        cancelled = threading.Event()
        work = asyncio.ensure_future(
            run(
                tool_probe,
                base_url,
                model,
                api_key_env,
                stream,
                timeout_s,
                concurrency,
                api,
                policy=probe_policy,
                cancelled=cancelled,
            )
        )

        def finished(task: asyncio.Future[dict[str, Any]]) -> None:
            probe_slots.release()
            if not task.cancelled():
                task.exception()  # retrieved, so a call nobody awaits any more logs no warning

        # A cancelled call starts no new request, and keeps its slot until its running requests have ended
        # (each within its deadline), so cancelling and calling again cannot exceed MAX_PARALLEL_PROBES.
        work.add_done_callback(finished)
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    return server


def serve(matrix: str | None = None, policy: ProbePolicy | None = None, *, lookup_only: bool = False) -> None:
    """Run the server on stdio until the client disconnects."""
    build_server(matrix, policy, lookup_only=lookup_only).run("stdio")
