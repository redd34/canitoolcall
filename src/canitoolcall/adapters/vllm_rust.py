"""vLLM Rust frontend adapter: the released ``vllm-rs`` server, with no model.

``vllm serve`` has two frontends. The ``vllm`` engine replays the Python one.
This engine replays the Rust one, which has its own tool-call and reasoning
parsers. The ``vllm-rs`` binary comes from the pinned vLLM wheel in
``.venvs/vllm_rust`` (Linux only), so it is the one users install.

* **Server:** ``vllm-rs serve <repo>`` with the parser flags of the ``vllm``
  engine. It loads the tokenizer, chat template and parsers, and renders the
  prompt from one user turn plus the fixture's tools.
* **Generation:** ``--remote-generation-url`` makes the server fetch tokens
  from a ``vllm.Inference`` gRPC endpoint. :class:`ReplayEngine` is that
  endpoint and sends each id group as one update. Only this part is replayed.
* **Stop token:** engines send it as the last id and the server drops it from
  the text, so the replay adds it, except for outputs that no stop token ended.
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import importlib.metadata
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

from canitoolcall.adapters.base import (
    PLACEHOLDER_USER_MESSAGE,
    Adapter,
    AdapterUnavailable,
    ReplayInput,
    Support,
    ToolSpec,
)
from canitoolcall.adapters.mlx_lm import NO_TEMPLATE
from canitoolcall.adapters.sglang import harmony_stop_token
from canitoolcall.adapters.vllm import chat_template_kwargs_for, resolve_parsers
from canitoolcall.results import ParsedToolCall, ParseResult, StreamAccumulator

RUST_PARSER_NAMES: dict[str | None, str] = {"openai": "auto", "openai_gptoss": "auto"}
"""``vllm-rs`` 0.35.0 has no parser named ``openai``; ``auto`` selects its Harmony parser for gpt-oss."""

VLLM_COMMIT = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"  # tag v0.35.0

STARTUP_TIMEOUT_SECS = 180


def cached_json(repo: str, revision: str, name: str) -> dict[str, Any]:
    """A repo file from the Hub cache, where the server put what it read; empty if it is not there."""
    from huggingface_hub import try_to_load_from_cache  # type: ignore[import-not-found]

    path = try_to_load_from_cache(repo, name, revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8")) if isinstance(path, str) else {}


@functools.cache
def special_ids(repo: str, revision: str) -> frozenset[int]:
    """Added tokens flagged ``special``. Repos with a tiktoken file list them only in ``tokenizer_config.json``."""
    decoder = cached_json(repo, revision, "tokenizer_config.json").get("added_tokens_decoder", {})
    added = cached_json(repo, revision, "tokenizer.json").get("added_tokens", [])
    special = {int(i): t.get("special") for i, t in decoder.items()}
    special |= {t["id"]: t["special"] for t in added}  # vllm-rs prefers tokenizer.json too
    return frozenset(i for i, flag in special.items() if flag)


def template_info(log: str, repo: str, revision: str) -> dict[str, Any]:
    """The renderer ``vllm-rs`` picked and the chat template it read, from its startup log."""
    renderer = re.search(r"loaded chat backend .* renderer=(\S+)", log)
    if renderer is None:
        raise RuntimeError(f"vllm-rs did not log its renderer: {log[-800:]}")
    if renderer[1] != "hf":
        return {"renderer": renderer[1], "source": "built into vllm-rs (no Jinja template)"}
    if dedicated := re.search(r"loaded dedicated chat template file.* path=(.+)", log):
        source = Path(dedicated[1]).name
        template: Any = Path(dedicated[1]).read_text(encoding="utf-8")
        if source.endswith(".json"):
            template = json.loads(template)["chat_template"]
    else:
        source = "tokenizer_config.json"
        template = cached_json(repo, revision, source).get("chat_template")
        if template is None:
            raise RuntimeError(
                f"vllm-rs needs a chat template, and the cached files of {repo}@{revision} have none. "
                "If the cache is complete, add the model to NO_TEMPLATE"
            )
    if isinstance(template, list):  # named templates: requests with tools use "tool_use"
        named = {t["name"]: t["template"] for t in template}
        template = named.get("tool_use") or named["default"]
    return {"renderer": "hf", "source": source, "sha256": hashlib.sha256(template.encode()).hexdigest()}


class ReplayEngine:
    """A ``vllm.Inference`` endpoint that streams ``updates``, then finishes."""

    def __init__(self) -> None:
        import grpc  # type: ignore[import-untyped]
        import inference_pb2  # type: ignore[import-not-found]

        self._pb = inference_pb2
        self.updates: list[list[int]] = []
        self.stop_token: int | None = None
        """Sent as the last update, with finish reason ``stop``; ``None`` finishes with ``length``."""
        self.error: Exception | None = None
        """What this endpoint raised. The server reports it as a 500, like a parser error."""
        self._server = grpc.server(ThreadPoolExecutor(max_workers=4))
        generate = grpc.unary_stream_rpc_method_handler(
            self._generate,
            request_deserializer=self._pb.GenerateRequest.FromString,
            response_serializer=self._pb.GenerateResponse.SerializeToString,
        )
        self._server.add_generic_rpc_handlers(
            (grpc.method_handlers_generic_handler("vllm.Inference", {"GenerateStream": generate}),)
        )
        self.port = self._server.add_insecure_port("127.0.0.1:0")
        self._server.start()

    def _generate(self, request: Any, context: Any) -> Iterator[Any]:
        try:
            yield from self._replay(request)
        except Exception as e:
            self.error = e
            raise

    def _replay(self, request: Any) -> Iterator[Any]:
        pb, prompt = self._pb, request.token_ids.ids
        yield pb.GenerateResponse(prompt_info=pb.PromptInfo(num_prompt_tokens=len(prompt), token_ids=prompt))
        stop = [] if self.stop_token is None else [[self.stop_token]]
        *updates, last = [*self.updates, *stop]
        for ids in updates:
            yield pb.GenerateResponse(outputs=pb.SequenceOutput(num_tokens=len(ids), token_ids=ids))
        finish = pb.FinishInfo(
            finish_reason=pb.FinishInfo.STOP if stop else pb.FinishInfo.LENGTH,
            eos_token_id=self.stop_token,
            num_output_tokens=sum(map(len, updates)) + len(last),
        )
        yield pb.GenerateResponse(outputs=pb.SequenceOutput(num_tokens=len(last), token_ids=last, finish_info=finish))

    def close(self) -> None:
        self._server.stop(None)


class Frontend:
    """One ``vllm-rs serve`` process."""

    def __init__(self, argv: list[str]) -> None:
        from huggingface_hub.constants import HF_HUB_CACHE  # type: ignore[import-not-found]

        self._dir = tempfile.TemporaryDirectory(prefix="vllm-rs-")
        self._socket = f"{self._dir.name}/http.sock"
        log = Path(self._dir.name, "log")
        # setpriv: the runner kills a worker that hangs, and the server must not outlive it.
        argv = ["setpriv", "--pdeathsig", "KILL", *argv, "--uds", self._socket]
        with log.open("w") as f:
            # vllm-rs ignores some variables that move the cache, such as XDG_CACHE_HOME.
            env = {**os.environ, "HF_HUB_CACHE": HF_HUB_CACHE}
            self._proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECS
        while not self._ready():
            if self._proc.poll() is not None or time.monotonic() > deadline:
                tail = log.read_text(errors="replace")[-800:]
                self.close()
                raise RuntimeError(f"vllm-rs did not start: {tail}")
            time.sleep(0.05)
        self.startup_log = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))

    def _ready(self) -> bool:
        try:
            return self.request("GET", "/v1/models")[0] == 200
        except OSError:
            return False

    def request(self, method: str, path: str, body: Any = None) -> tuple[int, str]:
        conn = http.client.HTTPConnection("localhost")
        conn.sock = socket.socket(socket.AF_UNIX)
        conn.sock.settimeout(60)
        try:
            conn.sock.connect(self._socket)
            data = None if body is None else json.dumps(body)
            conn.request(method, path, data, {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.read().decode()
        finally:
            conn.close()

    def close(self) -> None:
        """Stop the server and delete its files. Safe to call twice."""
        self._proc.kill()
        self._proc.wait()
        self._dir.cleanup()


class VllmRustAdapter(Adapter):
    name: ClassVar[str] = "vllm_rust"
    pinned_version: ClassVar[str] = "0.35.0"

    def __init__(self) -> None:
        self._engine: ReplayEngine | None = None
        self._frontend: Frontend | None = None
        self._argv: list[str] = []
        self._template: dict[str, Any] = {}

    def version(self) -> str:
        try:
            return importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError as e:
            raise AdapterUnavailable("vllm is not installed; run scripts/engines/vllm_rust.sh") from e

    def commit(self) -> str | None:
        return VLLM_COMMIT if self.version() == self.pinned_version else None

    def engine_details(self) -> dict[str, Any]:
        return {dist: importlib.metadata.version(dist) for dist in ("grpcio", "protobuf", "huggingface-hub")}

    def supports(self, family: str, model: str) -> Support:
        rule = resolve_parsers(family, model)
        if rule is None:
            return Support(False, f"no vLLM parser mapping for {model}", "unmapped_route")
        if rule.choice is None:
            return Support(False, rule.reason, "missing_parser")
        if "Llama-4" in model:
            return Support(False, "vllm-rs 0.35.0 has no llama4_pythonic parser", "missing_parser")
        if model in NO_TEMPLATE:
            return Support(False, "vllm-rs needs a chat template, and this repo has none", "unavailable_assets")
        return Support(True)

    @staticmethod
    def _pin(raw: ReplayInput) -> tuple[str, str]:
        pin = raw.tokenizer
        return (pin.repo, pin.revision) if pin else (raw.model, raw.revision or "main")

    def _serve(self, raw: ReplayInput) -> tuple[ReplayEngine, Frontend]:
        """The replay engine, and a server for ``raw``'s model (replays come grouped by model)."""
        if self._engine is None:
            self._engine = ReplayEngine()
        rule = resolve_parsers(raw.family, raw.model)
        assert rule is not None and rule.choice is not None  # checked by supports()
        tool, reasoning = rule.choice.tool_parser, rule.choice.reasoning_parser
        repo, revision = self._pin(raw)
        argv = [
            repo, "--revision", revision, "--max-model-len", "1048576", "--language-model-only", "true",
            "--tool-call-parser", RUST_PARSER_NAMES.get(tool, tool) or "none",
            "--reasoning-parser", RUST_PARSER_NAMES.get(reasoning, reasoning) or "none",
            # The remote endpoint takes no output grammar, which the glm47
            # parser requests by default. It does not change parsing.
            "--tool-strict-level", "auto",
        ]  # fmt: skip
        if self._frontend is None or argv != self._argv:
            if self._frontend is not None:
                self._frontend.close()
                self._frontend = None
            binary = importlib.metadata.distribution("vllm").locate_file("vllm/vllm-rs")
            url = f"http://127.0.0.1:{self._engine.port}"
            frontend = Frontend([str(binary), "serve", *argv, "--remote-generation-url", url])
            try:
                self._template = template_info(frontend.startup_log, repo, revision)
            except BaseException:
                frontend.close()
                raise
            self._frontend, self._argv = frontend, argv
        return self._engine, self._frontend

    @staticmethod
    def _stop_token(raw: ReplayInput, frontend: Frontend) -> int | None:
        if raw.finished_by_length:
            return None
        if raw.family == "gpt-oss":
            if raw.text.endswith("<|end|>"):  # closes a Harmony message, not the turn
                return None
            token = harmony_stop_token(raw.text)
        elif raw.stop_tokens:
            token = raw.stop_tokens[0]
        else:
            raise ValueError(f"no stop token known for {raw.model}: add stop_tokens to its reference model")
        status, reply = frontend.request("POST", "/tokenize", {"prompt": token, "add_special_tokens": False})
        if status != 200:
            raise RuntimeError(f"cannot tokenize stop token {token!r}: HTTP {status}: {reply[:300]}")
        ids = json.loads(reply)["tokens"]
        if len(ids) != 1:
            raise ValueError(f"stop token {token!r} is not one token for {raw.model}: {ids}")
        return int(ids[0])

    def parser_config(self, raw: ReplayInput) -> dict[str, Any]:
        _, frontend = self._serve(raw)
        return {
            "serve_args": self._argv,
            "template": self._template,
            "chat_template_kwargs": chat_template_kwargs_for(raw.thinking),
            "stop_token": self._stop_token(raw, frontend),
        }

    def units(self, raw: ReplayInput) -> list[int]:
        if raw.token_ids is None:
            raise ValueError("fixture has no output_token_ids")
        return list(raw.token_ids)

    def special_token_ids(self, raw: ReplayInput) -> Collection[int] | None:
        self._serve(raw)  # puts the tokenizer files in the cache
        return special_ids(*self._pin(raw)) or None

    def _chat(
        self, raw: ReplayInput, updates: Sequence[Sequence[int]], tools: Sequence[ToolSpec], stream: bool
    ) -> tuple[int, str]:
        """Status and body. A parser error is a 500; any other failure is a harness problem and raises."""
        engine, frontend = self._serve(raw)
        engine.updates = [list(ids) for ids in updates]
        engine.stop_token = self._stop_token(raw, frontend)
        engine.error = None
        if not engine.updates and engine.stop_token is None:
            raise ValueError("nothing to replay: no output tokens and no stop token")
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": PLACEHOLDER_USER_MESSAGE}],
            "chat_template_kwargs": chat_template_kwargs_for(raw.thinking),
            "stream": stream,
        }
        if tools:
            body |= {"tools": list(tools), "tool_choice": "auto"}
        status, text = frontend.request("POST", "/v1/chat/completions", body)
        if engine.error is not None:
            raise RuntimeError("the replay engine failed") from engine.error
        if status not in (200, 500):
            raise RuntimeError(f"HTTP {status}: {text[:300]}")
        return status, text

    def parse(self, raw: ReplayInput, tools: Sequence[ToolSpec]) -> ParseResult:
        status, text = self._chat(raw, [self.units(raw)], tools, stream=False)
        if status != 200:
            return ParseResult(exception=f"HTTP {status}: {text[:300]}")
        message = json.loads(text)["choices"][0]["message"]
        calls = [c["function"] for c in message.get("tool_calls") or ()]
        return ParseResult(
            content=message.get("content"),
            reasoning_content=message.get("reasoning"),
            tool_calls=tuple(ParsedToolCall(c["name"], c["arguments"]) for c in calls),
        )

    def parse_stream(self, raw: ReplayInput, chunks: Sequence[Sequence[int]], tools: Sequence[ToolSpec]) -> ParseResult:
        status, text = self._chat(raw, chunks, tools, stream=True)
        if status != 200:
            return ParseResult(exception=f"HTTP {status}: {text[:300]}")
        acc = StreamAccumulator()
        for line in text.splitlines():
            if not line.startswith("data: {"):
                continue
            event = json.loads(line.removeprefix("data: "))
            if "error" in event:
                return acc.result(exception=json.dumps(event["error"])[:300])
            for choice in event["choices"]:
                acc.add_openai_delta(choice["delta"])
        return acc.result()

    def close(self) -> None:
        if self._frontend is not None:
            self._frontend.close()
        if self._engine is not None:
            self._engine.close()
