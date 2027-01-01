# Test your engine's parser with pytest

For maintainers of an inference engine. The `canitoolcall` package contains the fixtures and a pytest plugin. The plugin does nothing until a test asks for one of its fixtures, so installing it does not change your other tests. No GPU, model weights or server are needed.

## Install

```sh
pip install 'canitoolcall==0.5.0'
```

The fixtures ship inside the package, so the version pin also fixes the set of tests.

## Write the tests

Create `tests/test_canitoolcall.py`. You supply the names that start with `my_` or `MY_`. The rest comes from the package.

```python
from canitoolcall.chunking import split
from canitoolcall.pytest_plugin import assert_conforms, assert_equivalent


def test_conformance(canitoolcall_fixture):
    result = my_engine_parse(canitoolcall_fixture)
    assert_conforms(canitoolcall_fixture, result)


def test_streaming(canitoolcall_fixture, canitoolcall_strategy):
    ids = canitoolcall_fixture.output_token_ids or my_tokenize(canitoolcall_fixture.raw_output)
    groups = split(ids, canitoolcall_strategy, special=MY_SPECIAL_TOKEN_IDS)
    streamed = my_engine_parse_stream(canitoolcall_fixture, groups)
    assert_conforms(canitoolcall_fixture, streamed, soft=True)
    assert_equivalent(my_engine_parse(canitoolcall_fixture), streamed)
```

- **`my_engine_parse`** builds a request, runs your tool and reasoning parsers on the output, and returns a [`ParseResult`](../src/canitoolcall/results.py) or this dict:

  ```python
  {"content": None, "reasoning_content": None, "tool_calls": [{"name": "search", "arguments_raw": '{"q": "cats"}'}]}
  ```

  If your parser raises, return `ParseResult(exception="Type: message")`. Some fixtures accept that.
- **`my_engine_parse_stream`** feeds the token groups to your streaming parser one at a time. Join the deltas by `index`, as an OpenAI client does.
- **`MY_SPECIAL_TOKEN_IDS`** is the set of special token IDs in your tokenizer. Only the `special` strategy uses it.
- **`soft=True`** accepts leading and trailing whitespace differences, which the matrix shows as a soft pass. Leave it out to be strict.

`assert_conforms` compares with the expected parse. `assert_equivalent` compares streaming with non-streaming. Both print a diff. This is a stream that merged two calls:

```text
E   -        "q": "cats"
E   +        "<invalid JSON>": "{\"q\": \"cats\"}{\"q\": \"dogs\"}"
```

### Use every input in the fixture

If your code ignores one of these, a correct parser can fail:

- **`models[0]` and `tokenizer`:** choose the parser and load the tokenizer from these. One family can need several parsers.
- **`tools`, `thinking` and `generation_prompt`:** build the prompt with the tools and the thinking setting (`None` means the template's default). `generation_prompt` is the text the template adds before the reply. If it opens `<think>`, the output starts inside the reasoning, and your parser must know that. vLLM needs `prompt_token_ids` for this. Without them, calls come out as content.
- **`output_token_ids`:** use these. Encoding `raw_output` again can give different tokens.
- **Stop token:** it is not in the output. Add it only if your server passes it to the parser.
- **`truncated`:** if true, the finish reason is `length` and there was no stop token.
- **`assumes`:** skip a fixture that has this, unless your server meets the condition.

The [adapter contract](DESIGN.md#adapter-contract), rules 2 to 5, has the details for each engine. The [vLLM adapter](../src/canitoolcall/adapters/vllm.py) is a working example.

## Choose what to run

Always give the path of the test file. Without it, pytest also runs the rest of your suite.

```sh
pytest tests/test_canitoolcall.py --canitoolcall-family qwen3-hermes
pytest tests/test_canitoolcall.py --canitoolcall-family qwen3-hermes --canitoolcall-tag parallel-calls
pytest tests/test_canitoolcall.py --canitoolcall-family qwen3-hermes --canitoolcall-strategy token
```

| Option | Selects |
|---|---|
| `--canitoolcall-family SLUG` | One [model family](formats/README.md). Repeat for more |
| `--canitoolcall-tag TAG` | Fixtures with a tag, such as `parallel-calls`, `reasoning`, `truncated` or `unicode` |
| `--canitoolcall-strategy ID` | How the stream is split. The default is eight: `one`, `special`, `token` and `rand:1:8` to `rand:5:8`. If your server sends one token per event, use `token` |
| `--canitoolcall-fixtures PATH` | Your own copy of the fixtures |

For CI, start with one family, such as the first command. An unknown family or tag stops pytest with exit code 4. So do options that select no fixture: a family and a tag that share none, or a `--canitoolcall-fixtures` directory without any. In 0.5.0 and earlier, those two cases only skip the tests and exit 0, so check there that tests ran.

Each test name contains the fixture ID, so you can run one case:

```sh
pytest "tests/test_canitoolcall.py::test_conformance[qwen3-hermes/single-call-thinking]"
```

## Mark known failures

Start the list from your engine's failing cases in the [matrix](https://redd34.github.io/canitoolcall/). [Upstream reports](upstream-reports.md) gives the engine's issue for several of them. Use pytest's own `xfail` in `tests/conftest.py`:

```python
import pytest

# (test function, fixture ID) -> the issue that tracks it
KNOWN_FAILURES = {
    ("test_conformance", "qwen3-hermes/truncated-in-reasoning"): "issue URL",
    ("test_streaming", "qwen3-hermes/truncated-in-reasoning"): "issue URL",
}


def pytest_collection_modifyitems(items):
    for item in items:
        params = item.callspec.params if hasattr(item, "callspec") else {}
        fixture_id = getattr(params.get("canitoolcall_fixture"), "id", None)
        reason = KNOWN_FAILURES.get((getattr(item, "originalname", None), fixture_id))
        if reason:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=True, raises=AssertionError))
```

With `strict=True`, a fixed case fails the run until you remove its entry. If a streaming case fails for some splits only, use `strict=False` for it.

If you think an expected value is wrong, [open an issue](https://github.com/redd34/canitoolcall/issues/new?template=bug_report.yml). The rules for cut-off and malformed output are in the [recovery contract](formats/recovery.md).

## Without Python

Read [`fixtures/<family>/*.jsonl`](../fixtures/), one JSON object per line. For each fixture:

1. Offer `tools`, and feed `output_token_ids` through your own detokenizer and parser. [Use every input in the fixture](#use-every-input-in-the-fixture). In the JSON, `truncated` is a tag.
2. Compare the result with `expected`, with arguments compared as parsed JSON. If the fixture has `expected_error` instead, any outcome in its `accept` list passes.
3. Repeat with the IDs split into different groups. The result must not change.

The [spec](../spec/README.md) defines the fields and checks.

## What has been tried

On 2026-12-22, the test code on this page ran against the Transformers 5.27.1 parser for all 51 Gemma 4 fixtures: 459 tests in about 3 seconds, 312 passed and 147 failed. A failing fixture counts up to nine times, once without streaming and once per split. The 147 failures come from 17 fixtures. Ten of them also fail in the [December 17 snapshot](../results/2026-12-17/README.md). The other seven differ only in whitespace, which the matrix counts as a soft pass. With `soft=True` in all three assertions, only the ten fail.

The `xfail` code ran with a small stand-in parser only.
