// ctcreplay: a long-lived JSON-lines driver for Ollama's REAL built-in output
// parsers (model/parsers, including the harmony handler), offline, no model.
//
// scripts/engines/ollama.sh copies this file into the pinned Ollama clone as
// cmd/ctcreplay and builds it there, so it links the exact parser code of
// that commit.
//
// It mirrors server/routes.go (ChatHandler) at the pin:
//
//	p := parsers.ParserForName(m.Config.Parser)
//	p.Init(req.Tools, lastMessage, req.Think)       // once per request
//	content, thinking, calls, err := p.Add(r.Content, r.Done)  // per runner event
//
// where req.Think is resolved like routes.go does for a model whose only
// thinking capability comes from its parser (nil -> true when the parser
// supports thinking), and tool calls are serialized with openai.ToToolCalls,
// exactly what Ollama's OpenAI-compatible endpoint returns.
//
// A request with "template" (the text of a model's Go template) instead of
// "parser" replays the other local route: thinking.Parser with the tags inferred
// from the template, then tools.Parser with the tool-call tag found in it. Both
// are Ollama's packages; templateParser.add repeats the lines of ChatHandler's
// completion callback that join them.
//
// Protocol: one JSON object per line on stdin, one reply per line on stdout.
//
//	{"op":"hello"}
//	  -> {"ok":true,"ollama_commit":..,"go_version":..}
//	{"op":"describe","parser":"qwen3-coder"}
//	  -> {"ok":true,"known":bool,"preserved_tokens":[..],"has_tool_support":bool,"has_thinking_support":bool}
//	{"op":"describe","template":..,"tools":[api.Tool..],"think":..}
//	  -> as above, plus "tool_call_tag", "think_tags" and the "prompt" rendered for one user message
//	{"op":"replay","parser" or "template":..,"tools":[api.Tool..],"think":bool|string|null,"streams":[[delta..],..],"finish":bool}
//	  -> {"ok":true,"think":<effective>,"streams":[{"events":[{"content","thinking","tool_calls"}..],"error":".."}..]}
//
// Each stream is a fresh parser; the LAST delta of a stream is passed with
// done=true unless "finish" is false (callers append the runner's final,
// empty, Done event themselves).
// A parser error or panic ends that stream and is reported in "error".
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"runtime"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/tools"
)

// Set with -ldflags "-X main.ollamaCommit=<sha>" by scripts/engines/ollama.sh.
var ollamaCommit = "unknown"

type request struct {
	Op     string `json:"op"`
	Parser string `json:"parser"`
	// Template selects the template route.
	Template string          `json:"template"`
	Tools    []api.Tool      `json:"tools"`
	Think    *api.ThinkValue `json:"think"`
	Streams  [][]string      `json:"streams"`
	// Finish (default true) passes the last delta of each stream with
	// done=true. False replays a request the runner aborted before Done.
	Finish *bool `json:"finish"`
}

type event struct {
	Content   string            `json:"content"`
	Thinking  string            `json:"thinking"`
	ToolCalls []openai.ToolCall `json:"tool_calls"`
}

type streamResult struct {
	Events []event `json:"events"`
	Error  string  `json:"error,omitempty"`
}

func fail(format string, args ...any) map[string]any {
	return map[string]any{"ok": false, "error": fmt.Sprintf(format, args...)}
}

// resolveThink mirrors server/routes.go ChatHandler: a model whose parser
// supports thinking has the thinking capability, and an unset request think
// becomes true for it. Otherwise the requested value passes through.
func resolveThink(p parsers.Parser, requested *api.ThinkValue) *api.ThinkValue {
	if requested == nil && p.HasThinkingSupport() {
		return &api.ThinkValue{Value: true}
	}
	return requested
}

// add calls p.Add, turning a panic inside the engine's parser into an error.
func add(p parsers.Parser, s string, done bool) (content, thinking string, calls []api.ToolCall, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("panic: %v", r)
		}
	}()
	return p.Add(s, done)
}

// templateParser is the state ChatHandler keeps for a model served through its
// Go template: thinkTagParser and toolParser, either of which may be nil.
type templateParser struct {
	think  *thinking.Parser
	tools  *tools.Parser
	prompt string
	// The effective request think value, and whether the template can think.
	value    *api.ThinkValue
	canThink bool
}

func newTemplateParser(req request) (*templateParser, error) {
	tmpl, err := template.Parse(req.Template)
	if err != nil {
		return nil, err
	}
	vars, err := tmpl.Vars()
	if err != nil {
		return nil, err
	}
	if len(req.Tools) > 0 && !slices.Contains(vars, "tools") {
		return nil, fmt.Errorf("Ollama rejects tools for this template")
	}
	p := &templateParser{value: req.Think}
	// goTemplateCapabilities: a template with both tags has the thinking capability.
	opening, closing := thinking.InferTags(tmpl.Template)
	p.canThink = opening != "" && closing != ""
	if p.canThink {
		if p.value == nil {
			p.value = &api.ThinkValue{Value: true}
		}
	} else if p.value != nil && p.value.Bool() {
		return nil, fmt.Errorf("Ollama rejects think=true for this template")
	}
	// renderPrompt, for the one user message a replay stands for.
	values := template.Values{
		Messages: []api.Message{{Role: "user", Content: "Use the tools to answer."}}, Tools: req.Tools, IsThinkSet: p.value != nil,
	}
	if p.value != nil {
		values.Think, values.ThinkLevel = p.value.Bool(), p.value.String()
	}
	var b strings.Builder
	if err := tmpl.Execute(&b, values); err != nil {
		return nil, err
	}
	p.prompt = b.String()
	if p.value != nil && p.value.Bool() && p.canThink {
		p.think = &thinking.Parser{OpeningTag: opening, ClosingTag: closing}
		if strings.HasSuffix(strings.TrimSpace(p.prompt), opening) {
			p.think.AddContent(opening)
		}
	}
	if len(req.Tools) > 0 {
		p.tools = tools.NewParser(tmpl.Template, req.Tools)
	}
	return p, nil
}

// add mirrors ChatHandler's completion callback without a built-in parser.
// sent is false where the handler returns without sending a response.
func (p *templateParser) add(s string, done bool) (content, think string, calls []api.ToolCall, sent bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("panic: %v", r)
		}
	}()
	content = s
	if p.think != nil {
		think, content = p.think.AddContent(content)
		if think == "" && content == "" && !done {
			return "", "", nil, false, nil
		}
	}
	if p.tools != nil {
		toolCalls, rest := p.tools.Add(content)
		if len(rest) > 0 || len(toolCalls) > 0 {
			content, calls = rest, toolCalls
		} else if think != "" {
			// The handler sends the response with its content unchanged.
		} else {
			if done {
				return p.tools.Content(), "", nil, true, nil
			}
			return "", "", nil, false, nil
		}
	}
	return content, think, calls, true, nil
}

func describeTemplate(req request) map[string]any {
	p, err := newTemplateParser(req)
	if err != nil {
		return fail("%v", err)
	}
	tag, tags := "", []string{}
	if p.tools != nil {
		tag = p.tools.Tag()
	}
	if p.think != nil {
		tags = append(tags, p.think.OpeningTag, p.think.ClosingTag)
	}
	return map[string]any{
		"ok": true, "known": true, "has_tool_support": true, "has_thinking_support": p.canThink,
		"preserved_tokens": append([]string{}, llamaServerPreservedTokensForToolTag(tag)...),
		"tool_call_tag":    tag, "think_tags": tags, "think": p.value, "prompt": p.prompt,
	}
}

func toolCalls(calls []api.ToolCall) []openai.ToolCall {
	if tcs := openai.ToToolCalls(calls); tcs != nil {
		return tcs
	}
	return []openai.ToolCall{}
}

func replayTemplate(req request) map[string]any {
	finish := req.Finish == nil || *req.Finish
	streams := make([]streamResult, 0, len(req.Streams))
	var think *api.ThinkValue
	for _, deltas := range req.Streams {
		p, err := newTemplateParser(req)
		if err != nil {
			return fail("%v", err)
		}
		think = p.value
		s := streamResult{Events: []event{}}
		for i, d := range deltas {
			content, thinking, calls, sent, err := p.add(d, finish && i == len(deltas)-1)
			if err != nil {
				s.Error = err.Error()
				break
			}
			if sent {
				s.Events = append(s.Events, event{Content: content, Thinking: thinking, ToolCalls: toolCalls(calls)})
			}
		}
		streams = append(streams, s)
	}
	return map[string]any{"ok": true, "think": think, "streams": streams}
}

func replay(req request) map[string]any {
	probe := parsers.ParserForName(req.Parser)
	if probe == nil {
		return fail("unknown parser %q", req.Parser)
	}
	think := resolveThink(probe, req.Think)
	// routes.go passes the last chat message; a replay's is the user's turn.
	last := &api.Message{Role: "user"}
	finish := req.Finish == nil || *req.Finish
	streams := make([]streamResult, 0, len(req.Streams))
	for _, deltas := range req.Streams {
		p := parsers.ParserForName(req.Parser)
		p.Init(req.Tools, last, think)
		s := streamResult{Events: []event{}}
		for i, d := range deltas {
			content, thinking, calls, err := add(p, d, finish && i == len(deltas)-1)
			if err != nil {
				s.Error = err.Error()
				break
			}
			s.Events = append(s.Events, event{Content: content, Thinking: thinking, ToolCalls: toolCalls(calls)})
		}
		streams = append(streams, s)
	}
	return map[string]any{"ok": true, "think": think, "streams": streams}
}

func handle(line []byte) map[string]any {
	var req request
	if err := json.Unmarshal(line, &req); err != nil {
		return fail("bad request: %v", err)
	}
	switch req.Op {
	case "hello":
		return map[string]any{"ok": true, "ollama_commit": ollamaCommit, "go_version": runtime.Version()}
	case "describe":
		if req.Template != "" {
			return describeTemplate(req)
		}
		p := parsers.ParserForName(req.Parser)
		if p == nil {
			return map[string]any{"ok": true, "known": false}
		}
		tokens := p.PreservedTokens()
		if tokens == nil {
			tokens = []string{}
		}
		return map[string]any{
			"ok":                   true,
			"known":                true,
			"preserved_tokens":     tokens,
			"has_tool_support":     p.HasToolSupport(),
			"has_thinking_support": p.HasThinkingSupport(),
		}
	case "replay":
		if req.Template != "" {
			return replayTemplate(req)
		}
		return replay(req)
	default:
		return fail("unknown op %q", req.Op)
	}
}

func main() {
	// Parsers log recoverable failures with slog.Warn; keep stderr quiet
	// unless CTCREPLAY_LOG is set. Logging never changes a parse.
	if os.Getenv("CTCREPLAY_LOG") == "" {
		slog.SetDefault(slog.New(slog.NewTextHandler(io.Discard, nil)))
	}
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 0, 1<<20), 256<<20)
	out := bufio.NewWriter(os.Stdout)
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)
	for in.Scan() {
		line := in.Bytes()
		if len(line) == 0 {
			continue
		}
		if err := enc.Encode(handle(line)); err != nil {
			fmt.Fprintln(os.Stderr, "encode:", err)
			os.Exit(1)
		}
		if err := out.Flush(); err != nil {
			os.Exit(1)
		}
	}
	if err := in.Err(); err != nil {
		fmt.Fprintln(os.Stderr, "read:", err)
		os.Exit(1)
	}
}
