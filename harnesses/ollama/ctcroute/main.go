// ctcroute: which route the pinned Ollama takes for a model, from its config,
// Go template and GGUF chat template.
//
// The decision is Ollama's own code. Its functions are unexported in package
// server, which does not build without cgo, so scripts/engines/ollama_routes.py
// copies them unchanged from the pinned source into selection.go next to this
// file (in the Ollama clone, cmd/ctcroute). Only the Model struct below is ours:
// it has the fields those functions read.
//
// Protocol: one JSON object per line on stdin, one reply per line on stdout.
package main

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"os"

	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

type Model struct {
	Config             model.ConfigV2
	HasChatTemplate    bool
	HasGoTemplate      bool
	PreferChatTemplate bool
	Template           *template.Template
}

type input struct {
	Config       json.RawMessage `json:"config"`
	GoTemplate   *string         `json:"go_template"`
	ChatTemplate string          `json:"chat_template"`
}

func main() {
	in, out := json.NewDecoder(os.Stdin), json.NewEncoder(os.Stdout)
	for {
		var req input
		if err := in.Decode(&req); errors.Is(err, io.EOF) {
			return
		} else if err != nil {
			log.Fatal(err)
		}
		m := &Model{Template: template.DefaultTemplate, HasChatTemplate: req.ChatTemplate != ""}
		if err := json.Unmarshal(req.Config, &m.Config); err != nil {
			log.Fatal(err)
		}
		if req.GoTemplate != nil {
			t, err := template.Parse(*req.GoTemplate)
			if err != nil {
				log.Fatal(err)
			}
			m.HasGoTemplate, m.Template = true, t
		}
		preferChatTemplate(m, req.ChatTemplate)
		usesHarmony := shouldUseHarmony(m)
		if err := out.Encode(map[string]string{
			"route":  selectedTemplateSource(m, usesHarmony),
			"parser": parserNameForModel(m),
		}); err != nil {
			log.Fatal(err)
		}
	}
}
