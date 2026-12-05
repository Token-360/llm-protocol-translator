// Chat Completions request → Anthropic Messages request.
//
//	go run ./examples/chat_to_messages
package main

import (
	"encoding/json"
	"fmt"
	"log"

	bridge "github.com/Token-360/llm-protocol-translator"
)

func main() {
	request := []byte(`{
		"model": "client-model",
		"messages": [
			{"role": "system", "content": "Answer succinctly."},
			{"role": "user", "content": "Summarize this in one sentence."}
		],
		"max_completion_tokens": 64,
		"seed": 7,
		"stream": true
	}`)

	body, err := bridge.TranslateRequestWithOptions(
		bridge.ChatCompletions,
		bridge.Messages,
		request,
		bridge.RequestOptions{
			Model:                     "upstream-claude",
			DropUnsupportedParameters: true,
		},
	)
	if err != nil {
		log.Fatal(err)
	}

	var pretty any
	if err := json.Unmarshal(body, &pretty); err != nil {
		log.Fatal(err)
	}
	out, _ := json.MarshalIndent(pretty, "", "  ")
	fmt.Println(string(out))
}
