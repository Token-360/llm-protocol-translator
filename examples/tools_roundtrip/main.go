// Preserve tool-call IDs across Chat → Messages request translation,
// then translate a Messages JSON response back to Chat Completions.
//
//	go run ./examples/tools_roundtrip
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
		"max_completion_tokens": 80,
		"messages": [
			{"role": "user", "content": "Weather in Paris?"},
			{"role": "assistant", "content": null, "tool_calls": [
				{"id": "call_weather", "type": "function",
				 "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}}
			]},
			{"role": "tool", "tool_call_id": "call_weather", "content": "Clear"}
		],
		"tools": [{"type": "function", "function": {
			"name": "weather",
			"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
		}}]
	}`)

	upstreamReq, err := bridge.TranslateRequestWithOptions(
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
	printJSON("Messages request", upstreamReq)

	upstreamResp := []byte(`{
		"id": "msg_demo",
		"model": "upstream-claude",
		"type": "message",
		"role": "assistant",
		"content": [{"type": "text", "text": "It is clear in Paris."}],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 42, "output_tokens": 9}
	}`)
	clientResp, err := bridge.TranslateResponseWithOptions(
		bridge.ChatCompletions,
		bridge.Messages,
		upstreamResp,
		bridge.ResponseOptions{Model: "client-model", ID: "chatcmpl-demo"},
	)
	if err != nil {
		log.Fatal(err)
	}
	printJSON("Chat Completions response", clientResp)
}

func printJSON(title string, raw []byte) {
	var pretty any
	if err := json.Unmarshal(raw, &pretty); err != nil {
		log.Fatal(err)
	}
	out, _ := json.MarshalIndent(pretty, "", "  ")
	fmt.Println("# " + title)
	fmt.Println(string(out))
	fmt.Println()
}
