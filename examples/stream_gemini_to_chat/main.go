// Upstream Gemini SSE chunks → OpenAI Chat Completions SSE events,
// then assemble one Chat JSON response with ResponseJSON.
//
//	go run ./examples/stream_gemini_to_chat
package main

import (
	"encoding/json"
	"fmt"
	"log"

	bridge "github.com/Token-360/llm-protocol-translator"
)

func main() {
	translator, err := bridge.NewStreamTranslator(
		bridge.ChatCompletions,
		bridge.GenerateContent,
		"public-gemini",
		"chatcmpl-demo",
	)
	if err != nil {
		log.Fatal(err)
	}

	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"Hello"}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":", world."}]},"finishReason":"STOP"}]}`,
		`{"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":3,"totalTokenCount":11}}`,
	}

	fmt.Println("# Chat Completions SSE")
	for i, raw := range chunks {
		events, err := translator.Push(json.RawMessage(raw))
		if err != nil {
			log.Fatalf("chunk %d: %v", i, err)
		}
		for _, ev := range events {
			if ev.Type != "" {
				fmt.Printf("event: %s\n", ev.Type)
			}
			fmt.Printf("data: %s\n\n", ev.Data)
		}
	}

	terminal, err := translator.Finish()
	if err != nil {
		log.Fatal(err)
	}
	for _, ev := range terminal {
		if ev.Type != "" {
			fmt.Printf("event: %s\n", ev.Type)
		}
		fmt.Printf("data: %s\n\n", ev.Data)
	}

	body, err := translator.ResponseJSON()
	if err != nil {
		log.Fatal(err)
	}
	var pretty any
	if err := json.Unmarshal(body, &pretty); err != nil {
		log.Fatal(err)
	}
	out, _ := json.MarshalIndent(pretty, "", "  ")
	fmt.Println("# Assembled Chat Completions JSON")
	fmt.Println(string(out))
}
