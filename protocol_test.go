package protocolbridge_test

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	bridge "github.com/Token-360/llm-protocol-translator"
)

func ExampleTranslateRequest() {
	out, err := bridge.TranslateRequest(bridge.Messages, bridge.GenerateContent, json.RawMessage(`{
		"model":"public-gemini","max_tokens":32,
		"messages":[{"role":"user","content":"hello"}]
	}`))
	if err != nil {
		panic(err)
	}
	fmt.Println(string(out))
	// Output: {"contents":[{"parts":[{"text":"hello"}],"role":"user"}],"generationConfig":{"maxOutputTokens":32}}
}

func TestStreamTranslatorEmitsToolAndTerminalEvents(t *testing.T) {
	translator, err := bridge.NewStreamTranslator(bridge.Messages, bridge.GenerateContent, "public-gemini", "round-1")
	if err != nil {
		t.Fatal(err)
	}
	out, err := translator.Push(json.RawMessage(`{
		"candidates":[{"content":{"parts":[{"functionCall":{"name":"lookup","args":{"id":9007199254740993}},
		"thoughtSignature":"opaque-sig=="}]},"finishReason":"STOP"}],
		"usageMetadata":{"promptTokenCount":13,"cachedContentTokenCount":3,"candidatesTokenCount":5}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	terminal, err := translator.Finish()
	if err != nil {
		t.Fatal(err)
	}
	events := append(out, terminal...)
	names := make([]string, 0, len(events))
	for _, event := range events {
		names = append(names, event.Type)
	}
	want := []string{"message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("event order %v, want %v", names, want)
	}
	if !strings.Contains(string(events[2].Data), "9007199254740993") {
		t.Fatalf("tool arguments lost integer precision: %s", events[2].Data)
	}
	if !strings.Contains(string(events[4].Data), `"input_tokens":10`) ||
		!strings.Contains(string(events[4].Data), `"cache_read_input_tokens":3`) ||
		!strings.Contains(string(events[4].Data), `"stop_reason":"tool_use"`) {
		t.Fatalf("incorrect terminal usage or reason: %s", events[4].Data)
	}
	if _, err := translator.Finish(); err == nil {
		t.Fatal("a second finish must not emit another terminal event")
	}
}

func TestTranslateRequestRejectsUnsupportedAndMalformedRequests(t *testing.T) {
	for _, raw := range []string{
		`null`,
		`{} {}`,
		`{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":"true"}`,
		`{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"}}`,
	} {
		if _, err := bridge.TranslateRequest(bridge.Messages, bridge.GenerateContent, json.RawMessage(raw)); err == nil {
			t.Fatalf("accepted unsupported request: %s", raw)
		}
	}
	if bridge.Supports("unknown", bridge.GenerateContent) {
		t.Fatal("unsupported bridge advertised")
	}
}
