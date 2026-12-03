package protocolbridge

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestGeminiMessagesRoundTripsSignedTextParts(t *testing.T) {
	stream := NewGeminiMessagesStream("m", "request")
	var blocks []any
	apply := func(events []map[string]any, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		for _, event := range events {
			switch event["type"] {
			case "content_block_start":
				blocks = append(blocks, event["content_block"])
			case "content_block_delta":
				block := blocks[event["index"].(int)].(map[string]any)
				delta := event["delta"].(map[string]any)
				switch delta["type"] {
				case "text_delta":
					block["text"] = block["text"].(string) + delta["text"].(string)
				case "signature_delta":
					block["signature"] = delta["signature"]
				}
			}
		}
	}
	for _, input := range []string{
		`{"candidates":[{"content":{"parts":[{"text":"unsigned"}]}}]}`,
		`{"candidates":[{"content":{"parts":[{"text":"signed","thoughtSignature":"text=="},{"text":"","thoughtSignature":"empty=="}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`,
	} {
		var chunk map[string]any
		if err := json.Unmarshal([]byte(input), &chunk); err != nil {
			t.Fatal(err)
		}
		apply(stream.Push(chunk))
	}
	apply(stream.Finish())
	out, err := MessagesToGenerateContent(map[string]any{
		"max_tokens": float64(10),
		"messages":   []any{map[string]any{"role": "assistant", "content": blocks}},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []any{map[string]any{"role": "model", "parts": []any{
		map[string]any{"text": "unsigned"},
		map[string]any{"text": "signed", "thoughtSignature": "text=="},
		map[string]any{"text": "", "thoughtSignature": "empty=="},
	}}}
	if !reflect.DeepEqual(out["contents"], want) {
		t.Fatalf("signed text part boundaries changed: %#v", out)
	}
}

func TestGeminiMessagesRejectsIncompleteStream(t *testing.T) {
	stream := NewGeminiMessagesStream("m", "request")
	chunk := map[string]any{"candidates": []any{map[string]any{
		"content": map[string]any{"parts": []any{map[string]any{"text": "partial"}}},
	}}}
	if events, err := stream.Push(chunk); err != nil || len(events) == 0 {
		t.Fatalf("did not emit partial text: %v", err)
	}
	if events, err := stream.Finish(); err == nil || len(events) != 0 {
		t.Fatalf("unexpected terminal success: %v, %v", events, err)
	}
}
