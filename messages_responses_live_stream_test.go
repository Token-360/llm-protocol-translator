package protocolbridge

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestMessagesTextStreamsBeforeDelayedResponsesReasoning(t *testing.T) {
	codec, err := NewMessagesResponsesReplay(bytes.Repeat([]byte{1}, 32), "fixture")
	if err != nil {
		t.Fatal(err)
	}
	codec = codec.WithReplayContext("fixture context")
	opts := ResponseOptions{
		Model: "public", ID: "msg_fixture", ResponsesReplay: codec,
		StreamMessagesTextBeforeReasoning: true,
	}
	stream, err := NewStreamTranslatorWithOptions(Messages, Responses, opts)
	if err != nil {
		t.Fatal(err)
	}
	push := func(frame string) []Event {
		t.Helper()
		events, err := stream.Push(json.RawMessage(frame))
		if err != nil {
			t.Fatal(err)
		}
		return events
	}

	push(`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_fixture","summary":[]}}`)
	first := push(`{"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"first "}`)
	second := push(`{"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"second"}`)
	for i, stage := range [][]Event{first, second} {
		count := 0
		for _, event := range stage {
			if strings.Contains(string(event.Data), `"type":"text_delta"`) {
				count++
			}
		}
		if count != 1 {
			t.Fatalf("stage %d emitted %d text deltas before reasoning closed, want 1", i, count)
		}
	}

	thought := `{"type":"reasoning","id":"rs_fixture","summary":[],"encrypted_content":"fixture"}`
	message := `{"type":"message","role":"assistant","content":[{"type":"output_text","text":"first second"}]}`
	call := `{"type":"function_call","id":"fc_fixture","call_id":"call_fixture","name":"lookup","arguments":"{}","status":"completed"}`
	push(`{"type":"response.output_item.done","output_index":1,"item":` + message + `}`)
	push(`{"type":"response.output_item.done","output_index":2,"item":` + call + `}`)
	push(`{"type":"response.output_item.done","output_index":0,"item":` + thought + `}`)
	final := push(`{"type":"response.completed","response":{"status":"completed","output":[` + thought + "," + message + "," + call +
		`],"usage":{"input_tokens":2,"output_tokens":4,"total_tokens":6}}}`)
	tail, err := stream.Finish()
	if err != nil {
		t.Fatal(err)
	}
	final = append(final, tail...)
	var opaque string
	for _, event := range final {
		if event.Type != "content_block_start" {
			continue
		}
		doc, err := decodeObject(event.Data)
		if err != nil {
			t.Fatal(err)
		}
		block := object(doc["content_block"])
		if block["type"] == "redacted_thinking" {
			opaque = str(block["data"])
		}
	}
	if opaque == "" {
		t.Fatal("missing deferred replay block")
	}
	if context, err := codec.ReadReplayContext(opaque); err != nil || context != "fixture context" {
		t.Fatalf("replay context = %q, error = %v", context, err)
	}

	raw, err := json.Marshal(map[string]any{
		"model": "example", "max_tokens": 64,
		"messages": []any{
			map[string]any{"role": "user", "content": "start"},
			map[string]any{"role": "assistant", "content": []any{
				map[string]any{"type": "text", "text": "first second"},
				map[string]any{"type": "tool_use", "id": "call_fixture", "name": "lookup", "input": map[string]any{}},
				map[string]any{"type": "redacted_thinking", "data": opaque},
			}},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "tool_result", "tool_use_id": "call_fixture", "content": "ready"},
			}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	upstream, err := TranslateRequestWithOptions(Messages, Responses, raw, RequestOptions{ResponsesReplay: codec})
	if err != nil {
		t.Fatal(err)
	}
	doc, err := decodeObject(upstream)
	if err != nil {
		t.Fatal(err)
	}
	input := list(doc["input"])
	if len(input) != 5 || object(input[1])["type"] != "reasoning" || object(input[2])["role"] != "assistant" ||
		object(input[3])["call_id"] != "call_fixture" || object(input[4])["type"] != "function_call_output" ||
		object(input[4])["call_id"] != "call_fixture" {
		t.Fatalf("Responses history order changed: %s", upstream)
	}
	expected, err := decodeObject(json.RawMessage(thought))
	if err != nil {
		t.Fatal(err)
	}
	if objectJSON(object(input[1])) != objectJSON(expected) {
		t.Fatalf("Responses reasoning item changed: %v", input[1])
	}
}

func TestMessagesDeferredReplayRejectsDuplicatePositions(t *testing.T) {
	codec, err := NewMessagesResponsesReplay(bytes.Repeat([]byte{2}, 32), "fixture")
	if err != nil {
		t.Fatal(err)
	}
	pos := 0
	data, err := codec.sealAt(map[string]any{"type": "reasoning", "id": "fixture"}, &pos)
	if err != nil {
		t.Fatal(err)
	}
	replay := block{reasoningProtocol: Messages, reasoningItem: map[string]any{"type": "redacted_thinking", "data": data}}
	conversation := conversation{turns: []turn{{role: "assistant", blocks: []block{replay, replay}}}}
	if err := codec.restore(&conversation); err == nil {
		t.Fatal("duplicate response positions must fail")
	}
}
