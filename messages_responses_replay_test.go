package protocolbridge

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestMessagesResponsesReasoningReplay(t *testing.T) {
	key := bytes.Repeat([]byte{1}, 32)
	codec, err := NewMessagesResponsesReplay(key, "tenant-1/provider-1/model-1")
	if err != nil {
		t.Fatal(err)
	}
	opts := ResponseOptions{Model: "public-model", ID: "msg_test", ResponsesReplay: codec}
	reasoning := json.RawMessage(`{"type":"reasoning","id":"rs_test","summary":[],"content":[{"type":"reasoning_text","text":"upstream-reasoning"}],"encrypted_content":"provider-opaque"}`)
	call := json.RawMessage(`{"type":"function_call","id":"fc_test","name":"get_status","call_id":"call_test","arguments":"{}","status":"completed"}`)
	payload := json.RawMessage(`{"id":"resp_test","model":"upstream-model","status":"completed","output":[` + string(reasoning) + `,` + string(call) + `],"usage":{"input_tokens":20,"output_tokens":10,"total_tokens":30}}`)
	jsonOutput, err := TranslateResponseWithOptions(Messages, Responses, payload, opts)
	if err != nil {
		t.Fatal(err)
	}
	out, err := decodeObject(jsonOutput)
	if err != nil || out["stop_reason"] != "tool_use" {
		t.Fatalf("invalid Messages JSON: %v, %s", err, jsonOutput)
	}

	stream, err := NewStreamTranslatorWithOptions(Messages, Responses, opts)
	if err != nil {
		t.Fatal(err)
	}
	var all []Event
	for _, data := range []json.RawMessage{
		json.RawMessage(`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[]}}`),
		json.RawMessage(`{"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"reasoning_text","text":""}}`),
		json.RawMessage(`{"type":"response.reasoning_text.delta","output_index":0,"content_index":0,"delta":"upstream-"}`),
		json.RawMessage(`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_test","call_id":"call_test","name":"get_status","arguments":""}}`),
		json.RawMessage(`{"type":"response.reasoning_text.delta","output_index":0,"content_index":0,"delta":"reasoning"}`),
		json.RawMessage(`{"type":"response.reasoning_text.done","output_index":0,"content_index":0,"text":"upstream-reasoning"}`),
		json.RawMessage(`{"type":"response.content_part.done","output_index":0,"content_index":0,"part":{"type":"reasoning_text","text":"upstream-reasoning"}}`),
		json.RawMessage(`{"type":"response.output_item.done","output_index":0,"item":` + string(reasoning) + `}`),
		json.RawMessage(`{"type":"response.output_item.done","output_index":1,"item":` + string(call) + `}`),
		json.RawMessage(`{"type":"response.completed","response":` + string(payload) + `}`),
	} {
		events, err := stream.Push(data)
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, events...)
	}
	end, err := stream.Finish()
	if err != nil {
		t.Fatal(err)
	}
	all = append(all, end...)
	var blocks []any
	var stopCount int
	for _, event := range all {
		if bytes.Contains(event.Data, []byte("upstream-reasoning")) || bytes.Contains(event.Data, []byte("provider-opaque")) {
			t.Fatalf("unprotected upstream reasoning in %s", event.Type)
		}
		switch event.Type {
		case "content_block_start":
			obj, err := decodeObject(event.Data)
			if err != nil {
				t.Fatal(err)
			}
			blocks = append(blocks, obj["content_block"])
		case "message_stop":
			stopCount++
		case "content_block_delta":
			// Tools start with an empty object and stream their arguments separately.
			obj, err := decodeObject(event.Data)
			if err != nil {
				t.Fatal(err)
			}
			delta := object(obj["delta"])
			if delta["type"] != "input_json_delta" || delta["partial_json"] != "{}" {
				t.Fatalf("unexpected Messages delta: %s", event.Data)
			}
		}
	}
	if len(blocks) != 2 || stopCount != 1 {
		t.Fatalf("expected reasoning and tool blocks with one stop, got %d/%d", len(blocks), stopCount)
	}
	buffered, err := stream.ResponseJSON()
	if err != nil {
		t.Fatal(err)
	}
	bufferedMessage, err := decodeObject(buffered)
	if err != nil || bufferedMessage["stop_reason"] != "tool_use" {
		t.Fatalf("invalid buffered Messages response: %v, %s", err, buffered)
	}

	wantReasoning, err := decodeObject(reasoning)
	if err != nil {
		t.Fatal(err)
	}
	for name, history := range map[string][]any{"json": list(out["content"]), "stream": blocks, "buffered stream": list(bufferedMessage["content"])} {
		t.Run(name, func(t *testing.T) {
			if len(history) != 2 || object(history[0])["type"] != "redacted_thinking" || object(history[1])["type"] != "tool_use" {
				t.Fatalf("expected redacted thinking then tool_use: %v", history)
			}
			body := messagesReplayToolHistory(t, history)
			got, err := TranslateRequestWithOptions(Messages, Responses, body, RequestOptions{ResponsesReplay: codec})
			if err != nil {
				t.Fatal(err)
			}
			request, err := decodeObject(got)
			if err != nil {
				t.Fatal(err)
			}
			items := list(request["input"])
			if len(items) != 4 || objectJSON(object(items[1])) != objectJSON(wantReasoning) {
				t.Fatalf("reasoning item changed or moved: %s", got)
			}
			tool, result := object(items[2]), object(items[3])
			if tool["type"] != "function_call" || tool["call_id"] != "call_test" || tool["name"] != "get_status" || tool["arguments"] != "{}" ||
				result["type"] != "function_call_output" || result["call_id"] != "call_test" || result["output"] != "READY" {
				t.Fatalf("tool history changed: %s", got)
			}
		})
	}

	history := list(out["content"])
	body := messagesReplayToolHistory(t, history)
	for _, boundary := range []struct {
		key   []byte
		scope string
	}{
		{key, "tenant-2/provider-1/model-1"},
		{bytes.Repeat([]byte{2}, 32), "tenant-1/provider-1/model-1"},
	} {
		other, err := NewMessagesResponsesReplay(boundary.key, boundary.scope)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := TranslateRequestWithOptions(Messages, Responses, body, RequestOptions{ResponsesReplay: other}); err == nil {
			t.Fatal("replay crossed its configured boundary")
		}
	}
}

func TestMessagesResponsesRejectsForeignAndInvalidReplay(t *testing.T) {
	codec, err := NewMessagesResponsesReplay(bytes.Repeat([]byte{1}, 32), "test-scope")
	if err != nil {
		t.Fatal(err)
	}
	for name, block := range map[string]map[string]any{
		"Claude thinking":     {"type": "thinking", "thinking": "summary", "signature": "claude-signature"},
		"Claude redacted":     {"type": "redacted_thinking", "data": "native-claude-data"},
		"invalid replay data": {"type": "redacted_thinking", "data": messagesResponsesReplayPrefix + "bad"},
	} {
		t.Run(name, func(t *testing.T) {
			body := messagesReplayToolHistory(t, []any{block, map[string]any{"type": "tool_use", "id": "call_test", "name": "get_status", "input": map[string]any{}}})
			_, err := TranslateRequestWithOptions(Messages, Responses, body, RequestOptions{ResponsesReplay: codec})
			if err == nil || strings.Contains(err.Error(), str(block["data"])) && block["data"] != nil {
				t.Fatalf("accepted invalid history or exposed its contents: %v", err)
			}
		})
	}
}

func messagesReplayToolHistory(t *testing.T, blocks []any) []byte {
	t.Helper()
	raw, err := json.Marshal(map[string]any{"model": "public-model", "max_tokens": 128, "messages": []any{
		map[string]any{"role": "user", "content": "Call get_status"},
		map[string]any{"role": "assistant", "content": blocks},
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "call_test", "content": "READY"}}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestMessagesResponsesReplayAuthenticatesApplicationContext(t *testing.T) {
	key := bytes.Repeat([]byte{7}, 32)
	base, err := NewMessagesResponsesReplay(key, "client-and-resource")
	if err != nil {
		t.Fatal(err)
	}
	reasoning := map[string]any{"type": "reasoning", "id": "rs_context", "content": []any{
		map[string]any{"type": "reasoning_text", "text": "sample"},
	}}
	issuer := base.WithReplayContext("first-resource")
	token, err := issuer.seal(reasoning)
	if err != nil {
		t.Fatal(err)
	}
	if context, err := base.ReadReplayContext(token); err != nil || context != "first-resource" {
		t.Fatalf("context: %q, %v", context, err)
	}
	if _, err := base.WithReplayContext("different-resource").ReadReplayContext(token); err == nil {
		t.Fatal("replayed another resource's context")
	}
	raw, err := base.seal(reasoning)
	if err != nil {
		t.Fatal(err)
	}
	if context, err := base.ReadReplayContext(raw); err != nil || context != "" {
		t.Fatalf("context-free replay changed: %q, %v", context, err)
	}
	if _, err := issuer.ReadReplayContext(raw); err == nil {
		t.Fatal("issued replay accepted a context-free token")
	}
}
