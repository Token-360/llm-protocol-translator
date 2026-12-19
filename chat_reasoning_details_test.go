package protocolbridge

import (
	"encoding/json"
	"strings"
	"testing"
)

const responsesReasoningOutput = `{"status":"completed","output":[{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"test-ciphertext"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}`

func TestChatResponseMirrorsReasoningDetails(t *testing.T) {
	raw, err := TranslateResponse(ChatCompletions, Responses, json.RawMessage(responsesReasoningOutput))
	if err != nil {
		t.Fatal(err)
	}
	var out struct {
		Choices []struct {
			Message map[string]any `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	message := out.Choices[0].Message
	details, _ := message["reasoning_details"].([]any)
	if len(details) != 1 {
		t.Fatalf("reasoning_details = %v", message["reasoning_details"])
	}
	detail := details[0].(map[string]any)
	if detail["type"] != "reasoning.encrypted" || detail["format"] != "openai-responses-v1" ||
		detail["data"] != "test-ciphertext" || detail["id"] != "rs_test" || detail["index"] != float64(0) {
		t.Fatalf("unexpected detail %v", detail)
	}
	native, _ := message["reasoning"].([]any)
	if len(native) != 1 || native[0].(map[string]any)["encrypted_content"] != "test-ciphertext" {
		t.Fatalf("native reasoning changed: %v", message["reasoning"])
	}
}

func TestChatResponseOmitsReasoningDetailsWithoutCiphertext(t *testing.T) {
	raw, err := TranslateResponse(ChatCompletions, Responses, json.RawMessage(`{"status":"completed","output":[{"type":"reasoning","id":"rs_plain","summary":[{"type":"summary_text","text":"summary"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "reasoning_details") {
		t.Fatalf("summary-only reasoning must not mirror: %s", raw)
	}
}

func TestChatStreamEmitsReasoningDetailsInSameFrame(t *testing.T) {
	translator, err := NewStreamTranslator(ChatCompletions, Responses, "example", "test")
	if err != nil {
		t.Fatal(err)
	}
	frames := []string{
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[]}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"test-ciphertext"}}`,
		`{"type":"response.output_item.added","output_index":1,"item":{"type":"reasoning","id":"rs_two","summary":[]}}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","id":"rs_two","summary":[],"encrypted_content":"second-ciphertext"}}`,
		`{"type":"response.completed","response":{"status":"completed","output":[{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"test-ciphertext"},{"type":"reasoning","id":"rs_two","summary":[],"encrypted_content":"second-ciphertext"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}}`,
	}
	var events []Event
	for _, frame := range frames {
		push, err := translator.Push(json.RawMessage(frame))
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, push...)
	}
	end, err := translator.Finish()
	if err != nil {
		t.Fatal(err)
	}
	events = append(events, end...)

	var reasoningFrames []map[string]any
	for _, event := range events {
		var chunk struct {
			Choices []struct {
				Delta map[string]any `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal(event.Data, &chunk) != nil || len(chunk.Choices) == 0 {
			continue
		}
		if _, ok := chunk.Choices[0].Delta["reasoning"]; ok {
			reasoningFrames = append(reasoningFrames, chunk.Choices[0].Delta)
		}
	}
	if len(reasoningFrames) != 2 {
		t.Fatalf("want one frame per reasoning item, got %d", len(reasoningFrames))
	}
	for i, delta := range reasoningFrames {
		details, _ := delta["reasoning_details"].([]any)
		if len(details) != 1 {
			t.Fatalf("frame %d reasoning_details = %v", i, delta["reasoning_details"])
		}
		if index := details[0].(map[string]any)["index"]; index != float64(i) {
			t.Fatalf("frame %d detail index = %v", i, index)
		}
	}
	if reasoningFrames[1]["reasoning_details"].([]any)[0].(map[string]any)["data"] != "second-ciphertext" {
		t.Fatalf("second frame carries wrong ciphertext: %v", reasoningFrames[1])
	}
}

func TestChatRequestRestoresReasoningFromDetailsOnly(t *testing.T) {
	out := translateChatReasoningHistory(t, []any{
		map[string]any{"type": "reasoning.encrypted", "format": "openai-responses-v1", "data": "test-ciphertext", "id": "rs_test", "index": 0},
	}, nil)
	if got := countReasoningItems(out); got != 1 {
		t.Fatalf("want one replayed reasoning item, got %d in %s", got, out)
	}
	if !strings.Contains(out, `"encrypted_content":"test-ciphertext"`) || !strings.Contains(out, `"id":"rs_test"`) {
		t.Fatalf("details ciphertext or id missing: %s", out)
	}
}

func TestChatRequestDoesNotDuplicateMatchingCarriers(t *testing.T) {
	native := []any{map[string]any{"type": "reasoning", "id": "rs_test", "summary": []any{}, "encrypted_content": "test-ciphertext"}}
	details := []any{map[string]any{"type": "reasoning.encrypted", "format": "openai-responses-v1", "data": "test-ciphertext", "id": "rs_test", "index": 0}}
	out := translateChatReasoningHistory(t, details, native)
	if got := countReasoningItems(out); got != 1 {
		t.Fatalf("matching carriers replayed %d items: %s", got, out)
	}
}

func TestChatRequestDetailsCoveringNativeKeepDetailOrder(t *testing.T) {
	native := []any{map[string]any{"type": "reasoning", "id": "rs_a", "summary": []any{}, "encrypted_content": "cipher-a"}}
	details := []any{
		map[string]any{"type": "reasoning.encrypted", "format": "openai-responses-v1", "data": "cipher-b", "id": "rs_b", "index": 0},
		map[string]any{"type": "reasoning.encrypted", "format": "openai-responses-v1", "data": "cipher-a", "id": "rs_a", "index": 1},
	}
	out := translateChatReasoningHistory(t, details, native)
	first := strings.Index(out, "cipher-b")
	second := strings.Index(out, "cipher-a")
	if first < 0 || second < 0 || first > second {
		t.Fatalf("detail order not preserved: %s", out)
	}
	if got := countReasoningItems(out); got != 2 {
		t.Fatalf("want two replayed items, got %d: %s", got, out)
	}
}

func TestChatRequestIgnoresForeignDetailFormats(t *testing.T) {
	out := translateChatReasoningHistory(t, []any{
		map[string]any{"type": "reasoning.encrypted", "format": "anthropic-claude-v1", "data": "foreign"},
		map[string]any{"type": "reasoning.text", "format": "openai-responses-v1", "text": "summary"},
	}, nil)
	if got := countReasoningItems(out); got != 0 || strings.Contains(out, "foreign") {
		t.Fatalf("foreign detail replayed: %s", out)
	}
}

func TestChatCarrierItemsSelection(t *testing.T) {
	item := func(id, cipher string) map[string]any {
		return map[string]any{"type": "reasoning", "id": id, "encrypted_content": cipher, "summary": []any{}}
	}
	detail := func(id, cipher string) map[string]any {
		return map[string]any{"type": "reasoning", "id": id, "encrypted_content": cipher, "summary": []any{}}
	}
	a, b := item("rs_a", "cipher-a"), item("rs_b", "cipher-b")

	if got := chatCarrierItems(nil, []map[string]any{a}); len(got) != 1 || got[0]["id"] != "rs_a" {
		t.Fatalf("details-only = %v", got)
	}
	if got := chatCarrierItems([]map[string]any{a}, nil); len(got) != 1 || got[0]["id"] != "rs_a" {
		t.Fatalf("native-only = %v", got)
	}
	if got := chatCarrierItems([]map[string]any{a, b}, []map[string]any{detail("rs_b", "cipher-b"), detail("rs_a", "cipher-a")}); len(got) != 2 || got[0]["id"] != "rs_a" {
		t.Fatalf("native covers details must keep native order: %v", got)
	}
	if got := chatCarrierItems([]map[string]any{a}, []map[string]any{detail("rs_b", "cipher-b"), detail("rs_a", "cipher-a")}); len(got) != 2 || got[0]["id"] != "rs_b" {
		t.Fatalf("details covering native must keep details order: %v", got)
	}
	if got := chatCarrierItems([]map[string]any{a}, []map[string]any{detail("rs_b", "cipher-b")}); len(got) != 1 || got[0]["id"] != "rs_a" {
		t.Fatalf("tie must prefer native: %v", got)
	}
}

// translateChatReasoningHistory sends one Chat assistant turn carrying the
// given reasoning_details and native reasoning to a Responses upstream.
func translateChatReasoningHistory(t *testing.T, details []any, native []any) string {
	t.Helper()
	message := map[string]any{"role": "assistant", "content": "answer"}
	if details != nil {
		message["reasoning_details"] = details
	}
	if native != nil {
		message["reasoning"] = native
	}
	body, err := json.Marshal(map[string]any{
		"model": "example",
		"messages": []any{
			map[string]any{"role": "user", "content": "hi"},
			message,
			map[string]any{"role": "user", "content": "continue"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := TranslateRequest(ChatCompletions, Responses, body)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func countReasoningItems(out string) int {
	return strings.Count(out, `"type":"reasoning"`)
}

// A Chat response's assistant message, returned verbatim as history, must
// replay the same Responses reasoning item exactly once.
func TestChatResponseMessageReplaysOnceAsHistory(t *testing.T) {
	chat, err := TranslateResponse(ChatCompletions, Responses, json.RawMessage(responsesReasoningOutput))
	if err != nil {
		t.Fatal(err)
	}
	var out struct {
		Choices []struct {
			Message map[string]any `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(chat, &out); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(map[string]any{
		"model": "example",
		"messages": []any{
			map[string]any{"role": "user", "content": "hi"},
			out.Choices[0].Message,
			map[string]any{"role": "user", "content": "continue"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := TranslateRequest(ChatCompletions, Responses, body)
	if err != nil {
		t.Fatal(err)
	}
	if got := countReasoningItems(string(raw)); got != 1 {
		t.Fatalf("round trip replayed %d reasoning items: %s", got, raw)
	}
	if !strings.Contains(string(raw), `"encrypted_content":"test-ciphertext"`) {
		t.Fatalf("ciphertext lost in round trip: %s", raw)
	}
}
