package protocolbridge

import (
	"encoding/json"
	"strings"
	"testing"
)

const (
	messagesThinkingResponse = `{"id":"msg_test","type":"message","role":"assistant","model":"example","content":[{"type":"thinking","thinking":"plan","signature":"claude-signature"},{"type":"redacted_thinking","data":"claude-redacted"},{"type":"text","text":"answer"}],"stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":3}}`
	geminiSignedResponse     = `{"candidates":[{"content":{"role":"model","parts":[{"text":"plan","thought":true,"thoughtSignature":"thought-sig"},{"text":"answer","thoughtSignature":"text-sig"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":3,"thoughtsTokenCount":1}}`
)

func chatMessageFrom(t *testing.T, upstream Protocol, raw string) map[string]any {
	t.Helper()
	chat, err := TranslateResponse(ChatCompletions, upstream, json.RawMessage(raw))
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
	return out.Choices[0].Message
}

func replayChatMessage(t *testing.T, upstream Protocol, message map[string]any) (string, error) {
	t.Helper()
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
	raw, err := TranslateRequestWithOptions(ChatCompletions, upstream, body, RequestOptions{DefaultMaxOutputTokens: 64})
	return string(raw), err
}

func detailsOf(t *testing.T, message map[string]any) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, raw := range list(message["reasoning_details"]) {
		out = append(out, object(raw))
	}
	return out
}

func TestChatResponseMirrorsClaudeThinking(t *testing.T) {
	details := detailsOf(t, chatMessageFrom(t, Messages, messagesThinkingResponse))
	if len(details) != 2 {
		t.Fatalf("reasoning_details = %v", details)
	}
	if d := details[0]; d["type"] != "reasoning.text" || d["format"] != "anthropic-claude-v1" ||
		d["text"] != "plan" || d["signature"] != "claude-signature" || d["index"] != float64(0) {
		t.Fatalf("thinking detail = %v", d)
	}
	if d := details[1]; d["type"] != "reasoning.encrypted" || d["format"] != "anthropic-claude-v1" ||
		d["data"] != "claude-redacted" || d["index"] != float64(1) {
		t.Fatalf("redacted detail = %v", d)
	}
}

func TestChatResponseMirrorsGeminiSignatures(t *testing.T) {
	details := detailsOf(t, chatMessageFrom(t, GenerateContent, geminiSignedResponse))
	if len(details) != 2 {
		t.Fatalf("reasoning_details = %v", details)
	}
	if d := details[0]; d["type"] != "reasoning.text" || d["format"] != "google-gemini-v1" || d["text"] != "plan" ||
		!strings.HasPrefix(str(d["signature"]), "llmp-gc-chat-v1:") {
		t.Fatalf("thought detail = %v", d)
	}
	if d := details[1]; d["type"] != "reasoning.encrypted" || d["format"] != "google-gemini-v1" ||
		!strings.HasPrefix(str(d["data"]), "llmp-gc-chat-v1:") {
		t.Fatalf("text signature detail = %v", d)
	}
}

func TestChatReasoningDetailsReplayToIssuingProtocol(t *testing.T) {
	for _, tc := range []struct {
		name     string
		upstream Protocol
		response string
		want     []string
	}{
		{"claude", Messages, messagesThinkingResponse, []string{`"signature":"claude-signature"`, `"data":"claude-redacted"`}},
		{"gemini", GenerateContent, geminiSignedResponse, []string{`"thoughtSignature":"thought-sig"`, `"thoughtSignature":"text-sig"`}},
	} {
		message := chatMessageFrom(t, tc.upstream, tc.response)
		detailsOnly := map[string]any{"role": "assistant", "content": message["content"], "reasoning_details": message["reasoning_details"]}
		for variant, history := range map[string]map[string]any{"both": message, "details-only": detailsOnly} {
			t.Run(tc.name+"/"+variant, func(t *testing.T) {
				out, err := replayChatMessage(t, tc.upstream, history)
				if err != nil {
					t.Fatal(err)
				}
				for _, want := range tc.want {
					if strings.Count(out, want) != 1 {
						t.Fatalf("want %s exactly once in %s", want, out)
					}
				}
				if !strings.Contains(out, "answer") {
					t.Fatalf("assistant text lost: %s", out)
				}
			})
		}
	}
}

func TestChatReasoningDetailsDropAcrossProtocols(t *testing.T) {
	for _, tc := range []struct {
		name     string
		source   Protocol
		response string
		upstream Protocol
		leaked   []string
	}{
		{"claude-to-responses", Messages, messagesThinkingResponse, Responses, []string{"claude-signature", "claude-redacted"}},
		{"claude-to-gemini", Messages, messagesThinkingResponse, GenerateContent, []string{"claude-signature", "claude-redacted"}},
		{"gemini-to-messages", GenerateContent, geminiSignedResponse, Messages, []string{"thought-sig", "text-sig"}},
		{"gemini-to-responses", GenerateContent, geminiSignedResponse, Responses, []string{"thought-sig", "text-sig"}},
		{"responses-to-messages", Responses, responsesReasoningOutput, Messages, []string{"test-ciphertext"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			message := chatMessageFrom(t, tc.source, tc.response)
			out, err := replayChatMessage(t, tc.upstream, message)
			if err != nil {
				t.Fatalf("cross-protocol details must not fail: %v", err)
			}
			for _, leaked := range tc.leaked {
				if strings.Contains(out, leaked) {
					t.Fatalf("foreign reasoning %s forwarded: %s", leaked, out)
				}
			}
			if !strings.Contains(out, "answer") {
				t.Fatalf("assistant text lost: %s", out)
			}
		})
	}
}

func TestChatNativeReasoningStaysStrictWithoutDetails(t *testing.T) {
	message := chatMessageFrom(t, Messages, messagesThinkingResponse)
	delete(message, "reasoning_details")
	if _, err := replayChatMessage(t, Responses, message); err == nil {
		t.Fatal("native cross-protocol reasoning must still be rejected")
	}
}

func TestChatReasoningDetailsIgnoreMalformedGeminiPayload(t *testing.T) {
	message := map[string]any{"role": "assistant", "content": "answer", "reasoning_details": []any{
		map[string]any{"type": "reasoning.encrypted", "format": "google-gemini-v1", "data": "llmp-gc-chat-v1:0:99:llmp-gc-responses-v1:text:sig"},
		map[string]any{"type": "reasoning.encrypted", "format": "google-gemini-v1", "data": "raw-provider-signature"},
	}}
	out, err := replayChatMessage(t, GenerateContent, message)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "thoughtSignature") {
		t.Fatalf("malformed Gemini detail replayed: %s", out)
	}
}

func TestChatStreamMirrorsClaudeThinkingInSameFrame(t *testing.T) {
	translator, err := NewStreamTranslator(ChatCompletions, Messages, "example", "test")
	if err != nil {
		t.Fatal(err)
	}
	frames := []string{
		`{"type":"message_start","message":{"content":[],"usage":{"input_tokens":12,"output_tokens":0}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"claude-signature"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"answer"}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`,
		`{"type":"message_stop"}`,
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
	found := 0
	for _, event := range events {
		var chunk struct {
			Choices []struct {
				Delta map[string]any `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal(event.Data, &chunk) != nil || len(chunk.Choices) == 0 {
			continue
		}
		delta := chunk.Choices[0].Delta
		if _, ok := delta["reasoning"]; !ok {
			continue
		}
		details := list(delta["reasoning_details"])
		if len(details) != 1 || object(details[0])["signature"] != "claude-signature" || object(details[0])["format"] != "anthropic-claude-v1" {
			t.Fatalf("frame reasoning_details = %v", delta["reasoning_details"])
		}
		found++
	}
	if found != 1 {
		t.Fatalf("want one reasoning frame, got %d", found)
	}
}
