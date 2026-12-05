package protocolbridge

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestChatBridgePreservesReasoningContinuation(t *testing.T) {
	for _, tc := range []struct {
		upstream Protocol
		frames   []string
		want     string
	}{
		{GenerateContent, []string{
			`{"candidates":[{"content":{"parts":[{"thought":true,"text":"summary","thoughtSignature":"test-thought-signature"}]}}]}`,
			`{"candidates":[{"content":{"parts":[{"text":"repeat "},{"text":"repeat ","thoughtSignature":"test-text-signature"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":2,"thoughtsTokenCount":1,"totalTokenCount":15}}`,
		}, `"text":"repeat ","thoughtSignature":"test-text-signature"`},
		{Messages, []string{
			`{"type":"message_start","message":{"content":[],"usage":{"input_tokens":12,"output_tokens":0}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"summary"}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"test-native-signature"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"answer"}}`,
			`{"type":"content_block_stop","index":1}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`,
			`{"type":"message_stop"}`,
		}, `"signature":"test-native-signature","thinking":"summary","type":"thinking"`},
		{Responses, []string{
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[]}}`,
			`{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"summary"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"test-ciphertext"}}`,
			`{"type":"response.completed","response":{"status":"completed","output":[{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"test-ciphertext"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}}`,
		}, `"encrypted_content":"test-ciphertext","id":"rs_test"`},
	} {
		t.Run(string(tc.upstream), func(t *testing.T) {
			translator, err := NewStreamTranslator(ChatCompletions, tc.upstream, "example", "test")
			if err != nil {
				t.Fatal(err)
			}
			var events []Event
			for _, frame := range tc.frames {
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
			done, replay := 0, 0
			for _, event := range events {
				if string(event.Data) == "[DONE]" {
					done++
				}
				if strings.Contains(string(event.Data), `"reasoning":[`) {
					replay++
				}
			}
			if done != 1 || replay == 0 {
				t.Fatalf("terminal=%d continuation events=%d", done, replay)
			}
			response, err := translator.ResponseJSON()
			if err != nil {
				t.Fatal(err)
			}
			result, err := decodeObject(response)
			if err != nil {
				t.Fatal(err)
			}
			assistant := object(object(list(result["choices"])[0])["message"])
			if assistant["reasoning_content"] != "summary" {
				t.Fatalf("missing displayable summary")
			}
			again, _ := json.Marshal(map[string]any{"model": "example", "max_completion_tokens": 4096,
				"messages": []any{map[string]any{"role": "user", "content": "First"}, assistant, map[string]any{"role": "user", "content": "Continue"}},
			})
			upstream, err := TranslateRequest(ChatCompletions, tc.upstream, again)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(upstream), tc.want) {
				t.Fatalf("continuation modified: %s", upstream)
			}
			if tc.upstream == GenerateContent && !strings.Contains(string(upstream), `{"text":"repeat "},{"text":"repeat ","thoughtSignature":"test-text-signature"}`) {
				t.Fatalf("signature attached to wrong occurrence: %s", upstream)
			}
		})
	}
}
