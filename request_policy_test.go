package protocolbridge

import (
	"strings"
	"testing"
)

func TestDropUnsupportedParametersMapsLimitsAndKeepsToolSchemas(t *testing.T) {
	request := []byte(`{"model":"test-model","messages":[{"role":"user","content":"hello"}],"max_completion_tokens":64,
		"min_tokens":12,"seed":7,"frequency_penalty":0.4,"presence_penalty":0.2,"top_k":10,
		"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object",
		"properties":{"days":{"type":"integer","minimum":1,"maximum":10}}}}}]}`)
	for _, target := range []Protocol{Messages, GenerateContent, Responses} {
		t.Run(string(target), func(t *testing.T) {
			if _, err := TranslateRequest(ChatCompletions, target, request); err == nil {
				t.Fatal("strict translation unexpectedly accepted optional unsupported fields")
			}
			wire, err := TranslateRequestWithOptions(ChatCompletions, target, request, RequestOptions{DropUnsupportedParameters: true})
			if err != nil {
				t.Fatal(err)
			}
			out, err := decodeObject(wire)
			if err != nil {
				t.Fatal(err)
			}
			converted, err := decodeConversation(target, out)
			if err != nil {
				t.Fatal(err)
			}
			if n, _ := number(converted.maxTokens); n != 64 {
				t.Fatalf("maximum output budget lost: %s", wire)
			}
			if strings.Contains(string(wire), "min_tokens") || (target != GenerateContent && converted.seed != nil) {
				t.Fatalf("unsupported optional controls reached target: %s", wire)
			}
			days := object(object(converted.tools[0].schema["properties"])["days"])
			min, _ := number(days["minimum"])
			max, _ := number(days["maximum"])
			if min != 1 || max != 10 {
				t.Fatalf("tool schema bounds changed: %s", wire)
			}
			frequency, hasFrequency := number(converted.frequencyPenalty)
			presence, hasPresence := number(converted.presencePenalty)
			if target == GenerateContent {
				seed, _ := number(converted.seed)
				if !hasFrequency || frequency != 0.4 || !hasPresence || presence != 0.2 || seed != 7 {
					t.Fatalf("portable penalties not translated: %s", wire)
				}
			} else if hasFrequency || hasPresence {
				t.Fatalf("unsupported penalties reached target: %s", wire)
			}
		})
	}
}

func TestDropUnsupportedParametersKeepsValidationAndNativeBoundary(t *testing.T) {
	opts := RequestOptions{DropUnsupportedParameters: true, DefaultMaxOutputTokens: 64}
	for _, req := range []string{
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"temperature":"invalid","seed":7}`,
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":-1,"min_tokens":10}`,
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":64,"max_completion_tokens":16}`,
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"temperature":1.5,"seed":7}`,
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"max_completon_tokens":64}`,
		`{"model":"m","messages":[{"role":"assistant","content":[{"type":"unknown_object"}]}],"seed":7}`,
	} {
		if _, err := TranslateRequestWithOptions(ChatCompletions, Messages, []byte(req), opts); err == nil {
			t.Fatalf("fail-open masked invalid or unrecognized input: %s", req)
		}
	}
	if _, err := TranslateRequestWithOptions(Responses, ChatCompletions, []byte(`{"model":"m","input":"hi","previous_response_id":"state","top_logprobs":2}`), opts); err == nil {
		t.Fatal("fail-open masked required conversation state")
	}
	if _, err := TranslateRequestWithOptions(ChatCompletions, ChatCompletions, []byte(`{"model":"m","messages":[{"role":"user","content":"hello"}],"temperature":"invalid"}`), opts); err == nil {
		t.Fatal("same-protocol requests must use native forwarding")
	}
}

func TestConditionalDropDoesNotMutateOriginalParameters(t *testing.T) {
	in := map[string]any{"generationConfig": map[string]any{"logprobs": 4, "maxOutputTokens": 64}}
	out := pruneOptionalRequestParameters(GenerateContent, in)
	if object(in["generationConfig"])["logprobs"] != 4 || object(out["generationConfig"])["logprobs"] != nil {
		t.Fatal("a request sent to a different route lost the original control")
	}
}
