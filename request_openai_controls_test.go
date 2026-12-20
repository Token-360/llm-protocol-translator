package protocolbridge

import (
	"strings"
	"testing"
)

const openAIControlsJSON = `"parallel_tool_calls":false,"user":"u-1","safety_identifier":"s-1",
	"prompt_cache_key":"k-1","prompt_cache_retention":"24h"`

func TestSharedOpenAIControlsPassBetweenChatAndResponses(t *testing.T) {
	for _, tc := range []struct {
		source, target Protocol
		request        string
	}{
		{ChatCompletions, Responses, `{"model":"m","messages":[{"role":"user","content":"hi"}],` + openAIControlsJSON + `}`},
		{Responses, ChatCompletions, `{"model":"m","input":"hi","store":false,` + openAIControlsJSON + `}`},
	} {
		t.Run(string(tc.source)+"->"+string(tc.target), func(t *testing.T) {
			wire, err := TranslateRequest(tc.source, tc.target, []byte(tc.request))
			if err != nil {
				t.Fatal(err)
			}
			out, err := decodeObject(wire)
			if err != nil {
				t.Fatal(err)
			}
			want := map[string]any{"parallel_tool_calls": false, "user": "u-1", "safety_identifier": "s-1",
				"prompt_cache_key": "k-1", "prompt_cache_retention": "24h"}
			for name, value := range want {
				if out[name] != value {
					t.Fatalf("%s = %v, want %v: %s", name, out[name], value, wire)
				}
			}
		})
	}
}

func TestSharedOpenAIControlsRejectedOrDroppedForOtherTargets(t *testing.T) {
	request := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],` + openAIControlsJSON + `}`)
	opts := RequestOptions{DefaultMaxOutputTokens: 64}
	for _, target := range []Protocol{Messages, GenerateContent} {
		t.Run(string(target), func(t *testing.T) {
			if _, err := TranslateRequestWithOptions(ChatCompletions, target, request, opts); err == nil {
				t.Fatal("strict translation accepted controls the target cannot express")
			}
			drop := opts
			drop.DropUnsupportedParameters = true
			wire, err := TranslateRequestWithOptions(ChatCompletions, target, request, drop)
			if err != nil {
				t.Fatal(err)
			}
			out, err := decodeObject(wire)
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range sharedOpenAIControls {
				if _, exists := out[name]; exists {
					t.Fatalf("%s reached target: %s", name, wire)
				}
			}
			if strings.Contains(string(wire), "u-1") || strings.Contains(string(wire), "k-1") {
				t.Fatalf("control values reached target: %s", wire)
			}
		})
	}
}

func TestSharedOpenAIControlsValidateTypes(t *testing.T) {
	for _, field := range []string{`"parallel_tool_calls":"yes"`, `"user":7`, `"prompt_cache_key":true`} {
		request := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],` + field + `}`)
		if _, err := TranslateRequest(ChatCompletions, Responses, request); err == nil {
			t.Fatalf("accepted invalid %s", field)
		}
	}
}
