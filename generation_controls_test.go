package protocolbridge

import (
	"encoding/json"
	"testing"
)

func TestTranslateGenerationControls(t *testing.T) {
	const schema = `{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}`
	cases := []struct {
		name           string
		client, target Protocol
		body           string
		path           []string
		want           string
	}{
		{"Chat JSON mode", ChatCompletions, GenerateContent, `{"messages":[{"role":"user","content":"JSON"}],"response_format":{"type":"json_object"}}`, []string{"generationConfig", "responseMimeType"}, `"application/json"`},
		{"Chat structured output", ChatCompletions, Responses, `{"messages":[{"role":"user","content":"JSON"}],"response_format":{"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":` + schema + `}}}`, []string{"text", "format", "schema"}, schema},
		{"Responses structured output", Responses, GenerateContent, `{"input":"JSON","text":{"format":{"type":"json_schema","name":"result","strict":true,"schema":` + schema + `}}}`, []string{"generationConfig", "responseJsonSchema"}, schema},
		{"Gemini structured output", GenerateContent, Messages, `{"contents":[{"parts":[{"text":"JSON"}]}],"generationConfig":{"responseMimeType":"application/json","responseJsonSchema":` + schema + `}}`, []string{"output_config", "format", "schema"}, schema},
		{"Messages structured output", Messages, GenerateContent, `{"messages":[{"role":"user","content":"JSON"}],"max_tokens":4096,"output_config":{"format":{"type":"json_schema","schema":` + schema + `}}}`, []string{"generationConfig", "responseJsonSchema"}, schema},
		{"Chat reasoning effort", ChatCompletions, GenerateContent, `{"messages":[{"role":"user","content":"OK"}],"reasoning":{"effort":"high","exclude":true}}`, []string{"generationConfig", "thinkingConfig"}, `{"thinkingLevel":"HIGH","includeThoughts":false}`},
		{"Chat reasoning to Responses", ChatCompletions, Responses, `{"messages":[{"role":"user","content":"OK"}],"reasoning_effort":"high"}`, []string{"reasoning"}, `{"effort":"high"}`},
		{"Messages adaptive thinking", Messages, GenerateContent, `{"messages":[{"role":"user","content":"OK"}],"max_tokens":4096,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}`, []string{"generationConfig", "thinkingConfig"}, `{"thinkingLevel":"HIGH","includeThoughts":true}`},
		{"Messages thinking budget", Messages, GenerateContent, `{"messages":[{"role":"user","content":"OK"}],"max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1024}}`, []string{"generationConfig", "thinkingConfig"}, `{"thinkingBudget":1024,"includeThoughts":true}`},
		{"Responses reasoning", Responses, GenerateContent, `{"input":"OK","reasoning":{"effort":"high","summary":"auto"}}`, []string{"generationConfig", "thinkingConfig"}, `{"thinkingLevel":"HIGH","includeThoughts":true}`},
		{"Combined format and thinking", Responses, Messages, `{"input":"JSON","max_output_tokens":4096,"reasoning":{"effort":"high"},"text":{"format":{"type":"json_schema","name":"result","strict":true,"schema":` + schema + `}}}`, []string{"output_config"}, `{"effort":"high","format":{"type":"json_schema","schema":` + schema + `}}`},
	}
	stream := true
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, failOpen := range []bool{false, true} {
				raw, err := TranslateRequestWithOptions(tc.client, tc.target, json.RawMessage(tc.body), RequestOptions{
					Model: "example", Stream: &stream, DropUnsupportedParameters: failOpen, DefaultMaxOutputTokens: 4096,
				})
				if err != nil {
					t.Fatal(err)
				}
				wire, err := decodeObject(raw)
				if err != nil {
					t.Fatal(err)
				}
				var got any = wire
				for _, key := range tc.path {
					got = object(got)[key]
				}
				var expected any
				if err := json.Unmarshal([]byte(tc.want), &expected); err != nil {
					t.Fatal(err)
				}
				gotJSON, _ := json.Marshal(got)
				wantJSON, _ := json.Marshal(expected)
				if string(gotJSON) != string(wantJSON) {
					t.Fatalf("wire %v = %s, want %s", tc.path, gotJSON, wantJSON)
				}
				if tc.target != GenerateContent && wire["stream"] != true {
					t.Fatal("upstream streaming disabled")
				}
			}
		})
	}
}

func TestGenerationControlsRejectLossOrMalformedValues(t *testing.T) {
	for _, tc := range []struct {
		client, target Protocol
		body           string
	}{
		{Responses, GenerateContent, `{"input":"JSON","text":{"format":{"type":"json_schema","name":"a","schema":"bad"}}}`},
		{ChatCompletions, GenerateContent, `{"messages":[{"role":"user","content":"OK"}],"reasoning_effort":"high","reasoning":{"effort":"low"}}`},
		{Messages, GenerateContent, `{"messages":[{"role":"user","content":"OK"}],"max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":1024}}`},
		{Messages, Responses, `{"messages":[{"role":"user","content":"OK"}],"max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1024}}`},
		{ChatCompletions, Messages, `{"messages":[{"role":"user","content":"JSON"}],"max_completion_tokens":4096,"response_format":{"type":"json_object"}}`},
		{GenerateContent, Responses, `{"contents":[{"parts":[{"text":"OK"}]}],"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH","thinkingBudget":2048}}}`},
	} {
		for _, failOpen := range []bool{false, true} {
			if _, err := TranslateRequestWithOptions(tc.client, tc.target, json.RawMessage(tc.body), RequestOptions{Model: "example", DropUnsupportedParameters: failOpen}); err == nil {
				t.Errorf("accepted invalid or lossy request %s", tc.body)
			}
		}
	}
}
