package protocolbridge

import (
	"strings"
	"testing"
)

func TestHistoricalBadRequestCompatibility(t *testing.T) {
	const chat = `"model":"m","messages":[{"role":"user","content":"hello"}],`
	const responses = `"model":"m","input":"hello",`
	const messages = `"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hello"}],`
	for _, tc := range []struct {
		name           string
		source, target Protocol
		body           string
		wantError      string
		want, absent   string
	}{
		{
			name: "Responses requests reasoning replay metadata", source: Responses, target: GenerateContent,
			body: `{` + responses + `"store":false,"include":["reasoning.encrypted_content"],"max_output_tokens":64}`,
			want: `"maxOutputTokens":64`, absent: `"include"`,
		},
		{
			name: "Responses include unsupported hosted artifact", source: Responses, target: GenerateContent,
			body:      `{` + responses + `"include":["reasoning.encrypted_content","web_search_call.action.sources"]}`,
			wantError: "unsupported Responses include",
		},
		{
			name: "Responses include has wrong shape", source: Responses, target: GenerateContent,
			body:      `{` + responses + `"include":"reasoning.encrypted_content"}`,
			wantError: "include must be an array",
		},
		{
			name: "no tools with Chat none", source: ChatCompletions, target: Messages,
			body: `{` + chat + `"tool_choice":"none"}`, absent: `"tool_choice"`,
		},
		{
			name: "no tools with empty Responses auto", source: Responses, target: GenerateContent,
			body: `{` + responses + `"tools":[],"tool_choice":"auto"}`, absent: `"toolConfig"`,
		},
		{
			name: "Messages text-only requests do not send empty Gemini tool config", source: Messages, target: GenerateContent,
			body: `{` + messages + `"tool_choice":{"type":"none"},"service_tier":"auto"}`, absent: `"toolConfig"`,
		},
		{
			name: "OpenAI no-argument function omits parameters", source: ChatCompletions, target: GenerateContent,
			body: `{` + chat + `"tools":[{"type":"function","function":{"name":"lookup"}}]}`,
			want: `"parametersJsonSchema":{"additionalProperties":false,"properties":{},"type":"object"}`,
		},
		{
			name: "OpenAI malformed function parameters remain invalid", source: ChatCompletions, target: Messages,
			body:      `{` + chat + `"tools":[{"type":"function","function":{"name":"lookup","parameters":[]}}]}`,
			wantError: "object schemas",
		},
		{
			name: "required Chat tool without declaration", source: ChatCompletions, target: Messages,
			body: `{` + chat + `"tool_choice":"required"}`, wantError: "requires at least one tool",
		},
		{
			name: "Gemini malformed function calling config stays invalid", source: GenerateContent, target: Responses,
			body:      `{"contents":[{"role":"user","parts":[{"text":"hello"}]}],"toolConfig":{"functionCallingConfig":"ANY"}}`,
			wantError: "functionCallingConfig must be an object",
		},
		{
			name: "required Gemini tool selector must be an array", source: GenerateContent, target: Responses,
			body: `{"contents":[{"role":"user","parts":[{"text":"hello"}]}],"tools":[{"functionDeclarations":[{"name":"one"}]}],
			  "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":"one"}}}`,
			wantError: "allowedFunctionNames must be an array",
		},
		{
			name: "required Gemini tool selector cannot be blank", source: GenerateContent, target: Responses,
			body: `{"contents":[{"role":"user","parts":[{"text":"hello"}]}],"tools":[{"functionDeclarations":[{"name":"one"}]}],
			  "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":[""]}}}`,
			wantError: "allowedFunctionNames must contain non-empty strings",
		},
		{
			name: "Chat optional minimum with maximum retained", source: ChatCompletions, target: GenerateContent,
			body: `{` + chat + `"min_tokens":24,"max_completion_tokens":64}`,
			want: `"maxOutputTokens":64`, absent: `"min_tokens"`,
		},
		{
			name: "invalid maximum with minimum stays invalid", source: ChatCompletions, target: GenerateContent,
			body:      `{` + chat + `"min_tokens":24,"max_completion_tokens":-1}`,
			wantError: "invalid max output tokens",
		},
		{
			name: "conflicting Chat caps stay invalid", source: ChatCompletions, target: Responses,
			body:      `{` + chat + `"max_tokens":16,"max_completion_tokens":64}`,
			wantError: "conflicting output token limits",
		},
		{
			name: "wrong tool name stays invalid", source: ChatCompletions, target: GenerateContent,
			body:      `{` + chat + `"tool_choice":{"type":"function","function":{"name":"missing"}}}`,
			wantError: "must refer to a declared tool",
		},
		{
			name: "declared tool selection and schema bounds", source: ChatCompletions, target: GenerateContent,
			body: `{` + chat + `"tool_choice":{"type":"function","function":{"name":"lookup"}},
			  "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"count":{"type":"integer","minimum":1,"maximum":9}}}}}]}`,
			want: `"allowedFunctionNames":["lookup"]`,
		},
		{
			name: "Responses provider-owned encrypted history stays invalid for Gemini", source: Responses, target: GenerateContent,
			body:      `{"model":"m","input":[{"type":"reasoning","encrypted_content":"foreign-state"},{"role":"user","content":"continue"}]}`,
			wantError: "reasoning",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wire, err := TranslateRequestWithOptions(tc.source, tc.target, []byte(tc.body), RequestOptions{
				Model: "upstream", DefaultMaxOutputTokens: 64, DropUnsupportedParameters: true,
			})
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("want error %q, got %v; wire=%s", tc.wantError, err, wire)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tc.want != "" && !strings.Contains(string(wire), tc.want) {
				t.Fatalf("missing %q in %s", tc.want, wire)
			}
			if tc.absent != "" && strings.Contains(string(wire), tc.absent) {
				t.Fatalf("%q should have been omitted in %s", tc.absent, wire)
			}
		})
	}
}
