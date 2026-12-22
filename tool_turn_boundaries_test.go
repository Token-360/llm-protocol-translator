package protocolbridge

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

var toolTurnRequests = map[Protocol]string{
	ChatCompletions: `{"model":"demo","max_tokens":80,"messages":[
		{"role":"user","content":"Look up both items."},
		{"role":"assistant","content":"Checking.","tool_calls":[
			{"type":"function","id":"call_a","function":{"name":"lookup","arguments":"{}"}},
			{"type":"function","id":"call_b","function":{"name":"lookup","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call_a","content":"blue"},
		{"role":"tool","tool_call_id":"call_b","content":"green"},
		{"role":"user","content":"Use both results."}]}`,
	Messages: `{"model":"demo","max_tokens":80,"messages":[
		{"role":"user","content":"Look up both items."},
		{"role":"assistant","content":[
			{"type":"tool_use","id":"call_a","name":"lookup","input":{}},
			{"type":"text","text":"Checking."},
			{"type":"tool_use","id":"call_b","name":"lookup","input":{}}]},
		{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"call_a","content":"blue"},
			{"type":"tool_result","tool_use_id":"call_b","content":"green"},
			{"type":"text","text":"Use both results."}]}]}`,
	Responses: `{"model":"demo","max_output_tokens":80,"input":[
		{"role":"user","content":"Look up both items."},
		{"type":"function_call","call_id":"call_a","name":"lookup","arguments":"{}"},
		{"role":"assistant","content":"Checking."},
		{"type":"function_call","call_id":"call_b","name":"lookup","arguments":"{}"},
		{"type":"function_call_output","call_id":"call_a","output":"blue"},
		{"type":"function_call_output","call_id":"call_b","output":"green"},
		{"role":"user","content":"Use both results."}]}`,
	GenerateContent: `{"generationConfig":{"maxOutputTokens":80},"contents":[
		{"role":"user","parts":[{"text":"Look up both items."}]},
		{"role":"model","parts":[
			{"functionCall":{"id":"call_a","name":"lookup","args":{}}},
			{"text":"Checking."},
			{"functionCall":{"id":"call_b","name":"lookup","args":{}}}]},
		{"role":"user","parts":[
			{"functionResponse":{"id":"call_a","name":"lookup","response":{"output":"blue"}}},
			{"functionResponse":{"id":"call_b","name":"lookup","response":{"output":"green"}}}]},
		{"role":"user","parts":[{"text":"Use both results."}]}]}`,
}

func TestToolTurnBoundariesAcrossProtocols(t *testing.T) {
	for _, source := range protocols {
		for _, target := range protocols {
			if source == target {
				continue
			}
			t.Run(string(source)+"_to_"+string(target), func(t *testing.T) {
				raw, err := TranslateRequestWithOptions(source, target, json.RawMessage(toolTurnRequests[source]), RequestOptions{
					Model: "demo", SeparateGeminiToolResults: target == GenerateContent,
				})
				if err != nil {
					t.Fatal(err)
				}
				out, err := decodeObject(raw)
				if err != nil {
					t.Fatal(err)
				}
				switch target {
				case ChatCompletions:
					messages := list(out["messages"])
					requireTurnKinds(t, messages, "role", "user", "assistant", "tool", "tool", "user")
					assistant := object(messages[1])
					calls := list(assistant["tool_calls"])
					requireTurnKinds(t, calls, "id", "call_a", "call_b")
					if object(contentBlocks(assistant["content"])[0])["text"] != "Checking." ||
						object(messages[2])["tool_call_id"] != "call_a" || object(messages[3])["tool_call_id"] != "call_b" ||
						object(messages[4])["content"] != "Use both results." {
						t.Fatalf("Chat tool results or message boundaries changed: %s", raw)
					}
				case Messages:
					messages := list(out["messages"])
					requireTurnKinds(t, messages, "role", "user", "assistant", "user")
					parts := list(object(messages[2])["content"])
					requireTurnKinds(t, parts, "type", "tool_result", "tool_result", "text")
					if object(parts[0])["tool_use_id"] != "call_a" || object(parts[1])["tool_use_id"] != "call_b" || object(parts[2])["text"] != "Use both results." {
						t.Fatalf("Messages tool results or order changed: %s", raw)
					}
				case Responses:
					input := list(out["input"])
					if len(input) < 3 {
						t.Fatalf("Responses input is incomplete: %s", raw)
					}
					last := input[len(input)-3:]
					requireTurnKinds(t, last, "type", "function_call_output", "function_call_output", "message")
					followup := object(last[2])
					if object(last[0])["call_id"] != "call_a" || object(last[1])["call_id"] != "call_b" ||
						followup["role"] != "user" || object(list(followup["content"])[0])["text"] != "Use both results." {
						t.Fatalf("Responses tool results or order changed: %s", raw)
					}
				case GenerateContent:
					assertGeminiToolTurnBoundary(t, out)
				}
			})
		}
	}
}

func TestLegacyMessagesToGeminiToolTurnBoundary(t *testing.T) {
	in, err := decodeObject(json.RawMessage(toolTurnRequests[Messages]))
	if err != nil {
		t.Fatal(err)
	}
	out, err := MessagesToGenerateContentWithToolResultSeparation(in, true)
	if err != nil {
		t.Fatal(err)
	}
	assertGeminiToolTurnBoundary(t, out)
}

func TestGeminiDefaultKeepsAlternatingContents(t *testing.T) {
	raw, err := TranslateRequest(ChatCompletions, GenerateContent, json.RawMessage(toolTurnRequests[ChatCompletions]))
	if err != nil {
		t.Fatal(err)
	}
	out, err := decodeObject(raw)
	if err != nil {
		t.Fatal(err)
	}
	contents := list(out["contents"])
	requireTurnKinds(t, contents, "role", "user", "model", "user")
	if parts := list(object(contents[2])["parts"]); len(parts) != 3 || object(parts[2])["text"] != "Use both results." {
		t.Fatalf("Gemini default did not preserve the original format: %s", raw)
	}
}

func TestMessagesRejectsToolResultAfterFollowup(t *testing.T) {
	raw := strings.Replace(toolTurnRequests[ChatCompletions],
		`{"role":"tool","tool_call_id":"call_b","content":"green"},`, "", 1)
	raw = strings.Replace(raw, `{"role":"user","content":"Use both results."}`,
		`{"role":"user","content":"Use both results."},{"role":"tool","tool_call_id":"call_b","content":"green"}`, 1)
	_, err := TranslateRequest(ChatCompletions, Messages, json.RawMessage(raw))
	if err == nil || !strings.Contains(err.Error(), "tool results must precede") {
		t.Fatalf("expected an error for a result after user input, got %v", err)
	}
}

func assertGeminiToolTurnBoundary(t *testing.T, out map[string]any) {
	t.Helper()
	contents := list(out["contents"])
	requireTurnKinds(t, contents, "role", "user", "model", "user", "user")
	results := list(object(contents[2])["parts"])
	followup := list(object(contents[3])["parts"])
	if len(results) != 2 || len(followup) != 1 ||
		object(object(results[0])["functionResponse"])["id"] != "call_a" ||
		object(object(results[1])["functionResponse"])["id"] != "call_b" ||
		object(followup[0])["text"] != "Use both results." {
		t.Fatalf("Gemini tool results or order changed: %#v", contents)
	}
}

func requireTurnKinds(t *testing.T, items []any, field string, want ...string) {
	t.Helper()
	got := make([]string, 0, len(items))
	for _, item := range items {
		got = append(got, str(object(item)[field]))
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s = %v, want %v", field, got, want)
	}
}
