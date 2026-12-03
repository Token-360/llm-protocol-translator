package protocolbridge

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

var protocols = []Protocol{ChatCompletions, Messages, Responses, GenerateContent}

var requestFixtures = map[Protocol]string{
	ChatCompletions: `{"model":"demo","max_completion_tokens":80,"temperature":0.5,"stream":true,"messages":[
		{"role":"system","content":"Answer succinctly."},{"role":"user","content":"Weather?"},
		{"role":"assistant","content":"Checking.","tool_calls":[{"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}}]},
		{"role":"tool","tool_call_id":"call_weather","content":"Clear"}],
		"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
		"tool_choice":{"type":"function","function":{"name":"weather"}}}`,
	Messages: `{"model":"demo","max_tokens":80,"temperature":0.5,"stream":true,"system":"Answer succinctly.","messages":[
		{"role":"user","content":"Weather?"},{"role":"assistant","content":[{"type":"text","text":"Checking."},{"type":"tool_use","id":"call_weather","name":"weather","input":{"city":"Paris"}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_weather","content":"Clear"}]}],
		"tools":[{"name":"weather","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"weather"}}`,
	Responses: `{"model":"demo","max_output_tokens":80,"temperature":0.5,"store":false,"stream":true,"instructions":"Answer succinctly.","input":[
		{"role":"user","content":[{"type":"input_text","text":"Weather?"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking.","annotations":[]}]},
		{"type":"function_call","call_id":"call_weather","name":"weather","arguments":"{\"city\":\"Paris\"}"},
		{"type":"function_call_output","call_id":"call_weather","output":"Clear"}],
		"tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}],"tool_choice":{"type":"function","name":"weather"}}`,
	GenerateContent: `{"systemInstruction":{"parts":[{"text":"Answer succinctly."}]},"contents":[
		{"role":"user","parts":[{"text":"Weather?"}]},{"role":"model","parts":[{"text":"Checking."},{"functionCall":{"name":"weather","args":{"city":"Paris"},"id":"call_weather"},"thoughtSignature":"opaque=="}]},
		{"role":"user","parts":[{"functionResponse":{"name":"weather","id":"call_weather","response":{"output":"Clear"}}}]}],
		"generationConfig":{"maxOutputTokens":80,"temperature":0.5},
		"tools":[{"functionDeclarations":[{"name":"weather","parametersJsonSchema":{"type":"object"}}]}],
		"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["weather"]}}}`,
}

var responseFixtures = map[Protocol]string{
	ChatCompletions: `{"id":"source","model":"upstream-model","created":123,"choices":[{"index":0,"finish_reason":"tool_calls","message":{
		"role":"assistant","content":"Checking.","tool_calls":[{"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}}]}}],
		"usage":{"prompt_tokens":12,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":3}}}`,
	Messages: `{"id":"source","model":"upstream-model","type":"message","role":"assistant","content":[{"type":"text","text":"Checking."},
		{"type":"tool_use","id":"call_weather","name":"weather","input":{"city":"Paris"}}],"stop_reason":"tool_use","stop_sequence":null,
		"usage":{"input_tokens":9,"cache_read_input_tokens":3,"output_tokens":5}}`,
	Responses: `{"id":"source","model":"upstream-model","created_at":123,"status":"completed","output":[
		{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
		{"type":"function_call","call_id":"call_weather","name":"weather","arguments":"{\"city\":\"Paris\"}"}],
		"usage":{"input_tokens":12,"input_tokens_details":{"cached_tokens":3},"output_tokens":5}}`,
	GenerateContent: `{"responseId":"source","modelVersion":"upstream-model","candidates":[{"index":0,"finishReason":"STOP","content":{"role":"model","parts":[
		{"text":"Checking."},{"functionCall":{"name":"weather","args":{"city":"Paris"},"id":"call_weather"},"thoughtSignature":"opaque=="}]}}],
		"usageMetadata":{"promptTokenCount":12,"cachedContentTokenCount":3,"candidatesTokenCount":5,"totalTokenCount":17}}`,
}

var streamFixtures = map[Protocol][]string{
	ChatCompletions: {
		`{"choices":[{"index":0,"delta":{"role":"assistant","content":"Check"},"finish_reason":null}]}`,
		`{"choices":[{"index":0,"delta":{"content":"ing.","tool_calls":[{"index":0,"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{\"city\":"}}]},"finish_reason":null}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]},"finish_reason":null}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		`{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":3}}}`,
		`[DONE]`,
	},
	Messages: {
		`{"type":"message_start","message":{"content":[],"usage":{"input_tokens":9,"cache_read_input_tokens":3,"output_tokens":0}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Checking."}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_weather","name":"weather","input":{}}}`,
		`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`,
		`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"Paris\"}"}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}`,
		`{"type":"message_stop"}`,
	},
	Responses: {
		`{"type":"response.created","response":{"created_at":123}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","content":[]}}`,
		`{"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}`,
		`{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Checking."}`,
		`{"type":"response.output_text.done","output_index":0,"content_index":0,"text":"Checking."}`,
		`{"type":"response.content_part.done","output_index":0,"content_index":0,"part":{"type":"output_text","text":"Checking."}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"Checking."}]}}`,
		`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","call_id":"call_weather","name":"weather","arguments":""}}`,
		`{"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\"city\":"}`,
		`{"type":"response.function_call_arguments.delta","output_index":1,"delta":"\"Paris\"}"}`,
		`{"type":"response.function_call_arguments.done","output_index":1,"arguments":"{\"city\":\"Paris\"}"}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","call_id":"call_weather","name":"weather","arguments":"{\"city\":\"Paris\"}"}}`,
		`{"type":"response.completed","response":` + responseFixtures[Responses] + `}`,
	},
	GenerateContent: {
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"Check"}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"ing."},{"functionCall":{"name":"weather","args":{"city":"Paris"},"id":"call_weather"},"thoughtSignature":"opaque=="}]},"finishReason":"STOP"}]}`,
		`{"usageMetadata":{"promptTokenCount":12,"cachedContentTokenCount":3,"candidatesTokenCount":5,"totalTokenCount":17}}`,
	},
}

func TestFourProtocolMatrix(t *testing.T) {
	for _, client := range protocols {
		for _, upstream := range protocols {
			if client == upstream {
				continue
			}
			t.Run(string(client)+"_to_"+string(upstream), func(t *testing.T) {
				t.Run("request", func(t *testing.T) { assertRequestConversion(t, client, upstream) })
				t.Run("json", func(t *testing.T) {
					raw, err := TranslateResponseWithOptions(client, upstream, []byte(responseFixtures[upstream]), ResponseOptions{Model: "public-model", ID: "public-id"})
					if err != nil {
						t.Fatal(err)
					}
					assertResponse(t, client, upstream == GenerateContent, raw)
				})
				t.Run("stream", func(t *testing.T) { assertStreamConversion(t, client, upstream) })
			})
		}
	}
}

func assertRequestConversion(t *testing.T, client, upstream Protocol) {
	t.Helper()
	if !Supports(client, upstream) {
		t.Fatal("missing cross protocol registration")
	}
	stream := true
	raw, err := TranslateRequestWithOptions(client, upstream, []byte(requestFixtures[client]), RequestOptions{Model: "routed-model", Stream: &stream})
	if err != nil {
		t.Fatal(err)
	}
	obj, err := decodeObject(raw)
	if err != nil {
		t.Fatal(err)
	}
	converted, err := decodeConversation(upstream, obj)
	if err != nil {
		t.Fatal(err)
	}
	if n, _ := number(converted.maxTokens); n != 80 || converted.toolName != "weather" || len(converted.tools) != 1 {
		t.Fatalf("unexpected request settings: %s", raw)
	}
	if upstream == GenerateContent {
		if obj["stream"] != nil || obj["model"] != nil {
			t.Fatalf("Gemini transport controls in body: %s", raw)
		}
	} else if converted.stream != true || converted.model != "routed-model" {
		t.Fatalf("stream or upstream model missing: %s", raw)
	}
	if upstream == ChatCompletions && object(obj["stream_options"])["include_usage"] != true {
		t.Fatalf("Chat usage was not requested for the upstream stream: %s", raw)
	}
	var kinds []string
	var call, result block
	var texts []string
	for _, turn := range converted.turns {
		for _, b := range turn.blocks {
			kinds = append(kinds, b.kind)
			switch b.kind {
			case "text":
				texts = append(texts, b.text)
			case "tool":
				call = b
			case "result":
				result = b
			}
		}
	}
	if fmt.Sprint(kinds) != "[text text text tool result]" || fmt.Sprint(texts) != "[Answer succinctly. Weather? Checking.]" || call.name != "weather" || call.args["city"] != "Paris" || call.id != result.id || resultString(result.result) != "Clear" {
		t.Fatalf("conversation ordering or tool replay changed: %s", raw)
	}
	if client == GenerateContent {
		_, sig, ok := carriedTool(call.id)
		if !ok || sig != "opaque==" {
			t.Fatalf("Gemini signature lost in outbound history: %s", raw)
		}
		replayed, err := TranslateRequest(upstream, GenerateContent, raw)
		if err != nil {
			t.Fatal(err)
		}
		wire, err := decodeObject(replayed)
		if err != nil {
			t.Fatal(err)
		}
		turns := list(wire["contents"])
		for _, turn := range turns {
			for _, item := range list(object(turn)["parts"]) {
				p := object(item)
				if call := object(p["functionCall"]); call != nil && call["id"] == "call_weather" && p["thoughtSignature"] == "opaque==" {
					return
				}
			}
		}
		t.Fatalf("Gemini upstream did not recover the original call and signature: %s", replayed)
	}
}

func assertResponse(t *testing.T, client Protocol, signedTool bool, raw []byte) {
	t.Helper()
	obj, err := decodeObject(raw)
	if err != nil {
		t.Fatal(err)
	}
	r, err := decodeResponse(client, obj)
	if err != nil {
		t.Fatal(err)
	}
	if r.model != "public-model" || r.id != "public-id" || r.stop != "tool" || r.usage == nil || r.usage.input != 12 || r.usage.output != 5 || r.usage.cacheRead != 3 || len(r.blocks) != 2 {
		t.Fatalf("incomplete translated response: %s", raw)
	}
	text, tool := r.blocks[0], r.blocks[1]
	if text.kind != "text" || text.text != "Checking." || tool.kind != "tool" || tool.name != "weather" || tool.args["city"] != "Paris" {
		t.Fatalf("invalid text or tool output: %s", raw)
	}
	if signedTool {
		id, sig, ok := carriedTool(tool.id)
		if !ok || sig != "opaque==" || id != "call_weather" {
			t.Fatalf("missing Gemini tool replay envelope: %s", raw)
		}
	}
}

func assertStreamConversion(t *testing.T, client, upstream Protocol) {
	t.Helper()
	translator, err := NewStreamTranslator(client, upstream, "public-model", "public-id")
	if err != nil {
		t.Fatal(err)
	}
	var events []Event
	seenBeforeFinish := false
	for i, raw := range streamFixtures[upstream] {
		out, err := translator.Push([]byte(raw))
		if err != nil {
			t.Fatalf("upstream event %d: %v", i, err)
		}
		for _, event := range out {
			if strings.Contains(string(event.Data), "Check") {
				seenBeforeFinish = true
			}
		}
		events = append(events, out...)
	}
	final, err := translator.Finish()
	if err != nil {
		t.Fatal(err)
	}
	events = append(events, final...)
	if !seenBeforeFinish {
		t.Fatal("text was buffered until stream termination")
	}
	last := events[len(events)-1]
	switch client {
	case ChatCompletions:
		if string(last.Data) != "[DONE]" {
			t.Fatal("missing Chat [DONE]")
		}
	case Messages:
		if last.Type != "message_stop" {
			t.Fatalf("incorrect Messages terminal: %s", last.Data)
		}
	case Responses:
		if last.Type != "response.completed" {
			t.Fatalf("incorrect Responses terminal: %s", last.Data)
		}
	case GenerateContent:
		if !strings.Contains(string(last.Data), `"finishReason":"STOP"`) {
			t.Fatalf("incorrect Gemini terminal: %s", last.Data)
		}
	}
	raw, err := translator.ResponseJSON()
	if err != nil {
		t.Fatal(err)
	}
	assertResponse(t, client, upstream == GenerateContent, raw)
	// Feed actual wire events into a second decoder and check that SDK-visible
	// stream structure agrees with the buffered projection.
	roundTrip, err := NewStreamTranslator(upstream, client, "public-model", "public-id")
	if err != nil {
		t.Fatal(err)
	}
	for _, event := range events {
		if _, err := roundTrip.Push(event.Data); err != nil {
			t.Fatalf("could not decode emitted %s event %s: %v", client, event.Data, err)
		}
	}
	if _, err := roundTrip.Finish(); err != nil {
		t.Fatal(err)
	}
	body, err := roundTrip.ResponseJSON()
	if err != nil {
		t.Fatal(err)
	}
	assertResponse(t, upstream, upstream == GenerateContent, body)
}

func TestConversionRejectsUnsupportedFieldsAndIncompleteStreams(t *testing.T) {
	for _, test := range []struct {
		source, target Protocol
		raw            string
	}{
		{Responses, ChatCompletions, `{"input":"hello","previous_response_id":"previous"}`},
		{ChatCompletions, GenerateContent, `{"messages":[{"role":"user","content":"hello"},{"role":"developer","content":"late"}]}`},
		{Messages, Responses, `{"max_tokens":20,"stop_sequences":["stop"],"messages":[{"role":"user","content":"hi"}]}`},
		{ChatCompletions, Messages, `{"messages":[{"role":"user","content":"hi"}]}`},
	} {
		if _, err := TranslateRequest(test.source, test.target, []byte(test.raw)); err == nil {
			t.Errorf("translated unsupported %s → %s", test.source, test.target)
		}
	}
	for _, upstream := range protocols {
		client := ChatCompletions
		if upstream == client {
			client = Messages
		}
		s, err := NewStreamTranslator(client, upstream, "model", "id")
		if err != nil {
			t.Fatal(err)
		}
		partial := streamFixtures[upstream][0]
		if _, err := s.Push(json.RawMessage(partial)); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Finish(); err == nil {
			t.Fatalf("%s accepted a truncated stream", upstream)
		}
		if _, err := s.ResponseJSON(); err == nil {
			t.Fatalf("%s returned buffered success for truncated upstream", upstream)
		}
	}
}
