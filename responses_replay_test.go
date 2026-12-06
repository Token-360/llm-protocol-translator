package protocolbridge

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestGeminiResponsesSignedParts(t *testing.T) {
	frames := []string{
		`{"candidates":[{"content":{"parts":[{"text":"Checking "}]}}]}`,
		`{"candidates":[{"content":{"parts":[{"text":"weather","thoughtSignature":"text=="},{"text":"summary","thought":true,"thoughtSignature":"thought=="},{"text":"","thoughtSignature":"empty=="},{"thoughtSignature":"only=="},{"functionCall":{"name":"weather","args":{"city":"Paris"},"id":"gemini-id"},"thoughtSignature":"tool=="}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2,"thoughtsTokenCount":1}}`,
	}
	stream, err := NewStreamTranslator(Responses, GenerateContent, "public", "resp_test")
	if err != nil {
		t.Fatal(err)
	}
	var events []Event
	for _, frame := range frames {
		chunk, err := stream.Push(json.RawMessage(frame))
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, chunk...)
	}
	terminal, err := stream.Finish()
	if err != nil {
		t.Fatal(err)
	}
	events = append(events, terminal...)
	raw, err := stream.ResponseJSON()
	if err != nil {
		t.Fatal(err)
	}
	response, err := decodeObject(raw)
	if err != nil {
		t.Fatal(err)
	}
	output := list(response["output"])
	var finished []any
	var text, thoughtSummary strings.Builder
	var completed int
	for i, frame := range events {
		event, err := decodeObject(frame.Data)
		if err != nil {
			t.Fatal(err)
		}
		sequence, ok := tokenCount(event["sequence_number"])
		if !ok || sequence != int64(i) {
			t.Fatalf("%s wrong sequence: %s", frame.Type, frame.Data)
		}
		switch frame.Type {
		case "response.output_text.delta":
			text.WriteString(str(event["delta"]))
		case "response.reasoning_summary_text.delta":
			thoughtSummary.WriteString(str(event["delta"]))
		case "response.output_item.done":
			index, ok := tokenCount(event["output_index"])
			if !ok || index != int64(len(finished)) {
				t.Fatalf("incorrect output index: %s", frame.Data)
			}
			finished = append(finished, event["item"])
		case "response.completed":
			completed++
			if !reflect.DeepEqual(event["response"], response) {
				t.Fatalf("terminal SSE response differs from buffered JSON")
			}
		}
	}
	if completed != 1 || text.String() != "Checking weather" || thoughtSummary.String() != "summary" || !reflect.DeepEqual(output, finished) || len(output) != 7 {
		t.Fatalf("unexpected Responses output: %s", raw)
	}

	input := []any{map[string]any{"role": "user", "content": "Find the weather"}}
	input = append(input, output...)
	input = append(input, map[string]any{"type": "function_call_output", "call_id": object(output[6])["call_id"], "output": "Sunny"})
	request, _ := json.Marshal(map[string]any{"model": "public", "input": input, "store": false, "include": []string{"reasoning.encrypted_content"}})
	translated, err := TranslateRequest(Responses, GenerateContent, request)
	if err != nil {
		t.Fatal(err)
	}
	gc, _ := decodeObject(translated)
	contents := list(gc["contents"])
	parts := list(object(contents[1])["parts"])
	frame0, _ := decodeObject(json.RawMessage(frames[0]))
	frame1, _ := decodeObject(json.RawMessage(frames[1]))
	candidateParts := func(frame map[string]any) []any {
		return list(object(object(list(frame["candidates"])[0])["content"])["parts"])
	}
	want := append(candidateParts(frame0), candidateParts(frame1)...)
	if !reflect.DeepEqual(want, parts) {
		t.Fatalf("Gemini replay changed part boundaries or content: %s", translated)
	}
	if result := object(object(list(object(contents[2])["parts"])[0])["functionResponse"]); result["id"] != "gemini-id" || result["name"] != "weather" {
		t.Fatalf("unexpected function result: %#v", result)
	}

	frame1Candidate := object(list(frame1["candidates"])[0])
	object(frame1Candidate["content"])["parts"] = want
	complete, _ := json.Marshal(frame1)
	direct, err := TranslateResponseWithOptions(Responses, GenerateContent, complete, ResponseOptions{Model: "public", ID: "resp_test"})
	if err != nil {
		t.Fatal(err)
	}
	directJSON, _ := decodeObject(direct)
	directOutput := list(directJSON["output"])
	if len(directOutput) != len(output) || !reflect.DeepEqual(directOutput[:6], output[:6]) {
		t.Fatalf("signed JSON parts differ from buffered stream: %s", direct)
	}
}

func TestResponsesReplayRejectsDetachedAndForeignState(t *testing.T) {
	for _, input := range []string{
		`[{"type":"reasoning","summary":[],"encrypted_content":"llmp-gc-responses-v1:text:signature=="}]`,
		`[{"role":"user","content":"wrong role"},{"type":"reasoning","summary":[],"encrypted_content":"llmp-gc-responses-v1:text:signature=="}]`,
		`[{"type":"reasoning","summary":[],"encrypted_content":"foreign-replay"}]`,
	} {
		if _, err := TranslateRequest(Responses, GenerateContent, json.RawMessage(`{"model":"m","input":`+input+`}`)); err == nil {
			t.Fatalf("accepted invalid reasoning replay: %s", input)
		}
	}
}

func TestGeminiUnsignedSummaryBeforeSignedAnswer(t *testing.T) {
	frames := []string{
		`{"candidates":[{"content":{"parts":[{"text":"display summary","thought":true}]}}]}`,
		`{"candidates":[{"content":{"parts":[{"text":"answer","thoughtSignature":"original=="}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"thoughtsTokenCount":1}}`,
	}
	for _, client := range []Protocol{Messages, Responses} {
		t.Run(string(client), func(t *testing.T) {
			stream, err := NewStreamTranslator(client, GenerateContent, "public", "test")
			if err != nil {
				t.Fatal(err)
			}
			for _, frame := range frames {
				if _, err := stream.Push(json.RawMessage(frame)); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := stream.Finish(); err != nil {
				t.Fatal(err)
			}
			wire, err := stream.ResponseJSON()
			if err != nil {
				t.Fatal(err)
			}
			response, err := decodeObject(wire)
			if err != nil {
				t.Fatal(err)
			}
			direct, err := TranslateResponseWithOptions(client, GenerateContent, json.RawMessage(
				`{"candidates":[{"content":{"parts":[{"text":"display summary","thought":true},{"text":"answer","thoughtSignature":"original=="}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"thoughtsTokenCount":1}}`),
				ResponseOptions{Model: "public", ID: "test"})
			if err != nil {
				t.Fatal(err)
			}
			directResponse, err := decodeObject(direct)
			if err != nil {
				t.Fatal(err)
			}
			contentField := "content"
			if client == Responses {
				contentField = "output"
			}
			if !reflect.DeepEqual(directResponse[contentField], response[contentField]) {
				t.Fatalf("direct response and buffered stream differ: %s and %s", direct, wire)
			}

			request := map[string]any{"model": "public"}
			prompt := map[string]any{"role": "user", "content": "test"}
			follow := map[string]any{"role": "user", "content": "continue"}
			if client == Messages {
				if strings.Contains(string(wire), "display summary") {
					t.Fatalf("unsigned summary appeared in a Messages block: %s", wire)
				}
				request["max_tokens"] = 32
				request["messages"] = []any{prompt, map[string]any{"role": "assistant", "content": response["content"]}, follow}
			} else {
				if !strings.Contains(string(wire), "display summary") {
					t.Fatalf("missing Responses summary: %s", wire)
				}
				history := append([]any{prompt}, list(response["output"])...)
				request["input"] = append(history, follow)
			}
			raw, err := json.Marshal(request)
			if err != nil {
				t.Fatal(err)
			}
			replay, err := TranslateRequest(client, GenerateContent, raw)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := decodeObject(replay)
			if err != nil {
				t.Fatal(err)
			}
			parts := list(object(list(decoded["contents"])[1])["parts"])
			want := []any{map[string]any{"text": "answer", "thoughtSignature": "original=="}}
			if !reflect.DeepEqual(parts, want) {
				t.Fatalf("unexpected replay parts: %s", replay)
			}
		})
	}
}
