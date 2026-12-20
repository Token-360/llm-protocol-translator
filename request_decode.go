package protocolbridge

import (
	"errors"
	"fmt"
	"strings"
)

func decodeConversation(source Protocol, body map[string]any) (conversation, error) {
	switch source {
	case ChatCompletions, Responses:
		return decodeOpenAIConversation(source, body)
	case Messages:
		return decodeMessagesConversation(body)
	case GenerateContent:
		return decodeGeminiConversation(body)
	}
	return conversation{}, errors.New("unknown source protocol")
}

func decodeOpenAIConversation(source Protocol, body map[string]any) (conversation, error) {
	var c conversation
	c.model, c.stream = str(body["model"]), body["stream"]
	c.temperature, c.topP = body["temperature"], body["top_p"]
	controls, err := decodeOpenAIControls(body)
	if err != nil {
		return c, err
	}
	c.openAIControls = controls
	if source == ChatCompletions {
		if err := checkFields(body, "model", "messages", "stream", "stream_options", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop", "tools", "tool_choice", "n", "frequency_penalty", "presence_penalty", "top_k", "seed", "response_format", "reasoning_effort", "reasoning", "parallel_tool_calls", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention"); err != nil {
			return c, err
		}
		c.frequencyPenalty, c.presencePenalty = body["frequency_penalty"], body["presence_penalty"]
		c.topK, c.seed = body["top_k"], body["seed"]
		if n := body["n"]; n != nil {
			if value, ok := number(n); !ok || value != 1 {
				return c, errors.New("only one completion is supported")
			}
		}
		if body["max_tokens"] != nil && body["max_completion_tokens"] != nil {
			return c, errors.New("conflicting output token limits")
		}
		c.maxTokens = body["max_completion_tokens"]
		if c.maxTokens == nil {
			c.maxTokens = body["max_tokens"]
		}
		switch raw := body["stop"].(type) {
		case nil:
		case string:
			c.stops = []any{raw}
		case []any:
			c.stops = raw
		default:
			return c, errors.New("invalid stop sequence")
		}
	} else {
		if err := checkFields(body, "model", "input", "instructions", "stream", "max_output_tokens", "temperature", "top_p", "tools", "tool_choice", "store", "text", "reasoning", "parallel_tool_calls", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention"); err != nil {
			return c, err
		}
		if value, exists := body["store"]; exists && value != false {
			return c, errors.New("stateful Responses cannot be translated")
		}
		c.maxTokens = body["max_output_tokens"]
		if instructions := body["instructions"]; instructions != nil {
			if _, ok := instructions.(string); !ok {
				return c, errors.New("instructions must be text")
			}
			c.turns = append(c.turns, turn{role: "developer", blocks: []block{{kind: "text", text: str(instructions)}}})
		}
	}
	history := body["messages"]
	if source == Responses {
		history = body["input"]
	}
	if text, ok := history.(string); ok && source == Responses {
		history = []any{map[string]any{"role": "user", "content": text}}
	}
	items, err := requireList(history, "conversation")
	if err != nil {
		return c, err
	}
	for _, item := range items {
		if item := object(item); source == Responses && item["type"] == "reasoning" {
			if _, _, ok := DecodeResponsesGeminiSignature(str(item["encrypted_content"])); !ok && item["encrypted_content"] == nil && item["summary"] != nil {
				// A summary is a display artifact, not opaque continuation state.
				continue
			}
			var err error
			c.turns, err = appendResponsesReplay(c.turns, item)
			if err != nil {
				return c, err
			}
			continue
		}
		t, err := decodeOpenAITurn(source, object(item))
		if err != nil {
			return c, err
		}
		c.turns = append(c.turns, t)
	}
	if body["tools"] != nil {
		tools, err := requireList(body["tools"], "tools")
		if err != nil {
			return c, err
		}
		for _, raw := range tools {
			def := object(raw)
			if str(def["type"]) != "function" {
				return c, errors.New("only custom function tools can be translated")
			}
			if source == ChatCompletions {
				def = object(def["function"])
			}
			if err := checkFields(def, "type", "name", "description", "parameters", "strict"); err != nil {
				return c, err
			}
			if def["strict"] != nil && def["strict"] != false {
				return c, errors.New("strict tool constraints are not portable")
			}
			schema := object(def["parameters"])
			if def["parameters"] == nil {
				schema = map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false}
			}
			c.tools = append(c.tools, tool{str(def["name"]), str(def["description"]), schema})
		}
	}
	mode, name := str(body["tool_choice"]), ""
	if choice := object(body["tool_choice"]); choice != nil {
		if str(choice["type"]) != "function" {
			return c, errors.New("unsupported OpenAI tool choice")
		}
		mode, name = "named", str(choice["name"])
		if source == ChatCompletions {
			name = str(object(choice["function"])["name"])
		}
	} else if body["tool_choice"] != nil && mode == "" {
		return c, errors.New("invalid OpenAI tool choice")
	}
	c.choice, c.toolName, err = normalizedChoice(mode, name)
	return c, err
}

func decodeOpenAITurn(source Protocol, item map[string]any) (turn, error) {
	switch source {
	case Responses:
		switch str(item["type"]) {
		case "function_call":
			b, err := decodeOpenAIToolCall(item, true)
			return turn{role: "assistant", blocks: []block{b}}, err
		case "function_call_output":
			b, err := openAIToolResult(item["output"], str(item["call_id"]))
			return turn{role: "user", blocks: []block{b}}, err
		case "", "message":
		default:
			return turn{}, fmt.Errorf("unsupported Responses input item %q", str(item["type"]))
		}
	}
	role := str(item["role"])
	if source == ChatCompletions && role == "tool" {
		b, err := openAIToolResult(item["content"], str(item["tool_call_id"]))
		return turn{role: "user", blocks: []block{b}}, err
	}
	switch role {
	case "user", "assistant", "system", "developer":
	default:
		return turn{}, fmt.Errorf("unsupported role %q", role)
	}
	t := turn{role: role}
	if content := item["content"]; content != nil {
		parts, err := decodeOpenAIContent(content)
		if err != nil {
			return t, err
		}
		t.blocks = append(t.blocks, parts...)
	}
	if source == ChatCompletions {
		if err := restoreChatReasoning(&t, item); err != nil {
			return t, err
		}
		if summary := item["reasoning_content"]; summary != nil {
			if _, ok := summary.(string); !ok {
				return t, errors.New("Chat reasoning_content must be text")
			}
		}
	}
	if item["refusal"] != nil && str(item["refusal"]) != "" {
		return t, errors.New("refusal history has no common request representation")
	}
	if rawCalls := item["tool_calls"]; rawCalls != nil {
		if role != "assistant" || source != ChatCompletions {
			return t, errors.New("tool_calls require a Chat assistant turn")
		}
		calls, err := requireList(rawCalls, "tool_calls")
		if err != nil {
			return t, err
		}
		for _, raw := range calls {
			b, err := decodeOpenAIToolCall(object(raw), false)
			if err != nil {
				return t, err
			}
			t.blocks = append(t.blocks, b)
		}
	}
	if item["name"] != nil || item["function_call"] != nil || item["audio"] != nil {
		return t, errors.New("unsupported message extension")
	}
	if len(t.blocks) == 0 {
		return t, errors.New("message has no supported content")
	}
	return t, nil
}

func decodeOpenAIContent(content any) ([]block, error) {
	if text, ok := content.(string); ok {
		return []block{{kind: "text", text: text}}, nil
	}
	items, err := requireList(content, "content")
	if err != nil {
		return nil, err
	}
	parts := make([]block, 0, len(items))
	for _, item := range items {
		p := object(item)
		switch str(p["type"]) {
		case "text", "input_text", "output_text":
			text, ok := p["text"].(string)
			if !ok {
				return nil, errors.New("missing text content")
			}
			parts = append(parts, block{kind: "text", text: text})
		case "input_image", "image_url":
			image := p
			if p["type"] == "image_url" {
				image = object(p["image_url"])
			}
			if image["detail"] != nil && image["detail"] != "auto" {
				return nil, errors.New("image detail levels are not portable")
			}
			url := str(image["image_url"])
			if url == "" {
				url = str(image["url"])
			}
			b, err := imageBlock(url)
			if err != nil {
				return nil, err
			}
			parts = append(parts, b)
		default:
			return nil, fmt.Errorf("unsupported OpenAI content type %q", str(p["type"]))
		}
	}
	return parts, nil
}

func openAIToolResult(value any, id string) (block, error) {
	if id == "" {
		return block{}, errors.New("tool result requires a tool call ID")
	}
	var result string
	switch v := value.(type) {
	case string:
		result = v
	case []any:
		var text strings.Builder
		for _, part := range v {
			p := object(part)
			t := str(p["type"])
			if t != "input_text" && t != "text" {
				return block{}, errors.New("tool result must be text")
			}
			data, ok := p["text"].(string)
			if !ok {
				return block{}, errors.New("tool result must be text")
			}
			text.WriteString(data)
		}
		result = text.String()
	default:
		return block{}, errors.New("tool result must be text")
	}
	return block{kind: "result", id: id, result: map[string]any{"output": result}}, nil
}

func decodeOpenAIToolCall(raw map[string]any, responses bool) (block, error) {
	id := str(raw["id"])
	fn := object(raw["function"])
	if responses {
		id = str(raw["call_id"])
		fn = raw
	} else if raw["type"] != "function" {
		return block{}, errors.New("unsupported Chat tool call")
	}
	name := str(fn["name"])
	if id == "" || name == "" {
		return block{}, errors.New("tool call requires an ID and name")
	}
	args, err := parseObjectJSON(fn["arguments"])
	if err != nil {
		return block{}, err
	}
	b := block{kind: "tool", id: id, name: name, args: args}
	if !responses {
		google := object(object(raw["extra_content"])["google"])
		signature := google["thought_signature"]
		if signature == nil {
			signature = google["thoughtSignature"]
		}
		if signature != nil {
			var ok bool
			b.signature, ok = signature.(string)
			if !ok || b.signature == "" {
				return block{}, errors.New("invalid Gemini tool signature in Chat history")
			}
			if replay, encoded := DecodeToolID(id); encoded && replay.Signature != b.signature {
				return block{}, errors.New("conflicting Gemini tool signatures")
			}
			b.geminiID = true
		}
	}
	return b, nil
}
