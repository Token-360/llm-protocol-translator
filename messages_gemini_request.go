package protocolbridge

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

func object(value any) map[string]any {
	result, _ := value.(map[string]any)
	return result
}

func list(value any) []any {
	result, _ := value.([]any)
	return result
}

func str(value any) string {
	result, _ := value.(string)
	return result
}

func contentBlocks(content any) []any {
	if text, ok := content.(string); ok {
		return []any{map[string]any{"type": "text", "text": text}}
	}
	return list(content)
}

func onlyFields(fields map[string]any, allowed ...string) error {
	for name := range fields {
		found := false
		for _, key := range allowed {
			if name == key {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("field %q is unsupported on this Messages route", name)
		}
	}
	return nil
}

type toolCall struct {
	name string
	id   string
}

func MessagesToGenerateContent(body map[string]any) (map[string]any, error) {
	return MessagesToGenerateContentWithToolResultSeparation(body, false)
}

// MessagesToGenerateContentWithToolResultSeparation translates a legacy
// Messages request and optionally preserves Gemini tool-result boundaries.
func MessagesToGenerateContentWithToolResultSeparation(body map[string]any, separateGeminiToolResults bool) (map[string]any, error) {
	if err := onlyFields(body, "model", "messages", "system", "max_tokens", "temperature", "top_p", "top_k", "tools", "tool_choice", "stream", "metadata", "session_id"); err != nil {
		return nil, err
	}
	if model, exists := body["model"]; exists && str(model) == "" {
		return nil, fmt.Errorf("model must be a nonempty string")
	}
	if stream, exists := body["stream"]; exists {
		if _, ok := stream.(bool); !ok {
			return nil, fmt.Errorf("stream must be a boolean")
		}
	}
	if n, ok := number(body["max_tokens"]); !ok || n < 1 || n != math.Trunc(n) {
		return nil, fmt.Errorf("max_tokens must be a positive integer")
	}
	cfg := map[string]any{"maxOutputTokens": body["max_tokens"]}
	for from, to := range map[string]string{"temperature": "temperature", "top_p": "topP", "top_k": "topK"} {
		if value, exists := body[from]; exists {
			n, ok := number(value)
			if !ok || n < 0 || (from == "top_k" && (n < 1 || n != math.Trunc(n))) || (from != "top_k" && n > 1) {
				return nil, fmt.Errorf("invalid %s", from)
			}
			cfg[to] = value
		}
	}
	out := map[string]any{"generationConfig": cfg}
	if system, ok := body["system"]; ok {
		parts := []any{}
		if contentBlocks(system) == nil {
			return nil, fmt.Errorf("system must be text or an array of text blocks")
		}
		for _, item := range contentBlocks(system) {
			block := object(item)
			if str(block["type"]) != "text" {
				return nil, fmt.Errorf("system must contain text blocks")
			}
			if err := onlyFields(block, "type", "text"); err != nil {
				return nil, err
			}
			parts = append(parts, map[string]any{"text": block["text"]})
		}
		if len(parts) > 0 {
			out["systemInstruction"] = map[string]any{"parts": parts}
		}
	}
	calls := map[string]toolCall{}
	contents := []any{}
	for _, item := range list(body["messages"]) {
		message := object(item)
		if err := onlyFields(message, "role", "content"); err != nil {
			return nil, err
		}
		role := str(message["role"])
		if role != "user" && role != "assistant" {
			return nil, fmt.Errorf("Messages role must be user or assistant")
		}
		parts := []any{}
		for _, item := range contentBlocks(message["content"]) {
			part, err := messagesPart(object(item), role, calls, parts)
			if err != nil {
				return nil, err
			}
			if part != nil {
				parts = append(parts, part)
			}
		}
		if len(parts) == 0 {
			return nil, fmt.Errorf("Messages content must contain a supported block")
		}
		if role == "assistant" {
			role = "model"
		}
		if separateGeminiToolResults {
			contents = appendGeminiContent(contents, role, parts)
		} else {
			contents = appendNativeContent(contents, role, "parts", parts, true)
		}
	}
	if len(contents) == 0 {
		return nil, fmt.Errorf("messages is required")
	}
	out["contents"] = contents
	if err := applyMessagesTools(out, body); err != nil {
		return nil, err
	}
	return out, nil
}

func messagesPart(block map[string]any, role string, calls map[string]toolCall, parts []any) (map[string]any, error) {
	switch str(block["type"]) {
	case "text":
		if err := onlyFields(block, "type", "text"); err != nil {
			return nil, err
		}
		text, ok := block["text"].(string)
		if !ok {
			return nil, fmt.Errorf("text block requires text")
		}
		return map[string]any{"text": text}, nil
	case "image":
		if err := onlyFields(block, "type", "source"); err != nil {
			return nil, err
		}
		source := object(block["source"])
		if str(source["type"]) != "base64" || !strings.HasPrefix(str(source["media_type"]), "image/") || str(source["data"]) == "" {
			return nil, fmt.Errorf("image blocks require a base64 image source")
		}
		return map[string]any{"inlineData": map[string]any{"mimeType": source["media_type"], "data": source["data"]}}, nil
	case "thinking":
		if err := onlyFields(block, "type", "signature", "thinking"); err != nil {
			return nil, err
		}
		kind, signature, ok := DecodeSignature(str(block["signature"]))
		if role != "assistant" || !ok {
			return nil, fmt.Errorf("thinking block cannot be replayed to this Gemini route")
		}
		if kind == "empty_text" {
			return map[string]any{"text": "", "thoughtSignature": signature}, nil
		}
		if kind == "text" {
			if len(parts) == 0 {
				return nil, fmt.Errorf("signed text must follow its text block")
			}
			previous := object(parts[len(parts)-1])
			if previous["text"] == nil || previous["thought"] != nil || previous["thoughtSignature"] != nil {
				return nil, fmt.Errorf("signed text must follow its text block")
			}
			previous["thoughtSignature"] = signature
			return nil, nil
		}
		return map[string]any{"text": str(block["thinking"]), "thought": true, "thoughtSignature": signature}, nil
	case "tool_use":
		if err := onlyFields(block, "type", "id", "name", "input"); err != nil {
			return nil, err
		}
		id, name := str(block["id"]), str(block["name"])
		if _, exists := calls[id]; exists || role != "assistant" || id == "" || name == "" || object(block["input"]) == nil {
			return nil, fmt.Errorf("invalid tool_use block")
		}
		replay, encoded := DecodeToolID(id)
		if !encoded {
			replay.ID = id
		}
		call := map[string]any{"name": name, "args": block["input"]}
		if replay.ID != "" {
			call["id"] = replay.ID
		}
		part := map[string]any{"functionCall": call}
		if replay.Signature != "" {
			part["thoughtSignature"] = replay.Signature
		}
		calls[id] = toolCall{name: name, id: replay.ID}
		return part, nil
	case "tool_result":
		if err := onlyFields(block, "type", "tool_use_id", "content", "is_error"); err != nil {
			return nil, err
		}
		call, exists := calls[str(block["tool_use_id"])]
		if role != "user" || !exists {
			return nil, fmt.Errorf("tool_result must reference an earlier tool_use")
		}
		response := map[string]any{}
		output := []string{}
		resultBlocks := contentBlocks(block["content"])
		if block["content"] != nil && resultBlocks == nil {
			return nil, fmt.Errorf("tool_result content must be text or an array of text blocks")
		}
		if isError, exists := block["is_error"]; exists {
			if _, ok := isError.(bool); !ok {
				return nil, fmt.Errorf("tool_result is_error must be a boolean")
			}
		}
		for _, item := range resultBlocks {
			part := object(item)
			if str(part["type"]) != "text" {
				return nil, fmt.Errorf("tool_result currently supports text content")
			}
			if err := onlyFields(part, "type", "text"); err != nil {
				return nil, err
			}
			text, ok := part["text"].(string)
			if !ok {
				return nil, fmt.Errorf("tool result text block requires text")
			}
			output = append(output, text)
		}
		if block["is_error"] == true {
			response["error"] = strings.Join(output, "\n")
		} else {
			response["output"] = strings.Join(output, "\n")
		}
		fn := map[string]any{"name": call.name, "response": response}
		if call.id != "" {
			fn["id"] = call.id
		}
		return map[string]any{"functionResponse": fn}, nil
	default:
		return nil, fmt.Errorf("unsupported Messages content block %q", str(block["type"]))
	}
}

func applyMessagesTools(out, body map[string]any) error {
	declarations := []any{}
	tools := list(body["tools"])
	if body["tools"] != nil && tools == nil {
		return fmt.Errorf("tools must be an array")
	}
	for _, item := range tools {
		tool := object(item)
		if err := onlyFields(tool, "name", "description", "input_schema", "type"); err != nil {
			return err
		}
		if (tool["type"] != nil && tool["type"] != "custom") || str(tool["name"]) == "" || object(tool["input_schema"]) == nil {
			return fmt.Errorf("tools must contain custom function declarations")
		}
		declaration := map[string]any{"name": tool["name"], "parametersJsonSchema": tool["input_schema"]}
		if tool["description"] != nil {
			declaration["description"] = tool["description"]
		}
		declarations = append(declarations, declaration)
	}
	if len(declarations) > 0 {
		out["tools"] = []any{map[string]any{"functionDeclarations": declarations}}
	}
	if choice := body["tool_choice"]; choice != nil {
		c := object(choice)
		if err := onlyFields(c, "type", "name"); err != nil {
			return err
		}
		cfg := map[string]any{}
		switch str(c["type"]) {
		case "auto":
			cfg["mode"] = "AUTO"
		case "none":
			cfg["mode"] = "NONE"
		case "any":
			cfg["mode"] = "ANY"
		case "tool":
			if str(c["name"]) == "" {
				return fmt.Errorf("named tool_choice requires name")
			}
			cfg["mode"] = "ANY"
			cfg["allowedFunctionNames"] = []any{c["name"]}
		default:
			return fmt.Errorf("unsupported Messages tool_choice")
		}
		out["toolConfig"] = map[string]any{"functionCallingConfig": cfg}
	}
	return nil
}

func number(value any) (float64, bool) {
	switch n := value.(type) {
	case float64:
		return n, !math.IsNaN(n) && !math.IsInf(n, 0)
	case json.Number:
		v, err := n.Float64()
		return v, err == nil && !math.IsNaN(v) && !math.IsInf(v, 0)
	default:
		return 0, false
	}
}
