package protocolbridge

import (
	"errors"
	"fmt"
	"maps"
	"strings"
)

func encodeConversation(target Protocol, c conversation, options RequestOptions) (map[string]any, error) {
	if err := validateTargetControls(c, target); err != nil {
		return nil, err
	}
	if target == ChatCompletions || target == Responses {
		body, err := encodeOpenAIConversation(target, c)
		return body, c.encodeGenerationControls(target, body, err)
	}
	body, err := encodeNativeConversation(target, c, options)
	return body, c.encodeGenerationControls(target, body, err)
}

func encodeOpenAIConversation(target Protocol, c conversation) (map[string]any, error) {
	out := map[string]any{}
	set(out, "model", nonempty(c.model))
	set(out, "stream", c.stream)
	set(out, "temperature", c.temperature)
	set(out, "top_p", c.topP)
	maps.Copy(out, c.openAIControls)
	if target == ChatCompletions {
		if c.stream == true {
			out["stream_options"] = map[string]any{"include_usage": true}
		}
		set(out, "max_completion_tokens", c.maxTokens)
		set(out, "frequency_penalty", c.frequencyPenalty)
		set(out, "presence_penalty", c.presencePenalty)
		set(out, "seed", c.seed)
		if len(c.stops) > 0 {
			out["stop"] = c.stops
		}
	} else {
		out["store"] = false
		set(out, "max_output_tokens", c.maxTokens)
	}
	var items []any
	calls := map[string]string{}
	for _, t := range c.turns {
		var content []any
		flush := func() {
			if len(content) == 0 {
				return
			}
			if target == ChatCompletions {
				if t.role == "assistant" && len(items) > 0 {
					previous := object(items[len(items)-1])
					if previous["role"] == "assistant" && len(list(previous["tool_calls"])) > 0 {
						// Chat keeps the assistant's text and calls together,
						// so the tool messages can immediately follow their calls.
						previous["content"] = append(contentBlocks(previous["content"]), content...)
						content = nil
						return
					}
				}
				msg := map[string]any{"role": t.role, "content": content}
				if len(content) == 1 && object(content[0])["type"] == "text" {
					msg["content"] = object(content[0])["text"]
				}
				items = append(items, msg)
			} else {
				items = append(items, map[string]any{"type": "message", "role": t.role, "content": content})
			}
			content = nil
		}
		for _, b := range t.blocks {
			b, keep := portableReplay(target, b)
			if !keep {
				continue
			}
			switch b.kind {
			case "text":
				if b.signature != "" {
					return nil, errors.New("target protocol cannot preserve a Gemini text signature")
				}
				partType := "text"
				if target == Responses {
					partType = "input_text"
					if t.role == "assistant" {
						partType = "output_text"
					}
				}
				part := map[string]any{"type": partType, "text": b.text}
				if partType == "output_text" {
					part["annotations"] = []any{}
				}
				content = append(content, part)
			case "image":
				if t.role != "user" {
					return nil, errors.New("image input requires a user turn")
				}
				if target == ChatCompletions {
					content = append(content, map[string]any{"type": "image_url", "image_url": map[string]any{"url": imageURI(b)}})
				} else {
					content = append(content, map[string]any{"type": "input_image", "image_url": imageURI(b), "detail": "auto"})
				}
			case "tool":
				if t.role != "assistant" {
					return nil, errors.New("function call requires an assistant turn")
				}
				flush()
				id := b.id
				if b.signature != "" && b.geminiID {
					original, _, _ := carriedTool(b.id)
					id = EncodeToolID(Replay{ID: original, Signature: b.signature, Key: b.id})
				}
				if _, exists := calls[b.id]; exists {
					return nil, errors.New("duplicate tool call ID")
				}
				calls[b.id] = id
				if target == Responses {
					items = append(items, map[string]any{"type": "function_call", "call_id": id, "name": b.name, "arguments": objectJSON(b.args)})
				} else {
					call := map[string]any{"id": id, "type": "function", "function": map[string]any{"name": b.name, "arguments": objectJSON(b.args)}}
					if len(items) > 0 {
						last := object(items[len(items)-1])
						if last["role"] == "assistant" {
							last["tool_calls"] = append(list(last["tool_calls"]), call)
							continue
						}
					}
					items = append(items, map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call}})
				}
			case "result":
				flush()
				id, ok := calls[b.id]
				if !ok {
					return nil, errors.New("tool result references an unknown or completed call")
				}
				delete(calls, b.id)
				result := resultString(b.result)
				if b.failed && b.result["error"] == nil {
					result = objectJSON(map[string]any{"error": result})
				}
				if target == Responses {
					items = append(items, map[string]any{"type": "function_call_output", "call_id": id, "output": result})
				} else {
					items = append(items, map[string]any{"role": "tool", "tool_call_id": id, "content": result})
				}
			case "thought":
				if target == Responses && b.reasoningProtocol == Responses {
					flush()
					items = append(items, b.reasoningItem)
					continue
				}
				return nil, errors.New("target protocol cannot preserve reasoning from a different protocol")
			default:
				return nil, fmt.Errorf("unsupported content %q", b.kind)
			}
		}
		flush()
	}
	if target == ChatCompletions {
		out["messages"] = items
	} else {
		out["input"] = items
	}
	if len(c.tools) > 0 {
		tools := make([]any, 0, len(c.tools))
		for _, t := range c.tools {
			def := map[string]any{"name": t.name, "parameters": t.schema}
			set(def, "description", nonempty(t.description))
			if target == ChatCompletions {
				def = map[string]any{"type": "function", "function": def}
			} else {
				def["type"] = "function"
			}
			tools = append(tools, def)
		}
		out["tools"] = tools
	}
	switch c.choice {
	case "":
	case "named":
		if target == ChatCompletions {
			out["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": c.toolName}}
		} else {
			out["tool_choice"] = map[string]any{"type": "function", "name": c.toolName}
		}
	default:
		out["tool_choice"] = c.choice
	}
	return out, nil
}

func encodeNativeConversation(target Protocol, c conversation, options RequestOptions) (map[string]any, error) {
	instructions, turns, err := leadingInstructions(c.turns)
	if err != nil {
		return nil, err
	}
	if len(turns) == 0 {
		return nil, errors.New("conversation has no user or assistant turns")
	}
	out := map[string]any{}
	var system []any
	for _, b := range instructions {
		if b.kind != "text" || b.signature != "" {
			return nil, errors.New("system instruction must be unsigned text")
		}
		p := map[string]any{"text": b.text}
		if target == Messages {
			p["type"] = "text"
		}
		system = append(system, p)
	}
	if target == Messages {
		set(out, "model", nonempty(c.model))
		set(out, "stream", c.stream)
		limit := c.maxTokens
		if limit == nil {
			if options.DefaultMaxOutputTokens <= 0 {
				return nil, errors.New("Messages requires a max token limit or DefaultMaxOutputTokens")
			}
			limit = options.DefaultMaxOutputTokens
		}
		out["max_tokens"] = limit
		set(out, "temperature", c.temperature)
		set(out, "top_p", c.topP)
		set(out, "top_k", c.topK)
		if len(c.stops) > 0 {
			out["stop_sequences"] = c.stops
		}
		if len(system) > 0 {
			out["system"] = system
		}
	} else {
		generation := map[string]any{}
		set(generation, "maxOutputTokens", c.maxTokens)
		set(generation, "temperature", c.temperature)
		set(generation, "topP", c.topP)
		set(generation, "topK", c.topK)
		set(generation, "frequencyPenalty", c.frequencyPenalty)
		set(generation, "presencePenalty", c.presencePenalty)
		set(generation, "seed", c.seed)
		if len(c.stops) > 0 {
			generation["stopSequences"] = c.stops
		}
		if len(generation) > 0 {
			out["generationConfig"] = generation
		}
		if len(system) > 0 {
			out["systemInstruction"] = map[string]any{"parts": system}
		}
	}
	calls := map[string]block{}
	items := []any{}
	messagesUserHasInput := false
	for _, t := range turns {
		role := t.role
		if target == GenerateContent && role == "assistant" {
			role = "model"
		}
		if role != "user" {
			messagesUserHasInput = false
		}
		parts := []any{}
		for _, b := range t.blocks {
			b, keep := portableReplay(target, b)
			if !keep {
				continue
			}
			if target == Messages && role == "user" {
				if b.kind == "result" && messagesUserHasInput {
					return nil, errors.New("Messages tool results must precede other user content in the turn")
				}
				messagesUserHasInput = messagesUserHasInput || b.kind != "result"
			}
			p, err := encodeNativeBlock(target, b, calls)
			if err != nil {
				return nil, err
			}
			parts = append(parts, p...)
		}
		if len(parts) == 0 {
			continue
		}
		if target == Messages {
			items = appendNativeContent(items, role, "content", parts, true)
		} else if options.SeparateGeminiToolResults {
			items = appendGeminiContent(items, role, parts)
		} else {
			items = appendNativeContent(items, role, "parts", parts, true)
		}
	}
	if target == Messages {
		out["messages"] = items
	} else {
		out["contents"] = items
	}
	if len(c.tools) > 0 {
		defs := []any{}
		for _, t := range c.tools {
			p := map[string]any{"name": t.name}
			set(p, "description", nonempty(t.description))
			if target == Messages {
				p["input_schema"] = t.schema
			} else {
				p["parametersJsonSchema"] = t.schema
			}
			defs = append(defs, p)
		}
		if target == Messages {
			out["tools"] = defs
		} else {
			out["tools"] = []any{map[string]any{"functionDeclarations": defs}}
		}
	}
	if c.choice != "" {
		if target == Messages {
			mode := c.choice
			if mode == "required" {
				mode = "any"
			}
			if mode == "named" {
				mode = "tool"
			}
			p := map[string]any{"type": mode}
			set(p, "name", nonempty(c.toolName))
			out["tool_choice"] = p
		} else {
			mode := strings.ToUpper(c.choice)
			if mode == "REQUIRED" || mode == "NAMED" {
				mode = "ANY"
			}
			p := map[string]any{"mode": mode}
			if c.toolName != "" {
				p["allowedFunctionNames"] = []any{c.toolName}
			}
			out["toolConfig"] = map[string]any{"functionCallingConfig": p}
		}
	}
	return out, nil
}

func appendNativeContent(items []any, role, key string, parts []any, merge bool) []any {
	if merge && len(items) > 0 {
		previous := object(items[len(items)-1])
		if previous["role"] == role {
			previous[key] = append(list(previous[key]), parts...)
			return items
		}
	}
	return append(items, map[string]any{"role": role, key: parts})
}

// Gemini tool results and ordinary user input use the same role but belong in
// separate contents. Coalesce only runs of the same kind, including results
// for parallel calls that arrived in separate source messages.
func appendGeminiContent(items []any, role string, parts []any) []any {
	if role != "user" {
		return appendNativeContent(items, role, "parts", parts, true)
	}
	for len(parts) > 0 {
		isResult := object(parts[0])["functionResponse"] != nil
		end := 1
		for end < len(parts) && (object(parts[end])["functionResponse"] != nil) == isResult {
			end++
		}
		merge := false
		if len(items) > 0 {
			previous := list(object(items[len(items)-1])["parts"])
			merge = len(previous) > 0 && (object(previous[0])["functionResponse"] != nil) == isResult
		}
		items = appendNativeContent(items, role, "parts", parts[:end], merge)
		parts = parts[end:]
	}
	return items
}

func encodeNativeBlock(target Protocol, b block, calls map[string]block) ([]any, error) {
	parts := []any{}
	if b.kind == "tool" {
		if _, exists := calls[b.id]; exists {
			return nil, errors.New("duplicate tool call ID")
		}
		if target == GenerateContent {
			original, sig, _ := carriedTool(b.id)
			if b.signature == "" {
				b.signature = sig
			}
			call := map[string]any{"name": b.name, "args": b.args}
			set(call, "id", nonempty(original))
			part := map[string]any{"functionCall": call}
			set(part, "thoughtSignature", nonempty(b.signature))
			calls[b.id] = block{id: original, name: b.name}
			return []any{part}, nil
		}
		id := b.id
		if b.geminiID && b.signature != "" {
			original, _, _ := carriedTool(b.id)
			id = EncodeToolID(Replay{ID: original, Signature: b.signature, Key: b.id})
		}
		calls[b.id] = block{id: id, name: b.name}
		return []any{map[string]any{"type": "tool_use", "id": id, "name": b.name, "input": b.args}}, nil
	}
	if b.kind == "result" {
		call, ok := calls[b.id]
		if !ok {
			return nil, errors.New("tool result references an unknown or completed call")
		}
		delete(calls, b.id)
		result := resultString(b.result)
		if target == Messages {
			part := map[string]any{"type": "tool_result", "tool_use_id": call.id, "content": result}
			if b.failed {
				part["is_error"] = true
			}
			return []any{part}, nil
		}
		value := b.result
		if b.failed && b.result["error"] == nil {
			value = map[string]any{"error": result}
		}
		f := map[string]any{"name": call.name, "response": value}
		set(f, "id", nonempty(call.id))
		return []any{map[string]any{"functionResponse": f}}, nil
	}
	if b.reasoningProtocol != "" {
		if target == b.reasoningProtocol && b.reasoningItem != nil {
			return []any{b.reasoningItem}, nil
		}
		return nil, errors.New("target protocol cannot preserve reasoning from a different protocol")
	}
	switch b.kind {
	case "text", "thought":
		if target == GenerateContent {
			part := map[string]any{"text": b.text}
			if b.signatureOnly {
				delete(part, "text")
			}
			if b.kind == "thought" {
				part["thought"] = true
			}
			set(part, "thoughtSignature", nonempty(b.signature))
			return []any{part}, nil
		}
		if b.kind == "text" && (b.text != "" || b.signature == "") {
			parts = append(parts, map[string]any{"type": "text", "text": b.text})
		}
		if b.signature != "" {
			kind, thought := "text", ""
			if b.kind == "thought" {
				kind, thought = "thought", b.text
			} else if b.text == "" {
				kind = "empty_text"
			}
			parts = append(parts, map[string]any{"type": "thinking", "thinking": thought, "signature": EncodeSignature(kind, b.signature)})
		} else if b.kind == "thought" {
			return nil, errors.New("unsigned Gemini thoughts cannot be replayed")
		}
	case "image":
		if target == Messages {
			src := map[string]any{"type": "base64", "media_type": b.mediaType, "data": b.data}
			if b.url != "" {
				src = map[string]any{"type": "url", "url": b.url}
			}
			parts = append(parts, map[string]any{"type": "image", "source": src})
		} else {
			if b.url != "" {
				return nil, errors.New("Gemini requires inline image data for this bridge")
			}
			parts = append(parts, map[string]any{"inlineData": map[string]any{"mimeType": b.mediaType, "data": b.data}})
		}
	default:
		return nil, fmt.Errorf("unsupported content %q", b.kind)
	}
	return parts, nil
}

func set(dst map[string]any, key string, value any) {
	if value != nil {
		dst[key] = value
	}
}
func nonempty(text string) any {
	if text == "" {
		return nil
	}
	return text
}
