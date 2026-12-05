package protocolbridge

import (
	"errors"
	"fmt"
	"strings"
)

func decodeMessagesConversation(body map[string]any) (conversation, error) {
	c := conversation{model: str(body["model"]), stream: body["stream"], maxTokens: body["max_tokens"], temperature: body["temperature"], topP: body["top_p"], topK: body["top_k"]}
	if err := checkFields(body, "model", "messages", "system", "stream", "max_tokens", "temperature", "top_p", "top_k", "stop_sequences", "tools", "tool_choice", "metadata", "thinking", "output_config"); err != nil {
		return c, err
	}
	if c.maxTokens == nil {
		return c, errors.New("Messages requires max_tokens")
	}
	if raw := body["stop_sequences"]; raw != nil {
		seq, err := requireList(raw, "stop_sequences")
		if err != nil {
			return c, err
		}
		c.stops = seq
	}
	if system := body["system"]; system != nil {
		blocks, err := textBlocks(system)
		if err != nil {
			return c, err
		}
		if len(blocks) > 0 {
			c.turns = append(c.turns, turn{role: "system", blocks: blocks})
		}
	}
	messages, err := requireList(body["messages"], "messages")
	if err != nil {
		return c, err
	}
	for _, raw := range messages {
		msg := object(raw)
		if err := checkFields(msg, "role", "content"); err != nil {
			return c, err
		}
		t := turn{role: str(msg["role"])}
		if t.role != "assistant" && t.role != "user" {
			return c, errors.New("invalid Messages role")
		}
		if text, ok := msg["content"].(string); ok {
			t.blocks = []block{{kind: "text", text: text}}
		} else {
			items, err := requireList(msg["content"], "content")
			if err != nil {
				return c, err
			}
			for _, item := range items {
				if err := appendMessagesBlock(&t, object(item)); err != nil {
					return c, err
				}
			}
		}
		if len(t.blocks) == 0 {
			return c, errors.New("empty Messages turn")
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
			if err := checkFields(def, "type", "name", "description", "input_schema"); err != nil {
				return c, err
			}
			if def["type"] != nil && def["type"] != "custom" {
				return c, errors.New("hosted tools are not portable")
			}
			c.tools = append(c.tools, tool{str(def["name"]), str(def["description"]), object(def["input_schema"])})
		}
	}
	if raw := body["tool_choice"]; raw != nil {
		choice := object(raw)
		if err := checkFields(choice, "type", "name"); err != nil {
			return c, err
		}
		var mode string
		switch str(choice["type"]) {
		case "auto", "none":
			mode = str(choice["type"])
		case "any":
			mode = "required"
		case "tool":
			mode = "named"
		default:
			return c, errors.New("unknown Messages tool choice")
		}
		c.choice, c.toolName, err = normalizedChoice(mode, str(choice["name"]))
	}
	return c, err
}

func appendMessagesBlock(t *turn, p map[string]any) error {
	var b block
	switch str(p["type"]) {
	case "text":
		if err := checkFields(p, "type", "text"); err != nil {
			return err
		}
		text, ok := p["text"].(string)
		if !ok {
			return errors.New("missing Messages text")
		}
		b = block{kind: "text", text: text}
	case "image":
		if err := checkFields(p, "type", "source"); err != nil {
			return err
		}
		source := object(p["source"])
		switch str(source["type"]) {
		case "base64":
			b = block{kind: "image", mediaType: str(source["media_type"]), data: str(source["data"])}
			if !strings.HasPrefix(b.mediaType, "image/") || b.data == "" {
				return errors.New("invalid inline image")
			}
		case "url":
			var err error
			b, err = imageBlock(str(source["url"]))
			if err != nil {
				return err
			}
		default:
			return errors.New("unsupported Messages image source")
		}
	case "tool_use":
		if err := checkFields(p, "type", "id", "name", "input"); err != nil {
			return err
		}
		b = block{kind: "tool", id: str(p["id"]), name: str(p["name"]), args: object(p["input"])}
		if t.role != "assistant" || b.id == "" || b.name == "" || b.args == nil {
			return errors.New("invalid Messages tool use")
		}
	case "tool_result":
		if err := checkFields(p, "type", "tool_use_id", "content", "is_error"); err != nil {
			return err
		}
		v := p["content"]
		if v == nil {
			v = ""
		}
		var err error
		b, err = openAIToolResult(v, str(p["tool_use_id"]))
		if err != nil {
			return err
		}
		b.failed = p["is_error"] == true
		if t.role != "user" {
			return errors.New("Messages tool result requires a user turn")
		}
	case "thinking":
		if err := checkFields(p, "type", "thinking", "signature"); err != nil {
			return err
		}
		kind, sig, ok := DecodeSignature(str(p["signature"]))
		if t.role != "assistant" {
			return errors.New("Messages thinking requires an assistant turn")
		}
		if !ok {
			native, err := messagesReasoningBlock(p)
			if err != nil {
				return err
			}
			t.blocks = append(t.blocks, native)
			return nil
		}
		switch kind {
		case "text":
			if len(t.blocks) == 0 {
				return errors.New("signed text must follow its text block")
			}
			prev := &t.blocks[len(t.blocks)-1]
			if prev.kind != "text" || prev.signature != "" {
				return errors.New("signed text must follow its text block")
			}
			prev.signature = sig
			return nil
		case "empty_text":
			b = block{kind: "text", signature: sig}
		case "thought":
			b = block{kind: "thought", text: str(p["thinking"]), signature: sig}
		}
	case "redacted_thinking":
		if t.role != "assistant" {
			return errors.New("Messages thinking requires an assistant turn")
		}
		native, err := messagesReasoningBlock(p)
		if err != nil {
			return err
		}
		b = native
	default:
		return fmt.Errorf("unsupported Messages content type %q", str(p["type"]))
	}
	t.blocks = append(t.blocks, b)
	return nil
}

func decodeGeminiConversation(body map[string]any) (conversation, error) {
	var c conversation
	if err := checkFields(body, "model", "contents", "systemInstruction", "generationConfig", "tools", "toolConfig"); err != nil {
		return c, err
	}
	c.model = str(body["model"])
	if raw := body["generationConfig"]; raw != nil {
		cfg := object(raw)
		if cfg == nil {
			return c, errors.New("generationConfig must be an object")
		}
		if err := checkFields(cfg, "maxOutputTokens", "temperature", "topP", "topK", "stopSequences", "candidateCount", "frequencyPenalty", "presencePenalty", "seed", "responseMimeType", "responseJsonSchema", "responseSchema", "thinkingConfig"); err != nil {
			return c, err
		}
		c.maxTokens, c.temperature, c.topP, c.topK = cfg["maxOutputTokens"], cfg["temperature"], cfg["topP"], cfg["topK"]
		c.frequencyPenalty, c.presencePenalty, c.seed = cfg["frequencyPenalty"], cfg["presencePenalty"], cfg["seed"]
		if cfg["candidateCount"] != nil {
			if n, ok := number(cfg["candidateCount"]); !ok || n != 1 {
				return c, errors.New("only one candidate is supported")
			}
		}
		if raw := cfg["stopSequences"]; raw != nil {
			items, err := requireList(raw, "stopSequences")
			if err != nil {
				return c, err
			}
			c.stops = items
		}
	}
	if system := body["systemInstruction"]; system != nil {
		parts, err := requireList(object(system)["parts"], "systemInstruction.parts")
		if err != nil {
			return c, err
		}
		instructions := turn{role: "system"}
		for _, part := range parts {
			raw := object(part)
			text, ok := raw["text"].(string)
			if !ok || len(raw) != 1 {
				return c, errors.New("Gemini system instructions must be text")
			}
			instructions.blocks = append(instructions.blocks, block{kind: "text", text: text})
		}
		if len(instructions.blocks) > 0 {
			c.turns = append(c.turns, instructions)
		}
	}
	contents, err := requireList(body["contents"], "contents")
	if err != nil {
		return c, err
	}
	byName := map[string][]string{}
	byID := map[string]string{}
	seen := 0
	for _, item := range contents {
		raw := object(item)
		t := turn{role: str(raw["role"])}
		switch t.role {
		case "model":
			t.role = "assistant"
		case "", "user", "function":
			t.role = "user"
		default:
			return c, fmt.Errorf("invalid Gemini role %q", t.role)
		}
		parts, err := requireList(raw["parts"], "contents.parts")
		if err != nil {
			return c, err
		}
		for _, item := range parts {
			b, err := geminiBlock(object(item))
			if err != nil {
				return c, err
			}
			switch b.kind {
			case "tool":
				if t.role != "assistant" {
					return c, errors.New("Gemini function call requires a model turn")
				}
				seen++
				b.geminiID = true
				if b.id == "" {
					b.id = EncodeToolID(Replay{Key: fmt.Sprintf("request-%d", seen)})
				} else {
					byID[b.id] = b.name
				}
				byName[b.name] = append(byName[b.name], b.id)
			case "result":
				if t.role != "user" {
					return c, errors.New("Gemini function response requires a user turn")
				}
				if b.id == "" {
					pending := byName[b.name]
					if len(pending) == 0 {
						return c, errors.New("Gemini function response has no pending call with this name")
					}
					b.id = pending[0]
				} else if byID[b.id] != b.name {
					return c, errors.New("Gemini function response ID and name do not match a prior call")
				}
				pending := byName[b.name]
				for i, id := range pending {
					if id == b.id {
						byName[b.name] = append(pending[:i], pending[i+1:]...)
						break
					}
				}
				delete(byID, b.id)
			}
			t.blocks = append(t.blocks, b)
		}
		if len(t.blocks) == 0 {
			return c, errors.New("empty Gemini content")
		}
		c.turns = append(c.turns, t)
	}
	if body["tools"] != nil {
		tools, err := requireList(body["tools"], "tools")
		if err != nil {
			return c, err
		}
		for _, raw := range tools {
			group := object(raw)
			if err := checkFields(group, "functionDeclarations"); err != nil {
				return c, err
			}
			defs, err := requireList(group["functionDeclarations"], "functionDeclarations")
			if err != nil {
				return c, err
			}
			for _, raw := range defs {
				def := object(raw)
				if err := checkFields(def, "name", "description", "parameters", "parametersJsonSchema"); err != nil {
					return c, err
				}
				schema := object(def["parametersJsonSchema"])
				if schema == nil {
					schema = object(def["parameters"])
				}
				if schema == nil {
					schema = map[string]any{"type": "object"}
				}
				c.tools = append(c.tools, tool{str(def["name"]), str(def["description"]), schema})
			}
		}
	}
	if raw := body["toolConfig"]; raw != nil {
		cfg := object(raw)
		if cfg == nil {
			return c, errors.New("toolConfig must be an object")
		}
		if err := checkFields(cfg, "functionCallingConfig"); err != nil {
			return c, err
		}
		rawCalling := cfg["functionCallingConfig"]
		fc := object(rawCalling)
		if rawCalling != nil && fc == nil {
			return c, errors.New("functionCallingConfig must be an object")
		}
		if err := checkFields(fc, "mode", "allowedFunctionNames"); err != nil {
			return c, err
		}
		var names []any
		if rawNames := fc["allowedFunctionNames"]; rawNames != nil {
			names, err = requireList(rawNames, "allowedFunctionNames")
			if err != nil {
				return c, err
			}
			for _, name := range names {
				if strings.TrimSpace(str(name)) == "" {
					return c, errors.New("allowedFunctionNames must contain non-empty strings")
				}
			}
		}
		switch str(fc["mode"]) {
		case "AUTO", "":
			c.choice = "auto"
		case "NONE":
			c.choice = "none"
		case "ANY":
			switch len(names) {
			case 0:
				c.choice = "required"
			case 1:
				c.choice, c.toolName = "named", str(names[0])
			default:
				return c, errors.New("multiple allowed function names are not portable")
			}
		default:
			return c, errors.New("unsupported Gemini function calling mode")
		}
	}
	return c, nil
}

func geminiBlock(p map[string]any) (block, error) {
	sig := str(p["thoughtSignature"])
	if sig == "" {
		sig = str(p["thought_signature"])
	}
	switch {
	case p["functionCall"] != nil:
		f := object(p["functionCall"])
		if f["partialArgs"] != nil || f["willContinue"] == true {
			return block{}, errors.New("partial Gemini functionCall arguments are unsupported")
		}
		b := block{kind: "tool", id: str(f["id"]), name: str(f["name"]), args: object(f["args"]), signature: sig}
		if b.name == "" {
			return b, errors.New("Gemini function call needs a name")
		}
		if b.args == nil {
			if f["args"] != nil {
				return b, errors.New("Gemini function arguments must be an object")
			}
			b.args = map[string]any{}
		}
		return b, nil
	case p["functionResponse"] != nil:
		f := object(p["functionResponse"])
		b := block{kind: "result", id: str(f["id"]), name: str(f["name"]), result: object(f["response"])}
		if b.name == "" || b.result == nil {
			return b, errors.New("invalid Gemini function result")
		}
		if _, hasError := b.result["error"]; hasError {
			b.failed = true
		}
		return b, nil
	case p["inlineData"] != nil:
		item := object(p["inlineData"])
		b := block{kind: "image", mediaType: str(item["mimeType"]), data: str(item["data"])}
		if !strings.HasPrefix(b.mediaType, "image/") || b.data == "" || sig != "" {
			return b, errors.New("unsupported Gemini inline data")
		}
		return b, nil
	case p["text"] != nil || sig != "":
		kind := "text"
		if p["thought"] == true {
			kind = "thought"
		}
		return block{kind: kind, text: str(p["text"]), signature: sig, signatureOnly: p["text"] == nil}, nil
	default:
		return block{}, errors.New("unsupported Gemini part")
	}
}
