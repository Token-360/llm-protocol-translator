package protocolbridge

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

type response struct {
	id, model, stop, stopSequence string
	created                       int64
	blocks                        []block
	usage                         *tokenUsage
}

type tokenUsage struct {
	input, output, cacheRead, cacheWrite, thought int64
	hasCache, hasCacheWrite, hasThought           bool
}

// ResponseOptions overrides upstream identifiers when the caller publishes
// different IDs or model names.
type ResponseOptions struct {
	Model string
	ID    string
	// ResponsesReplay carries Responses reasoning in Messages responses.
	ResponsesReplay *MessagesResponsesReplay
	// StreamMessagesTextBeforeReasoning sends available text before unfinished
	// Responses reasoning. Deferred reasoning is restored to its original
	// position when an authenticated Messages history is replayed.
	StreamMessagesTextBeforeReasoning bool
}

// TranslateResponse projects a complete upstream JSON response to the client
// protocol. Call TranslateResponseWithOptions to supply public identifiers.
func TranslateResponse(client, upstream Protocol, raw json.RawMessage) (json.RawMessage, error) {
	return TranslateResponseWithOptions(client, upstream, raw, ResponseOptions{})
}

func TranslateResponseWithOptions(client, upstream Protocol, raw json.RawMessage, opts ResponseOptions) (json.RawMessage, error) {
	if !Supports(client, upstream) {
		return nil, unsupported(client, upstream)
	}
	obj, err := decodeObject(raw)
	if err != nil {
		return nil, err
	}
	r, err := decodeResponse(upstream, obj)
	if err != nil {
		return nil, err
	}
	if opts.Model != "" {
		r.model = opts.Model
	}
	if opts.ID != "" {
		r.id = opts.ID
	}
	out, err := encodeResponse(client, r, opts.ResponsesReplay)
	if err != nil {
		return nil, err
	}
	return json.Marshal(out)
}

func decodeResponse(source Protocol, obj map[string]any) (response, error) {
	r := response{id: str(obj["id"]), model: str(obj["model"])}
	if obj["error"] != nil {
		return r, errors.New("upstream returned a protocol error")
	}
	var err error
	switch source {
	case ChatCompletions:
		choices, err := requireList(obj["choices"], "choices")
		if err != nil || len(choices) != 1 {
			return r, errors.New("expected one Chat completion choice")
		}
		c := object(choices[0])
		r.created, _ = tokenCount(obj["created"])
		r.stop, err = decodeStop(source, str(c["finish_reason"]), false)
		if err != nil {
			return r, err
		}
		msg := object(c["message"])
		if msg == nil {
			return r, errors.New("missing Chat assistant message")
		}
		if msg["reasoning_content"] != nil || msg["function_call"] != nil || msg["audio"] != nil {
			return r, errors.New("unsupported Chat response extension")
		}
		if content := msg["content"]; content != nil {
			parts, err := decodeOpenAIContent(content)
			if err != nil {
				return r, err
			}
			r.blocks = append(r.blocks, parts...)
		}
		if refusal := str(msg["refusal"]); refusal != "" {
			r.blocks = append(r.blocks, block{kind: "refusal", text: refusal})
		}
		for _, raw := range list(msg["tool_calls"]) {
			b, err := decodeOpenAIToolCall(object(raw), false)
			if err != nil {
				return r, err
			}
			r.blocks = append(r.blocks, b)
		}
	case Messages:
		r.stop, err = decodeStop(source, str(obj["stop_reason"]), false)
		r.stopSequence = str(obj["stop_sequence"])
		if err != nil {
			return r, err
		}
		t := turn{role: "assistant"}
		parts, err := requireList(obj["content"], "content")
		if err != nil {
			return r, err
		}
		for _, part := range parts {
			if err := appendMessagesBlock(&t, object(part)); err != nil {
				return r, err
			}
		}
		r.blocks = t.blocks
	case Responses:
		r.created, _ = tokenCount(obj["created_at"])
		r.stop, err = decodeResponsesStop(obj)
		if err != nil {
			return r, err
		}
		output, err := requireList(obj["output"], "output")
		if err != nil {
			return r, err
		}
		for _, raw := range output {
			item := object(raw)
			switch str(item["type"]) {
			case "message":
				for _, raw := range list(item["content"]) {
					p := object(raw)
					switch str(p["type"]) {
					case "output_text":
						r.blocks = append(r.blocks, block{kind: "text", text: str(p["text"])})
					case "refusal":
						r.blocks = append(r.blocks, block{kind: "refusal", text: str(p["refusal"])})
					default:
						return r, errors.New("unsupported Responses output content")
					}
				}
			case "reasoning":
				r.blocks = append(r.blocks, responsesReasoningBlock(item))
			case "function_call":
				b, err := decodeOpenAIToolCall(item, true)
				if err != nil {
					return r, err
				}
				r.blocks = append(r.blocks, b)
			default:
				return r, fmt.Errorf("unsupported Responses output item %q", str(item["type"]))
			}
		}
	case GenerateContent:
		r.id, r.model = str(obj["responseId"]), str(obj["modelVersion"])
		candidates := list(obj["candidates"])
		if len(candidates) == 0 && str(object(obj["promptFeedback"])["blockReason"]) != "" {
			r.stop = "blocked"
		} else {
			if len(candidates) != 1 {
				return r, errors.New("expected one Gemini candidate")
			}
			c := object(candidates[0])
			hasTool := false
			for _, raw := range list(object(c["content"])["parts"]) {
				b, err := geminiBlock(object(raw))
				if err != nil {
					return r, err
				}
				if b.kind == "tool" {
					hasTool = true
					b.geminiID = true
				}
				r.blocks = append(r.blocks, b)
			}
			r.stop, err = decodeStop(source, str(c["finishReason"]), hasTool)
			if err != nil {
				return r, err
			}
		}
	}
	rawUsage := obj["usage"]
	if source == GenerateContent {
		rawUsage = obj["usageMetadata"]
	}
	r.usage, err = decodeUsage(source, rawUsage)
	if err != nil {
		return r, err
	}
	finalizeResponse(&r)
	return r, nil
}

func finalizeResponse(r *response) {
	for i := range r.blocks {
		b := &r.blocks[i]
		if b.kind == "tool" {
			if r.stop == "end" {
				r.stop = "tool"
			}
			if b.geminiID {
				b.id = EncodeToolID(Replay{ID: b.id, Signature: b.signature, Key: fmt.Sprintf("%s-%d", r.id, i)})
				b.geminiID = false
				b.signature = ""
			}
		}
	}
}

func decodeResponsesStop(obj map[string]any) (string, error) {
	switch str(obj["status"]) {
	case "completed":
		return "end", nil
	case "incomplete":
		switch str(object(obj["incomplete_details"])["reason"]) {
		case "max_output_tokens":
			return "length", nil
		case "content_filter":
			return "blocked", nil
		}
	}
	return "", errors.New("Responses stream did not reach a supported terminal status")
}

func decodeStop(source Protocol, value string, tool bool) (string, error) {
	switch source {
	case ChatCompletions:
		switch value {
		case "stop":
			return "end", nil
		case "tool_calls":
			return "tool", nil
		case "length":
			return "length", nil
		case "content_filter":
			return "blocked", nil
		}
	case Messages:
		switch value {
		case "end_turn":
			return "end", nil
		case "stop_sequence":
			return "sequence", nil
		case "tool_use":
			return "tool", nil
		case "max_tokens":
			return "length", nil
		case "refusal":
			return "blocked", nil
		}
	case GenerateContent:
		switch value {
		case "STOP":
			if tool {
				return "tool", nil
			}
			return "end", nil
		case "MAX_TOKENS":
			return "length", nil
		case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
			return "blocked", nil
		}
	}
	return "", fmt.Errorf("unsupported %s finish reason %q", source, value)
}

func targetStop(target Protocol, stop string) string {
	switch target {
	case ChatCompletions:
		switch stop {
		case "tool":
			return "tool_calls"
		case "length":
			return "length"
		case "blocked":
			return "content_filter"
		default:
			return "stop"
		}
	case Messages:
		switch stop {
		case "tool":
			return "tool_use"
		case "length":
			return "max_tokens"
		case "blocked":
			return "refusal"
		case "sequence":
			return "stop_sequence"
		default:
			return "end_turn"
		}
	case GenerateContent:
		switch stop {
		case "length":
			return "MAX_TOKENS"
		case "blocked":
			return "SAFETY"
		default:
			return "STOP"
		}
	}
	return ""
}

func tokenCount(raw any) (int64, bool) {
	switch n := raw.(type) {
	case json.Number:
		i, err := n.Int64()
		return i, err == nil && i >= 0 && i <= 1<<52
	case float64:
		return int64(n), n >= 0 && n <= 1<<52 && n == float64(int64(n))
	case int64:
		return n, n >= 0 && n <= 1<<52
	case int:
		return int64(n), n >= 0 && int64(n) <= 1<<52
	default:
		return 0, false
	}
}

func decodeUsage(source Protocol, raw any) (*tokenUsage, error) {
	if raw == nil {
		return nil, nil
	}
	m := object(raw)
	if m == nil {
		return nil, errors.New("usage must be an object")
	}
	u := &tokenUsage{}
	var invalid bool
	count := func(obj map[string]any, key string) (int64, bool) {
		n, exists := obj[key]
		if !exists || n == nil {
			return 0, false
		}
		v, ok := tokenCount(n)
		invalid = invalid || !ok
		return v, ok
	}
	switch source {
	case ChatCompletions, Responses:
		in, out := "prompt_tokens", "completion_tokens"
		if source == Responses {
			in, out = "input_tokens", "output_tokens"
		}
		u.input, _ = count(m, in)
		u.output, _ = count(m, out)
		u.cacheRead, u.hasCache = count(object(m[in+"_details"]), "cached_tokens")
		u.cacheWrite, u.hasCacheWrite = count(object(m[in+"_details"]), "cache_write_tokens")
		u.thought, u.hasThought = count(object(m[out+"_details"]), "reasoning_tokens")
	case Messages:
		u.input, _ = count(m, "input_tokens")
		u.output, _ = count(m, "output_tokens")
		u.cacheRead, u.hasCache = count(m, "cache_read_input_tokens")
		u.cacheWrite, u.hasCacheWrite = count(m, "cache_creation_input_tokens")
		u.thought, u.hasThought = count(object(m["output_tokens_details"]), "thinking_tokens")
		u.input += u.cacheRead + u.cacheWrite
	case GenerateContent:
		u.input, _ = count(m, "promptTokenCount")
		tool, _ := count(m, "toolUsePromptTokenCount")
		u.input += tool
		u.output, _ = count(m, "candidatesTokenCount")
		u.cacheRead, u.hasCache = count(m, "cachedContentTokenCount")
		u.thought, u.hasThought = count(m, "thoughtsTokenCount")
		u.output += u.thought
	}
	if invalid || u.cacheRead+u.cacheWrite > u.input || u.thought > u.output {
		return nil, errors.New("inconsistent token usage")
	}
	return u, nil
}

func encodeUsage(target Protocol, u *tokenUsage) map[string]any {
	if u == nil {
		return nil
	}
	out := map[string]any{}
	switch target {
	case ChatCompletions, Responses:
		in, outName := "prompt_tokens", "completion_tokens"
		if target == Responses {
			in, outName = "input_tokens", "output_tokens"
		}
		out[in], out[outName], out["total_tokens"] = u.input, u.output, u.input+u.output
		if u.hasCache || (target == Responses && u.hasCacheWrite) {
			details := map[string]any{}
			if u.hasCache {
				details["cached_tokens"] = u.cacheRead
			}
			if target == Responses && u.hasCacheWrite {
				details["cache_write_tokens"] = u.cacheWrite
			}
			out[in+"_details"] = details
		}
		if u.hasThought {
			out[outName+"_details"] = map[string]any{"reasoning_tokens": u.thought}
		}
	case Messages:
		out["input_tokens"], out["output_tokens"] = u.input-u.cacheRead-u.cacheWrite, u.output
		if u.hasCache {
			out["cache_read_input_tokens"] = u.cacheRead
		}
		if u.hasCacheWrite {
			out["cache_creation_input_tokens"] = u.cacheWrite
		}
		if u.hasThought {
			out["output_tokens_details"] = map[string]any{"thinking_tokens": u.thought}
		}
	case GenerateContent:
		out["promptTokenCount"], out["candidatesTokenCount"], out["totalTokenCount"] = u.input, u.output-u.thought, u.input+u.output
		if u.hasCache {
			out["cachedContentTokenCount"] = u.cacheRead
		}
		if u.hasThought {
			out["thoughtsTokenCount"] = u.thought
		}
	}
	return out
}

func validateResponseContent(r response) error {
	if r.stop == "" {
		return errors.New("missing successful terminal response")
	}
	if r.stop == "length" || r.stop == "blocked" {
		return nil
	}
	for _, b := range r.blocks {
		if b.text != "" && (b.kind == "text" || b.kind == "refusal") || b.kind == "tool" || b.kind == "image" {
			return nil
		}
	}
	return errors.New("terminal response contained no generated output")
}

func encodeResponse(target Protocol, r response, replay *MessagesResponsesReplay) (map[string]any, error) {
	if err := validateResponseContent(r); err != nil {
		return nil, err
	}
	switch target {
	case ChatCompletions:
		var text, refusal, reasoning strings.Builder
		var calls, replay []any
		for _, b := range r.blocks {
			switch b.kind {
			case "text", "thought":
				offset := text.Len()
				if b.kind == "text" {
					text.WriteString(b.text)
				} else {
					reasoning.WriteString(b.text)
				}
				if item := chatReasoningItem(b, offset); item != nil {
					replay = append(replay, item)
				}
			case "refusal":
				refusal.WriteString(b.text)
			case "tool":
				calls = append(calls, map[string]any{"id": b.id, "type": "function", "function": map[string]any{"name": b.name, "arguments": objectJSON(b.args)}})
			default:
				return nil, fmt.Errorf("Chat cannot encode %q output", b.kind)
			}
		}
		message := map[string]any{"role": "assistant", "content": nonempty(text.String()), "refusal": nonempty(refusal.String())}
		if len(calls) > 0 {
			message["tool_calls"] = calls
		}
		if len(replay) > 0 {
			message["reasoning"] = replay
			if details := chatReasoningDetails(replay, 0); len(details) > 0 {
				message["reasoning_details"] = details
			}
		}
		set(message, "reasoning_content", nonempty(reasoning.String()))
		out := map[string]any{"id": r.id, "object": "chat.completion", "created": r.created, "model": r.model,
			"choices": []any{map[string]any{"index": 0, "message": message, "finish_reason": targetStop(target, r.stop), "logprobs": nil}}}
		if usage := encodeUsage(target, r.usage); usage != nil {
			out["usage"] = usage
		}
		return out, nil
	case Messages:
		content := []any{}
		for _, b := range r.blocks {
			if b.kind == "thought" && b.signature == "" && b.reasoningProtocol == "" {
				// Unsigned Gemini summaries cannot form replayable Messages blocks.
				continue
			}
			switch b.kind {
			case "refusal":
				content = append(content, map[string]any{"type": "text", "text": b.text})
			default:
				parts, err := encodeMessagesBlock(b, replay)
				if err != nil {
					return nil, err
				}
				content = append(content, parts...)
			}
		}
		u := encodeUsage(target, r.usage)
		if u == nil {
			u = map[string]any{"input_tokens": 0, "output_tokens": 0}
		}
		return map[string]any{"id": r.id, "model": r.model, "type": "message", "role": "assistant", "content": content,
			"stop_reason": targetStop(target, r.stop), "stop_sequence": nonempty(r.stopSequence), "usage": u}, nil
	case Responses:
		out := responsesEnvelope(r)
		output := []any{}
		for i, b := range r.blocks {
			status := "completed"
			if out["status"] == "incomplete" && i == len(r.blocks)-1 {
				status = "incomplete"
			}
			items, err := responsesOutputItems(r, len(output), b, status)
			if err != nil {
				return nil, err
			}
			for _, item := range items {
				output = append(output, item)
			}
		}
		out["output"] = output
		return out, nil
	case GenerateContent:
		parts := []any{}
		for _, b := range r.blocks {
			if b.kind == "refusal" {
				continue
			}
			p, err := encodeNativeBlock(target, b, map[string]block{})
			if err != nil {
				return nil, err
			}
			parts = append(parts, p...)
		}
		c := map[string]any{"index": 0, "finishReason": targetStop(target, r.stop)}
		if len(parts) > 0 {
			c["content"] = map[string]any{"role": "model", "parts": parts}
		}
		out := map[string]any{"candidates": []any{c}}
		set(out, "modelVersion", nonempty(r.model))
		set(out, "responseId", nonempty(r.id))
		if u := encodeUsage(target, r.usage); u != nil {
			out["usageMetadata"] = u
		}
		return out, nil
	}
	return nil, errors.New("unknown target protocol")
}

func responsesEnvelope(r response) map[string]any {
	status := "completed"
	var details any
	if r.stop == "length" || r.stop == "blocked" {
		status = "incomplete"
		reason := "max_output_tokens"
		if r.stop == "blocked" {
			reason = "content_filter"
		}
		details = map[string]any{"reason": reason}
	}
	var usage any
	if value := encodeUsage(Responses, r.usage); value != nil {
		usage = value
	}
	return map[string]any{"id": r.id, "object": "response", "created_at": r.created, "model": r.model, "status": status,
		"error": nil, "incomplete_details": details, "output": []any{}, "usage": usage,
		"parallel_tool_calls": true, "tool_choice": "auto", "tools": []any{}, "metadata": map[string]any{}}
}

func responsesOutputItem(r response, i int, b block, status string) (map[string]any, error) {
	switch b.kind {
	case "text", "refusal":
		content := map[string]any{"type": "output_text", "text": b.text, "annotations": []any{}, "logprobs": []any{}}
		if b.kind == "refusal" {
			content = map[string]any{"type": "refusal", "refusal": b.text}
		}
		return map[string]any{"type": "message", "id": fmt.Sprintf("msg_%s_%d", r.id, i), "status": status, "role": "assistant", "content": []any{content}}, nil
	case "tool":
		return map[string]any{"type": "function_call", "id": fmt.Sprintf("fc_%s_%d", r.id, i), "call_id": b.id, "name": b.name, "arguments": objectJSON(b.args), "status": status}, nil
	default:
		return nil, fmt.Errorf("Responses cannot encode %q output", b.kind)
	}
}
