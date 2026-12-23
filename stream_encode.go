package protocolbridge

import (
	"encoding/json"
	"errors"
	"fmt"
)

type outgoingEvents struct {
	events []Event
	err    error
}

func (out *outgoingEvents) add(kind string, value map[string]any) {
	if out.err != nil {
		return
	}
	raw, err := json.Marshal(value)
	if err != nil {
		out.err = err
		return
	}
	out.events = append(out.events, Event{Type: kind, Data: raw})
}

func (s *streamConversion) emit(final bool) ([]Event, error) {
	out := &outgoingEvents{}
	if !s.started && (len(s.blocks) > 0 || final) {
		s.emitStart(out)
		s.started = true
	}
	for s.cursor < len(s.blocks) {
		b := s.blocks[s.cursor]
		waitForStatus := s.target == Responses && !final && s.cursor == len(s.blocks)-1
		if b.kind == "tool" || b.kind == "thought" || b.kind == "image" || b.signature != "" {
			if s.deferResponsesReasoning && b.kind == "thought" && !b.closed && !final && s.latestResponsesText > s.cursor {
				s.deferredResponsesReasoning = append(s.deferredResponsesReasoning, s.cursor)
				s.cursor++
				continue
			}
			if (!b.closed && !final) || waitForStatus {
				break
			}
			if err := s.emitWhole(out, b); err != nil {
				return nil, err
			}
			s.cursor++
			continue
		}
		if b.kind != "text" && b.kind != "refusal" {
			return nil, errors.New("unsupported streaming content block")
		}
		if !b.opened {
			b.wireIndex = s.wireIndex
			s.wireIndex++
			b.opened = true
			s.emitTextStart(out, b)
		}
		text := b.value().text
		if len(text) > b.sent {
			s.emitTextDelta(out, b, text[b.sent:])
			b.sent = len(text)
		}
		if (!b.closed && !final) || waitForStatus {
			break
		}
		s.emitTextEnd(out, b, text, s.responsesItemStatus())
		s.cursor++
	}
	if final {
		for _, pos := range s.deferredResponsesReasoning {
			b := s.blocks[pos]
			data, err := s.responsesReplay.sealAt(b.reasoningItem, &pos)
			if err != nil {
				return nil, err
			}
			index := s.wireIndex
			s.wireIndex++
			s.messagesEvent(out, "content_block_start", map[string]any{
				"index": index, "content_block": map[string]any{"type": "redacted_thinking", "data": data},
			})
			s.messagesEvent(out, "content_block_stop", map[string]any{"index": index})
		}
		s.r.blocks = make([]block, 0, len(s.blocks))
		for _, b := range s.blocks {
			s.r.blocks = append(s.r.blocks, b.value())
		}
		finalizeResponse(&s.r)
		if err := validateResponseContent(s.r); err != nil {
			return nil, err
		}
		if err := s.emitEnd(out); err != nil {
			return nil, err
		}
	}
	return out.events, out.err
}

func (s *streamConversion) step(out *outgoingEvents, kind string, value map[string]any) {
	value["type"], value["sequence_number"] = kind, s.sequence
	s.sequence++
	out.add(kind, value)
}
func (s *streamConversion) messagesEvent(out *outgoingEvents, kind string, value map[string]any) {
	value["type"] = kind
	out.add(kind, value)
}

func (s *streamConversion) chatChunk(out *outgoingEvents, delta map[string]any, finish any, usage map[string]any) {
	s.chatContentBytes += len(str(delta["content"]))
	packet := map[string]any{"id": s.r.id, "object": "chat.completion.chunk", "created": s.r.created, "model": s.r.model}
	if usage != nil {
		packet["choices"] = []any{}
		packet["usage"] = usage
	} else {
		packet["choices"] = []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": nil}}
	}
	out.add("", packet)
}
func (s *streamConversion) geminiChunk(out *outgoingEvents, parts []any, stop string, usage map[string]any) {
	candidate := map[string]any{"index": 0}
	if len(parts) > 0 {
		candidate["content"] = map[string]any{"role": "model", "parts": parts}
	}
	if stop != "" {
		candidate["finishReason"] = stop
	}
	chunk := map[string]any{"candidates": []any{candidate}, "modelVersion": s.r.model, "responseId": s.r.id}
	if usage != nil {
		chunk["usageMetadata"] = usage
	}
	out.add("", chunk)
}
func (s *streamConversion) emitStart(out *outgoingEvents) {
	switch s.target {
	case ChatCompletions:
		s.chatChunk(out, map[string]any{"role": "assistant"}, nil, nil)
	case Messages:
		usage := encodeUsage(Messages, s.r.usage)
		if usage == nil {
			usage = map[string]any{"input_tokens": 0}
		}
		usage["output_tokens"] = 0
		s.messagesEvent(out, "message_start", map[string]any{"message": map[string]any{
			"id": s.r.id, "type": "message", "role": "assistant", "model": s.r.model, "content": []any{}, "stop_reason": nil, "stop_sequence": nil, "usage": usage}})
	case Responses:
		response := responsesEnvelope(s.r)
		response["status"], response["usage"], response["incomplete_details"] = "in_progress", nil, nil
		s.step(out, "response.created", map[string]any{"response": response})
		s.step(out, "response.in_progress", map[string]any{"response": response})
	}
}

func (s *streamConversion) textPart(b *streamBlock, text string) map[string]any {
	if b.kind == "refusal" {
		return map[string]any{"type": "refusal", "refusal": text}
	}
	return map[string]any{"type": "output_text", "text": text, "annotations": []any{}, "logprobs": []any{}}
}
func (s *streamConversion) textItemID(i int) string { return fmt.Sprintf("msg_%s_%d", s.r.id, i) }

func (s *streamConversion) emitTextStart(out *outgoingEvents, b *streamBlock) {
	i := b.wireIndex
	switch s.target {
	case Messages:
		s.messagesEvent(out, "content_block_start", map[string]any{"index": i, "content_block": map[string]any{"type": "text", "text": ""}})
	case Responses:
		item := map[string]any{"type": "message", "id": s.textItemID(i), "status": "in_progress", "role": "assistant", "content": []any{}}
		s.step(out, "response.output_item.added", map[string]any{"output_index": i, "item": item})
		s.step(out, "response.content_part.added", map[string]any{"output_index": i, "content_index": 0, "item_id": s.textItemID(i), "part": s.textPart(b, "")})
	}
}
func (s *streamConversion) emitTextDelta(out *outgoingEvents, b *streamBlock, text string) {
	i := b.wireIndex
	switch s.target {
	case ChatCompletions:
		key := "content"
		if b.kind == "refusal" {
			key = "refusal"
		}
		s.chatChunk(out, map[string]any{key: text}, nil, nil)
	case GenerateContent:
		if b.kind != "refusal" {
			s.geminiChunk(out, []any{map[string]any{"text": text}}, "", nil)
		}
	case Messages:
		s.messagesEvent(out, "content_block_delta", map[string]any{"index": i, "delta": map[string]any{"type": "text_delta", "text": text}})
	case Responses:
		kind := "response.output_text.delta"
		value := map[string]any{"output_index": i, "content_index": 0, "item_id": s.textItemID(i), "delta": text}
		if b.kind == "refusal" {
			kind = "response.refusal.delta"
		} else {
			value["logprobs"] = []any{}
		}
		s.step(out, kind, value)
	}
}
func (s *streamConversion) emitTextEnd(out *outgoingEvents, b *streamBlock, text, status string) {
	i := b.wireIndex
	switch s.target {
	case Messages:
		s.messagesEvent(out, "content_block_stop", map[string]any{"index": i})
	case Responses:
		kind, key := "response.output_text.done", "text"
		if b.kind == "refusal" {
			kind, key = "response.refusal.done", "refusal"
		}
		field := map[string]any{"output_index": i, "content_index": 0, "item_id": s.textItemID(i), key: text}
		if b.kind == "text" {
			field["logprobs"] = []any{}
		}
		s.step(out, kind, field)
		part := s.textPart(b, text)
		s.step(out, "response.content_part.done", map[string]any{"output_index": i, "content_index": 0, "item_id": s.textItemID(i), "part": part})
		item := map[string]any{"type": "message", "id": s.textItemID(i), "status": status, "role": "assistant", "content": []any{part}}
		s.step(out, "response.output_item.done", map[string]any{"output_index": i, "item": item})
	}
}
func (s *streamConversion) responsesItemStatus() string {
	if (s.r.stop == "length" || s.r.stop == "blocked") && s.cursor == len(s.blocks)-1 {
		return "incomplete"
	}
	return "completed"
}

func (s *streamConversion) emitWhole(out *outgoingEvents, b *streamBlock) error {
	if b.kind == "tool" {
		if b.argsBuf.Len() > 0 {
			args, err := parseObjectJSON(b.argsBuf.String())
			if err != nil {
				return errors.New("incomplete streamed tool arguments")
			}
			b.args = args
		}
		if b.name == "" || b.args == nil || b.id == "" && !b.geminiID {
			return errors.New("incomplete streamed tool call")
		}
		if b.geminiID {
			b.id = EncodeToolID(Replay{ID: b.id, Signature: b.signature, Key: fmt.Sprintf("%s-%d", s.r.id, s.cursor)})
			b.signature = ""
			b.geminiID = false
		}
		i := s.wireIndex
		s.wireIndex++
		switch s.target {
		case ChatCompletions:
			index := s.toolIndex
			s.toolIndex++
			s.chatChunk(out, map[string]any{"tool_calls": []any{map[string]any{"index": index, "id": b.id, "type": "function", "function": map[string]any{"name": b.name, "arguments": objectJSON(b.args)}}}}, nil, nil)
		case Responses:
			item, err := responsesOutputItem(s.r, i, b.value(), s.responsesItemStatus())
			if err != nil {
				return err
			}
			args := item["arguments"]
			start := map[string]any{"type": "function_call", "id": item["id"], "call_id": b.id, "name": b.name, "arguments": "", "status": "in_progress"}
			s.step(out, "response.output_item.added", map[string]any{"output_index": i, "item": start})
			s.step(out, "response.function_call_arguments.delta", map[string]any{"output_index": i, "item_id": item["id"], "delta": args})
			s.step(out, "response.function_call_arguments.done", map[string]any{"output_index": i, "item_id": item["id"], "name": b.name, "arguments": args})
			s.step(out, "response.output_item.done", map[string]any{"output_index": i, "item": item})
		case Messages:
			s.messagesEvent(out, "content_block_start", map[string]any{"index": i, "content_block": map[string]any{"type": "tool_use", "id": b.id, "name": b.name, "input": map[string]any{}}})
			s.messagesEvent(out, "content_block_delta", map[string]any{"index": i, "delta": map[string]any{"type": "input_json_delta", "partial_json": objectJSON(b.args)}})
			s.messagesEvent(out, "content_block_stop", map[string]any{"index": i})
		case GenerateContent:
			parts, err := encodeNativeBlock(s.target, b.value(), map[string]block{})
			if err != nil {
				return err
			}
			s.geminiChunk(out, parts, "", nil)
		}
		return nil
	}
	switch s.target {
	case ChatCompletions:
		value := b.value()
		offset := s.chatContentBytes - b.sent
		switch value.kind {
		case "text":
			if len(value.text) > b.sent {
				s.chatChunk(out, map[string]any{"content": value.text[b.sent:]}, nil, nil)
			}
		case "thought":
			if value.text != "" {
				s.chatChunk(out, map[string]any{"reasoning_content": value.text}, nil, nil)
			}
		default:
			return fmt.Errorf("Chat cannot encode %q output", value.kind)
		}
		if item := chatReasoningItem(value, offset); item != nil {
			delta := map[string]any{"reasoning": []any{item}}
			if details := chatReasoningDetails([]any{item}, s.reasoningDetailIndex); len(details) > 0 {
				delta["reasoning_details"] = details
				s.reasoningDetailIndex += len(details)
			}
			s.chatChunk(out, delta, nil, nil)
		}
	case Responses:
		items, err := responsesOutputItems(s.r, s.wireIndex, b.value(), s.responsesItemStatus())
		if err != nil {
			return err
		}
		for _, item := range items {
			if item["type"] == "message" {
				b.wireIndex = s.wireIndex
				text := b.value().text
				s.emitTextStart(out, b)
				s.emitTextDelta(out, b, text)
				s.emitTextEnd(out, b, text, str(item["status"]))
			} else {
				s.emitResponsesReasoning(out, item)
			}
			s.wireIndex++
		}
	case GenerateContent:
		parts, err := encodeNativeBlock(s.target, b.value(), map[string]block{})
		if err != nil {
			return err
		}
		s.geminiChunk(out, parts, "", nil)
	case Messages:
		parts, err := encodeMessagesBlock(b.value(), s.responsesReplay)
		if err != nil {
			return err
		}
		for _, raw := range parts {
			part := object(raw)
			i := s.wireIndex
			s.wireIndex++
			switch str(part["type"]) {
			case "text":
				s.messagesEvent(out, "content_block_start", map[string]any{"index": i, "content_block": map[string]any{"type": "text", "text": ""}})
				s.messagesEvent(out, "content_block_delta", map[string]any{"index": i, "delta": map[string]any{"type": "text_delta", "text": part["text"]}})
			case "redacted_thinking":
				s.messagesEvent(out, "content_block_start", map[string]any{"index": i, "content_block": part})
			case "thinking":
				s.messagesEvent(out, "content_block_start", map[string]any{"index": i, "content_block": map[string]any{"type": "thinking", "thinking": ""}})
				if text := str(part["thinking"]); text != "" {
					s.messagesEvent(out, "content_block_delta", map[string]any{"index": i, "delta": map[string]any{"type": "thinking_delta", "thinking": text}})
				}
				s.messagesEvent(out, "content_block_delta", map[string]any{"index": i, "delta": map[string]any{"type": "signature_delta", "signature": part["signature"]}})
			default:
				return errors.New("unsupported Messages streaming output")
			}
			s.messagesEvent(out, "content_block_stop", map[string]any{"index": i})
		}
	default:
		return fmt.Errorf("%s cannot represent Gemini signed or media output", s.target)
	}
	return nil
}

func (s *streamConversion) emitResponsesReasoning(out *outgoingEvents, item map[string]any) {
	start := map[string]any{"type": "reasoning", "id": item["id"], "summary": []any{}, "status": "in_progress"}
	s.step(out, "response.output_item.added", map[string]any{"output_index": s.wireIndex, "item": start})
	for i, value := range list(item["summary"]) {
		part := object(value)
		text := part["text"]
		s.step(out, "response.reasoning_summary_part.added", map[string]any{
			"output_index": s.wireIndex, "item_id": item["id"], "summary_index": i, "part": map[string]any{"type": "summary_text", "text": ""},
		})
		s.step(out, "response.reasoning_summary_text.delta", map[string]any{
			"output_index": s.wireIndex, "item_id": item["id"], "summary_index": i, "delta": text,
		})
		s.step(out, "response.reasoning_summary_text.done", map[string]any{
			"output_index": s.wireIndex, "item_id": item["id"], "summary_index": i, "text": text,
		})
		s.step(out, "response.reasoning_summary_part.done", map[string]any{
			"output_index": s.wireIndex, "item_id": item["id"], "summary_index": i, "part": part,
		})
	}
	s.step(out, "response.output_item.done", map[string]any{"output_index": s.wireIndex, "item": item})
}

func (s *streamConversion) emitEnd(out *outgoingEvents) error {
	switch s.target {
	case ChatCompletions:
		s.chatChunk(out, map[string]any{}, targetStop(s.target, s.r.stop), nil)
		if usage := encodeUsage(s.target, s.r.usage); usage != nil {
			s.chatChunk(out, nil, nil, usage)
		}
		out.events = append(out.events, Event{Data: json.RawMessage("[DONE]")})
	case Messages:
		usage := encodeUsage(s.target, s.r.usage)
		if usage == nil {
			usage = map[string]any{"output_tokens": 0}
		}
		s.messagesEvent(out, "message_delta", map[string]any{"delta": map[string]any{"stop_reason": targetStop(s.target, s.r.stop), "stop_sequence": nonempty(s.r.stopSequence)}, "usage": usage})
		s.messagesEvent(out, "message_stop", map[string]any{})
	case Responses:
		final, err := encodeResponse(s.target, s.r, s.responsesReplay)
		if err != nil {
			return err
		}
		s.step(out, "response."+str(final["status"]), map[string]any{"response": final})
	case GenerateContent:
		s.geminiChunk(out, nil, targetStop(s.target, s.r.stop), encodeUsage(s.target, s.r.usage))
	}
	return nil
}
