package protocolbridge

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
)

type GeminiMessagesStream struct {
	model, id        string
	index            int
	active           string
	started, hasTool bool
	stop             string
	usage            map[string]any
}

func NewGeminiMessagesStream(model, requestID string) *GeminiMessagesStream {
	digest := sha256.Sum256([]byte(requestID))
	return &GeminiMessagesStream{model: model, id: fmt.Sprintf("msg_%x", digest[:16]), usage: map[string]any{}}
}

func (s *GeminiMessagesStream) Push(chunk map[string]any) ([]map[string]any, error) {
	if chunk["error"] != nil {
		return nil, errors.New("Gemini returned a stream error")
	}
	for key, value := range object(chunk["usageMetadata"]) {
		s.usage[key] = value
	}
	candidates := list(chunk["candidates"])
	if len(candidates) == 0 {
		if str(object(chunk["promptFeedback"])["blockReason"]) != "" {
			s.stop = "refusal"
		}
		return nil, nil
	}
	if len(candidates) > 1 || s.stop != "" {
		return nil, errors.New("Gemini returned unexpected candidates")
	}
	candidate := object(candidates[0])
	events := []map[string]any{}
	for part := range GeminiCandidateParts(candidate) {
		if err := s.part(part, &events); err != nil {
			return nil, err
		}
	}
	switch finish := str(candidate["finishReason"]); finish {
	case "", "FINISH_REASON_UNSPECIFIED":
	case "STOP":
		s.stop = "end_turn"
		if s.hasTool {
			s.stop = "tool_use"
		}
	case "MAX_TOKENS":
		s.stop = "max_tokens"
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		s.stop = "refusal"
	default:
		return nil, fmt.Errorf("unsupported Gemini finish reason %q", finish)
	}
	return events, nil
}

func (s *GeminiMessagesStream) start(events *[]map[string]any) {
	if s.started {
		return
	}
	s.started = true
	usage := s.messagesUsage()
	usage["output_tokens"] = 0
	*events = append(*events, map[string]any{"type": "message_start", "message": map[string]any{
		"id": s.id, "type": "message", "role": "assistant", "model": s.model,
		"content": []any{}, "stop_reason": nil, "stop_sequence": nil, "usage": usage,
	}})
}

func (s *GeminiMessagesStream) open(events *[]map[string]any, block map[string]any) {
	s.start(events)
	s.close(events)
	s.active = str(block["type"])
	*events = append(*events, map[string]any{"type": "content_block_start", "index": s.index, "content_block": block})
}

func (s *GeminiMessagesStream) delta(events *[]map[string]any, kind, key, value string) {
	*events = append(*events, map[string]any{"type": "content_block_delta", "index": s.index, "delta": map[string]any{"type": kind, key: value}})
}

func (s *GeminiMessagesStream) close(events *[]map[string]any) {
	if s.active == "" {
		return
	}
	*events = append(*events, map[string]any{"type": "content_block_stop", "index": s.index})
	s.index++
	s.active = ""
}

func (s *GeminiMessagesStream) part(part GeminiPart, events *[]map[string]any) error {
	signature := part.Signature
	if part.Thought {
		// The Messages bridge currently supports opaque replay, with no public
		// opt-in to Gemini's thought summaries.
		if signature != "" {
			s.signatureBlock(events, "thought", signature, part.Text)
		}
		return nil
	}
	if call := part.FunctionCall; call != nil {
		name := str(call["name"])
		args := object(call["args"])
		if name == "" || call["partialArgs"] != nil || call["willContinue"] == true || (call["args"] != nil && args == nil) {
			return errors.New("Gemini returned an unsupported function call")
		}
		if args == nil {
			args = map[string]any{}
		}
		raw, err := json.Marshal(args)
		if err != nil {
			return err
		}
		s.close(events)
		id := EncodeToolID(Replay{Key: fmt.Sprintf("%s-%d", s.id, s.index), ID: str(call["id"]), Signature: signature})
		s.open(events, map[string]any{"type": "tool_use", "name": name, "id": id, "input": map[string]any{}})
		s.delta(events, "input_json_delta", "partial_json", string(raw))
		s.hasTool = true
		s.close(events)
		return nil
	}
	if part.HasText || part.SignatureOnly {
		if signature != "" {
			if part.Text == "" {
				s.signatureBlock(events, "empty_text", signature, "")
			} else {
				// A signed part remains a standalone block on replay.
				s.open(events, map[string]any{"type": "text", "text": ""})
				s.delta(events, "text_delta", "text", part.Text)
				s.signatureBlock(events, "text", signature, "")
			}
		} else if part.Text != "" {
			if s.active != "text" {
				s.open(events, map[string]any{"type": "text", "text": ""})
			}
			s.delta(events, "text_delta", "text", part.Text)
		}
		return nil
	}
	return errors.New("Gemini returned an unsupported content part")
}

func (s *GeminiMessagesStream) signatureBlock(events *[]map[string]any, kind, signature, text string) {
	s.open(events, map[string]any{"type": "thinking", "thinking": ""})
	if text != "" {
		s.delta(events, "thinking_delta", "thinking", text)
	}
	s.delta(events, "signature_delta", "signature", EncodeSignature(kind, signature))
	s.close(events)
}

func (s *GeminiMessagesStream) Finish() ([]map[string]any, error) {
	if s.stop == "" || (!s.started && s.stop != "refusal") {
		return nil, errors.New("Gemini stream ended without a complete Messages response")
	}
	events := []map[string]any{}
	s.start(&events)
	s.close(&events)
	events = append(events,
		map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": s.stop, "stop_sequence": nil}, "usage": s.messagesUsage()},
		map[string]any{"type": "message_stop"},
	)
	return events, nil
}

func (s *GeminiMessagesStream) messagesUsage() map[string]any {
	count := func(key string) float64 {
		n, _ := number(s.usage[key])
		return n
	}
	input := count("promptTokenCount") + count("toolUsePromptTokenCount")
	cached := count("cachedContentTokenCount")
	usage := map[string]any{
		"input_tokens":  max(0, input-cached),
		"output_tokens": count("candidatesTokenCount") + count("thoughtsTokenCount"),
	}
	if _, ok := s.usage["cachedContentTokenCount"]; ok {
		usage["cache_read_input_tokens"] = cached
	}
	return usage
}
