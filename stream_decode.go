package protocolbridge

import (
	"errors"
	"fmt"
	"strings"
)

const streamByteLimit = 32 << 20

type streamBlock struct {
	block
	textBuf, argsBuf strings.Builder
	closed           bool
	sent             int
	opened           bool
	wireIndex        int
	position         int
}

type streamConversion struct {
	source, target                                Protocol
	responsesReplay                               *MessagesResponsesReplay
	r                                             response
	blocks                                        []*streamBlock
	keys                                          map[string]*streamBlock
	usage                                         map[string]any
	terminal                                      bool
	latestGeminiText                              *streamBlock
	sawEvent                                      bool
	chatContentBytes                              int
	reasoningDetailIndex                          int
	started                                       bool
	deferResponsesReasoning                       bool
	latestResponsesText                           int
	deferredResponsesReasoning                    []int
	cursor, wireIndex, toolIndex, sequence, bytes int
}

func (s *streamConversion) namedPart(key, kind string) (*streamBlock, error) {
	if b := s.keys[key]; b != nil {
		if b.kind != kind {
			return nil, errors.New("stream block changed type")
		}
		return b, nil
	}
	b := &streamBlock{block: block{kind: kind}, position: len(s.blocks)}
	s.blocks = append(s.blocks, b)
	s.keys[key] = b
	return b, nil
}

func (s *streamConversion) addPart(kind string) *streamBlock {
	b := &streamBlock{block: block{kind: kind}, position: len(s.blocks)}
	s.blocks = append(s.blocks, b)
	return b
}

func (b *streamBlock) appendText(v string) { b.textBuf.WriteString(v) }
func (b *streamBlock) value() block {
	out := b.block
	if b.textBuf.Len() > 0 {
		out.text = b.textBuf.String()
	}
	return out
}

func (s *streamConversion) read(chunk map[string]any) error {
	event := str(chunk["type"])
	if chunk["error"] != nil || event == "error" || event == "response.failed" {
		return errors.New("upstream returned a stream error")
	}
	switch s.source {
	case ChatCompletions:
		return s.readChat(chunk)
	case Messages:
		return s.readMessages(chunk)
	case Responses:
		return s.readResponses(chunk)
	case GenerateContent:
		return s.readGemini(chunk)
	}
	return errors.New("unknown stream source")
}

func (s *streamConversion) mergeUsage(raw any) error {
	if raw == nil {
		return nil
	}
	usage := object(raw)
	if usage == nil {
		return errors.New("usage must be an object")
	}
	for k, v := range usage {
		if child := object(v); child != nil {
			old := object(s.usage[k])
			if old == nil {
				old = map[string]any{}
			}
			for key, value := range child {
				old[key] = value
			}
			s.usage[k] = old
		} else {
			s.usage[k] = v
		}
	}
	var err error
	s.r.usage, err = decodeUsage(s.source, s.usage)
	return err
}

func indexOf(value any) (int64, error) {
	i, ok := tokenCount(value)
	if !ok || i > 1<<20 {
		return 0, errors.New("invalid stream content index")
	}
	return i, nil
}

func (s *streamConversion) readChat(chunk map[string]any) error {
	if err := s.mergeUsage(chunk["usage"]); err != nil {
		return err
	}
	choices := list(chunk["choices"])
	if len(choices) == 0 {
		return nil
	}
	if len(choices) != 1 || s.terminal {
		return errors.New("unexpected Chat stream choice")
	}
	choice := object(choices[0])
	if i, err := indexOf(choice["index"]); err != nil || i != 0 {
		return errors.New("expected Chat choice zero")
	}
	delta := object(choice["delta"])
	if delta["function_call"] != nil || delta["reasoning_content"] != nil || delta["audio"] != nil {
		return errors.New("unsupported Chat stream delta")
	}
	for _, kind := range []string{"text", "refusal"} {
		key := kind
		if kind == "text" {
			key = "content"
		}
		if text := str(delta[key]); text != "" {
			b := s.keys[kind]
			if b == nil || b.closed {
				s.closeOpenText()
				b = s.addPart(kind)
				s.keys[kind] = b
			}
			b.appendText(text)
		}
	}
	for _, item := range list(delta["tool_calls"]) {
		s.closeOpenText()
		call := object(item)
		i, err := indexOf(call["index"])
		if err != nil {
			return err
		}
		b, err := s.namedPart(fmt.Sprintf("tool:%d", i), "tool")
		if err != nil {
			return err
		}
		if call["type"] != nil && call["type"] != "function" {
			return errors.New("unsupported Chat tool type")
		}
		if id := str(call["id"]); id != "" {
			if b.id != "" && b.id != id {
				return errors.New("Chat tool ID changed during streaming")
			}
			b.id = id
		}
		fn := object(call["function"])
		b.name += str(fn["name"])
		b.argsBuf.WriteString(str(fn["arguments"]))
	}
	if raw := str(choice["finish_reason"]); raw != "" {
		stop, err := decodeStop(ChatCompletions, raw, false)
		if err != nil {
			return err
		}
		s.r.stop = stop
		s.terminal = true
	}
	return nil
}

func (s *streamConversion) closeOpenText() {
	for _, key := range []string{"text", "refusal"} {
		if b := s.keys[key]; b != nil {
			b.closed = true
		}
	}
}

func (s *streamConversion) readMessages(chunk map[string]any) error {
	event := str(chunk["type"])
	if s.terminal && event != "ping" {
		return errors.New("Messages event arrived after message_stop")
	}
	switch event {
	case "ping":
	case "message_start":
		if s.keys["messages-start"] != nil {
			return errors.New("duplicate Messages message_start")
		}
		msg := object(chunk["message"])
		if msg == nil || len(list(msg["content"])) != 0 {
			return errors.New("invalid Messages message_start")
		}
		s.keys["messages-start"] = &streamBlock{}
		return s.mergeUsage(msg["usage"])
	case "content_block_start", "content_block_delta", "content_block_stop":
		if s.keys["messages-start"] == nil {
			return errors.New("Messages stream omitted message_start")
		}
		i, err := indexOf(chunk["index"])
		if err != nil {
			return err
		}
		key := fmt.Sprintf("messages:%d", i)
		if event == "content_block_start" {
			if s.keys[key] != nil {
				return errors.New("duplicate Messages stream block")
			}
			block := object(chunk["content_block"])
			switch str(block["type"]) {
			case "text":
				b, _ := s.namedPart(key, "text")
				b.appendText(str(block["text"]))
			case "tool_use":
				b, _ := s.namedPart(key, "tool")
				b.id, b.name, b.args = str(block["id"]), str(block["name"]), object(block["input"])
			case "thinking", "redacted_thinking":
				b, _ := s.namedPart(key, "thought")
				b.reasoningProtocol, b.reasoningItem = Messages, block
				b.appendText(str(block["thinking"]))
			default:
				return fmt.Errorf("unsupported Messages streaming block %q", str(block["type"]))
			}
			return nil
		}
		b := s.keys[key]
		if b == nil || b.closed {
			return errors.New("Messages delta does not reference an open block")
		}
		if event == "content_block_stop" {
			if b.kind == "thought" {
				if b.reasoningItem["type"] == "thinking" {
					b.reasoningItem["thinking"] = b.textBuf.String()
				}
				if _, err := messagesReasoningBlock(b.reasoningItem); err != nil {
					return err
				}
			}
			b.closed = true
			return nil
		}
		d := object(chunk["delta"])
		switch {
		case b.kind == "text" && d["type"] == "text_delta":
			b.appendText(str(d["text"]))
		case b.kind == "tool" && d["type"] == "input_json_delta":
			b.argsBuf.WriteString(str(d["partial_json"]))
		case b.kind == "thought" && b.reasoningItem["type"] == "thinking" && d["type"] == "thinking_delta":
			b.appendText(str(d["thinking"]))
		case b.kind == "thought" && b.reasoningItem["type"] == "thinking" && d["type"] == "signature_delta":
			if str(b.reasoningItem["signature"]) != "" {
				return errors.New("duplicate Messages thinking signature")
			}
			b.reasoningItem["signature"] = d["signature"]
		default:
			return errors.New("unsupported Messages stream delta")
		}
	case "message_delta":
		if s.keys["messages-start"] == nil {
			return errors.New("Messages stream omitted message_start")
		}
		delta := object(chunk["delta"])
		if raw := str(delta["stop_reason"]); raw != "" {
			stop, err := decodeStop(Messages, raw, false)
			if err != nil {
				return err
			}
			s.r.stop, s.r.stopSequence = stop, str(delta["stop_sequence"])
		}
		return s.mergeUsage(chunk["usage"])
	case "message_stop":
		if s.r.stop == "" {
			return errors.New("Messages message_stop omitted a stop reason")
		}
		for _, b := range s.blocks {
			if !b.closed {
				return errors.New("Messages stopped with an open block")
			}
		}
		s.terminal = true
	default:
		return fmt.Errorf("unsupported Messages event %q", event)
	}
	return nil
}

func (s *streamConversion) responsesPart(chunk map[string]any, kind string, isTool bool) (*streamBlock, error) {
	i, err := indexOf(chunk["output_index"])
	if err != nil {
		return nil, err
	}
	key := fmt.Sprintf("responses:%d:tool", i)
	if !isTool {
		j, err := indexOf(chunk["content_index"])
		if err != nil {
			return nil, err
		}
		key = fmt.Sprintf("responses:%d:%d", i, j)
	}
	return s.namedPart(key, kind)
}

func (s *streamConversion) readResponses(chunk map[string]any) error {
	event := str(chunk["type"])
	if s.terminal {
		return errors.New("Responses event arrived after termination")
	}
	switch event {
	case "response.created", "response.in_progress":
		r := object(chunk["response"])
		s.r.created, _ = tokenCount(r["created_at"])
	case "response.output_item.added", "response.output_item.done":
		item := object(chunk["item"])
		switch str(item["type"]) {
		case "message":
			if event == "response.output_item.done" {
				for i, data := range list(item["content"]) {
					copyChunk := map[string]any{"output_index": chunk["output_index"], "content_index": i, "part": data}
					if err := s.setResponsesContent(copyChunk, true); err != nil {
						return err
					}
				}
			}
		case "reasoning":
			b, err := s.responsesPart(chunk, "thought", true)
			if err != nil {
				return err
			}
			if event == "response.output_item.done" {
				b.block = responsesReasoningBlock(item)
				b.closed = true
			}
		case "function_call":
			b, err := s.responsesPart(chunk, "tool", true)
			if err != nil {
				return err
			}
			b.id, b.name = str(item["call_id"]), str(item["name"])
			if event == "response.output_item.done" {
				if err := setStreamArguments(b, str(item["arguments"])); err != nil {
					return err
				}
				b.closed = true
			} else if args := str(item["arguments"]); args != "" {
				b.argsBuf.WriteString(args)
			}
		default:
			return fmt.Errorf("unsupported Responses streaming item %q", str(item["type"]))
		}
	case "response.reasoning_summary_part.added", "response.reasoning_summary_part.done",
		"response.reasoning_summary_text.delta", "response.reasoning_summary_text.done",
		"response.reasoning_text.delta", "response.reasoning_text.done":
		return s.observeResponsesReasoning(chunk)
	case "response.content_part.added":
		return s.setResponsesContent(chunk, false)
	case "response.content_part.done":
		return s.setResponsesContent(chunk, true)
	case "response.output_text.delta", "response.refusal.delta", "response.output_text.done", "response.refusal.done":
		kind := "text"
		if strings.Contains(event, ".refusal.") {
			kind = "refusal"
		}
		b, err := s.responsesPart(chunk, kind, false)
		if err != nil {
			return err
		}
		if strings.HasSuffix(event, ".delta") {
			if b.closed {
				return errors.New("Responses text delta arrived after closure")
			}
			delta := str(chunk["delta"])
			b.appendText(delta)
			if kind == "text" && delta != "" && b.position > s.latestResponsesText {
				s.latestResponsesText = b.position
			}
		} else {
			text := str(chunk[kind])
			if err := setStreamText(b, text); err != nil {
				return err
			}
		}
	case "response.function_call_arguments.delta", "response.function_call_arguments.done":
		b, err := s.responsesPart(chunk, "tool", true)
		if err != nil {
			return err
		}
		if event == "response.function_call_arguments.delta" {
			if b.closed {
				return errors.New("Responses tool delta arrived after closure")
			}
			b.argsBuf.WriteString(str(chunk["delta"]))
		} else {
			if err := setStreamArguments(b, str(chunk["arguments"])); err != nil {
				return err
			}
		}
	case "response.completed", "response.incomplete":
		r, err := decodeResponse(Responses, object(chunk["response"]))
		if err != nil {
			return err
		}
		if err := s.reconcileResponses(r); err != nil {
			return err
		}
		s.r.usage = r.usage
		s.r.stop = r.stop
		s.r.created = r.created
		s.terminal = true
	default:
		return fmt.Errorf("unsupported Responses event %q", event)
	}
	return nil
}

// The completed reasoning item is authoritative. Its partial text is not a
// separate output block and must not be emitted as assistant text.
func (s *streamConversion) observeResponsesReasoning(chunk map[string]any) error {
	b, err := s.responsesPart(chunk, "thought", true)
	if err != nil {
		return err
	}
	if b.closed {
		return errors.New("Responses reasoning event arrived after closure")
	}
	return nil
}

func (s *streamConversion) setResponsesContent(chunk map[string]any, closed bool) error {
	p := object(chunk["part"])
	kind, key := "text", "text"
	switch str(p["type"]) {
	case "reasoning_text":
		return s.observeResponsesReasoning(chunk)
	case "output_text":
	case "refusal":
		kind, key = "refusal", "refusal"
	default:
		return errors.New("unsupported Responses stream content")
	}
	b, err := s.responsesPart(chunk, kind, false)
	if err != nil {
		return err
	}
	if err := setStreamText(b, str(p[key])); err != nil {
		return err
	}
	if closed {
		b.closed = true
	}
	return nil
}

func setStreamText(b *streamBlock, current string) error {
	old := b.textBuf.String()
	if !strings.HasPrefix(current, old) {
		return errors.New("stream terminal text conflicts with emitted deltas")
	}
	b.appendText(current[len(old):])
	return nil
}

func setStreamArguments(b *streamBlock, args string) error {
	old := b.argsBuf.String()
	if !strings.HasPrefix(args, old) {
		return errors.New("stream terminal arguments conflict with deltas")
	}
	b.argsBuf.WriteString(args[len(old):])
	return nil
}

// sameResponsesReasoningItem reports whether a closed streamed reasoning item
// matches the terminal one. Some Responses upstreams re-encrypt the same
// reasoning between output_item.done and response.completed: the ciphertext
// differs while every other field matches. Both forms replay upstream, so only
// that case is accepted. Any other drift still fails the stream.
func sameResponsesReasoningItem(streamed, terminal map[string]any) bool {
	if str(streamed["encrypted_content"]) == "" || str(terminal["encrypted_content"]) == "" {
		return objectJSON(streamed) == objectJSON(terminal)
	}
	a, b := map[string]any{}, map[string]any{}
	for k, v := range streamed {
		if k != "encrypted_content" {
			a[k] = v
		}
	}
	for k, v := range terminal {
		if k != "encrypted_content" {
			b[k] = v
		}
	}
	return objectJSON(a) == objectJSON(b)
}

func (s *streamConversion) reconcileResponses(r response) error {
	if len(s.blocks) > len(r.blocks) {
		return errors.New("Responses terminal output omitted streamed blocks")
	}
	for i, full := range r.blocks {
		if i == len(s.blocks) {
			b := s.addPart(full.kind)
			b.block, b.closed = full, true
			continue
		}
		b := s.blocks[i]
		if full.kind != b.kind {
			return errors.New("Responses terminal output changed block type")
		}
		if b.kind == "tool" {
			if b.id != "" && b.id != full.id || b.name != "" && b.name != full.name {
				return errors.New("Responses terminal output changed tool identity")
			}
			if b.argsBuf.Len() > 0 {
				args, err := parseObjectJSON(b.argsBuf.String())
				if err != nil || objectJSON(args) != objectJSON(full.args) {
					return errors.New("Responses terminal output changed tool arguments")
				}
			}
			b.id, b.name, b.args = full.id, full.name, full.args
		} else if b.kind == "thought" {
			if b.closed {
				// The streamed item was already emitted to the client, so it
				// stays authoritative for replay once it has been closed.
				if !sameResponsesReasoningItem(b.reasoningItem, full.reasoningItem) {
					return errors.New("Responses terminal output changed reasoning history")
				}
			} else {
				b.block = full
			}
		} else if err := setStreamText(b, full.text); err != nil {
			return err
		}
		b.closed = true
	}
	return nil
}

func (s *streamConversion) readGemini(chunk map[string]any) error {
	if err := s.mergeUsage(chunk["usageMetadata"]); err != nil {
		return err
	}
	candidates := list(chunk["candidates"])
	if len(candidates) == 0 {
		if str(object(chunk["promptFeedback"])["blockReason"]) != "" {
			s.r.stop = "blocked"
			s.terminal = true
		}
		return nil
	}
	if len(candidates) != 1 || s.terminal {
		return errors.New("unexpected Gemini streaming candidates")
	}
	candidate := object(candidates[0])
	for _, raw := range list(object(candidate["content"])["parts"]) {
		b, err := geminiBlock(object(raw))
		if err != nil {
			return err
		}
		if b.kind == "text" && b.signature == "" {
			if b.text == "" {
				continue
			}
			if s.latestGeminiText == nil {
				s.latestGeminiText = s.addPart("text")
			}
			s.latestGeminiText.appendText(b.text)
			continue
		}
		if s.latestGeminiText != nil {
			s.latestGeminiText.closed = true
			s.latestGeminiText = nil
		}
		if s.target == Messages && b.kind == "thought" && b.signature == "" {
			// Gemini streams display-only summaries without a signature. A
			// Messages thinking block must carry a replayable signature.
			continue
		}
		if b.kind == "tool" {
			b.geminiID = true
		}
		seg := s.addPart(b.kind)
		seg.block, seg.closed = b, true
	}
	if finish := str(candidate["finishReason"]); finish != "" && finish != "FINISH_REASON_UNSPECIFIED" {
		hasTool := false
		for _, b := range s.blocks {
			if b.kind == "tool" {
				hasTool = true
				break
			}
		}
		stop, err := decodeStop(GenerateContent, finish, hasTool)
		if err != nil {
			return err
		}
		s.r.stop, s.terminal = stop, true
	}
	return nil
}
