package protocolbridge

import (
	"errors"
	"strings"
)

// chatGeminiReasoning carries provider continuation data in the structured
// Chat reasoning field alongside the ordinary display fields.
func chatGeminiReasoning(b block, offset int) map[string]any {
	if b.signature == "" {
		return nil
	}
	kind := b.kind
	if kind == "text" && b.text == "" {
		kind = "empty_text"
	}
	if b.signatureOnly {
		kind = "signature_only"
		if b.kind == "thought" {
			kind = "thought_signature_only"
		}
	}
	return map[string]any{"type": "thinking", "thinking": b.text, "signature": responsesReplayPrefix + kind + ":" + b.signature, "text_offset": offset}
}

func restoreChatGeminiReasoning(t *turn, raw any) error {
	if raw == nil {
		return nil
	}
	items, ok := raw.([]any)
	if !ok {
		// A display-only reasoning string has no replay semantics.
		if _, ok := raw.(string); ok {
			return nil
		}
		return errors.New("Chat reasoning history must contain reasoning blocks")
	}
	if len(items) == 0 {
		return nil
	}
	if t.role != "assistant" {
		return errors.New("Chat reasoning history requires an assistant turn")
	}
	first := object(items[0])
	_, _, gemini := DecodeResponsesGeminiSignature(str(first["signature"]))
	if !gemini {
		var blocks []block
		for _, raw := range items {
			item := object(raw)
			switch item["type"] {
			case "reasoning":
				if str(item["encrypted_content"]) != "" {
					blocks = append(blocks, responsesReasoningBlock(item))
				}
			case "thinking", "redacted_thinking":
				b, err := messagesReasoningBlock(item)
				if err != nil {
					return err
				}
				blocks = append(blocks, b)
			default:
				return errors.New("unsupported Chat reasoning history")
			}
		}
		t.blocks = append(blocks, t.blocks...)
		return nil
	}
	var content string
	if len(t.blocks) == 1 && t.blocks[0].kind == "text" {
		content = t.blocks[0].text
		t.blocks = nil
	} else if len(t.blocks) != 0 {
		return errors.New("Gemini Chat reasoning replay requires plain assistant text")
	}
	position := 0
	for _, item := range items {
		replay := object(item)
		text, validText := replay["thinking"].(string)
		kind, signature, validSig := DecodeResponsesGeminiSignature(str(replay["signature"]))
		rawOffset, offsetErr := indexOf(replay["text_offset"])
		offset := int(rawOffset)
		if replay["type"] != "thinking" || !validText || !validSig || offsetErr != nil ||
			offset < position || offset-position > len(content) {
			return errors.New("unsupported Chat reasoning history")
		}
		if prefix := offset - position; prefix > 0 {
			t.blocks = append(t.blocks, block{kind: "text", text: content[:prefix]})
			content = content[prefix:]
			position = offset
		}
		switch kind {
		case "text":
			after, ok := strings.CutPrefix(content, text)
			if !ok || text == "" {
				return errors.New("signed Chat text is missing from assistant content")
			}
			t.blocks = append(t.blocks, block{kind: "text", text: text, signature: signature})
			content, position = after, position+len(text)
		case "empty_text", "signature_only":
			if text != "" {
				return errors.New("signature-only Chat replay contains text")
			}
			t.blocks = append(t.blocks, block{kind: "text", signature: signature, signatureOnly: kind == "signature_only"})
		case "thought", "thought_signature_only":
			if kind == "thought_signature_only" && text != "" {
				return errors.New("signature-only Chat thought contains text")
			}
			t.blocks = append(t.blocks, block{kind: "thought", text: text, signature: signature, signatureOnly: kind == "thought_signature_only"})
		}
	}
	if content != "" {
		t.blocks = append(t.blocks, block{kind: "text", text: content})
	}
	return nil
}
