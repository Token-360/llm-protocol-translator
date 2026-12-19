package protocolbridge

import (
	"fmt"
	"strconv"
	"strings"
)

// Chat messages carry replayable reasoning twice: natively under reasoning and
// in the OpenRouter-compatible reasoning_details extension. Each entry keeps
// the provider's opaque state verbatim; format names the issuing protocol.
const (
	chatDetailText      = "reasoning.text"
	chatDetailEncrypted = "reasoning.encrypted"

	chatDetailResponses = "openai-responses-v1"
	chatDetailClaude    = "anthropic-claude-v1"
	chatDetailGemini    = "google-gemini-v1"

	// Gemini signatures depend on their position in the assistant content, so
	// the detail payload carries the content span next to the native signature.
	chatDetailGeminiPrefix = "llmp-gc-chat-v1:"
)

// chatReasoningDetails mirrors native Chat reasoning items into
// reasoning_details. startIndex continues numbering across stream frames of
// one assistant message. Items without replayable state are skipped.
func chatReasoningDetails(items []any, startIndex int) []any {
	var out []any
	for _, raw := range items {
		detail := chatReasoningDetail(object(raw))
		if detail == nil {
			continue
		}
		detail["index"] = startIndex + len(out)
		out = append(out, detail)
	}
	return out
}

func chatReasoningDetail(item map[string]any) map[string]any {
	switch item["type"] {
	case "reasoning":
		data := str(item["encrypted_content"])
		if data == "" {
			return nil
		}
		detail := map[string]any{"type": chatDetailEncrypted, "data": data, "format": chatDetailResponses}
		if id := str(item["id"]); id != "" {
			detail["id"] = id
		}
		return detail
	case "redacted_thinking":
		if data := str(item["data"]); data != "" {
			return map[string]any{"type": chatDetailEncrypted, "data": data, "format": chatDetailClaude}
		}
	case "thinking":
		signature := str(item["signature"])
		if signature == "" {
			return nil
		}
		kind, _, gemini := DecodeResponsesGeminiSignature(signature)
		if !gemini {
			return map[string]any{"type": chatDetailText, "text": str(item["thinking"]), "signature": signature, "format": chatDetailClaude}
		}
		offset, err := indexOf(item["text_offset"])
		if err != nil {
			return nil
		}
		text := str(item["thinking"])
		if kind == "thought" || kind == "thought_signature_only" {
			payload := fmt.Sprintf("%s%d:0:%s", chatDetailGeminiPrefix, offset, signature)
			return map[string]any{"type": chatDetailText, "text": text, "signature": payload, "format": chatDetailGemini}
		}
		payload := fmt.Sprintf("%s%d:%d:%s", chatDetailGeminiPrefix, offset, len(text), signature)
		return map[string]any{"type": chatDetailEncrypted, "data": payload, "format": chatDetailGemini}
	}
	return nil
}

// chatDetailItems restores native reasoning items from reasoning_details, in
// array order without repeats. content is the assistant text that Gemini
// entries index into. Unknown formats, display-only entries and malformed
// payloads are ignored.
func chatDetailItems(raw any, content string) []map[string]any {
	seen := map[string]bool{}
	var out []map[string]any
	for _, entry := range list(raw) {
		item := chatDetailItem(object(entry), content)
		if item == nil {
			continue
		}
		keys := chatItemKeys(item)
		repeated := false
		for _, key := range keys {
			repeated = repeated || seen[key]
		}
		if repeated {
			continue
		}
		for _, key := range keys {
			seen[key] = true
		}
		out = append(out, item)
	}
	return out
}

func chatDetailItem(detail map[string]any, content string) map[string]any {
	kind := strings.ToLower(strings.TrimSpace(str(detail["type"])))
	switch strings.ToLower(strings.TrimSpace(str(detail["format"]))) {
	case chatDetailResponses:
		data := str(detail["data"])
		if kind != chatDetailEncrypted || strings.TrimSpace(data) == "" {
			return nil
		}
		item := map[string]any{"type": "reasoning", "encrypted_content": data, "summary": []any{}}
		if id := str(detail["id"]); id != "" {
			item["id"] = id
		}
		return item
	case chatDetailClaude:
		switch kind {
		case chatDetailText:
			if signature := str(detail["signature"]); signature != "" {
				return map[string]any{"type": "thinking", "thinking": str(detail["text"]), "signature": signature}
			}
		case chatDetailEncrypted:
			if data := str(detail["data"]); data != "" {
				return map[string]any{"type": "redacted_thinking", "data": data}
			}
		}
	case chatDetailGemini:
		payload := str(detail["data"])
		if kind == chatDetailText {
			payload = str(detail["signature"])
		}
		offset, length, signature, ok := decodeChatGeminiDetail(payload)
		if !ok {
			return nil
		}
		geminiKind, _, _ := DecodeResponsesGeminiSignature(signature)
		thought := geminiKind == "thought" || geminiKind == "thought_signature_only"
		if thought != (kind == chatDetailText) {
			return nil
		}
		text := str(detail["text"])
		if !thought {
			if offset+length > len(content) {
				return nil
			}
			text = content[offset : offset+length]
		}
		return map[string]any{"type": "thinking", "thinking": text, "signature": signature, "text_offset": offset}
	}
	return nil
}

func decodeChatGeminiDetail(payload string) (offset, length int, signature string, ok bool) {
	rest, found := strings.CutPrefix(payload, chatDetailGeminiPrefix)
	if !found {
		return 0, 0, "", false
	}
	parts := strings.SplitN(rest, ":", 3)
	if len(parts) != 3 {
		return 0, 0, "", false
	}
	offset, offsetErr := strconv.Atoi(parts[0])
	length, lengthErr := strconv.Atoi(parts[1])
	if offsetErr != nil || lengthErr != nil || offset < 0 || length < 0 {
		return 0, 0, "", false
	}
	if _, _, valid := DecodeResponsesGeminiSignature(parts[2]); !valid {
		return 0, 0, "", false
	}
	return offset, length, parts[2], true
}

// chatNativeItems reads the native reasoning field. A string is display-only
// and has no replay items.
func chatNativeItems(raw any) []map[string]any {
	var out []map[string]any
	for _, entry := range list(raw) {
		if item := object(entry); item != nil {
			out = append(out, item)
		}
	}
	return out
}

// chatCarrierItems picks the more complete of the two Chat carriers. When one
// carrier's items cover the other, its order is used and overlapping items keep
// the native object. Otherwise the larger carrier wins, and native wins ties,
// so carriers are never interleaved in an order the upstream did not produce.
func chatCarrierItems(native, details []map[string]any) []map[string]any {
	if len(details) == 0 {
		return native
	}
	if len(native) == 0 {
		return details
	}
	nativeIndex := indexChatItems(native)
	detailIndex := indexChatItems(details)
	if chatCoversAll(nativeIndex, details) {
		return native
	}
	if chatCoversAll(detailIndex, native) {
		out := make([]map[string]any, 0, len(details))
		for _, item := range details {
			if original := lookupChatItem(nativeIndex, item); original != nil {
				out = append(out, original)
				continue
			}
			out = append(out, item)
		}
		return out
	}
	if len(details) > len(native) {
		return details
	}
	return native
}

// chatItemKeys lists every identity of a reasoning item so a carrier that
// dropped an optional ID still matches the same opaque state in the other.
func chatItemKeys(item map[string]any) []string {
	switch item["type"] {
	case "reasoning":
		keys := []string{"blob:" + str(item["encrypted_content"])}
		if id := str(item["id"]); id != "" {
			keys = append(keys, "id:"+id)
		}
		return keys
	case "redacted_thinking":
		return []string{"data:" + str(item["data"])}
	case "thinking":
		offset, _ := indexOf(item["text_offset"])
		return []string{fmt.Sprintf("sig:%d:%s", offset, str(item["signature"]))}
	}
	return []string{"raw:" + objectJSON(item)}
}

func indexChatItems(items []map[string]any) map[string]map[string]any {
	index := make(map[string]map[string]any, len(items)*2)
	for _, item := range items {
		for _, key := range chatItemKeys(item) {
			if index[key] == nil {
				index[key] = item
			}
		}
	}
	return index
}

func lookupChatItem(index map[string]map[string]any, item map[string]any) map[string]any {
	for _, key := range chatItemKeys(item) {
		if found := index[key]; found != nil {
			return found
		}
	}
	return nil
}

func chatCoversAll(index map[string]map[string]any, items []map[string]any) bool {
	for _, item := range items {
		if lookupChatItem(index, item) == nil {
			return false
		}
	}
	return true
}

// restoreChatReasoning rebuilds reasoning blocks from a Chat assistant message.
// Without reasoning_details the native field keeps its strict replay
// semantics. With reasoning_details the client uses the provider-neutral
// carrier, so restored reasoning is optional: it replays to its issuing
// protocol and is dropped elsewhere, and history that cannot be restored
// falls back to the native field alone.
func restoreChatReasoning(t *turn, msg map[string]any) error {
	content, _ := msg["content"].(string)
	details := chatDetailItems(msg["reasoning_details"], content)
	if len(details) == 0 {
		return restoreChatGeminiReasoning(t, msg["reasoning"])
	}
	items := chatCarrierItems(chatNativeItems(msg["reasoning"]), details)
	replay := make([]any, 0, len(items))
	for _, item := range items {
		replay = append(replay, item)
	}
	original := t.blocks
	if err := restoreChatGeminiReasoning(t, replay); err != nil {
		t.blocks = original
		return restoreChatGeminiReasoning(t, msg["reasoning"])
	}
	for i := range t.blocks {
		if t.blocks[i].replayProtocol() != "" {
			t.blocks[i].optionalReplay = true
		}
	}
	return nil
}

// replayProtocol names the protocol whose opaque state a block carries.
func (b block) replayProtocol() Protocol {
	if b.kind == "tool" {
		return ""
	}
	if b.reasoningProtocol != "" {
		return b.reasoningProtocol
	}
	if b.signature != "" {
		return GenerateContent
	}
	return ""
}

// portableReplay drops optional replay state that the target cannot accept.
// Reasoning is removed; signed text keeps its text without the signature.
func portableReplay(target Protocol, b block) (block, bool) {
	if !b.optionalReplay || b.replayProtocol() == target {
		return b, true
	}
	if b.kind != "text" || b.text == "" {
		return block{}, false
	}
	return block{kind: "text", text: b.text}, true
}
