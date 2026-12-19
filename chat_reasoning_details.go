package protocolbridge

import "strings"

// OpenRouter-compatible reasoning_details carries replayable Responses
// reasoning items inside Chat messages next to the native reasoning field. The
// ciphertext and item ID are copied verbatim: they are provider-scoped
// continuation state, not displayable text.
const (
	chatDetailEncryptedType = "reasoning.encrypted"
	chatDetailResponsesV1   = "openai-responses-v1"
)

// isReplayableResponsesItem reports whether a reasoning item carries the
// ciphertext needed to resume the Responses continuation.
func isReplayableResponsesItem(item map[string]any) bool {
	return item["type"] == "reasoning" && str(item["encrypted_content"]) != ""
}

// chatReasoningDetails mirrors replayable Responses reasoning items into
// reasoning_details. startIndex continues numbering across stream frames of
// one assistant message.
func chatReasoningDetails(items []any, startIndex int) []any {
	var out []any
	for _, raw := range items {
		item := object(raw)
		if !isReplayableResponsesItem(item) {
			continue
		}
		detail := map[string]any{
			"type":   chatDetailEncryptedType,
			"data":   str(item["encrypted_content"]),
			"format": chatDetailResponsesV1,
			"index":  startIndex + len(out),
		}
		if id := str(item["id"]); id != "" {
			detail["id"] = id
		}
		out = append(out, detail)
	}
	return out
}

// chatDetailItems restores Responses reasoning items from reasoning_details
// entries in the Responses wire format, in array order without repeats. Other
// formats and text or summary entries are ignored.
func chatDetailItems(raw any) []map[string]any {
	details := list(raw)
	seen := map[string]bool{}
	var out []map[string]any
	for _, entry := range details {
		detail := object(entry)
		if !strings.EqualFold(strings.TrimSpace(str(detail["type"])), chatDetailEncryptedType) ||
			!strings.EqualFold(strings.TrimSpace(str(detail["format"])), chatDetailResponsesV1) {
			continue
		}
		encrypted := str(detail["data"])
		if strings.TrimSpace(encrypted) == "" {
			continue
		}
		item := map[string]any{"type": "reasoning", "encrypted_content": encrypted, "summary": []any{}}
		if id := str(detail["id"]); id != "" {
			item["id"] = id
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

// chatNativeReasoningItems reads the native reasoning field. It reports false
// when the field carries anything other than Responses reasoning items, such
// as Messages thinking blocks or Gemini signature replays.
func chatNativeReasoningItems(raw any) ([]map[string]any, bool) {
	if raw == nil {
		return nil, true
	}
	if _, ok := raw.(string); ok {
		return nil, true
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, false
	}
	var out []map[string]any
	for _, entry := range items {
		item := object(entry)
		if item["type"] != "reasoning" {
			return nil, false
		}
		if isReplayableResponsesItem(item) {
			out = append(out, item)
		}
	}
	return out, true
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
// dropped the ID still matches the same ciphertext in the other carrier.
func chatItemKeys(item map[string]any) []string {
	keys := []string{"blob:" + str(item["encrypted_content"])}
	if id := str(item["id"]); id != "" {
		keys = append(keys, "id:"+id)
	}
	return keys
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

// restoreChatReasoning rebuilds Responses reasoning blocks from a Chat assistant
// message. When reasoning_details is present and the native field holds only
// Responses items, both carriers are reconciled by chatCarrierItems. Every other
// shape keeps the existing native restore path unchanged.
func restoreChatReasoning(t *turn, msg map[string]any) error {
	details := chatDetailItems(msg["reasoning_details"])
	native, nativeOnly := chatNativeReasoningItems(msg["reasoning"])
	if len(details) == 0 || !nativeOnly {
		return restoreChatGeminiReasoning(t, msg["reasoning"])
	}
	items := chatCarrierItems(native, details)
	if len(items) == 0 {
		return nil
	}
	blocks := make([]block, 0, len(items))
	for _, item := range items {
		blocks = append(blocks, responsesReasoningBlock(item))
	}
	t.blocks = append(blocks, t.blocks...)
	return nil
}
