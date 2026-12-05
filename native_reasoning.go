package protocolbridge

import (
	"errors"
	"maps"
	"strings"
)

func responsesReasoningBlock(item map[string]any) block {
	var summary strings.Builder
	for _, raw := range list(item["summary"]) {
		part := object(raw)
		if part["type"] == "summary_text" {
			summary.WriteString(str(part["text"]))
		}
	}
	return block{kind: "thought", text: summary.String(), reasoningProtocol: Responses, reasoningItem: maps.Clone(item)}
}

func messagesReasoningBlock(item map[string]any) (block, error) {
	switch item["type"] {
	case "thinking":
		if str(item["signature"]) == "" {
			return block{}, errors.New("Messages thinking history requires a signature")
		}
	case "redacted_thinking":
		if str(item["data"]) == "" {
			return block{}, errors.New("Messages redacted thinking is missing data")
		}
	default:
		return block{}, errors.New("unknown Messages reasoning block")
	}
	return block{kind: "thought", text: str(item["thinking"]), reasoningProtocol: Messages, reasoningItem: maps.Clone(item)}, nil
}

func chatReasoningItem(b block, offset int) map[string]any {
	if b.reasoningItem != nil {
		if b.reasoningProtocol == Responses && str(b.reasoningItem["encrypted_content"]) == "" {
			// The public summary remains available in reasoning_content.
			return nil
		}
		return b.reasoningItem
	}
	return chatGeminiReasoning(b, offset)
}
