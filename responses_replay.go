package protocolbridge

import (
	"errors"
	"fmt"
	"strings"
)

const responsesReplayPrefix = "llmp-gc-responses-v1:"

// DecodeResponsesGeminiSignature recognizes bridge-issued reasoning content.
// The returned kind describes the original Gemini part, and the signature
// is the opaque value received from Gemini.
func DecodeResponsesGeminiSignature(value string) (kind, signature string, ok bool) {
	value, ok = strings.CutPrefix(value, responsesReplayPrefix)
	if !ok {
		return "", "", false
	}
	kind, signature, ok = strings.Cut(value, ":")
	switch kind {
	case "text", "empty_text", "signature_only", "thought", "thought_signature_only":
		return kind, signature, ok && signature != ""
	default:
		return "", "", false
	}
}

func responsesOutputItems(r response, index int, b block, status string) ([]map[string]any, error) {
	if b.reasoningProtocol == Responses {
		return []map[string]any{b.reasoningItem}, nil
	}
	if b.reasoningProtocol != "" {
		return nil, errors.New("Responses cannot represent native reasoning from another protocol")
	}
	if b.kind == "thought" && b.signature == "" {
		return []map[string]any{{
			"type": "reasoning", "id": fmt.Sprintf("rs_%s_%d", r.id, index), "status": status,
			"summary": []any{map[string]any{"type": "summary_text", "text": b.text}},
		}}, nil
	}
	if b.signature == "" || (b.kind != "text" && b.kind != "thought") {
		item, err := responsesOutputItem(r, index, b, status)
		if err != nil {
			return nil, err
		}
		return []map[string]any{item}, nil
	}
	items := make([]map[string]any, 0, 2)
	kind := "text"
	summary := []any{}
	switch {
	case b.kind == "thought":
		kind = "thought"
		if b.signatureOnly {
			kind = "thought_signature_only"
		}
		if b.text != "" {
			summary = append(summary, map[string]any{"type": "summary_text", "text": b.text})
		}
	case b.signatureOnly:
		kind = "signature_only"
	case b.text == "":
		kind = "empty_text"
	default:
		// The carrier follows the message containing the exact signed part.
		item, err := responsesOutputItem(r, index, b, status)
		if err != nil {
			return nil, err
		}
		items = append(items, item)
		index++
	}
	return append(items, map[string]any{
		"type": "reasoning", "id": fmt.Sprintf("rs_%s_%d", r.id, index), "status": status,
		"summary": summary, "encrypted_content": responsesReplayPrefix + kind + ":" + b.signature,
	}), nil
}

func appendResponsesReplay(turns []turn, item map[string]any) ([]turn, error) {
	kind, signature, ok := DecodeResponsesGeminiSignature(str(item["encrypted_content"]))
	if !ok {
		return turns, errors.New("unsupported Responses reasoning history")
	}
	summary, err := requireList(item["summary"], "reasoning summary")
	if err != nil {
		return turns, err
	}
	b := block{kind: "text", signature: signature}
	switch kind {
	case "text":
		if len(turns) == 0 {
			return turns, errors.New("Gemini reasoning replay requires the preceding assistant text")
		}
		prior := &turns[len(turns)-1]
		if prior.role != "assistant" || len(prior.blocks) != 1 || prior.blocks[0].kind != "text" ||
			prior.blocks[0].text == "" || prior.blocks[0].signature != "" || len(summary) != 0 {
			return turns, errors.New("Gemini reasoning replay requires the preceding assistant text")
		}
		prior.blocks[0].signature = signature
		return turns, nil
	case "thought", "thought_signature_only":
		b.kind, b.signatureOnly = "thought", kind == "thought_signature_only"
		if len(summary) > 0 {
			part := object(summary[0])
			if b.signatureOnly || len(summary) != 1 || part["type"] != "summary_text" || str(part["text"]) == "" {
				return turns, errors.New("invalid Gemini thought summary")
			}
			b.text = str(part["text"])
		}
	case "signature_only", "empty_text":
		if len(summary) != 0 {
			return turns, errors.New("unexpected Gemini reasoning summary")
		}
		b.signatureOnly = kind == "signature_only"
	}
	return append(turns, turn{role: "assistant", blocks: []block{b}}), nil
}

// The bridge emits its replay items by default. An explicit SDK include
// requests the same behavior and has no corresponding Gemini request field.
func consumeResponsesReplayInclude(request map[string]any) error {
	include, present := request["include"]
	if !present {
		return nil
	}
	if include != nil {
		values, err := requireList(include, "include")
		if err != nil {
			return err
		}
		for _, value := range values {
			if str(value) != "reasoning.encrypted_content" {
				return errors.New("unsupported Responses include value")
			}
		}
	}
	delete(request, "include")
	return nil
}
