package protocolbridge

import "iter"

// GeminiPart is the ordered portion of a GenerateContent candidate relevant
// to text, thought and function-call consumers.
type GeminiPart struct {
	Text          string
	HasText       bool
	Thought       bool
	Signature     string
	FunctionCall  map[string]any
	SignatureOnly bool
}

func GeminiCandidateParts(candidate map[string]any) iter.Seq[GeminiPart] {
	return func(yield func(GeminiPart) bool) {
		for _, raw := range list(object(candidate["content"])["parts"]) {
			part := object(raw)
			text, hasText := part["text"].(string)
			signature := str(part["thoughtSignature"])
			if signature == "" {
				signature = str(part["thought_signature"])
			}
			if !yield(GeminiPart{
				Text: text, HasText: hasText, Thought: part["thought"] == true,
				Signature: signature, FunctionCall: object(part["functionCall"]),
				SignatureOnly: signature != "" && len(part) == 1,
			}) {
				return
			}
		}
	}
}
