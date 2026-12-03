package protocolbridge

import (
	"encoding/base64"
	"encoding/json"
	"strings"
)

const toolIDPrefix = "toolu_gc_"
const signaturePrefix = "llmp-gc:"

type Replay struct {
	Key       string `json:"key,omitempty"`
	ID        string `json:"id,omitempty"`
	Signature string `json:"sig,omitempty"`
}

func EncodeToolID(replay Replay) string {
	raw, _ := json.Marshal(replay)
	return toolIDPrefix + base64.RawURLEncoding.EncodeToString(raw)
}

func DecodeToolID(id string) (Replay, bool) {
	var replay Replay
	encoded, ok := strings.CutPrefix(id, toolIDPrefix)
	if !ok {
		return replay, false
	}
	raw, err := base64.RawURLEncoding.DecodeString(encoded)
	if err != nil || json.Unmarshal(raw, &replay) != nil {
		return Replay{}, false
	}
	return replay, true
}

// A native Messages thinking block carries the signature for its original
// Gemini thought, for the immediately preceding public text block, or for a
// distinct empty Gemini text part.
func EncodeSignature(kind, signature string) string {
	return signaturePrefix + kind + ":" + signature
}

func DecodeSignature(value string) (kind, signature string, ok bool) {
	raw, found := strings.CutPrefix(value, signaturePrefix)
	if !found {
		return "", "", false
	}
	kind, signature, ok = strings.Cut(raw, ":")
	return kind, signature, ok && signature != "" && (kind == "text" || kind == "empty_text" || kind == "thought")
}

// HasMessagesReplay keeps a Gemini continuation on the matching bridge even
// when the same public model also has a native Messages route.
func HasMessagesReplay(body map[string]any) bool {
	for _, item := range list(body["messages"]) {
		message := object(item)
		if message["role"] != "assistant" {
			continue
		}
		for _, item := range list(message["content"]) {
			block := object(item)
			switch block["type"] {
			case "tool_use":
				if _, ok := DecodeToolID(str(block["id"])); ok {
					return true
				}
			case "thinking":
				if _, _, ok := DecodeSignature(str(block["signature"])); ok {
					return true
				}
			}
		}
	}
	return false
}
