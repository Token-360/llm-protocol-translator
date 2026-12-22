package protocolbridge

import (
	"crypto/aes"
	"crypto/cipher"
	"encoding/base64"
	"encoding/json"
	"errors"
	"strings"
)

const messagesResponsesReplayPrefix = "llmp-responses-v1:"

// MessagesResponsesReplay protects Responses reasoning items carried in
// Messages redacted_thinking blocks. It is safe to reuse across requests.
// Scope must identify the caller and upstream replay boundary. Callers must
// supply a stable secret key and the same scope when encoding and replaying.
type MessagesResponsesReplay struct {
	aead    cipher.AEAD
	scope   []byte
	context string
}

func NewMessagesResponsesReplay(key []byte, scope string) (*MessagesResponsesReplay, error) {
	if scope == "" {
		return nil, errors.New("Messages Responses replay requires a scope")
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	aead, err := cipher.NewGCMWithRandomNonce(block)
	if err != nil {
		return nil, err
	}
	return &MessagesResponsesReplay{aead: aead, scope: []byte(messagesResponsesReplayPrefix + scope)}, nil
}

// WithReplayContext returns a copy that carries application context inside
// the replay data and requires the same context when restoring history.
func (r *MessagesResponsesReplay) WithReplayContext(context string) *MessagesResponsesReplay {
	if r == nil {
		return nil
	}
	configured := *r
	configured.context = context
	return &configured
}

// ReadReplayContext authenticates a Messages replay block and returns any
// application context it carries.
func (r *MessagesResponsesReplay) ReadReplayContext(data string) (string, error) {
	encoded, ok := strings.CutPrefix(data, messagesResponsesReplayPrefix)
	if !ok {
		return "", errors.New("invalid Messages Responses reasoning replay")
	}
	_, context, err := r.open(encoded)
	return context, err
}

func (r *MessagesResponsesReplay) seal(item map[string]any) (string, error) {
	if r == nil || r.aead == nil {
		return "", errors.New("Messages Responses reasoning replay is not configured")
	}
	payload := item
	if r.context != "" {
		payload = map[string]any{"context": r.context, "item": item}
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	if len(raw) > streamByteLimit {
		return "", errors.New("Responses reasoning item exceeds the translation limit")
	}
	sealed := r.aead.Seal(nil, nil, raw, r.scope)
	return messagesResponsesReplayPrefix + base64.RawURLEncoding.EncodeToString(sealed), nil
}

func (r *MessagesResponsesReplay) open(encoded string) (map[string]any, string, error) {
	if r == nil || r.aead == nil {
		return nil, "", errors.New("Messages Responses reasoning replay is not configured")
	}
	if len(encoded) > base64.RawURLEncoding.EncodedLen(streamByteLimit+r.aead.Overhead()) {
		return nil, "", errors.New("Responses reasoning item exceeds the translation limit")
	}
	sealed, err := base64.RawURLEncoding.DecodeString(encoded)
	if err != nil {
		return nil, "", errors.New("invalid Messages Responses reasoning replay")
	}
	raw, err := r.aead.Open(sealed[:0], nil, sealed, r.scope)
	if err != nil {
		return nil, "", errors.New("invalid Messages Responses reasoning replay")
	}
	payload, err := decodeObject(raw)
	if err != nil {
		return nil, "", errors.New("invalid Messages Responses reasoning item")
	}
	item := payload
	var context string
	if nested := object(payload["item"]); payload["type"] == nil && nested != nil {
		item = nested
		context = str(payload["context"])
	}
	if item["type"] != "reasoning" {
		return nil, "", errors.New("invalid Messages Responses reasoning item")
	}
	if r.context != "" && r.context != context {
		return nil, "", errors.New("Messages Responses reasoning replay context does not match")
	}
	return item, context, nil
}

func (r *MessagesResponsesReplay) restore(c *conversation) error {
	for i := range c.turns {
		for j, b := range c.turns[i].blocks {
			if b.reasoningProtocol != Messages || b.reasoningItem["type"] != "redacted_thinking" {
				continue
			}
			encoded, ok := strings.CutPrefix(str(b.reasoningItem["data"]), messagesResponsesReplayPrefix)
			if !ok {
				continue
			}
			item, _, err := r.open(encoded)
			if err != nil {
				return err
			}
			c.turns[i].blocks[j] = responsesReasoningBlock(item)
		}
	}
	return nil
}

func encodeMessagesBlock(b block, replay *MessagesResponsesReplay) ([]any, error) {
	if b.reasoningProtocol == Responses {
		data, err := replay.seal(b.reasoningItem)
		if err != nil {
			return nil, err
		}
		return []any{map[string]any{"type": "redacted_thinking", "data": data}}, nil
	}
	return encodeNativeBlock(Messages, b, map[string]block{})
}
