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
	payload, err := r.open(encoded)
	return payload.context, err
}

func (r *MessagesResponsesReplay) seal(item map[string]any) (string, error) {
	return r.sealAt(item, nil)
}

func (r *MessagesResponsesReplay) sealAt(item map[string]any, position *int) (string, error) {
	if r == nil || r.aead == nil {
		return "", errors.New("Messages Responses reasoning replay is not configured")
	}
	payload := item
	if position != nil {
		payload = map[string]any{"context": r.context, "positioned_item": item, "position": *position}
	} else if r.context != "" {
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

type replayItem struct {
	item     map[string]any
	context  string
	position *int
}

func (r *MessagesResponsesReplay) open(encoded string) (replayItem, error) {
	if r == nil || r.aead == nil {
		return replayItem{}, errors.New("Messages Responses reasoning replay is not configured")
	}
	if len(encoded) > base64.RawURLEncoding.EncodedLen(streamByteLimit+r.aead.Overhead()) {
		return replayItem{}, errors.New("Responses reasoning item exceeds the translation limit")
	}
	sealed, err := base64.RawURLEncoding.DecodeString(encoded)
	if err != nil {
		return replayItem{}, errors.New("invalid Messages Responses reasoning replay")
	}
	raw, err := r.aead.Open(sealed[:0], nil, sealed, r.scope)
	if err != nil {
		return replayItem{}, errors.New("invalid Messages Responses reasoning replay")
	}
	payload, err := decodeObject(raw)
	if err != nil {
		return replayItem{}, errors.New("invalid Messages Responses reasoning item")
	}
	replay := replayItem{item: payload}
	if payload["type"] == nil {
		replay.context = str(payload["context"])
		replay.item = object(payload["item"])
		if positioned := object(payload["positioned_item"]); positioned != nil {
			index, ok := tokenCount(payload["position"])
			if !ok || index > 1<<20 {
				return replayItem{}, errors.New("invalid Responses reasoning position")
			}
			position := int(index)
			replay.item, replay.position = positioned, &position
		}
	}
	if replay.item["type"] != "reasoning" {
		return replayItem{}, errors.New("invalid Messages Responses reasoning item")
	}
	if r.context != "" && r.context != replay.context {
		return replayItem{}, errors.New("Messages Responses reasoning replay context does not match")
	}
	return replay, nil
}

func (r *MessagesResponsesReplay) restore(c *conversation) error {
	for i := range c.turns {
		t := &c.turns[i]
		var destinations map[int]int
		for j, b := range t.blocks {
			if b.reasoningProtocol != Messages || b.reasoningItem["type"] != "redacted_thinking" {
				continue
			}
			encoded, ok := strings.CutPrefix(str(b.reasoningItem["data"]), messagesResponsesReplayPrefix)
			if !ok {
				continue
			}
			replay, err := r.open(encoded)
			if err != nil {
				return err
			}
			t.blocks[j] = responsesReasoningBlock(replay.item)
			if replay.position == nil {
				continue
			}
			if t.role != "assistant" {
				return errors.New("positioned Responses reasoning requires an assistant turn")
			}
			if *replay.position >= len(t.blocks) {
				return errors.New("Responses reasoning position is outside the Messages turn")
			}
			if destinations == nil {
				destinations = make(map[int]int)
			}
			if _, duplicate := destinations[*replay.position]; duplicate {
				return errors.New("duplicate Responses reasoning position in Messages turn")
			}
			destinations[*replay.position] = j
		}
		if len(destinations) == 0 {
			continue
		}
		moved := make([]bool, len(t.blocks))
		ordered := make([]block, len(t.blocks))
		for dest, original := range destinations {
			ordered[dest] = t.blocks[original]
			moved[original] = true
		}
		next := 0
		for j := range ordered {
			if _, fixed := destinations[j]; fixed {
				continue
			}
			for moved[next] {
				next++
			}
			ordered[j] = t.blocks[next]
			next++
		}
		t.blocks = ordered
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
