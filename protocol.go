// Package protocolbridge translates LLM request bodies and decoded stream
// events. The caller owns HTTP transport, endpoint selection and credentials.
package protocolbridge

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
)

// Protocol identifies an API wire format.
type Protocol string

const (
	Messages        Protocol = "messages"
	GenerateContent Protocol = "generate_content"
)

// Supports reports whether the package implements request and response
// translation for the given client and upstream protocols.
func Supports(client, upstream Protocol) bool {
	return client == Messages && upstream == GenerateContent
}

// TranslateRequest converts a client request into an upstream JSON object.
// Upstream model and streaming selection belong to the upstream URL.
func TranslateRequest(client, upstream Protocol, raw json.RawMessage) (json.RawMessage, error) {
	if !Supports(client, upstream) {
		return nil, unsupported(client, upstream)
	}
	request, err := decodeObject(raw)
	if err != nil {
		return nil, err
	}
	body, err := MessagesToGenerateContent(request)
	if err != nil {
		return nil, err
	}
	return json.Marshal(body)
}

// Event is an outgoing protocol event. A server can use Type as the SSE event
// name and Data as its JSON data without re-encoding either.
type Event struct {
	Type string
	Data json.RawMessage
}

// StreamTranslator converts one upstream response into client events. Each
// caller creates a fresh translator per upstream attempt.
type StreamTranslator struct {
	messages *GeminiMessagesStream
	finished bool
}

// NewStreamTranslator returns a translator with the public model name and a
// caller-supplied ID unique to this response.
func NewStreamTranslator(client, upstream Protocol, model, responseID string) (*StreamTranslator, error) {
	if !Supports(client, upstream) {
		return nil, unsupported(client, upstream)
	}
	if model == "" || responseID == "" {
		return nil, errors.New("model and response ID are required")
	}
	return &StreamTranslator{messages: NewGeminiMessagesStream(model, responseID)}, nil
}

// Push converts one decoded SSE data payload. Comments and SSE framing are
// processed by the caller.
func (s *StreamTranslator) Push(data json.RawMessage) ([]Event, error) {
	if s == nil || s.messages == nil || s.finished {
		return nil, errors.New("translation stream is closed")
	}
	chunk, err := decodeObject(data)
	if err != nil {
		s.finished = true
		return nil, err
	}
	events, err := s.messages.Push(chunk)
	if err != nil {
		s.finished = true
		return nil, err
	}
	return encodeEvents(events)
}

// Finish validates that the upstream sent a terminal candidate and returns
// the public terminal events. Call it once after a clean upstream EOF.
func (s *StreamTranslator) Finish() ([]Event, error) {
	if s == nil || s.messages == nil || s.finished {
		return nil, errors.New("translation stream is closed")
	}
	s.finished = true
	events, err := s.messages.Finish()
	if err != nil {
		return nil, err
	}
	return encodeEvents(events)
}

func decodeObject(raw json.RawMessage) (map[string]any, error) {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var body map[string]any
	if err := decoder.Decode(&body); err != nil {
		return nil, fmt.Errorf("invalid protocol JSON: %w", err)
	}
	if body == nil {
		return nil, errors.New("protocol payload must be a JSON object")
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, errors.New("protocol payload must contain exactly one JSON object")
	}
	return body, nil
}

func encodeEvents(events []map[string]any) ([]Event, error) {
	out := make([]Event, 0, len(events))
	for _, event := range events {
		raw, err := json.Marshal(event)
		if err != nil {
			return nil, err
		}
		out = append(out, Event{Type: str(event["type"]), Data: raw})
	}
	return out, nil
}

func unsupported(client, upstream Protocol) error {
	return fmt.Errorf("unsupported protocol bridge %q → %q", client, upstream)
}
