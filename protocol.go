// Package protocolbridge translates LLM request bodies and decoded stream
// events. The caller owns HTTP transport, endpoint selection and credentials.
package protocolbridge

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"time"
)

// Protocol identifies an API wire format.
type Protocol string

const (
	ChatCompletions Protocol = "chat_completions"
	Messages        Protocol = "messages"
	Responses       Protocol = "responses"
	GenerateContent Protocol = "generate_content"
)

// Supports reports whether the package implements a cross-protocol bridge.
func Supports(client, upstream Protocol) bool {
	return client != upstream && knownProtocol(client) && knownProtocol(upstream)
}

func knownProtocol(p Protocol) bool {
	switch p {
	case ChatCompletions, Messages, Responses, GenerateContent:
		return true
	}
	return false
}

// TranslateRequest converts a client request into an upstream JSON object.
func TranslateRequest(client, upstream Protocol, raw json.RawMessage) (json.RawMessage, error) {
	return TranslateRequestWithOptions(client, upstream, raw, RequestOptions{})
}

// TranslateRequestWithOptions lets a caller supply transport choices or a
// Messages token limit when those values are absent from the client protocol.
func TranslateRequestWithOptions(client, upstream Protocol, raw json.RawMessage, options RequestOptions) (json.RawMessage, error) {
	if !Supports(client, upstream) {
		return nil, unsupported(client, upstream)
	}
	request, err := decodeObject(raw)
	if err != nil {
		return nil, err
	}
	if client == Responses && upstream == GenerateContent {
		if err := consumeResponsesReplayInclude(request); err != nil {
			return nil, err
		}
	}
	if options.DropUnsupportedParameters {
		request = pruneOptionalRequestParameters(client, request)
		if client == Messages {
			dropMessagesCacheControls(request)
		}
	}
	c, err := decodeConversation(client, request)
	if err != nil {
		return nil, err
	}
	if client == Messages && upstream == Responses {
		if err := options.ResponsesReplay.restore(&c); err != nil {
			return nil, err
		}
	}
	if err := c.decodeGenerationControls(client, request); err != nil {
		return nil, err
	}
	if err := validateRequest(c); err != nil {
		return nil, err
	}
	if len(c.tools) == 0 {
		// Auto and none both leave the model with no callable tools.
		c.choice = ""
	}
	if options.DropUnsupportedParameters {
		c.omitUnsupportedTargetParameters(upstream)
	}
	if options.Stream != nil {
		c.stream = *options.Stream
	}
	if options.Model != "" {
		c.model = options.Model
	}
	if upstream != GenerateContent && c.model == "" {
		return nil, errors.New("an upstream model is required by the target protocol")
	}
	body, err := encodeConversation(upstream, c, options)
	if err != nil {
		return nil, err
	}
	return json.Marshal(body)
}

// Event contains one SSE event name and its payload. A blank Type denotes
// unnamed SSE data. OpenAI Chat uses a literal [DONE] terminal payload.
type Event struct {
	Type string
	Data json.RawMessage
}

// StreamTranslator converts one upstream response into client events. Each
// caller creates a fresh translator per upstream attempt.
type StreamTranslator struct {
	conversion *streamConversion
	finished   bool
	ready      bool
}

// NewStreamTranslator configures the public model name and an ID unique to
// this response.
func NewStreamTranslator(client, upstream Protocol, model, responseID string) (*StreamTranslator, error) {
	return NewStreamTranslatorWithOptions(client, upstream, ResponseOptions{Model: model, ID: responseID})
}

// NewStreamTranslatorWithOptions configures the public identifiers and
// optional Messages replay handling for this stream.
func NewStreamTranslatorWithOptions(client, upstream Protocol, opts ResponseOptions) (*StreamTranslator, error) {
	if !Supports(client, upstream) {
		return nil, unsupported(client, upstream)
	}
	if opts.Model == "" || opts.ID == "" {
		return nil, errors.New("model and response ID are required")
	}
	if opts.StreamMessagesTextBeforeReasoning && (client != Messages || upstream != Responses || opts.ResponsesReplay == nil) {
		return nil, errors.New("streaming Messages text before reasoning requires a Responses replay codec")
	}
	return &StreamTranslator{conversion: &streamConversion{
		source: upstream, target: client, responsesReplay: opts.ResponsesReplay,
		deferResponsesReasoning: opts.StreamMessagesTextBeforeReasoning,
		r:                       response{model: opts.Model, id: opts.ID, created: time.Now().Unix()},
		keys:                    map[string]*streamBlock{}, usage: map[string]any{},
	}}, nil
}

// Push converts one upstream SSE data payload. The caller removes framing
// and comments before calling Push.
func (s *StreamTranslator) Push(data json.RawMessage) ([]Event, error) {
	if s == nil || s.conversion == nil || s.finished {
		return nil, errors.New("translation stream is closed")
	}
	events, err := s.push(data)
	if err != nil {
		s.finished = true
	}
	return events, err
}

func (s *StreamTranslator) push(data json.RawMessage) ([]Event, error) {
	c := s.conversion
	if len(data) > streamByteLimit-c.bytes {
		return nil, errors.New("protocol stream exceeds the 32 MiB translation limit")
	}
	c.bytes += len(data)
	if bytes.Equal(bytes.TrimSpace(data), []byte("[DONE]")) {
		if c.source != ChatCompletions || !c.terminal {
			return nil, errors.New("unexpected stream completion sentinel")
		}
		return nil, nil
	}
	chunk, err := decodeObject(data)
	if err != nil {
		return nil, err
	}
	if err := c.read(chunk); err != nil {
		return nil, err
	}
	return c.emit(false)
}

// Finish validates the upstream terminal event and returns the downstream
// terminal events. Call it once, after a clean upstream EOF.
func (s *StreamTranslator) Finish() ([]Event, error) {
	if s == nil || s.conversion == nil || s.finished {
		return nil, errors.New("translation stream is closed")
	}
	s.finished = true
	if !s.conversion.terminal || s.conversion.r.stop == "" {
		return nil, errors.New("upstream stream ended without a supported terminal event")
	}
	events, err := s.conversion.emit(true)
	s.ready = err == nil
	return events, err
}

// ResponseJSON assembles the client protocol's complete non-stream response
// from the same upstream stream. Call it after a successful Finish.
func (s *StreamTranslator) ResponseJSON() (json.RawMessage, error) {
	if s == nil || !s.ready {
		return nil, errors.New("response stream has not completed successfully")
	}
	out, err := encodeResponse(s.conversion.target, s.conversion.r, s.conversion.responsesReplay)
	if err != nil {
		return nil, err
	}
	return json.Marshal(out)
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

func unsupported(client, upstream Protocol) error {
	return fmt.Errorf("unsupported protocol bridge %q → %q", client, upstream)
}
