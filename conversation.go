package protocolbridge

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

type block struct {
	kind, text, id, name, signature, mediaType, data, url string
	args, result                                          map[string]any
	failed, geminiID, signatureOnly                       bool
	// optionalReplay marks reasoning restored from Chat reasoning_details,
	// which targets of a different protocol drop instead of rejecting.
	optionalReplay    bool
	reasoningProtocol Protocol
	reasoningItem     map[string]any
}

type turn struct {
	role   string
	blocks []block
}

type conversation struct {
	model                                   string
	stream                                  any
	maxTokens, temperature, topP, topK      any
	frequencyPenalty, presencePenalty, seed any
	stops                                   []any
	turns                                   []turn
	tools                                   []tool
	choice                                  string
	toolName                                string
	format                                  *responseFormat
	thinking                                *thinkingControl
	// openAIControls holds controls that Chat Completions and Responses
	// share under the same name and meaning.
	openAIControls map[string]any
}

var sharedOpenAIControls = []string{"parallel_tool_calls", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention"}

func decodeOpenAIControls(body map[string]any) (map[string]any, error) {
	var out map[string]any
	for _, name := range sharedOpenAIControls {
		value := body[name]
		if value == nil {
			continue
		}
		if name == "parallel_tool_calls" {
			if _, ok := value.(bool); !ok {
				return nil, errors.New("parallel_tool_calls must be a boolean")
			}
		} else if _, ok := value.(string); !ok {
			return nil, fmt.Errorf("%s must be a string", name)
		}
		if out == nil {
			out = map[string]any{}
		}
		out[name] = value
	}
	return out, nil
}

type tool struct {
	name, description string
	schema            map[string]any
}

// RequestOptions supplies target fields that do not exist in all source
// protocols. Messages requires a positive maximum output-token count.
type RequestOptions struct {
	// DropUnsupportedParameters enables fail-open for known optional controls
	// on cross-protocol requests. Invalid supported values still fail validation.
	DropUnsupportedParameters bool

	DefaultMaxOutputTokens int
	// Model supplies the upstream model when it differs from the source or the source selects it in the URL.
	Model string
	// Stream overrides the upstream body flag when the target has one.
	Stream *bool
	// SeparateGeminiToolResults keeps following user input in a separate
	// content when the destination accepts consecutive Gemini user contents.
	SeparateGeminiToolResults bool
	// ResponsesReplay restores Responses reasoning from Messages history.
	ResponsesReplay *MessagesResponsesReplay
}

func requireList(value any, field string) ([]any, error) {
	items, ok := value.([]any)
	if !ok {
		return nil, fmt.Errorf("%s must be an array", field)
	}
	return items, nil
}

func parseObjectJSON(strValue any) (map[string]any, error) {
	text, ok := strValue.(string)
	if !ok {
		return nil, errors.New("function arguments must be a JSON string")
	}
	return decodeObject(json.RawMessage(text))
}

func objectJSON(value map[string]any) string {
	if value == nil {
		return "{}"
	}
	b, _ := json.Marshal(value)
	return string(b)
}

func resultString(result map[string]any) string {
	if len(result) == 1 {
		if value, ok := result["output"].(string); ok {
			return value
		}
	}
	return objectJSON(result)
}

func checkFields(value map[string]any, fields ...string) error {
	for name := range value {
		found := false
		for _, field := range fields {
			if name == field {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("unsupported field %q in protocol conversion", name)
		}
	}
	return nil
}

func normalizedChoice(mode string, toolName string) (string, string, error) {
	switch mode {
	case "", "auto", "none", "required":
		return mode, "", nil
	case "named":
		if toolName != "" {
			return mode, toolName, nil
		}
	}
	return "", "", errors.New("unsupported tool choice")
}

func validateRequest(c conversation) error {
	for _, param := range []struct {
		name     string
		value    any
		integer  bool
		positive bool
	}{{"max output tokens", c.maxTokens, true, true}, {"temperature", c.temperature, false, false}, {"top_p", c.topP, false, false}, {"top_k", c.topK, true, true}} {
		if param.value == nil {
			continue
		}
		n, ok := number(param.value)
		if !ok || n < 0 || (param.positive && n < 1) || (param.integer && n != float64(int64(n))) {
			return fmt.Errorf("invalid %s", param.name)
		}
	}
	for _, penalty := range []struct {
		name  string
		value any
	}{{"frequency_penalty", c.frequencyPenalty}, {"presence_penalty", c.presencePenalty}} {
		if penalty.value == nil {
			continue
		}
		if n, ok := number(penalty.value); !ok || n < -2 || n > 2 {
			return fmt.Errorf("invalid %s", penalty.name)
		}
	}
	if c.seed != nil {
		if n, ok := number(c.seed); !ok || n < -1<<53 || n > 1<<53 || n != float64(int64(n)) {
			return errors.New("invalid seed")
		}
	}
	if c.stream != nil {
		if _, ok := c.stream.(bool); !ok {
			return errors.New("stream must be a boolean")
		}
	}
	for _, seq := range c.stops {
		if _, ok := seq.(string); !ok {
			return errors.New("stop sequence must be text")
		}
	}
	if len(c.turns) == 0 {
		return errors.New("conversation must contain at least one turn")
	}
	tools := map[string]bool{}
	for _, def := range c.tools {
		if def.name == "" || def.schema == nil || tools[def.name] {
			return errors.New("tool definitions require unique names and object schemas")
		}
		tools[def.name] = true
	}
	if c.choice == "required" && len(tools) == 0 {
		return errors.New("required tool choice requires at least one tool")
	}
	if c.choice == "named" && !tools[c.toolName] {
		return errors.New("named tool choice must refer to a declared tool")
	}
	return nil
}

func validateTargetControls(c conversation, target Protocol) error {
	if (c.frequencyPenalty != nil || c.presencePenalty != nil) && !supportsPenalties(target) {
		return errors.New("target protocol lacks frequency and presence penalties")
	}
	if c.seed != nil && !supportsPenalties(target) {
		return errors.New("target protocol lacks seed")
	}
	if n, ok := number(c.seed); ok && target == GenerateContent && (n < -1<<31 || n > 1<<31-1) {
		return errors.New("seed is outside Gemini's integer range")
	}

	if c.topK != nil && target != Messages && target != GenerateContent {
		return errors.New("target protocol lacks top_k")
	}
	if target != ChatCompletions && target != Responses {
		for _, name := range sharedOpenAIControls {
			if _, exists := c.openAIControls[name]; exists {
				return fmt.Errorf("target protocol lacks %s", name)
			}
		}
	}
	if len(c.stops) > 0 && target == Responses {
		return errors.New("Responses has no stop sequence field")
	}
	if n, ok := number(c.temperature); ok && ((target == Messages && n > 1) || (target != Messages && n > 2)) {
		return errors.New("temperature is outside target protocol bounds")
	}
	if n, ok := number(c.topP); ok && n > 1 {
		return errors.New("top_p is outside target protocol bounds")
	}
	return nil
}

func splitDataURL(value string) (mime, payload string, ok bool) {
	header, payload, hasComma := strings.Cut(value, ",")
	mime, hasBase64 := strings.CutSuffix(strings.TrimPrefix(header, "data:"), ";base64")
	return mime, payload, strings.HasPrefix(header, "data:") && hasBase64 && hasComma && strings.HasPrefix(mime, "image/") && payload != ""
}

func imageBlock(uri string) (block, error) {
	if mime, data, ok := splitDataURL(uri); ok {
		return block{kind: "image", mediaType: mime, data: data}, nil
	}
	if strings.HasPrefix(uri, "https://") || strings.HasPrefix(uri, "http://") {
		return block{kind: "image", url: uri}, nil
	}
	return block{}, errors.New("unsupported image reference")
}

func imageURI(b block) string {
	if b.url != "" {
		return b.url
	}
	return "data:" + b.mediaType + ";base64," + b.data
}

func carriedTool(id string) (upstreamID, signature string, replay bool) {
	r, ok := DecodeToolID(id)
	if !ok {
		return id, "", false
	}
	return r.ID, r.Signature, true
}

func leadingInstructions(turns []turn) ([]block, []turn, error) {
	i := 0
	var instructions []block
	for ; i < len(turns) && (turns[i].role == "system" || turns[i].role == "developer"); i++ {
		instructions = append(instructions, turns[i].blocks...)
	}
	for _, t := range turns[i:] {
		if t.role == "system" || t.role == "developer" {
			return nil, nil, errors.New("target protocol cannot preserve interleaved instructions")
		}
	}
	// The single system field preserves instruction order, but has no way to
	// express mixed developer/system precedence.
	if i > 1 {
		for _, instruction := range turns[1:i] {
			if instruction.role != turns[0].role {
				return nil, nil, errors.New("target protocol cannot preserve mixed instruction precedence")
			}
		}
	}
	return instructions, turns[i:], nil
}

func textBlocks(value any) ([]block, error) {
	if text, ok := value.(string); ok {
		return []block{{kind: "text", text: text}}, nil
	}
	raw, err := requireList(value, "instructions")
	if err != nil {
		return nil, err
	}
	out := make([]block, 0, len(raw))
	for _, item := range raw {
		p := object(item)
		if err := checkFields(p, "type", "text"); err != nil {
			return nil, err
		}
		t := str(p["type"])
		text, ok := p["text"].(string)
		if (t != "text" && t != "input_text") || !ok {
			return nil, errors.New("instructions must be text")
		}
		out = append(out, block{kind: "text", text: text})
	}
	return out, nil
}
