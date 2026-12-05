package protocolbridge

import (
	"errors"
	"fmt"
	"strings"
)

type thinkingControl struct {
	effort, mode, summary string
	budget, include       any
}

func (c *conversation) decodeGenerationControls(source Protocol, body map[string]any) error {
	thinking, err := decodeThinking(source, body, c.maxTokens)
	if err != nil {
		return err
	}
	format, err := decodeResponseFormat(source, body)
	if err != nil {
		return err
	}
	c.thinking, c.format = thinking, format
	return nil
}

func (c conversation) encodeGenerationControls(target Protocol, body map[string]any, err error) error {
	if err != nil {
		return err
	}
	if c.format != nil {
		if err := c.format.encode(target, body); err != nil {
			return err
		}
	}
	if c.thinking != nil {
		return c.thinking.encode(target, body)
	}
	return nil
}

func decodeThinking(source Protocol, body map[string]any, limit any) (*thinkingControl, error) {
	switch source {
	case ChatCompletions:
		spec, err := optionalControlObject(body["reasoning"], "reasoning", "effort", "enabled", "exclude", "max_tokens")
		if err != nil {
			return nil, err
		}
		if spec == nil && body["reasoning_effort"] == nil {
			return nil, nil
		}
		t := &thinkingControl{}
		effort := spec["effort"]
		if direct := body["reasoning_effort"]; direct != nil {
			if effort != nil && str(effort) != str(direct) {
				return nil, errors.New("conflicting reasoning efforts")
			}
			if effort != nil {
				if _, ok := effort.(string); !ok {
					return nil, errors.New("reasoning effort must be a string")
				}
			}
			effort = direct
		}
		if err := t.setEffort(effort); err != nil {
			return nil, err
		}
		if enabled := spec["enabled"]; enabled != nil {
			switch enabled {
			case true:
				t.mode = "adaptive"
			case false:
				t.mode = "disabled"
			default:
				return nil, errors.New("reasoning.enabled must be a boolean")
			}
		}
		if exclude := spec["exclude"]; exclude != nil {
			v, ok := exclude.(bool)
			if !ok {
				return nil, errors.New("reasoning.exclude must be a boolean")
			}
			t.include = !v
		}
		if t.mode == "adaptive" && t.include == nil {
			t.include = true
		}
		if spec["max_tokens"] != nil {
			if err := t.setBudget(spec["max_tokens"], limit, 1); err != nil {
				return nil, err
			}
		}
		return t, t.validate()
	case Responses:
		spec, err := optionalControlObject(body["reasoning"], "reasoning", "effort", "summary", "generate_summary")
		if err != nil || spec == nil {
			return nil, err
		}
		t := &thinkingControl{}
		if err := t.setEffort(spec["effort"]); err != nil {
			return nil, err
		}
		summary := spec["summary"]
		if value := spec["generate_summary"]; value != nil {
			if summary != nil && str(summary) != str(value) {
				return nil, errors.New("conflicting reasoning summaries")
			}
			summary = value
		}
		if summary != nil {
			switch summary {
			case "auto", "concise", "detailed":
				t.summary = str(summary)
				t.include = true
			default:
				return nil, errors.New("unsupported reasoning summary")
			}
		}
		return t, t.validate()
	case Messages:
		output, err := optionalControlObject(body["output_config"], "output_config", "format", "effort")
		if err != nil {
			return nil, err
		}
		spec, err := optionalControlObject(body["thinking"], "thinking", "type", "budget_tokens", "display")
		if err != nil {
			return nil, err
		}
		if spec == nil && output["effort"] == nil {
			return nil, nil
		}
		t := &thinkingControl{}
		if err := t.setEffort(output["effort"]); err != nil {
			return nil, err
		}
		if spec == nil {
			return t, t.validate()
		}
		switch spec["type"] {
		case "adaptive", "enabled", "disabled":
			t.mode = str(spec["type"])
		default:
			return nil, errors.New("unsupported Messages thinking type")
		}
		if t.mode == "enabled" {
			if err := t.setBudget(spec["budget_tokens"], limit, 1024); err != nil {
				return nil, err
			}
		} else if spec["budget_tokens"] != nil {
			return nil, errors.New("thinking budget requires enabled thinking")
		}
		if t.mode != "disabled" {
			t.include = true
		}
		switch spec["display"] {
		case nil, "summarized":
		case "omitted":
			if t.mode == "disabled" {
				return nil, errors.New("thinking display requires thinking")
			}
			t.include = false
		default:
			return nil, errors.New("unsupported Messages thinking display")
		}
		return t, t.validate()
	case GenerateContent:
		spec, err := optionalControlObject(object(body["generationConfig"])["thinkingConfig"], "thinkingConfig", "thinkingBudget", "thinkingLevel", "includeThoughts")
		if err != nil || spec == nil {
			return nil, err
		}
		t := &thinkingControl{}
		if level := spec["thinkingLevel"]; level != nil {
			switch level {
			case "MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH":
				t.effort = strings.ToLower(str(level))
			default:
				return nil, errors.New("unsupported Gemini thinking level")
			}
		}
		if budget := spec["thinkingBudget"]; budget != nil {
			if err := t.setBudget(budget, limit, -1); err != nil {
				return nil, err
			}
		}
		if include := spec["includeThoughts"]; include != nil {
			if _, ok := include.(bool); !ok {
				return nil, errors.New("includeThoughts must be a boolean")
			}
			t.include = include
		}
		return t, t.validate()
	default:
		return nil, nil
	}
}

func (t *thinkingControl) setEffort(raw any) error {
	switch raw {
	case nil:
		return nil
	case "none", "minimal", "low", "medium", "high", "xhigh", "max":
		t.effort = str(raw)
		return nil
	default:
		return errors.New("unsupported reasoning effort")
	}
}

func (t *thinkingControl) setBudget(raw, limit any, min float64) error {
	n, ok := number(raw)
	if !ok || n < min || n > 1<<31-1 || n != float64(int64(n)) {
		return errors.New("invalid thinking token budget")
	}
	if max, ok := number(limit); ok && n >= max {
		return errors.New("thinking budget must be below the output token limit")
	}
	t.budget = raw
	return nil
}

func (t thinkingControl) validate() error {
	if t.budget != nil && t.effort != "" {
		return errors.New("thinking budget and effort cannot be combined portably")
	}
	if t.mode == "disabled" && t.effort != "" && t.effort != "none" {
		return errors.New("disabled thinking conflicts with reasoning effort")
	}
	if (t.mode == "disabled" || t.effort == "none") && t.include == true {
		return errors.New("disabled reasoning conflicts with thinking output")
	}
	return nil
}

func (t thinkingControl) encode(target Protocol, body map[string]any) error {
	disabled := t.mode == "disabled" || t.effort == "none" || isZeroNumber(t.budget)
	switch target {
	case GenerateContent:
		if t.summary != "" && t.summary != "auto" {
			return errors.New("Gemini cannot select a reasoning summary style")
		}
		cfg := map[string]any{}
		switch {
		case disabled:
			cfg["thinkingBudget"] = 0
		case t.budget != nil:
			cfg["thinkingBudget"] = t.budget
		case t.effort == "max":
			return errors.New("Gemini has no max reasoning level")
		case t.effort != "":
			cfg["thinkingLevel"] = strings.ToUpper(t.effort)
		}
		set(cfg, "includeThoughts", t.include)
		if len(cfg) > 0 {
			ensureObject(body, "generationConfig")["thinkingConfig"] = cfg
		}
	case Messages:
		if t.summary != "" && t.summary != "auto" {
			return errors.New("Messages cannot select a reasoning summary style")
		}
		thinking := map[string]any{}
		switch {
		case disabled:
			thinking["type"] = "disabled"
		case t.budget != nil:
			budget, _ := number(t.budget)
			max, _ := number(body["max_tokens"])
			if budget < 1024 || budget >= max {
				return errors.New("thinking budget is outside Messages bounds")
			}
			thinking["type"], thinking["budget_tokens"] = "enabled", t.budget
		case t.mode != "" || t.effort != "" || t.include != nil:
			thinking["type"] = "adaptive"
		}
		if !disabled && t.include == false {
			thinking["display"] = "omitted"
		}
		if len(thinking) > 0 {
			body["thinking"] = thinking
		}
		if !disabled && t.effort != "" {
			if t.effort == "minimal" {
				return errors.New("Messages has no minimal reasoning effort")
			}
			ensureObject(body, "output_config")["effort"] = t.effort
		}
	case ChatCompletions, Responses:
		if !disabled && t.budget != nil {
			return fmt.Errorf("%s has no exact thinking budget", target)
		}
		if t.effort == "max" {
			return fmt.Errorf("%s has no max reasoning effort", target)
		}
		effort := t.effort
		if disabled {
			effort = "none"
		}
		if target == ChatCompletions {
			if t.summary != "" || (!disabled && t.include != nil) || (!disabled && t.mode != "") {
				return errors.New("Chat cannot express the requested reasoning display or mode")
			}
			set(body, "reasoning_effort", nonempty(effort))
			return nil
		}
		if !disabled && t.mode != "" && effort == "" {
			return errors.New("Responses has no explicit adaptive thinking mode")
		}
		cfg := map[string]any{}
		set(cfg, "effort", nonempty(effort))
		if t.summary != "" {
			cfg["summary"] = t.summary
		} else if t.include == true {
			cfg["summary"] = "auto"
		}
		if len(cfg) > 0 {
			body["reasoning"] = cfg
		}
	}
	return nil
}

func isZeroNumber(value any) bool {
	n, ok := number(value)
	return ok && n == 0
}
