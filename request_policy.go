package protocolbridge

import "maps"

// pruneOptionalRequestParameters removes only known optional controls the
// bridge does not implement. Request structure, replay state, output budgets
// and unknown extensions remain subject to the ordinary validation path.
func pruneOptionalRequestParameters(client Protocol, body map[string]any) map[string]any {
	switch client {
	case ChatCompletions:
		return withoutParameters(body, "logprobs", "top_logprobs", "min_p", "min_tokens", "min_completion_tokens")
	case Messages:
		return withoutParameters(body, "service_tier", "cache_control")
	case Responses:
		return withoutParameters(body, "top_logprobs", "seed", "min_output_tokens")
	case GenerateContent:
		cfg := object(body["generationConfig"])
		if cfg == nil {
			return body
		}
		pruned := withoutParameters(cfg, "responseLogprobs", "logprobs", "minOutputTokens")
		if len(pruned) == len(cfg) {
			return body
		}
		out := maps.Clone(body)
		out["generationConfig"] = pruned
		return out
	default:
		return body
	}
}

// dropMessagesCacheControls receives the privately decoded request. It only
// visits cache breakpoint positions on Messages envelopes, never tool inputs
// or schemas, where a property named cache_control is ordinary user data.
func dropMessagesCacheControls(body map[string]any) {
	for _, raw := range list(body["system"]) {
		part := object(raw)
		if part["type"] == "text" {
			delete(part, "cache_control")
		}
	}
	for _, raw := range list(body["messages"]) {
		for _, rawPart := range list(object(raw)["content"]) {
			part := object(rawPart)
			switch part["type"] {
			case "text", "image", "tool_use", "tool_result":
				delete(part, "cache_control")
			}
		}
	}
	for _, raw := range list(body["tools"]) {
		tool := object(raw)
		if tool["type"] == nil || tool["type"] == "custom" {
			delete(tool, "cache_control")
		}
	}
}

func withoutParameters(input map[string]any, fields ...string) map[string]any {
	var out map[string]any
	for _, field := range fields {
		if _, exists := input[field]; !exists {
			continue
		}
		if out == nil {
			out = maps.Clone(input)
		}
		delete(out, field)
	}
	if out == nil {
		return input
	}
	return out
}

func (c *conversation) omitUnsupportedTargetParameters(target Protocol) {
	if target != Messages && target != GenerateContent {
		c.topK = nil
	}
	if target == Responses {
		c.stops = nil
	}
	if target != ChatCompletions && target != Responses {
		c.openAIControls = nil
	}
	if !supportsPenalties(target) {
		c.frequencyPenalty = nil
		c.presencePenalty = nil
		c.seed = nil
	}
}

func supportsPenalties(target Protocol) bool {
	return target == ChatCompletions || target == GenerateContent
}
