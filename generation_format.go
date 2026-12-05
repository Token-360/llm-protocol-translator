package protocolbridge

import "errors"

type responseFormat struct {
	kind, name, description string
	schema                  map[string]any
	strict                  any
}

func decodeResponseFormat(source Protocol, body map[string]any) (*responseFormat, error) {
	var raw any
	switch source {
	case ChatCompletions:
		raw = body["response_format"]
	case Responses:
		text, err := optionalControlObject(body["text"], "text", "format")
		if err != nil {
			return nil, err
		}
		raw = text["format"]
	case Messages:
		raw = object(body["output_config"])["format"]
	case GenerateContent:
		cfg := object(body["generationConfig"])
		mime, jsonSchema, schema := cfg["responseMimeType"], cfg["responseJsonSchema"], cfg["responseSchema"]
		switch mime {
		case nil, "text/plain":
			if schema != nil || jsonSchema != nil {
				return nil, errors.New("Gemini response schema requires application/json")
			}
			return nil, nil
		case "application/json":
		default:
			return nil, errors.New("unsupported Gemini response MIME type")
		}
		if schema != nil && jsonSchema != nil {
			return nil, errors.New("conflicting Gemini response schemas")
		}
		if schema != nil {
			// responseSchema is a Gemini/OpenAPI subset, not an arbitrary JSON Schema.
			return nil, errors.New("Gemini responseSchema cannot be translated safely; use responseJsonSchema")
		}
		if jsonSchema == nil {
			return &responseFormat{kind: "json_object"}, nil
		}
		return newResponseSchema(map[string]any{"schema": jsonSchema}, false)
	}
	if raw == nil {
		return nil, nil
	}
	format := object(raw)
	if format == nil {
		return nil, errors.New("response format must be an object")
	}
	switch str(format["type"]) {
	case "text", "json_object":
		if source == Messages {
			return nil, errors.New("Messages output format requires json_schema")
		}
		if err := checkFields(format, "type"); err != nil {
			return nil, err
		}
		if format["type"] == "text" {
			return nil, nil
		}
		return &responseFormat{kind: "json_object"}, nil
	case "json_schema":
		switch source {
		case ChatCompletions:
			if err := checkFields(format, "type", "json_schema"); err != nil {
				return nil, err
			}
			return newResponseSchema(object(format["json_schema"]), true)
		case Messages:
			if err := checkFields(format, "type", "schema"); err != nil {
				return nil, err
			}
			return newResponseSchema(format, false)
		default:
			return newResponseSchema(format, true)
		}
	default:
		return nil, errors.New("unsupported response format type")
	}
}

func newResponseSchema(spec map[string]any, nameRequired bool) (*responseFormat, error) {
	if err := checkFields(spec, "type", "name", "description", "schema", "strict"); err != nil {
		return nil, err
	}
	schema := object(spec["schema"])
	if schema == nil {
		return nil, errors.New("response format schema must be a JSON object")
	}
	name, description := str(spec["name"]), str(spec["description"])
	if nameRequired && name == "" {
		return nil, errors.New("response format schema name is required")
	}
	if spec["description"] != nil {
		if _, ok := spec["description"].(string); !ok {
			return nil, errors.New("response schema description must be a string")
		}
	}
	if spec["strict"] != nil {
		if _, ok := spec["strict"].(bool); !ok {
			return nil, errors.New("response schema strict must be a boolean")
		}
	}
	return &responseFormat{kind: "json_schema", name: name, description: description, schema: schema, strict: spec["strict"]}, nil
}

func (f *responseFormat) encode(target Protocol, body map[string]any) error {
	switch target {
	case ChatCompletions, Responses:
		format := map[string]any{"type": f.kind}
		if f.schema != nil {
			spec := map[string]any{"name": f.name, "schema": f.schema}
			if f.name == "" {
				spec["name"] = "response"
			}
			set(spec, "description", nonempty(f.description))
			set(spec, "strict", f.strict)
			if target == ChatCompletions {
				format["json_schema"] = spec
			} else {
				for k, v := range spec {
					format[k] = v
				}
			}
		}
		if target == ChatCompletions {
			body["response_format"] = format
		} else {
			ensureObject(body, "text")["format"] = format
		}
	case Messages:
		if f.schema == nil {
			return errors.New("Messages requires a schema for structured output")
		}
		ensureObject(body, "output_config")["format"] = map[string]any{"type": "json_schema", "schema": f.schema}
	case GenerateContent:
		generation := ensureObject(body, "generationConfig")
		generation["responseMimeType"] = "application/json"
		set(generation, "responseJsonSchema", f.schema)
		if f.schema == nil {
			delete(generation, "responseJsonSchema")
		}
	}
	return nil
}

func ensureObject(body map[string]any, name string) map[string]any {
	value := object(body[name])
	if value == nil {
		value = map[string]any{}
		body[name] = value
	}
	return value
}

func optionalControlObject(raw any, field string, keys ...string) (map[string]any, error) {
	if raw == nil {
		return nil, nil
	}
	value := object(raw)
	if value == nil {
		return nil, errors.New(field + " must be an object")
	}
	return value, checkFields(value, keys...)
}
