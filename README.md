# LLM Protocol Translator

**Connect a client written for one LLM API to an upstream that speaks another.**

[![Go Reference](https://pkg.go.dev/badge/github.com/Token-360/llm-protocol-translator.svg)](https://pkg.go.dev/github.com/Token-360/llm-protocol-translator)
[![Go 1.24+](https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go)](go.mod)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Token-360/llm-protocol-translator?include_prereleases)](https://github.com/Token-360/llm-protocol-translator/releases)

Your proxy, gateway, or agent runtime already speaks **OpenAI Chat Completions**, **Anthropic Messages**, **OpenAI Responses**, or **Gemini GenerateContent**. The upstream you need to call often speaks a different one. This library translates requests, JSON responses, and live SSE across all **12 directed pairs** with one Go API.

Your application owns model selection, credentials, and HTTP transport. The library uses only the Go standard library.

| Client \ Upstream | Chat Completions | Messages | Responses | GenerateContent |
| --- | --- | --- | --- | --- |
| Chat Completions | — | ✓ | ✓ | ✓ |
| Messages | ✓ | — | ✓ | ✓ |
| Responses | ✓ | ✓ | — | ✓ |
| GenerateContent | ✓ | ✓ | ✓ | — |

- **Stream as it arrives.** Forward text deltas immediately, or assemble upstream SSE into one downstream JSON response.
- **Keep tool conversations intact.** Preserve tool call IDs, JSON argument precision, and Gemini function-call signatures across turns.
- **Choose how strict to be.** Reject unsupported controls by default, or opt into dropping known optional controls on a cross-protocol route.

## Install

```sh
go get github.com/Token-360/llm-protocol-translator@v0.1.0
```

## Quickstart

A Chat request becomes a Messages request while retaining its explicit output budget.

```go
package main

import (
	"fmt"

	bridge "github.com/Token-360/llm-protocol-translator"
)

func main() {
	request := []byte(`{
		"model": "client-model",
		"messages": [{"role": "user", "content": "Summarize this in one sentence."}],
		"max_completion_tokens": 64,
		"seed": 7
	}`)
	body, err := bridge.TranslateRequestWithOptions(
		bridge.ChatCompletions,
		bridge.Messages,
		request,
		bridge.RequestOptions{
			Model:                     "upstream-model",
			DropUnsupportedParameters: true,
		},
	)
	if err != nil {
		panic(err)
	}
	fmt.Println(string(body))
}
```

`max_completion_tokens` becomes `max_tokens`, and the unsupported `seed` is omitted. When the target is Gemini, the caller selects the model and streaming operation in the upstream URL.

## Examples

Runnable samples live under [`examples/`](examples):

```sh
go run ./examples/chat_to_messages      # Chat request → Messages request
go run ./examples/stream_gemini_to_chat # Gemini SSE → Chat SSE + assembled JSON
go run ./examples/tools_roundtrip       # Tool history + JSON response round-trip
```

## Why this library

| Approach | Cost |
| --- | --- |
| Hand-written converters per pair | 12 request paths × stream + tools + usage drift |
| Force every client onto one vendor SDK | Breaks existing OpenAI / Anthropic / Gemini clients |
| **This library** | One API for request, JSON response, and SSE; stdlib only |

Use it inside an LLM gateway, evaluation harness, or multi-provider router when the public surface and the upstream wire format disagree.

## Parameter policy

Use strict mode to surface incompatibilities. Set `DropUnsupportedParameters: true` to enable **fail-open mode** for known optional controls. For example, the bridge can omit `top_k` when translating Messages to Responses, or translate Chat's `frequency_penalty` to Gemini's `frequencyPenalty`. The maximum output budget and tool schema constraints remain intact. Malformed requests, invalid values for supported fields, and unavailable conversation state still return errors. For same-protocol requests, forward the native request so the upstream can apply its own validation.

Structured-output requests preserve the provided JSON Schema across Chat, Responses, Messages and Gemini's `responseJsonSchema` where the destination can express the requested format. Thinking controls preserve explicit effort or token budgets when the destination supports that form. A mismatched budget, schema or provider-native continuation returns an error rather than changing the requested behavior.

## Responses and streaming

- **JSON** uses `TranslateResponseWithOptions`. Supply the public model name and response ID when they differ from upstream identifiers.
- **SSE** uses `NewStreamTranslator` per upstream attempt. Pass each decoded SSE data payload to `Push`, forward its returned events, and call `Finish` after a clean EOF.
- **Upstream SSE, downstream JSON** uses the same translator. Call `ResponseJSON` after `Finish` to get a complete response.

## Compatibility

The shared request surface includes ordered instructions, text, inline images, custom function tools, and explicit tool-call and tool-result history. The shared response surface covers one candidate, text and function calls, terminal status, and upstream token usage.

When clients replay Gemini tool calls, keep the emitted tool identifiers and assistant history intact.

For a **Responses client with a Gemini upstream**, Gemini signatures attached to text or thoughts are carried in Responses `reasoning.encrypted_content`. The value is opaque and specific to this bridge. Use the complete `output` in the next request's `input`, keeping the item order and the original tool call IDs. With SSE, use the finalized items from `response.output_item.done` or `response.completed`. The bridge accepts `store: false` and `include: ["reasoning.encrypted_content"]` for this stateless flow. Route the continuation to the same issuing upstream.

Stateful Responses continuation, hosted tools, unsupported media or reasoning formats, and instructions that the target cannot represent can still produce compatibility errors.

## Tests

```sh
go test -race ./...
go vet ./...
```

The optional SDK matrix runs **24 JSON and SSE cases** against a local fixture using the official OpenAI, Anthropic, and Google SDKs. It uses synthetic responses and requires no provider API keys.

```sh
python3 -m pip install -r tests/sdk-requirements.txt
tests/run-sdk-matrix.sh
```

## License

Apache-2.0. See [LICENSE](LICENSE).
