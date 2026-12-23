# LLM Protocol Translator

**Connect a client written for one LLM API to an upstream that speaks another.**

[![Go Reference](https://pkg.go.dev/badge/github.com/Token-360/llm-protocol-translator.svg)](https://pkg.go.dev/github.com/Token-360/llm-protocol-translator)
[![Go 1.24+](https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go)](go.mod)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Token-360/llm-protocol-translator?include_prereleases)](https://github.com/Token-360/llm-protocol-translator/releases)

LLM Protocol Translator is a Go library for gateways, proxies, and agent runtimes. It converts requests, JSON responses, and Server-Sent Events (SSE) across all **12 directions** among **OpenAI Chat Completions**, **Anthropic Messages**, **OpenAI Responses**, and **Gemini GenerateContent**.

Your application owns model selection, credentials, and HTTP transport. The library uses only the Go standard library.

## Try it without API keys

The 12-second demo converts a Chat Completions request into a Gemini request, then translates synthetic Gemini SSE into Chat Completions, Anthropic Messages, and OpenAI Responses streams.

https://github.com/user-attachments/assets/dc3430ad-cde1-4736-a30d-ff46c5c004f0

[MP4 in the repository](docs/assets/protocol-translator-stream.mp4)

Run the Gemini-to-Chat streaming example from any directory with Go 1.24 or newer. Go downloads the tagged example on the first run.

```sh
go run github.com/Token-360/llm-protocol-translator/examples/stream_gemini_to_chat@v0.1.0
```

The example feeds synthetic Gemini chunks through the translator. It prints Chat Completions SSE deltas for `Hello` and `, world.`, ends the stream with `data: [DONE]`, and prints one assembled JSON response whose assistant message is `Hello, world.`.

[Streaming example source](examples/stream_gemini_to_chat/main.go) · [Go API reference](https://pkg.go.dev/github.com/Token-360/llm-protocol-translator)

## Protocol matrix

Each cell represents a client-to-upstream request route and the corresponding upstream-to-client JSON and SSE conversion. Field support depends on what each protocol can express. See [Compatibility](#compatibility).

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

## More runnable examples

Run either example without provider credentials. The commands work outside a clone.

```sh
go run github.com/Token-360/llm-protocol-translator/examples/chat_to_messages@v0.1.0
go run github.com/Token-360/llm-protocol-translator/examples/tools_roundtrip@v0.1.0
```

- [Chat Completions request → Anthropic Messages](examples/chat_to_messages/main.go) maps the output token budget and optionally drops an unsupported field.
- [Tool call replay](examples/tools_roundtrip/main.go) translates tool history and converts the upstream JSON response back to the client protocol.

Inside a clone, use `go run ./examples/<name>` to try the checked-out revision.

## Parameter policy

Use strict mode to surface incompatibilities. Set `DropUnsupportedParameters: true` to enable **fail-open mode** for known optional controls. For example, the bridge can omit `top_k` when translating Messages to Responses, or translate Chat's `frequency_penalty` to Gemini's `frequencyPenalty`. The maximum output budget and tool schema constraints remain intact. Malformed requests, invalid values for supported fields, and unavailable conversation state still return errors. For same-protocol requests, forward the native request so the upstream can apply its own validation.

Structured-output requests preserve the provided JSON Schema across Chat, Responses, Messages and Gemini's `responseJsonSchema` where the destination can express the requested format. Thinking controls preserve explicit effort or token budgets when the destination supports that form. A mismatched budget, schema or provider-native continuation returns an error rather than changing the requested behavior.

Chat and Responses share `parallel_tool_calls`, `user`, `safety_identifier`, `prompt_cache_key` and `prompt_cache_retention` under the same names, so these pass through unchanged between the two. Messages and Gemini have no equivalent: strict mode rejects them and fail-open mode omits them.

## Responses and streaming

- **JSON** uses `TranslateResponseWithOptions`. Supply the public model name and response ID when they differ from upstream identifiers.
- **SSE** uses `NewStreamTranslator` per upstream attempt. Pass each decoded SSE data payload to `Push`, forward its returned events, and call `Finish` after a clean EOF.
- **Upstream SSE, downstream JSON** uses the same translator. Call `ResponseJSON` after `Finish` to get a complete response.

## Compatibility

The shared request surface includes ordered instructions, text, inline images, custom function tools, and explicit tool-call and tool-result history. The shared response surface covers one candidate, text and function calls, terminal status, and upstream token usage.

When clients replay Gemini tool calls, keep the emitted tool identifiers and assistant history intact.

For a **Responses client with a Gemini upstream**, Gemini signatures attached to text or thoughts are carried in Responses `reasoning.encrypted_content`. The value is opaque and specific to this bridge. Use the complete `output` in the next request's `input`, keeping the item order and the original tool call IDs. With SSE, use the finalized items from `response.output_item.done` or `response.completed`. The bridge accepts `store: false` and `include: ["reasoning.encrypted_content"]` for this stateless flow. Route the continuation to the same issuing upstream.

For a **Messages client with a Responses upstream**, configure `NewMessagesResponsesReplay(key, scope)` and pass the resulting codec as `ResponsesReplay` in both `RequestOptions` and `ResponseOptions`. For SSE, pass the response options to `NewStreamTranslatorWithOptions`. The codec encrypts upstream reasoning items into Messages `redacted_thinking` blocks. Preserve these blocks alongside `tool_use` and `tool_result` in the next request. The codec restores the original reasoning items in order.

Set `ResponseOptions.StreamMessagesTextBeforeReasoning` to let SSE text advance when an earlier Responses reasoning item is still open. The stream appends any deferred `redacted_thinking` blocks before its terminal event. Clients must accept that the blocks can follow text or a tool call and replay all assistant blocks unchanged. The codec authenticates each deferred block's original position and restores that order upstream. Deploy this version on all processes that can handle the next turn before enabling the option. Earlier versions cannot restore the positioned blocks.

Use a secret key and a stable scope that identifies the caller and the upstream continuation boundary. Use the same key and scope on every process that handles those turns. For upstreams that require an explicit `include` to return replayable reasoning, set it when building the upstream request. The normal strict behavior applies to native Claude thinking history and to other protocol pairs.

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
