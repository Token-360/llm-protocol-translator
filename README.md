# LLM Protocol Translator

A standard-library Go package for translating LLM API requests, JSON responses and server-sent events. The caller owns endpoint selection, credentials, HTTP transport and SSE framing. Go 1.24 or later is required.

## Protocols

The development branch implements all 12 directed conversions between:

- OpenAI Chat Completions
- Anthropic Messages
- OpenAI Responses
- Google Gemini GenerateContent

The compatibility matrix checks each direction using request history, JSON responses and live text deltas, tool calls, and usage. Use the native protocol directly when the upstream already speaks the client's protocol.

## Use

```sh
go get github.com/Token-360/llm-protocol-translator@main
```

```go
import bridge "github.com/Token-360/llm-protocol-translator"
```

- Use `TranslateRequest` or `TranslateRequestWithOptions` for the upstream JSON body. Supply `RequestOptions.Model` when the target model differs or the client selected its model in the URL. Use the stream override when downstream and upstream stream modes differ. Gemini streaming is selected by the upstream endpoint, which the caller must configure.
- Use `TranslateResponseWithOptions` for complete upstream JSON. Supply the public model name and response ID when your application uses its own identifiers.
- For upstream SSE, create a `NewStreamTranslator` for each response. Pass the JSON data payload of each event to `Push` and forward the returned event name and data. Call `Finish` after a clean EOF. For a downstream JSON client, call `ResponseJSON` after `Finish` instead of forwarding the events.

This example translates Chat Completions to Messages and forces upstream streaming. The output limit is used only if the source did not provide one.

```go
stream := true
body, err := bridge.TranslateRequestWithOptions(
	bridge.ChatCompletions,
	bridge.Messages,
	clientJSON,
	bridge.RequestOptions{DefaultMaxOutputTokens: 1024, Stream: &stream},
)
```

## Compatibility

The shared request scope includes ordered instructions, text, inline image input, custom function definitions, tool choice, and explicit tool-call and tool-result history. Remote image URLs require an upstream protocol that supports them. The shared response scope includes one candidate, text and function calls, terminal status, and token usage reported by the upstream. Tool arguments retain JSON number precision. When the target needs complete arguments the translator buffers those arguments while continuing to stream preceding text.

Gemini function-call thought signatures travel in opaque tool identifiers on translated protocols. Preserve the assistant history and echo those identifiers when sending tool results. The JSON Messages codec can also carry Gemini signatures attached to text. Signed text and provider-native reasoning have more restricted streaming and target support than function-call signatures.

A target can reject features it cannot represent, including stateful Responses continuation, hosted tools, some kinds of provider reasoning, multiple choices, and interleaved instructions when the target offers only one system field. Protocol support alone does not imply that every model supports every field.

## Verify

```sh
go test -race ./...
go vet ./...
```

The optional SDK integration matrix uses synthetic responses on loopback and
requires no provider API keys.

```sh
python3 -m pip install -r tests/sdk-requirements.txt
tests/run-sdk-matrix.sh
```

## License

Apache-2.0. See [LICENSE](LICENSE).
