# LLM Protocol Go

A standalone Go library that translates LLM API request bodies and incremental response events. It requires Go 1.24 or later, uses the standard library and runs without network access. Your application chooses the upstream URL, opens the HTTP stream, and forwards the translated events.

## Preview support

The preview translates Anthropic Messages requests to Gemini GenerateContent and converts Gemini streaming events back to Messages. It handles text, inline base64 image input, custom function tools, tool-result replay, sampling controls, stop reasons, and usage. It carries Gemini thought signatures through Messages tool identifiers or signature blocks so the caller can replay an assistant turn.

Anthropic-specific controls such as prompt-cache directives, hosted tools, and thinking configuration return an error when supplied. OpenAI Chat Completions and Responses are outside this preview's supported protocol pairs.

## Use

```sh
go get github.com/Token-360/llm-protocol-go@v0.1.0-preview.1
```

```go
import protocolbridge "github.com/Token-360/llm-protocol-go"
```

Call `TranslateRequest(Messages, GenerateContent, body)` to build the upstream JSON payload. Submit it to the chosen Gemini `streamGenerateContent` endpoint with `alt=sse`.

Create a `NewStreamTranslator(Messages, GenerateContent, publicModel, responseID)` for the response. Send each complete upstream SSE data payload to `Push`. Each returned event contains an SSE event name and a JSON payload. Call `Finish` after a clean upstream EOF to validate termination and emit the final Messages events. On a read or conversion error, the caller handles the failure and discards the translator.

The stream state belongs to a single attempt. Use a unique response ID and replay the returned assistant content blocks with tool results to retain tool identities and signatures across turns.

## Verify

```sh
go test -race ./...
go vet ./...
```

## License

Apache-2.0. See [LICENSE](LICENSE).
