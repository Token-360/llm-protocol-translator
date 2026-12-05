package protocolbridge

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"
)

func TestLocalSDKFixture(t *testing.T) {
	ready := os.Getenv("SDK_FIXTURE_READY_FILE")
	if ready == "" {
		t.Skip("external SDK harness is inactive")
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := &http.Server{Handler: http.HandlerFunc(serveSDKFixture)}
	defer server.Close()
	go server.Serve(listener)
	if err := os.WriteFile(ready, []byte(listener.Addr().String()), 0600); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 180; i++ {
		if _, err := os.Stat(ready + ".stop"); err == nil {
			return
		}
		time.Sleep(time.Second)
	}
	t.Fatal("external SDK fixture did not signal completion")
}

func serveSDKFixture(w http.ResponseWriter, r *http.Request) {
	var client Protocol
	switch {
	case strings.Contains(r.URL.Path, "/chat/completions"):
		client = ChatCompletions
	case strings.HasSuffix(r.URL.Path, "/messages"):
		client = Messages
	case strings.HasSuffix(r.URL.Path, "/responses"):
		client = Responses
	case strings.Contains(r.URL.Path, "/models/"):
		client = GenerateContent
	default:
		http.NotFound(w, r)
		return
	}
	upstream := Protocol(r.Header.Get("X-Fixture-Upstream"))
	raw, err := io.ReadAll(io.LimitReader(r.Body, 2<<20))
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	body, err := decodeObject(raw)
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	stream := body["stream"] == true || strings.HasSuffix(r.URL.Path, ":streamGenerateContent")
	upstreamStream := true
	translated, err := TranslateRequestWithOptions(client, upstream, raw, RequestOptions{DefaultMaxOutputTokens: 64, Model: "upstream-fixture", Stream: &upstreamStream})
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	frames := streamFixtures[upstream]
	if client == Responses && upstream == GenerateContent {
		frames = append([]string(nil), frames...)
		frames[1] = strings.Replace(frames[1], `"text":"ing."`, `"text":"ing.","thoughtSignature":"text-fixture=="`, 1)
		if _, replay := body["input"].([]any); replay && !strings.Contains(string(translated), `"text":"ing.","thoughtSignature":"text-fixture=="`) {
			http.Error(w, "signed text was not replayed", 400)
			return
		}
	}
	converter, err := NewStreamTranslator(client, upstream, "fixture-model", "fixture-id")
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	if stream {
		w.Header().Set("Content-Type", "text/event-stream")
	}
	emit := func(events []Event) {
		if !stream {
			return
		}
		for _, ev := range events {
			if ev.Type != "" {
				fmt.Fprintf(w, "event: %s\n", ev.Type)
			}
			fmt.Fprintf(w, "data: %s\n\n", ev.Data)
		}
		w.(http.Flusher).Flush()
	}
	for _, data := range frames {
		out, err := converter.Push(json.RawMessage(data))
		if err != nil {
			http.Error(w, err.Error(), 502)
			return
		}
		emit(out)
	}
	terminal, err := converter.Finish()
	if err != nil {
		http.Error(w, err.Error(), 502)
		return
	}
	emit(terminal)
	if !stream {
		response, err := converter.ResponseJSON()
		if err != nil {
			http.Error(w, err.Error(), 502)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write(response)
	}
}
