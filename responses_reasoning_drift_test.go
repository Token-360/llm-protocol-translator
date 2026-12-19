package protocolbridge

import (
	"encoding/json"
	"strings"
	"testing"
)

func driveResponsesDrift(t *testing.T, terminalReasoning string) (string, error) {
	t.Helper()
	translator, err := NewStreamTranslator(ChatCompletions, Responses, "example", "test")
	if err != nil {
		t.Fatal(err)
	}
	frames := []string{
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[]}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"streamed-ciphertext"}}`,
		`{"type":"response.completed","response":{"status":"completed","output":[` + terminalReasoning + `,{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}}`,
	}
	var events []Event
	for _, frame := range frames {
		push, err := translator.Push(json.RawMessage(frame))
		if err != nil {
			return "", err
		}
		events = append(events, push...)
	}
	end, err := translator.Finish()
	if err != nil {
		return "", err
	}
	events = append(events, end...)
	var all strings.Builder
	for _, event := range events {
		all.Write(event.Data)
	}
	return all.String(), nil
}

func TestResponsesTerminalReencryptionIsAcceptedAndStreamedCiphertextKept(t *testing.T) {
	terminal := `{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"terminal-ciphertext"}`
	out, err := driveResponsesDrift(t, terminal)
	if err != nil {
		t.Fatalf("re-encrypted terminal reasoning must be accepted: %v", err)
	}
	if !strings.Contains(out, `"encrypted_content":"streamed-ciphertext"`) {
		t.Fatalf("replay must keep the streamed ciphertext that was already emitted: %s", out)
	}
	if strings.Contains(out, "terminal-ciphertext") {
		t.Fatalf("terminal re-encryption must not be replayed as a second reasoning item: %s", out)
	}
}

func TestResponsesTerminalReasoningDriftBeyondCiphertextStillFails(t *testing.T) {
	terminal := `{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"different summary"}],"encrypted_content":"terminal-ciphertext"}`
	if _, err := driveResponsesDrift(t, terminal); err == nil || !strings.Contains(err.Error(), "changed reasoning history") {
		t.Fatalf("summary drift must still be rejected, got %v", err)
	}
}

func TestResponsesTerminalMissingCiphertextStillFails(t *testing.T) {
	terminal := `{"type":"reasoning","id":"rs_test","summary":[{"type":"summary_text","text":"summary"}]}`
	if _, err := driveResponsesDrift(t, terminal); err == nil || !strings.Contains(err.Error(), "changed reasoning history") {
		t.Fatalf("dropped ciphertext must still be rejected, got %v", err)
	}
}
