package models

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestNewAnthropicModelCredentialEnvironment(t *testing.T) {
	t.Run("Given only ANTHROPIC_AUTH_TOKEN in the environment, when a request is sent, assert that it carries Authorization Bearer and no x-api-key", func(t *testing.T) {
		var authorization, apiKey string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			authorization, apiKey = r.Header.Get("Authorization"), r.Header.Get("X-Api-Key")
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-6",
				"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,
				"usage":{"input_tokens":1,"output_tokens":1}}`)
		}))
		t.Cleanup(server.Close)
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "test-bearer")

		m, err := NewAnthropicModel(context.Background(), &AnthropicConfig{Model: "claude-sonnet-4-6", BaseUrl: server.URL})
		require.NoError(t, err)
		finalResponse(t, m, false)

		require.Equal(t, "Bearer test-bearer", authorization)
		require.Empty(t, apiKey)
	})

	t.Run("Given neither ANTHROPIC_API_KEY nor ANTHROPIC_AUTH_TOKEN in the environment, when the model is created, assert that creation fails naming both variables", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
		_, err := NewAnthropicModel(context.Background(), &AnthropicConfig{Model: "claude-sonnet-4-6"})
		require.ErrorContains(t, err, "ANTHROPIC_API_KEY")
		require.ErrorContains(t, err, "ANTHROPIC_AUTH_TOKEN")
	})
}
