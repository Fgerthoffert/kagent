package models

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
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

// TestNewAnthropicModelAuthScheme pins the mixed-scheme behavior: the runtime
// environment can hold the variables of several models, so a model reads
// exactly the variable its compiled scheme names.
func TestNewAnthropicModelAuthScheme(t *testing.T) {
	newRecordingServer := func(t *testing.T, authorization, apiKey *string) *httptest.Server {
		t.Helper()
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			*authorization, *apiKey = r.Header.Get("Authorization"), r.Header.Get("X-Api-Key")
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-6",
				"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,
				"usage":{"input_tokens":1,"output_tokens":1}}`)
		}))
		t.Cleanup(server.Close)
		return server
	}

	t.Run("Given authScheme Bearer and both credential variables set, when a request is sent, assert that it carries the token of ANTHROPIC_AUTH_TOKEN and no x-api-key", func(t *testing.T) {
		var authorization, apiKey string
		server := newRecordingServer(t, &authorization, &apiKey)
		t.Setenv("ANTHROPIC_API_KEY", "other-model-key")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "test-bearer")

		m, err := NewAnthropicModel(context.Background(), &AnthropicConfig{Model: "claude-sonnet-4-6", BaseUrl: server.URL, AuthScheme: AnthropicAuthSchemeBearer})
		require.NoError(t, err)
		finalResponse(t, m, false)

		require.Equal(t, "Bearer test-bearer", authorization)
		require.Empty(t, apiKey)
	})

	t.Run("Given authScheme APIKey and both credential variables set, when a request is sent, assert that it carries x-api-key and no Authorization", func(t *testing.T) {
		var authorization, apiKey string
		server := newRecordingServer(t, &authorization, &apiKey)
		t.Setenv("ANTHROPIC_API_KEY", "test-key")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "other-model-bearer")

		m, err := NewAnthropicModel(context.Background(), &AnthropicConfig{Model: "claude-sonnet-4-6", BaseUrl: server.URL, AuthScheme: AnthropicAuthSchemeAPIKey})
		require.NoError(t, err)
		finalResponse(t, m, false)

		require.Equal(t, "test-key", apiKey)
		require.Empty(t, authorization)
	})

	t.Run("Given authScheme Bearer without ANTHROPIC_AUTH_TOKEN, when the model is created, assert that creation fails naming that variable alone", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "other-model-key")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
		_, err := NewAnthropicModel(context.Background(), &AnthropicConfig{Model: "claude-sonnet-4-6", AuthScheme: AnthropicAuthSchemeBearer})
		require.ErrorContains(t, err, "ANTHROPIC_AUTH_TOKEN")
		require.NotContains(t, err.Error(), "ANTHROPIC_API_KEY")
	})

	t.Run("Given authScheme APIKey without ANTHROPIC_API_KEY, when the model is created, assert that creation fails naming that variable alone", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "other-model-bearer")
		_, err := NewAnthropicModel(context.Background(), &AnthropicConfig{Model: "claude-sonnet-4-6", AuthScheme: AnthropicAuthSchemeAPIKey})
		require.ErrorContains(t, err, "ANTHROPIC_API_KEY")
		require.NotContains(t, err.Error(), "ANTHROPIC_AUTH_TOKEN")
	})

	t.Run("Given passthrough with authScheme Bearer, when a request is sent, assert that the caller token travels as Authorization Bearer and no x-api-key", func(t *testing.T) {
		var authorization, apiKey string
		server := newRecordingServer(t, &authorization, &apiKey)
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

		config := &AnthropicConfig{Model: "claude-sonnet-4-6", BaseUrl: server.URL, AuthScheme: AnthropicAuthSchemeBearer}
		config.APIKeyPassthrough = true
		m, err := NewAnthropicModel(context.Background(), config)
		require.NoError(t, err)

		ctx := context.WithValue(context.Background(), BearerTokenKey, "caller-token")
		_, err = m.Client.Messages.New(ctx, anthropic.MessageNewParams{
			Model:     anthropic.Model("claude-sonnet-4-6"),
			MaxTokens: 16,
			Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock("hello"))},
		}, anthropicPassthroughOpts(ctx, m.Config)...)
		require.NoError(t, err)

		require.Equal(t, "Bearer caller-token", authorization)
		require.Empty(t, apiKey)
	})
}
