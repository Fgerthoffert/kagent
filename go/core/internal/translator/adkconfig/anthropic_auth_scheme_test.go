package adkconfig

import (
	"testing"

	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"

	"github.com/kagent-dev/kagent/go/api/v1alpha3"
	"github.com/kagent-dev/kagent/go/core/internal/translator"
)

func TestAnthropicAuthSchemeSelectsCredentialEnvironment(t *testing.T) {
	scenarios := []struct {
		name        string
		scheme      v1alpha3.AnthropicAuthScheme
		environment string
	}{
		{
			name:        "Given an Anthropic model without an authScheme, when the model is translated, assert that the Secret binds ANTHROPIC_API_KEY",
			environment: "ANTHROPIC_API_KEY",
		},
		{
			name:        "Given an Anthropic model with authScheme Bearer, when the model is translated, assert that the Secret binds ANTHROPIC_AUTH_TOKEN",
			scheme:      v1alpha3.AnthropicAuthSchemeBearer,
			environment: "ANTHROPIC_AUTH_TOKEN",
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			resolved := &translator.ResolvedModelConfig{Config: &v1alpha3.ModelConfig{Spec: v1alpha3.ModelConfigSpec{
				Provider: v1alpha3.ModelProviderAnthropic, Model: "claude-sonnet-4-5",
				APIKeySecret: "model-auth", APIKeySecretKey: "credential",
				Anthropic: &v1alpha3.AnthropicConfig{AuthScheme: scenario.scheme},
			}}}
			_, data, err := translateModel(resolved)
			require.NoError(t, err)
			require.Contains(t, data.EnvVars, corev1.EnvVar{Name: scenario.environment, ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{
				LocalObjectReference: corev1.LocalObjectReference{Name: "model-auth"}, Key: "credential",
			}}})
		})
	}
}

func TestAnthropicClaudeCodeOAuthRequiresTheClaudeHarness(t *testing.T) {
	t.Run("Given an Anthropic model with authScheme ClaudeCodeOAuth, when the model is translated for an ADK runtime, assert that translation is rejected", func(t *testing.T) {
		resolved := &translator.ResolvedModelConfig{Config: &v1alpha3.ModelConfig{Spec: v1alpha3.ModelConfigSpec{
			Provider: v1alpha3.ModelProviderAnthropic, Model: "claude-sonnet-4-5",
			APIKeySecret: "model-auth", APIKeySecretKey: "credential",
			Anthropic: &v1alpha3.AnthropicConfig{AuthScheme: v1alpha3.AnthropicAuthSchemeClaudeCodeOAuth},
		}}}
		_, _, err := translateModel(resolved)
		require.ErrorContains(t, err, "ClaudeCodeOAuth requires the Claude harness")
	})
}
