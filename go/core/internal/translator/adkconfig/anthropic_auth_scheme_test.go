package adkconfig

import (
	"testing"

	"github.com/stretchr/testify/require"
	"istio.io/istio/pkg/kube/krt"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/kagent-dev/kagent/go/api/v1alpha3"
	"github.com/kagent-dev/kagent/go/core/internal/translator"
	"github.com/kagent-dev/kagent/go/core/pkg/env"
)

func TestAnthropicAuthSchemeSelectsCredentialEnvironment(t *testing.T) {
	scenarios := []struct {
		name        string
		scheme      v1alpha3.AnthropicAuthScheme
		environment string
		wantScheme  string
	}{
		{
			name:        "Given an Anthropic model without an authScheme, when the model is translated, assert that the Secret binds ANTHROPIC_API_KEY",
			environment: "ANTHROPIC_API_KEY",
			wantScheme:  "APIKey",
		},
		{
			name:        "Given an Anthropic model with authScheme Bearer, when the model is translated, assert that the Secret binds ANTHROPIC_AUTH_TOKEN",
			scheme:      v1alpha3.AnthropicAuthSchemeBearer,
			environment: "ANTHROPIC_AUTH_TOKEN",
			wantScheme:  "Bearer",
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			resolved := &translator.ResolvedModelConfig{Config: &v1alpha3.ModelConfig{Spec: v1alpha3.ModelConfigSpec{
				Provider: v1alpha3.ModelProviderAnthropic, Model: "claude-sonnet-4-5",
				APIKeySecret: "model-auth", APIKeySecretKey: "credential",
				Anthropic: &v1alpha3.AnthropicConfig{AuthScheme: scenario.scheme},
			}}}
			config, data, err := translateModel(resolved)
			require.NoError(t, err)
			require.Equal(t, scenario.wantScheme, config.GetAnthropic().AuthScheme)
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
		// A ValidationError reports Compatible=False UnsupportedConfiguration; a
		// plain error would read as a failed reference resolution.
		var validation *translator.ValidationError
		require.ErrorAs(t, err, &validation)
		require.ErrorContains(t, err, "ClaudeCodeOAuth requires the Claude harness")
	})
}

func TestAnthropicMixedAuthSchemesCarryPerModelCredentials(t *testing.T) {
	t.Run("Given a root APIKey model and a Bearer sub-agent model, when the agent is compiled, assert that each model records its scheme and each credential variable is bound", func(t *testing.T) {
		root := anthropicModel("root-model", "")
		gateway := anthropicModel("gateway-model", "https://gateway.example.com/anthropic")
		gateway.Spec.Anthropic.AuthScheme = v1alpha3.AnthropicAuthSchemeBearer
		collections := contextTestCollections(t, root, gateway)
		result, err := NewBuilder(krt.TestingDummyContext{}, collections).Build(t.Context(), &translator.HarnessInput{
			Harness: &translator.HarnessConfiguration{Spec: v1alpha3.HarnessSpec{Kagent: &v1alpha3.KagentHarness{}}},
			Root: &translator.AgentInput{
				Template:            &translator.TemplateConfiguration{},
				ResolvedModelConfig: resolvedModel(t, collections, "root-model"),
				Shared: []translator.AgentInputBinding{{Name: "gateway", Agent: &translator.AgentInput{
					Template:            &translator.TemplateConfiguration{},
					ResolvedModelConfig: resolvedModel(t, collections, "gateway-model"),
				}}},
			},
		})
		require.NoError(t, err)
		require.Equal(t, "APIKey", result.Config.Model.GetAnthropic().AuthScheme)
		require.Len(t, result.Config.SubAgents, 1)
		require.Equal(t, "Bearer", result.Config.SubAgents[0].Model.GetAnthropic().AuthScheme)
		bound := map[string]bool{}
		for _, variable := range result.Environment {
			bound[variable.Name] = true
		}
		require.True(t, bound[env.AnthropicAPIKey.Name()], "the root Secret binds ANTHROPIC_API_KEY")
		require.True(t, bound[env.AnthropicAuthToken.Name()], "the sub-agent Secret binds ANTHROPIC_AUTH_TOKEN")
	})
}

func anthropicModel(name, baseURL string) *v1alpha3.ModelConfig {
	return &v1alpha3.ModelConfig{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "test"},
		Spec: v1alpha3.ModelConfigSpec{
			Provider: v1alpha3.ModelProviderAnthropic, Model: "claude-sonnet-4-5",
			APIKeySecret: name + "-auth", APIKeySecretKey: "credential",
			Anthropic: &v1alpha3.AnthropicConfig{BaseURL: baseURL},
		},
	}
}
