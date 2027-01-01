package models

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/anthropics/anthropic-sdk-go/vertex"

	"github.com/kagent-dev/kagent/go/core/pkg/env"
	"github.com/kagent-dev/kagent/go/pkg/logging"
)

// Anthropic auth scheme values, mirroring the CRD's anthropic.authScheme. The
// runtime compares the serialized config string, so it does not import the CRD
// API package.
const (
	AnthropicAuthSchemeAPIKey = "APIKey"
	AnthropicAuthSchemeBearer = "Bearer"
)

// anthropicPassthroughOpts returns a per-request option that forwards the bearer
// token from ctx when APIKeyPassthrough is enabled. The scheme picks the header:
// APIKey (the default) sends the token as x-api-key, the Anthropic API's native
// auth mechanism; Bearer sends it as Authorization: Bearer, for
// Anthropic-compatible endpoints that do not accept x-api-key.
func anthropicPassthroughOpts(ctx context.Context, cfg *AnthropicConfig) []option.RequestOption {
	token, ok := PassthroughToken(ctx, cfg.APIKeyPassthrough)
	if !ok {
		return nil
	}
	switch cfg.AuthScheme {
	case AnthropicAuthSchemeBearer:
		return []option.RequestOption{option.WithAuthToken(token), option.WithHeaderDel("X-Api-Key")}
	case AnthropicAuthSchemeAPIKey:
		return []option.RequestOption{option.WithAPIKey(token), option.WithHeaderDel("Authorization")}
	}
	return []option.RequestOption{option.WithAPIKey(token)}
}

// AnthropicConfig holds Anthropic configuration
type AnthropicConfig struct {
	TransportConfig
	Model       string
	BaseUrl     string // Optional: override API base URL
	MaxTokens   *int64
	Temperature *float64
	TopP        *float64
	TopK        *int64
	// PromptCaching, when true, marks the last tool definition, the last system
	// prompt block and the last block of the latest conversation turn with a
	// cache_control breakpoint so Anthropic bills the stable prefix of an agent
	// loop as a cache read instead of fresh input. See markAnthropicCacheBreakpoints.
	PromptCaching bool
	// CacheTTL selects the cache retention window when PromptCaching is on.
	// "" or "5m" uses the API's default 5-minute cache; "1h" opts into the
	// 1-hour cache, which is billed at a higher cache-write rate. See anthropicCacheControl.
	CacheTTL string
	// AuthScheme selects the credential variable and the header: "" or "APIKey"
	// reads ANTHROPIC_API_KEY and sends x-api-key; "Bearer" reads
	// ANTHROPIC_AUTH_TOKEN and sends Authorization: Bearer. With
	// APIKeyPassthrough the caller token travels on the scheme's header instead.
	AuthScheme string
}

// AnthropicModel implements model.LLM for Anthropic Claude models.
type AnthropicModel struct {
	Config *AnthropicConfig
	Client anthropic.Client
	Logger *slog.Logger
}

// NewAnthropicModel creates a new Anthropic model instance with a logger
func NewAnthropicModel(ctx context.Context, config *AnthropicConfig) (*AnthropicModel, error) {
	apiKey := "passthrough" // placeholder; real auth set per-request by transport
	// The SDK client also applies a credential from the environment as a
	// default, which in a mixed-scheme runtime can belong to another model, so
	// an explicit scheme clears the other scheme's header.
	if config.APIKeyPassthrough {
		if config.AuthScheme == AnthropicAuthSchemeBearer {
			// anthropicPassthroughOpts replaces this placeholder per request, on
			// the same Authorization header.
			return newAnthropicModelFromConfig(ctx, config, option.WithAuthToken(apiKey), option.WithHeaderDel("X-Api-Key"))
		}
		if config.AuthScheme == AnthropicAuthSchemeAPIKey {
			return newAnthropicModelFromConfig(ctx, config, option.WithAPIKey(apiKey), option.WithHeaderDel("Authorization"))
		}
		return newAnthropicModelFromConfig(ctx, config, option.WithAPIKey(apiKey))
	}
	switch config.AuthScheme {
	case AnthropicAuthSchemeBearer:
		token := env.AnthropicAuthToken.Get()
		if token == "" {
			return nil, fmt.Errorf("anthropic auth scheme Bearer requires the ANTHROPIC_AUTH_TOKEN environment variable")
		}
		return newAnthropicModelFromConfig(ctx, config, option.WithAuthToken(token), option.WithHeaderDel("X-Api-Key"))
	case AnthropicAuthSchemeAPIKey:
		apiKey = env.AnthropicAPIKey.Get()
		if apiKey == "" {
			return nil, fmt.Errorf("anthropic auth scheme APIKey requires the ANTHROPIC_API_KEY environment variable")
		}
	default:
		// Configuration from a controller that predates auth_scheme carries
		// none: keep the original selection, ANTHROPIC_API_KEY first.
		apiKey = env.AnthropicAPIKey.Get()
		if apiKey == "" {
			// ANTHROPIC_AUTH_TOKEN authenticates Anthropic-compatible endpoints
			// with Authorization: Bearer (anthropic.authScheme: Bearer).
			if token := env.AnthropicAuthToken.Get(); token != "" {
				return newAnthropicModelFromConfig(ctx, config, option.WithAuthToken(token))
			}
			return nil, fmt.Errorf("neither ANTHROPIC_API_KEY nor ANTHROPIC_AUTH_TOKEN environment variable is set")
		}
	}
	return newAnthropicModelFromConfig(ctx, config, option.WithAPIKey(apiKey))
}

func newAnthropicModelFromConfig(ctx context.Context, config *AnthropicConfig, credential ...option.RequestOption) (*AnthropicModel, error) {
	logger := logging.FromContext(ctx)
	opts := append([]option.RequestOption{}, credential...)

	// Set base URL if provided (useful for proxies or custom endpoints)
	if config.BaseUrl != "" {
		opts = append(opts, option.WithBaseURL(config.BaseUrl))
	}

	// Create HTTP client with TLS, custom headers, and timeout.
	httpClient, err := BuildHTTPClient(config.TransportConfig)
	if err != nil {
		return nil, err
	}
	if len(config.Headers) > 0 {
		logger.InfoContext(ctx, "setting default headers for Anthropic client", "headers_count", len(config.Headers))
	}
	opts = append(opts, option.WithHTTPClient(httpClient))

	client := anthropic.NewClient(opts...)
	logger.InfoContext(ctx, "initialized Anthropic model", "model", config.Model, "base_url", config.BaseUrl)

	return &AnthropicModel{
		Config: config,
		Client: client,
		Logger: logger,
	}, nil
}

// NewAnthropicVertexAIModel creates an Anthropic model that authenticates
// via Google Cloud Vertex AI using Application Default Credentials (ADC).
// This is used for the GeminiAnthropic / AnthropicVertexAI provider type.
func NewAnthropicVertexAIModel(ctx context.Context, config *AnthropicConfig, region, projectID string) (*AnthropicModel, error) {
	logger := logging.FromContext(ctx)
	opts := []option.RequestOption{
		vertex.WithGoogleAuth(ctx, region, projectID),
	}

	// Create HTTP client with timeout, custom headers, TLS, and passthrough
	httpClient, err := BuildHTTPClient(config.TransportConfig)
	if err != nil {
		return nil, err
	}
	opts = append(opts, option.WithHTTPClient(httpClient))

	client := anthropic.NewClient(opts...)
	logger.InfoContext(ctx, "initialized Anthropic Vertex AI model", "model", config.Model, "region", region, "project", projectID)

	return &AnthropicModel{
		Config: config,
		Client: client,
		Logger: logger,
	}, nil
}
