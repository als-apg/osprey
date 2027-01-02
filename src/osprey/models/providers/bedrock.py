"""Amazon Bedrock Provider Adapter Implementation.

This provider uses LiteLLM as the backend for unified API access. Bedrock
serves Claude models under inference-profile ids (``us.anthropic.claude-...``)
and authenticates with a Bedrock API key, a bearer token that is valid for
Bedrock alone, read from ``AWS_BEARER_TOKEN_BEDROCK``. The endpoint names the
AWS region: ``https://bedrock-runtime.<region>.amazonaws.com``.
"""

from typing import Any

from .litellm_adapter import check_litellm_health, execute_litellm_completion
from .litellm_delegating import LiteLLMDelegatingProvider

__all__ = ["BedrockProviderAdapter", "check_litellm_health", "execute_litellm_completion"]

AWS_SDK_MISSING = (
    "AWS SDK not installed "
    "(install osprey-framework[bedrock]; for an image, through OSPREY_PIP_SPEC)"
)


def _aws_sdk_installed() -> bool:
    """Whether the AWS SDK, which LiteLLM builds every Bedrock request with, is importable."""
    try:
        import boto3  # noqa: F401 - presence is the whole question
    except ImportError:
        return False
    return True


class BedrockProviderAdapter(LiteLLMDelegatingProvider):
    """Amazon Bedrock provider implementation using LiteLLM."""

    # Metadata (single source of truth)
    name = "bedrock"
    description = "Amazon Bedrock (Claude models, Bedrock API key)"
    requires_api_key = True
    requires_base_url = True
    supports_proxy = True
    # The endpoint of AWS's own default region, so a call that names none still
    # reaches Bedrock. A deployment in another region names that region's
    # endpoint in api.providers.bedrock.base_url.
    default_base_url = "https://bedrock-runtime.us-east-1.amazonaws.com"
    # Bedrock's model list is a control-plane call on another host, which a
    # Bedrock API key scoped to inference cannot make; health is the model call.
    models_probe = None
    default_model_id = "us.anthropic.claude-sonnet-5-5"
    health_check_model_id = "us.anthropic.claude-haiku-5-5"

    # API key acquisition information
    api_key_url = "https://console.aws.amazon.com/bedrock/home#/api-keys"
    api_key_instructions = [
        "Sign in to the AWS account that holds your Bedrock model access",
        "Open Amazon Bedrock -> API keys and generate a key",
        "Set AWS_BEARER_TOKEN_BEDROCK in your environment",
    ]
    api_key_note = (
        "A Bedrock API key works for Bedrock only. Scope its IAM policy to model "
        "invocation and set a budget alert on the account."
    )

    # Provider facts (see BaseProvider)
    api_key_env_var = "AWS_BEARER_TOKEN_BEDROCK"
    # The agent reaches Bedrock through Claude Code's own Bedrock backend, with
    # no translation proxy in between.
    api_protocol = "anthropic"
    supports_interactive_login = False
    supports_images = True
    supports_thinking = False
    self_hosted = False

    # LiteLLM integration
    litellm_prefix = "bedrock"

    @classmethod
    def accepts_temperature(cls, model_id: str) -> bool:
        """Whether a request for *model_id* carries the caller's temperature.

        Bedrock's Claude 5 models refuse every temperature but 1, and an account
        may be granted a new model before this adapter knows its rules, so no
        request carries one and every model samples at its default.

        Args:
            model_id: The Bedrock model or inference-profile id.

        Returns:
            False for every model.
        """
        return False

    def execute_completion(self, *args: Any, **kwargs: Any) -> str | Any:
        """Execute a chat completion on Bedrock.

        Raises:
            ImportError: When the AWS SDK is not installed, naming the extra.
        """
        if not _aws_sdk_installed():
            raise ImportError(AWS_SDK_MISSING)
        return super().execute_completion(*args, **kwargs)

    def check_health(self, *args: Any, **kwargs: Any) -> tuple[bool, str]:
        """Check Bedrock by a model call; a missing AWS SDK is reported, not raised."""
        if not _aws_sdk_installed():
            return False, AWS_SDK_MISSING
        return super().check_health(*args, **kwargs)
