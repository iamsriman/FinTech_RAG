"""Only these fixed messages are safe to show to callers."""

MESSAGES = {
    "sensitive": "Please remove personal or confidential details from your question.",
    "external_disabled": "External generation is disabled. No passages were sent.",
    "missing_key": "The OpenRouter API key is missing.",
    "configuration": "Check the approved free model and OpenRouter URL in .env.",
    "authentication": "OpenRouter rejected the credentials or access permissions.",
    "rate_limit": "OpenRouter rate limit reached. Wait before trying again.",
    "timeout": "The model request timed out.",
    "connection": "Could not connect to OpenRouter.",
    "unavailable": "The requested free model is unavailable. No fallback was used.",
    "provider": "OpenRouter did not complete the request.",
    "empty_response": "OpenRouter returned no final assistant content.",
    "token_limit": "The model reached the output token limit before finishing its answer.",
    "token_configuration": "OPENROUTER_MAX_TOKENS must be an integer between 1 and 65536.",
    "invalid_json": "The model did not return a valid structured answer.",
    "invalid_citation": "The model returned an unverified citation or excerpt.",
    "unsupported_claim": "The model selected evidence that could not support the request.",
    "retrieval": "The local index or evidence could not be verified.",
    "permission": "Check access to the local model cache, index and temporary directory.",
    "invalid_query": "Use a shorter nonempty question and 1 to 5 generation context chunks.",
}


class GenerationError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(MESSAGES[code])


class InvalidOutput(GenerationError):
    """Only errors in the proposed answer are eligible for one retry."""
