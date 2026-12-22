Claude Code runs on OpenAI's GPT-6 reasoning models again through the
`openai` provider. These models take tool calls only on `/v1/responses` and
refuse reasoning effort `none`, so the translation proxy now calls the
Responses API for this provider, leaving the model's default reasoning effort
in place. Every other OpenAI-protocol provider keeps Chat Completions.
