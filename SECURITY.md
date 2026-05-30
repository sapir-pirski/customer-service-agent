# Security Policy

## Supported Use

This repository is an educational customer-service dataset analyst agent. It is
intended for local development and assignment review, not for handling
production customer data without an additional security review.

## Reporting Security Issues

Do not open a public issue or pull request that contains:

- API keys or access tokens;
- `.env` contents;
- private credentials;
- real customer PII;
- private runtime logs containing secrets.

If a secret is exposed, rotate or revoke it immediately before sharing any
details.

## Secret Handling

- Store the Nebius Token Factory key only in `.env` or a secure runtime secret
  manager.
- Keep `.env` out of Git. This is already enforced by `.gitignore`.
- Use `.env.example` only for placeholders.
- Do not paste API keys into the agent chat. The input guardrail blocks likely
  secret leakage, but it should not be treated as a full secret-scanning
  solution.

## Runtime Data

The following paths can contain local runtime data and should not be committed:

- `storage/checkpoints/`
- `storage/profiles/`
- `storage/traces/`
- `artifacts/eval/`
- `data/cache/`

## Model And Dataset Scope

The agent should only answer questions grounded in the Bitext customer service
dataset. Out-of-scope questions should be declined rather than answered from
general model knowledge.
