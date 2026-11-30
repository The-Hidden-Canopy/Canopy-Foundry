# Canopy Foundry plugin 0.3.0

Free skills-only package for Codex and Claude Code. Apache-2.0 public deterministic static compatibility checks, typed public model/profile/format metadata, versioned preflight, interoperable capability discovery, handoffs and receipt fingerprints. No model file access, training, inference, backend launches, private runtime, networking, or auto-dispatch.

## Test without installing

Python 3.10+:

```sh
python skills/foundry-compatibility/scripts/interop.py capabilities
python skills/foundry-compatibility/scripts/preflight.py catalog
python skills/foundry-compatibility/scripts/preflight.py schema
python -m unittest discover -s tests
```

See [interoperability](skills/foundry-compatibility/references/interoperability.md), [preflight](skills/foundry-compatibility/references/preflight-workflow.md) and [scope](skills/foundry-compatibility/references/scope.md). Machine readable shared schemas live in interop/. The v0.1 and v0.2 helper APIs remain packaged. Digests are integrity fingerprints rather than authentication, truth or execution proof. A receiving plugin must be independently exercised to establish end-to-end interoperability.

Root portable plugin.json supports OpenAI packages; .claude-plugin/plugin.json supplies Claude Code manifest. No MCP server, hooks, credentials or hosted service. Future transport can relay the data-only envelopes if separately authorized; host installation and public directory approval remain unverified.

[OpenAI packaging](https://developers.openai.com/plugins/build/plugins) · [Claude plugin documentation](https://code.claude.com/docs/en/plugins). See LICENSE and NOTICE; unchanged upstream validator/catalog remain public Apache-2.0 material.
