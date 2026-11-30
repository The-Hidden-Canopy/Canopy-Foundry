# Public model metadata scope

Original [Canopy-Foundry](https://github.com/The-Hidden-Canopy/Canopy-Foundry) public main snapshot retrieved November 30, 2026. Bundled unmodified public source: scripts/model_contracts.py (Git blob 40c87fb7258a18842b31dc0f8dad83053a321e5e) and configs/public/capabilities.json (Git blob d681f52a9386d5b07cf046155997dff3aef9e142), Apache-2.0.

The deterministic helper accepts only these optional metadata fields:
- architecture_contract: known public contract
- generic_moe_num_experts
- generic_moe_top_k
- generic_moe_expert_width
- generic_moe_shared_expert_width

Numeric values must be bounded nonnegative integers. The public validator rejects shared-expert MoE layouts and nonzero MoE fields under dense contracts. It does not validate model dimensions, weights, device, manifests or execution. The public repository documents training and planning, not a standalone inference API, so this plugin does not claim an inference capability.
