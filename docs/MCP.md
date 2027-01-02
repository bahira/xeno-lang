<!-- SPDX-License-Identifier: MIT -->
# XENO-MIND MCP Server (`xl-mind-mcp`)

Zero-dependency stdio MCP `2025-06-18` JSON-RPC 2.0 server bundled with `xl-lang`. Auto-detects and echoes NDJSON (`\n`-delimited) or `Content-Length` framing; diagnostics go strictly to stderr.

- **Package:** `xl-lang==2.9.0` (Python `>=3.10`, `dependencies = []`)
- **Server:** `xl-mind-mcp` v`2.9.0` | **Protocol:** `2025-06-18` | **Transport:** `stdio`
- **Source:** [`xlc_core/mcp_mind.py`](../xlc_core/mcp_mind.py), [`xl_mind_mcp.py`](../xl_mind_mcp.py), [`xlc_core/verticals.py`](../xlc_core/verticals.py)
- **Manifest:** [`mcp-server.json`](../mcp-server.json), [`smithery.yaml`](../smithery.yaml)

## Install & Verify

```bash
pip install xl-lang==2.9.0
xl-mind-mcp --self-test
xl-mind-mcp --print-config
```

`--self-test` executes an in-process `initialize` handshake, checks `tools/list` (21 tools with `outputSchema`), `resources/templates/list`, depth DoS guard (`-32602`), `structuredContent`, sandbox policy flags (`--allow-tools`, `--read-only`, `--no-exec`), runs `xl_mind_doctor`, and solves an `NQ=4` Ising instance verified against brute force.

## Client Configurations

### Claude Desktop

Add to `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`, Windows: `%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "xl-mind": {
      "command": "xl-mind-mcp",
      "args": []
    }
  }
}
```

### Cursor

Add to `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (project):

```json
{
  "mcpServers": {
    "xl-mind": {
      "command": "xl-mind-mcp",
      "args": []
    }
  }
}
```

### Codex CLI

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.xl-mind]
command = "xl-mind-mcp"
args = []
```

### Antigravity

Add to your Antigravity MCP config (`mcp_config.json`):

```json
{
  "mcpServers": {
    "xl-mind": {
      "command": "xl-mind-mcp",
      "args": []
    }
  }
}
```

## Capabilities

### Tools (21)

| Tool | Purpose | Key Arguments |
| --- | --- | --- |
| `xl_mind_info` | Runtime dir, cache dir, compiler/Node availability, header status | *(none)* |
| `xl_mind_doctor` | Fast self-tests across `xl_qubo_bnb.h`, `xl_lie_so3.h`, `xl_tans11.h`, `xl_v04_bucket_xpv4.h`, optional `xl_se3_planner.h`, and optional WASM | *(none)* |
| `xl_mind_solve_qubo` | Solve Ising `{h, J}` or QUBO `{Q}` via exact branch-and-bound (or decomposition) | `{h, J}` or `{Q}`, optional `decomp`, `block_size`, `max_sweeps`, `max_nodes` |
| `xl_mind_optimize_vertical` | Optimize `portfolio`, `placement`, or `scheduling` with optional Ed25519 receipt signing | `domain`, `payload`, optional `sign_seed_hex`, `decomp`, `block_size`, `max_sweeps`, `max_nodes` |
| `xl_mind_verify_receipt` | Verify canonical SHA-256 digest, optional Ed25519 signature, and audit invariants | `receipt` |
| `xl_mind_tans_compress` | Compress base64 bytes via GPR-only framed 8-lane tANS-11 (`XT11`) | `data_b64` |
| `xl_mind_tans_decompress` | Decompress an `XT11` tANS-11 frame back to base64 bytes | `compressed_b64` |
| `xl_mind_tans_cycle_check` | Detect sterile reasoning cycles via lag-XOR tANS-11 compression ratios | `trace_u8` or `trace_b64`, optional `threshold` |
| `xl_mind_lie_rollout` | Deterministic FP64 Block-SO(3) Lie RevNet rollout with optional inverse backtrack | optional `dim`, `steps`, `scale`, `backtrack` |
| `xl_mind_pot_verify` | Verify freestanding 0-import WASM32 SIMD128 Proof-of-Thought binary (with tamper check & optional signing) | optional `wasm_path`, `tamper` (`none`/`logit`/`weight`/`state`/`nonce`), `sign_seed_hex` |
| `xl_mind_plan_se3` | Plan certified hybrid SE(3) Lie transport + QUBO contact schedule with Block-SO(3) latent state and optional `xl.mind.se3.receipt.v1` receipt | optional `scenario` (`quadruped_gait`/`drone_6dof_dock`/`arm_grasp`), `horizon` (`1..24`), `switch_penalty`, `max_nodes`, `latent_dim` (`0..64`), `emit_receipt`, `sign_seed_hex` |
| `xl_mind_check_xl` | Multi-error `.xl` syntax, type, purity, and capability checker over MCP | `.xl` source `source`, optional `filename` |
| `xl_mind_verify_wasm` | Adversarial WASM zero-import, `0xFD` SIMD128, start-section, duplicate-export, memory-limit & SHA-256 auditor | `path` or `wasm_base64` (`<= 4 MiB`) |
| `xl_mind_verify_chain` | Verify Merkle-linked decision receipt chains (`prev_receipt_sha256`, monotonic `chain.index`, Ed25519 signatures) | `receipts` |
| `xl_mind_conformal_predict` | Pure-stdlib exact `Fraction` finite-sample split-conformal prediction quantile & optional signed `xl.mind.conformal.receipt.v1` | `calibration_scores`, `alpha`, optional `candidate_scores`, `point_prediction`, `sign`, `sign_seed_hex` |
| `xl_mind_tropical_solve` | Pure-Python tropical semiring (`min_plus_mm`, `max_plus_mm`, `floyd_warshall`, `viterbi`); rejects NaN and negative cycles | `op`, `a`/`b` or `dist` or `initial`/`trans`/`emit` |
| `xl_mind_symplectic_sim` | FP64 Hamiltonian/symplectic integrator (`verlet`, `yoshida4`, `kepler`) matching `lib/symplectic.xl` with drift tracking | `method`, `dt`, `steps`, `q0`, `p0`, optional `omega2`, `mu` |
| `xl_mind_compile_inequality` | Compile signed linear inequality `sum_i coeffs[i]*x_i <= rhs` (`x_i in {0,1}`) into a symmetric QUBO penalty matrix with minimal binary slack | `coeffs`, `rhs`, optional `penalty` |
| `xl_mind_diff_receipts` | Semantic diff between two XENO-MIND receipts (schema, objective delta, flipped bits, added/removed IDs, chain gap, changed fields) | `receipt_a`, `receipt_b` |
| `xl_mind_fmt_xl` | Canonical, idempotent, comment- and string-safe XL formatter (`xlc_core.fmt`) | `source`, optional `indent_size`, `insert_spaces` |
| `xl_mind_optimize_csv` | Optimize inline CSV vertical (`portfolio`, `placement`, `scheduling`) with optional sparse `edge_list_csv` and Ed25519 signing | `domain`, `csv_text`, optional `edge_list_csv`, `target_k`, `max_per_sector`, `risk_weight`, `fatigue_weight`, `penalty`, `decomp`, `block_size`, `max_sweeps`, `max_nodes`, `sign_seed_hex` |

All 21 tools expose MCP `2025-06-18` `outputSchema` definitions and return both `content` (text JSON) and `structuredContent` on success. Incoming JSON-RPC requests enforce an iterative nesting-depth DoS guard (`<= 64`, returning `-32602`), and sandbox flags restrict execution surface:

```bash
xl-mind-mcp --allow-tools xl_mind_info,xl_mind_verify_receipt --read-only --no-exec
```

### Resources (5) & Resource Templates (2)

| URI | MIME Type | Contents |
| --- | --- | --- |
| `xl-mind://info` | `application/json` | Runtime directory, cache location, compiler/Node availability, and header status |
| `xl-mind://doctor` | `application/json` | Live self-test diagnostics across core C headers and optional WASM assets |
| `xl-mind://headers` | `application/json` | Installed `share/xl/runtime/*.h` headers with byte sizes and SHA-256 digests |
| `xl-mind://lean-proofs` | `application/json` | Machine-checked Lean 4 proof manifest/status from `proofs/XenoMind.lean` |
| `xl-mind://receipt-schemas` | `application/json` | Strict JSON Schemas for vertical, score, SE(3), and conformal Ed25519 receipt envelopes |
| `xl-mind://header/{name}` | `text/plain` | Individual bundled `runtime/*.h` header via `resources/templates/list` (path-traversal blocked) |
| `xl-mind://stdlib/{mod}` | `text/plain` | Individual bundled `lib/*.xl` stdlib module via `resources/templates/list` (path-traversal blocked) |

### Prompts (6)

| Name | Arguments | Workflow |
| --- | --- | --- |
| `neuro_symbolic_qubo_audit` | `problem_summary?`, `variables?` | Doctor check -> encode QUBO/Ising -> `xl_mind_solve_qubo` -> inspect certification -> `xl_mind_tans_cycle_check` |
| `verifiable_edge_scorer` | `wasm_path?`, `domain?` | `xl_mind_pot_verify` (`none` & `logit`) -> `xl_mind_lie_rollout` -> optional `xl_mind_optimize_vertical` + `xl_mind_verify_receipt` |
| `se3_motion_audit` | `scenario?`, `horizon?` | Hybrid SE(3) contact planning (`xl_mind_plan_se3`), `xl.mind.se3.receipt.v1` emission, and `xl_mind_verify_receipt` audit |
| `conformal_calibration_audit` | `alpha?`, `n_cal?` | Audit finite-sample split-conformal calibration set, exact rational rank, and signed conformal receipt |
| `tropical_path_proof` | `op?`, `nodes?` | Verify tropical semiring (`min_plus_mm`, `max_plus_mm`, `floyd_warshall`, `viterbi`) shortest paths or decoding |
| `symplectic_drift_check` | `method?`, `dt?`, `steps?` | Verify Hamiltonian energy and angular-momentum drift across Verlet, Yoshida-4, or Kepler integrators |

## Quickstart Walkthrough

### 1. Run the End-to-End Stdio Audit Demo

[`examples/mcp/run_mcp_audit_demo.py`](../examples/mcp/run_mcp_audit_demo.py) uses only the Python stdlib, spawns `xl_mind_mcp.py` over real stdio (NDJSON), optimizes all three `N=12` fixtures (`portfolio`, `placement`, `scheduling`), verifies honest Ed25519 receipts, rejects a tampered `selected_ids` control, runs Proof-of-Thought honest + `tamper="logit"` checks, runs `xl_mind_plan_se3` (`quadruped_gait`, `horizon=12`), and verifies/rejects signed `xl.mind.se3.receipt.v1` receipts (`14/14` checks):

```bash
python3 examples/mcp/run_mcp_audit_demo.py
python3 examples/mcp/run_mcp_audit_demo.py --json
```

All three fixtures (`examples/mcp/portfolio_demo.json`, `examples/mcp/placement_demo.json`, `examples/mcp/scheduling_demo.json`) plus the CSV equivalent (`examples/mcp/portfolio_demo.csv`) are constructed so naive greedy selection fails feasibility (`greedy_feasible=false`), while exact branch-and-bound certifies an optimal feasible selection (`certified=true`, `feasible=true`).

### 2. Run & Verify Verticals via CLI (`xl-mind vertical`)

```bash
# Produce a signed decision receipt (DEMO ONLY seed — see warning below)
xl-mind vertical portfolio \
  --input examples/mcp/portfolio_demo.json \
  --sign-seed-hex 0101010101010101010101010101010101010101010101010101010101010101 \
  --json > portfolio_receipt.json

# Verify digest, Ed25519 signature, and audit invariants
xl-mind vertical portfolio --input portfolio_receipt.json --verify --json
```

Supported domains: `portfolio`, `placement`, `scheduling`. Additional flags: `--decomp`, `--block-size`, `--max-sweeps`, `--max-nodes`.

### 3. Plan Certified SE(3) Contact Schedules via CLI (`xl-mind se3`)

```bash
xl-mind se3 --scenario quadruped_gait --horizon 12 --json
xl-mind se3 --scenario drone_6dof_dock --horizon 12 --switch-penalty 0.78 --latent-dim 24 --json
xl-mind se3 --scenario arm_grasp --horizon 12 --max-nodes 0 --json
```

Supported scenarios: `quadruped_gait`, `drone_6dof_dock`, `arm_grasp`. Additional flags: `--horizon` (`1..24`), `--switch-penalty`, `--max-nodes` (`0` = unlimited exact B&B), `--latent-dim` (`0..64`), `--receipt`, `--sign-seed-hex`, `--json`.

### 4. Verify Receipts in the Browser

Open [`docs/xeno_receipt_verifier.html`](xeno_receipt_verifier.html) locally (offline, no backend required) and paste or load `portfolio_receipt.json` (or an `xl.mind.se3.receipt.v1` receipt) to independently verify canonical JSON SHA-256 digests, Ed25519 signatures, and audit invariants.

## Honest Limits & Security Notes

- **Exact vs. decomposed scale:** Exact branch-and-bound (`xl_qubo_bnb.h`, `certified=true` guarantee) targets small-to-medium instances (`N <= 32`). For `N > 32` up to `N <= 256` (`_MAX_N = 256` in `xlc_core/verticals.py`), `optimize_vertical` automatically enables component decomposition / LNS (`decomp=true`), which scales further via `block_size` and `max_sweeps` but may return uncertified heuristic optima when coupled components exceed the exact solver bound.
- **Cardinality constraints:** `max_per_sector=1` uses pairwise conflicts; `max_per_sector >= 2` uses exact binary slack-bit cardinality encoding (bounded to `n + total_slack <= 256`).
- **`tANS-11` scratch allocation:** `xl_tans11_compress()` and `xl_tans11_decompress()` allocate scratch buffers internally; use zero-malloc `xl_tans11_{compress,decompress}_with_scratch()` for caller-owned scratch buffers.
- **PoT live verification:** `xl_mind_pot_verify` runs live WASM execution (`mode="live_node"`) when `node` is on `PATH`; otherwise it falls back to static binary inspection (`mode="static_only"`, `tamper_detected=null`).
- **Demo seed disclaimer:** The seed `"01" * 32` used in `examples/mcp/run_mcp_audit_demo.py` and the CLI example above is a **public DEMO ONLY key** for reproducible verification. Never use hard-coded or committed seeds in production; load 32-byte CSPRNG seeds from your secret store or KMS at runtime.

## Registry Metadata

For listing on **Smithery**, **PulseMCP**, or **`modelcontextprotocol/servers`**, point at [`mcp-server.json`](../mcp-server.json) and [`smithery.yaml`](../smithery.yaml) (stdio `xl-mind-mcp`, zero secrets, zero external dependencies):

```json
{
  "name": "xl-mind-mcp",
  "version": "2.9.0",
  "protocolVersion": "2025-06-18",
  "package": "xl-lang",
  "transport": "stdio",
  "command": "xl-mind-mcp",
  "args": [],
  "license": "MIT",
  "dependencies": [],
  "repository": "https://github.com/bahira/xeno-lang",
  "homepage": "https://bahira.github.io/xeno-lang/"
}
```
