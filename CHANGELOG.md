# Changelog

All notable changes to XL (Xeno-AI Language) are recorded here.
Format: [Keep a Changelog](https://keepachangelog.com/), versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.9.0] - 2027-01-02

### Added
- **Frontier Wave (`10`-worker `/swarm` → `43` `top_200_inedits` + `24` `top_200_roadmap` items)**:
  - **Stdlib frontier (`lib/ntt.xl`, `lib/ot_sinkhorn.xl`, `lib/gorilla.xl`)** ([`tests/test_v29_stdlib_frontier.py`](tests/test_v29_stdlib_frontier.py)): zero-alloc/zero-IO C99 + freestanding 0-import WASM32 SIMD128 kernels for NTT (`2,570 B`), log-domain Sinkhorn optimal transport (`15,871 B`), and Gorilla XOR float/delta-of-delta codec (`3,423 B`).
  - **Zero-NumPy crypto & certificate lifecycle** ([`xlc_core/crypto_ext.py`](xlc_core/crypto_ext.py), [`xlc_core/certs.py`](xlc_core/certs.py), [`tests/test_v29_crypto_ext.py`](tests/test_v29_crypto_ext.py)): `FiatShamirTranscript`, `MerkleMountainRange` (`O(log N)` peaks), branchless RFC 7748 `x25519_*`, RFC 9381 `ecvrf_*`, `GF(2^8)` `shamir_split`/`combine`, PEM/OpenSSH key I/O, and `key_id`/`issued_at`/`expires_at`/`revoked_key_ids` rotation/revocation.
  - **Language frontend, `static_assert` & `@proof` provenance** ([`xlc_core/lexer.py`](xlc_core/lexer.py), [`xlc_core/ast_nodes.py`](xlc_core/ast_nodes.py), [`xlc_core/parser.py`](xlc_core/parser.py), [`xlc_core/checker.py`](xlc_core/checker.py), [`xlc_core/codegen_c.py`](xlc_core/codegen_c.py), [`tests/test_v29_lang_const_lexer.py`](tests/test_v29_lang_const_lexer.py)): `_` numeric separators & `0b`/`0B` binary literals; full `eval_const` (ternary, bitwise, shifts, comparisons, logical, casts); `static_assert(cond, "msg")`; `@proof("TheoremName")` validated against `proofs/XenoMind.lean` and emitted in `xlc.facts.v1`.
  - **LSP v3.2 & VS Code commands** ([`xl_lsp.py`](xl_lsp.py), [`editors/vscode/extension.js`](editors/vscode/extension.js), [`editors/vscode/package.json`](editors/vscode/package.json), [`editors/vscode/syntaxes/xl.tmLanguage.json`](editors/vscode/syntaxes/xl.tmLanguage.json), [`tests/test_v29_lsp_vscode.py`](tests/test_v29_lsp_vscode.py)): `typeDefinition`, `documentLink` (`import`/`@certified`/`@proof`), `prepareCallHierarchy`/`incomingCalls`/`outgoingCalls`, TextMate updates (`proof`, `static_assert`, `0b`/`_`), and `xl.fmt`/`xl.bench` commands.
  - **4 new C99 headers (`15` total) & Freivalds WASM (`7` total)** ([`runtime/xl_gf2.h`](runtime/xl_gf2.h), [`runtime/xl_assignment.h`](runtime/xl_assignment.h), [`runtime/xl_siphash.h`](runtime/xl_siphash.h), [`runtime/xl_se2_pga.h`](runtime/xl_se2_pga.h), [`tools/build_freivalds_wasm.py`](tools/build_freivalds_wasm.py), [`tools/build_all_wasm.py`](tools/build_all_wasm.py), [`docs/assets/xeno_freivalds.wasm`](docs/assets/xeno_freivalds.wasm), [`lib/xl.h`](lib/xl.h), [`pyproject.toml`](pyproject.toml), [`tests/test_v29_runtime_c99_wasm.py`](tests/test_v29_runtime_c99_wasm.py)): zero-malloc GF(2), Hungarian assignment, SipHash-2-4 (64 official vectors), `SU(2)`/`ScLERP`/`SE(2)` PGA; freestanding 0-import `xeno_freivalds.wasm` (`8,173 B`) + unified `build_all_wasm.py`; all 4 headers bundled in `share/xl/runtime` and `XL_INCLUDE_ALL_RUNTIME`.
  - **Lean 4.16.0 Sections 9 & 10** ([`proofs/XenoMind.lean`](proofs/XenoMind.lean), [`tests/test_lean4_proofs.py`](tests/test_lean4_proofs.py)): **168 total theorems** (`131` public, `37` private; `+17` public in Sec 9–10; `0 import`, `0 sorry`, `0 axiom`, `0 Mathlib`, `0` warnings; `#print axioms ⊆ {propext, Quot.sound}`) covering `mod61Reduce`, `pickBest` permutation invariance, inductive `fwhtPow2`/`fwht64_energy_scale`, and AnchorKV DP bounds & monotonicity.
  - **MCP `2025-06-18` v2.9 (`21` tools, `5` resources, `6` prompts) & CSV sparse edges** ([`xlc_core/mcp_mind.py`](xlc_core/mcp_mind.py), [`xlc_core/csv_vertical.py`](xlc_core/csv_vertical.py), [`mcp-server.json`](mcp-server.json), [`docs/MCP.md`](docs/MCP.md), [`tests/test_v29_mcp_sandbox_csv.py`](tests/test_v29_mcp_sandbox_csv.py)): added `xl_mind_tropical_solve`, `xl_mind_symplectic_sim`, `xl_mind_compile_inequality`, `xl_mind_diff_receipts`, `xl_mind_fmt_xl`, `xl_mind_optimize_csv`, `xl-mind://receipt-schemas`, 3 audit prompts, sandbox flags (`--allow-tools`, `--read-only`, `--no-exec`), and CSV `max_per_sector`/`edge_list_csv`.
  - **Offline sovereign studios** ([`docs/xeno_receipt_verifier.html`](docs/xeno_receipt_verifier.html), [`docs/xeno_frontier_lab.html`](docs/xeno_frontier_lab.html), [`tests/test_v29_sovereign_studios.py`](tests/test_v29_sovereign_studios.py)): `xl.mind.conformal.receipt.v1` verification, Merkle Chain Timeline, exact `BigInt` split-conformal calibrator, drag-and-drop WASM inspector, and Frontier Lab (live `xeno_tans11.wasm`, Euler/Verlet/Yoshida-4/Kepler, tropical Floyd-Warshall/Viterbi, live `xeno_lie_so3.wasm`); zero CDNs.
  - **Bindings, CLI & supply-chain release gates** ([`xlc_core/bindings.py`](xlc_core/bindings.py), [`xlc_core/cli.py`](xlc_core/cli.py), [`tools/bump_version.py`](tools/bump_version.py), [`tests/test_v29_bindings_cli.py`](tests/test_v29_bindings_cli.py), [`tests/test_v29_supply_chain_gates.py`](tests/test_v29_supply_chain_gates.py)): `--target rust` crate emission, `<stem>Config.cmake`/`<stem>.pc`, `WebAssembly.instantiateStreaming` fallback, `xlc build --target wgsl|cuda|rust --dry-run` (`xl.build_plan.v1`), `xlc completions bash|zsh|fish`, `xlc fmt --stdin-filename`, C++ `extern "C"` guards on `lib/xl.h`, idempotent `tools/bump_version.py` (`13` files synced), and 10 supply-chain checks.

## [2.8.0] - 2027-01-02

### Added
- **Top 200 Inédits frontier wave (`15` novel capabilities shipped, `IM001–IM100` + `IN001–IN100` matrix)**:
  - **Constant-time Ed25519, Merkle receipt chains & signed linear-inequality QUBO compiler** ([`xlc_core/ed25519.py`](xlc_core/ed25519.py), [`xlc_core/verticals.py`](xlc_core/verticals.py), [`tests/test_v28_ct_merkle_receipts.py`](tests/test_v28_ct_merkle_receipts.py)): branchless `_cselect_point` + fixed-round `_scalarmult` (`rounds = max(256, k.bit_length())`, zero `ast.If`, never reduces mod `_L`) + `hmac.compare_digest` in `verify()`; optional `prev_receipt_sha256`/`chain_index` across all 5 receipt emitters (`optimize_portfolio`, `optimize_placement`, `optimize_scheduling`, `score_verifiable_edge`, `plan_se3_receipt`) + `receipt_sha256()` + `verify_receipt_chain()`; generalized signed integer inequality QUBO compiler `compile_linear_inequality_qubo(coeffs, rhs, penalty)`.
  - **Tropical semiring & symplectic Hamiltonian stdlib** ([`lib/tropical.xl`](lib/tropical.xl), [`lib/symplectic.xl`](lib/symplectic.xl), [`tests/test_v28_tropical_symplectic_wasm.py`](tests/test_v28_tropical_symplectic_wasm.py)): `@export @no_alloc @no_io` (`@pure` on read-only `hamiltonian_oscillator_energy_f64`, complying with `M009`) C99 + 0-import WASM32 SIMD128 kernels (`tropical_min_plus_mm_f32`, `tropical_max_plus_mm_f32`, `tropical_viterbi_step_f32`, `tropical_floyd_warshall_f32`, `hamiltonian_oscillator_energy_f64`, `symplectic_verlet_oscillator_f64`, `symplectic_yoshida4_oscillator_f64`, `symplectic_kepler_step_f64`).
  - **Two new freestanding 0-import WASM32 SIMD128 engines (`6` total)** ([`tools/build_extra_wasm.py`](tools/build_extra_wasm.py), [`docs/assets/xeno_tans11.wasm`](docs/assets/xeno_tans11.wasm), [`docs/assets/xeno_lie_so3.wasm`](docs/assets/xeno_lie_so3.wasm)): `xeno_tans11.wasm` (`9,711 B`, byte-identical compressed frames vs C99, zero-malloc scratch) and `xeno_lie_so3.wasm` (`9,315 B`, `K=500` norm drift `<1e-13`, exact RevNet inverse).
  - **Lean 4.16.0 Sections 7 & 8** ([`proofs/XenoMind.lean`](proofs/XenoMind.lean), [`tests/test_lean4_proofs.py`](tests/test_lean4_proofs.py)): **135 total theorems** (`114` public, `21` private; `+19` public / `+5` private; `0 import`, `0 sorry`, `0 axiom`, `0 Mathlib`, `0` warnings; `#print axioms ⊆ {propext, Quot.sound}`) proving binary slack-bit cardinality decomposition completeness (Section 7), tropical semiring axioms, and 2×2 symplectic shear `det=1` Liouville area conservation (Section 8).
  - **MCP `2025-06-18` v2.8 (15 tools), split-conformal prediction & self-contained wheel** ([`xlc_core/mcp_mind.py`](xlc_core/mcp_mind.py), [`mcp-server.json`](mcp-server.json), [`pyproject.toml`](pyproject.toml), [`xlc_core/paths.py`](xlc_core/paths.py), [`tests/test_v28_mcp_packaging.py`](tests/test_v28_mcp_packaging.py)): added `xl_mind_verify_wasm` (allowlist-guarded via `M051` `_validate_wasm_path`), `xl_mind_verify_chain`, and pure-stdlib exact `Fraction` split-conformal `xl_mind_conformal_predict` (`xl.mind.conformal.receipt.v1`); added `outputSchema` + `structuredContent`, `resources/templates/list` (`xl-mind://header/{name}`, `xl-mind://stdlib/{mod}` with path-traversal block), JSON nesting-depth DoS guard (`<= 64`, `-32602`); bundled `share/xl/{assets,proofs,mcp}` in wheel; added `find_assets_dir()`, `find_proofs_dir()`, and `detect_cpu_isa()`.
  - **Adversarial WASM parser, LRU JIT cache, structured CLI JSON & Q8H non-finite safety** ([`xlc_core/wasm.py`](xlc_core/wasm.py), [`xlc_core/jit.py`](xlc_core/jit.py), [`xlc_core/cli.py`](xlc_core/cli.py), [`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py), [`tests/test_v28_hardening_jit_wasm.py`](tests/test_v28_hardening_jit_wasm.py)): u32 LEB128 overflow guard, `has_start_section`, `duplicate_exports`, `memory_limits`, `wasm-ld-21`/`22`; thread-safe bounded LRU `_MEM_CACHE` (`XL_JIT_MEM_CACHE_MAX`) + `cache_stats()`/`clear_cache()`; `xlc test --json` (`xl.test.v1`) & `xlc fmt --json` (`xl.fmt.v1`); zero `RuntimeWarning` in `_pack_mat_q8h` on `NaN`/`±Inf`/subnormal tensors.
  - **Compiler & MCP security hardening (`50fd3dc`)**: `M002` (`i64`/`u64` exact suffixes, `INT64_MIN`, shift-width UB checks), `M009` (`@pure` forbids direct/transitive param writes and entropy, independent `@no_alloc`/`@no_io`), `M010` (`--strict-types`, bounds/loop intervals, interprocedural UAF/double-free), `M051` (`xl-mind-mcp` 16 MiB cap, `batch<=64`, `headers<=32`, `wasm_path` allowlist, `XL_MIND_ED25519_SEED_HEX`, `notifications/initialized` with `id` → `-32600`), and `M072` (`hmac.compare_digest`, `timeout=120`).

## [2.7.0] - 2027-01-02

### Added
- **2027-01-02 — Clean-room `dice_bole` & `anchorkv_dp` stdlib kernels (`ba3f1f7`)**:
  - [`lib/dice_bole.xl`](lib/dice_bole.xl) (6 `@export @no_alloc @no_io @pure` kernels: SplitMix64 counter-based DICE PRNG `dice_hash64`/`dice_u01_f64`/`dice_gumbel_f64`/`dice_score_tokens_f32` + Bole DeltaNet tree verify/commit `bole_deltanet_tree_verify_f32`/`bole_deltanet_tree_commit_f32`) and [`lib/anchorkv_dp.xl`](lib/anchorkv_dp.xl) (4 `@export @no_alloc @no_io` kernels: Proposition 1 break-even `anchorkv_breakeven_rho_f64`/`anchorkv_min_saving_spacing_i32` + exact `O(k·L²)` DP planner `anchorkv_plan_dp_i32` with `O(L)` `prev_dem` and `u8[128][128]` successor table).
  - Tests: [`tests/test_dice_bole.py`](tests/test_dice_bole.py), [`tests/test_anchorkv_dp.py`](tests/test_anchorkv_dp.py) (`21 passed, 3 skipped, 17 subtests passed`); verified across C99 `-Wall -Wextra -Werror`, `wasm32-simd128`, `arm64-neon`, `sanitizers`, and `Shift-Left Gate` (CI [`53285697005`](https://github.com/bahira/xeno-lang/actions/runs/53285697005)).
- **CLI DX & TypeScript/C++17 bindings** ([`xlc_core/bindings.py`](xlc_core/bindings.py), [`xlc_core/cli.py`](xlc_core/cli.py), [`tests/test_v27_cli_ts_bindings.py`](tests/test_v27_cli_ts_bindings.py)): `emit_ts_declarations()` auto-emitting `<stem>.d.ts` with `LoadOptions`/`XlModule`/`loadModule` alongside `--target js`; zero-dep C++17 `--target cpp` header wrapper (`std::span` under C++20); `xlc init <dir>`; `xlc doctor [--json]`; and `xlc check --json`.
- **Zero-malloc `tANS-11` scratch APIs, `max_per_sector > 1` slack-bit encoding & MCP v2.7** ([`runtime/xl_tans11.h`](runtime/xl_tans11.h), [`xlc_core/verticals.py`](xlc_core/verticals.py), [`xlc_core/mcp_mind.py`](xlc_core/mcp_mind.py), [`mcp-server.json`](mcp-server.json), [`tests/test_v27_verticals_mcp_tans.py`](tests/test_v27_verticals_mcp_tans.py)): caller-scratch `xl_tans11_{compress,decompress}_with_scratch` (0 heap calls verified via `-Wl,--wrap`), exact binary slack-bit cardinality encoding for `max_per_sector >= 2`, 12th MCP tool `xl_mind_check_xl` (zero-NumPy), 4th resource `xl-mind://lean-proofs`, and 3rd prompt `se3_motion_audit`.
- **Lean 4.16.0 Section 6 (`XPv4 AABB` + `Q8H Walsh-Hadamard`)** ([`proofs/XenoMind.lean`](proofs/XenoMind.lean), [`tests/test_lean4_proofs.py`](tests/test_lean4_proofs.py)): **111 total theorems** (`95` public, `16` private; +13 public / +1 private; `0 import`, `0 sorry`, `0 axiom`, `0 Mathlib`, `0` warnings; `#print axioms ⊆ {propext, Quot.sound}`).
- **LSP v3.1 & VS Code snippets/commands** ([`xl_lsp.py`](xl_lsp.py), [`editors/vscode/snippets/xl.json`](editors/vscode/snippets/xl.json), [`editors/vscode/package.json`](editors/vscode/package.json), [`tests/test_v27_lsp_vscode.py`](tests/test_v27_lsp_vscode.py)): `textDocument/documentHighlight`, `textDocument/selectionRange`, `textDocument/codeLens`, 12 XL snippets, and `xl.init`/`xl.doctor` commands.
- **Docs, security & SEO hygiene** ([`SECURITY.md`](SECURITY.md), [`CITATION.cff`](CITATION.cff), [`docs/site.py`](docs/site.py), [`docs/CLI.md`](docs/CLI.md), [`docs/INFERENCE.md`](docs/INFERENCE.md), [`tests/test_v27_docs_hygiene.py`](tests/test_v27_docs_hygiene.py)): updated support line to `2.7.x`, `CITATION.cff` to `2.7.0`, registered `MCP.md`/`XENO_MIND.md` + `sitemap.xml`/`robots.txt` in `docs/site.py`, and refreshed `docs/INFERENCE.md` with measured `Qwen2.5-0.5B-Instruct` VNNI/AVX2 results.

## [2.6.1] - 2026-12-31

### Added
- **Canonical Ed25519 SE(3) receipts (`xl.mind.se3.receipt.v1`) end-to-end** ([`xlc_core/verticals.py`](xlc_core/verticals.py), [`xlc_core/mind.py`](xlc_core/mind.py), [`xlc_core/mcp_mind.py`](xlc_core/mcp_mind.py), [`docs/xeno_se3_planner.html`](docs/xeno_se3_planner.html), [`docs/xeno_receipt_verifier.html`](docs/xeno_receipt_verifier.html), [`tests/test_se3_receipts.py`](tests/test_se3_receipts.py)): canonical sorted-JSON SHA-256 + RFC 8032 Ed25519 signing/verification across Python, `xl-mind se3 --receipt [--sign-seed-hex]`, MCP `xl_mind_plan_se3` (`emit_receipt`/`sign_seed_hex`), and offline browser UIs (cross-language Node ↔ Python parity, zero CDNs, `examples/mcp/run_mcp_audit_demo.py` **`14/14 PASS`**).
- **Lean 4.16.0 Section 5 (`SE(3)` rigid-body group & isometric action)** ([`proofs/XenoMind.lean`](proofs/XenoMind.lean), [`tests/test_lean4_proofs.py`](tests/test_lean4_proofs.py)): added `Mat3`, `IsOrthogonal3`, `SE3`, `se3Compose`, `se3Inv`, `se3Act`, and 22 public + 10 private theorems (**97 total: 82 public, 15 private**; `0 import`, `0 sorry`, `0 axiom`, `0 Mathlib`, `0` warnings; `#print axioms ⊆ {propext, Quot.sound}`).
- **Portable AVX2 Q8H prefill + decode wired into `XLQ8HModel`** ([`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py), [`tests/test_q8h_prefill_tiled.py`](tests/test_q8h_prefill_tiled.py)): added `xl_q8h_avx2_mv_g64`, unified `xl_q8h_simd_{mv,mm}_g64` dispatch, `host_has_avx2()` (`XL_AVX2=0` opt-out), and `use_avx2` auto-fallback (`use_vnni > use_avx2 > scalar`). End-to-end `Qwen/Qwen2.5-0.5B-Instruct` CPU prefill (`4T`, `g=64`): `XL-VNNI` `341.8 tok/s` (`1.50×` vs PT-BF16) at `T=64` and `373.9 tok/s` (`1.38×`) at `T=128`; `XL-AVX2` `275.0 tok/s` (`1.20×`) at `T=64` and `282.6 tok/s` (`1.05×`) at `T=128` (`cos >= 0.999605`, exact argmax match).

## [2.6.0] - 2026-12-31

### Added
- **Full freestanding 0-import `SE(3)+QUBO` WASM32 SIMD128 planner** ([`tools/build_se3_wasm.py`](tools/build_se3_wasm.py), [`docs/assets/xeno_se3_planner.wasm`](docs/assets/xeno_se3_planner.wasm), [`docs/xeno_se3_planner.html`](docs/xeno_se3_planner.html), [`tests/test_se3_wasm.py`](tests/test_se3_wasm.py)): `22,991 B` (`0` imports, `SIMD128=True`), libm-free FP64 `sin`/`cos`/`atan2`/`acos`/`hypot` shims (`<=4.44e-16`), 10 exports (`exp`, `log`, `compose`, `ortho_err`, `geodesic_dist`, `rollout`, `plan_contacts`), bit-level C99 parity (`0.0–5.55e-17` across `quadruped_gait`, `drone_6dof_dock`, `arm_grasp` at `H=12`).
- **11th MCP tool `xl_mind_plan_se3`, `xl-mind se3` CLI & Smithery manifest** ([`xlc_core/mind.py`](xlc_core/mind.py), [`xlc_core/mcp_mind.py`](xlc_core/mcp_mind.py), [`smithery.yaml`](smithery.yaml), [`mcp-server.json`](mcp-server.json), [`examples/mcp/run_mcp_audit_demo.py`](examples/mcp/run_mcp_audit_demo.py)): zero-NumPy stdlib+`ctypes` SE(3)+QUBO contact planning exposed over CLI and stdio MCP `2025-06-18` (`12/12` end-to-end demo checks).
- **Weight-reusing tiled Q8H GEMM prefill (AVX-512 VNNI + portable AVX2)** ([`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py), [`tests/test_q8h_prefill_tiled.py`](tests/test_q8h_prefill_tiled.py)): dropped `-mavx512dq` requirement (`_mm512_and_si512`), 4×4 register-blocked `G_TILE=256 / T_TILE=64` VNNI kernel reaching `430.0–496.4 GF/s` (`2.68×–5.83×` vs matvec, `1.86×–2.17×` vs naive, `rel<=5.67e-7` at `T=128`), plus portable `#elif defined(__AVX2__)` `xl_q8h_avx2_mm_g64` (`297.8–316.2 GF/s`, `1.32×–1.59×` vs naive).
- **0-server WASM32 QUBO B&B solver & offline Ed25519 receipt studio** ([`tools/build_qubo_wasm.py`](tools/build_qubo_wasm.py), [`docs/assets/xeno_qubo_bnb.wasm`](docs/assets/xeno_qubo_bnb.wasm), [`docs/xeno_qubo_solver.html`](docs/xeno_qubo_solver.html), [`tests/test_qubo_wasm.py`](tests/test_qubo_wasm.py)): freestanding compilation of `runtime/xl_qubo_bnb.h` (`10,058 B`, `0` imports, `SIMD128=True`, byte-identical rebuild), 3 preset CSVs (`Portfolio`/`Placement`/`Scheduling`, `greedy_feas=False`, WASM certified `<0.82 ms`), pure-JS offline FIPS 180-4 SHA-256/512 + RFC 8032 Ed25519 signing/verification matching Python `verify_receipt()` (`6 passed`).
- **Machine-checked Lean 4 core proofs (`0 sorry / 0 axiom`, zero Mathlib)** ([`proofs/XenoMind.lean`](proofs/XenoMind.lean), [`proofs/lean-toolchain`](proofs/lean-toolchain), [`.github/workflows/lean.yml`](.github/workflows/lean.yml), [`tests/test_lean4_proofs.py`](tests/test_lean4_proofs.py)): verified on `Lean 4.16.0` (`65` theorems: `60` public, `5` private; `#print axioms` strictly `[propext]` / `[propext, Quot.sound]`, `0` warnings) covering `CertStop-K` N-D Cauchy-Schwarz argmax invariance, `QUBO B&B` pruning soundness + exact component decomposition + LNS conditional field delta, `Block-SO(3)` Rodrigues norm preservation + exact inverse + 2-half `RevNet` invertibility, and `PoT v2` `F_{2^61-1}` Freivalds completeness (`5 passed`).
- **Certified hybrid discrete-continuous `SE(3)` + `QUBO` contact planner (`xeno-lang × Vaektor × xeno-jepa`)** ([`runtime/xl_se3_planner.h`](runtime/xl_se3_planner.h), [`notebooks/xeno_se3_planner.py`](notebooks/xeno_se3_planner.py), [`docs/xeno_se3_planner.html`](docs/xeno_se3_planner.html), [`tests/test_se3_planner.py`](tests/test_se3_planner.py)): strict ISO C99 FP64 `SE(3)` Lie group (Rodrigues, left Jacobian, Shepperd `log`), exact `xl_qubo_solve_ising` contact scheduling (`12/12` certified `H=8..20`, `H=20` in `0.319–0.411 ms` median, `99.3–100%` pruned), coupled `Block-SO(3)` latent transport (`K=500` `ortho=6.84e-15`, `drift=2.22e-16` vs Euler `1.92e+08` / `2.23e+04`), and interactive 3D `<canvas>` orbit visualizer (`17 passed`).
- **Zero-dep CSV→Ed25519 vertical & offline pure-JS Ed25519 receipt verifier** ([`xlc_core/csv_vertical.py`](xlc_core/csv_vertical.py), [`docs/xeno_receipt_verifier.html`](docs/xeno_receipt_verifier.html), [`tests/test_csv_and_verifier.py`](tests/test_csv_and_verifier.py), `xl-mind vertical --csv`): header-based CSV loader (`portfolio`, `placement`, `scheduling`) + zero-CDN browser verifier implementing raw-number-preserving canonical JSON, FIPS 180-4 SHA-256/SHA-512, and RFC 8032 Ed25519 verified cross-language in Node `v22.23.5` (`27 passed`).
- **MCP distribution pack & manifest** ([`docs/MCP.md`](docs/MCP.md), [`mcp-server.json`](mcp-server.json), [`examples/mcp/`](examples/mcp/), [`tests/test_mcp_examples.py`](tests/test_mcp_examples.py)): `N=12` demo fixtures where greedy fails cardinality/conflicts (`greedy_feasible=False`) while `xl_qubo_bnb.h` certifies optimality in `<0.1 ms`, plus runnable stdio client `run_mcp_audit_demo.py` (`11/11` PASS, `7 passed`).

## [2.5.0] - 2026-12-31

### Added
- **Zero-dependency stdio MCP `2025-06-18` server (`xl-mind-mcp`)** ([`xlc_core/mcp_mind.py`](xlc_core/mcp_mind.py), [`xl_mind_mcp.py`](xl_mind_mcp.py), [`tests/test_xl_mind_mcp.py`](tests/test_xl_mind_mcp.py), registered in `pyproject.toml` and `xl-mind mcp|mcp-config`): bare Python 3.10+ stdlib, binary-safe NDJSON + `Content-Length` framing, batch arrays & notification suppression, **10 tools** (`xl_mind_info`, `xl_mind_doctor`, `xl_mind_solve_qubo`, `xl_mind_optimize_vertical`, `xl_mind_verify_receipt`, `xl_mind_tans_compress`, `xl_mind_tans_decompress`, `xl_mind_tans_cycle_check`, `xl_mind_lie_rollout`, `xl_mind_pot_verify`), **3 resources**, **2 prompts**, `--print-config`, `--self-test`.
- **Auditable Ed25519 decision verticals & verifiable edge scoring receipts** ([`xlc_core/verticals.py`](xlc_core/verticals.py), [`tests/test_verticals.py`](tests/test_verticals.py), `xl-mind vertical`): bare Python 3.10+ stdlib (`portfolio`, `placement`, `scheduling`, `score_verifiable_edge`, `verify_receipt`), canonical sorted-JSON SHA-256 digests (`xl.mind.vertical.receipt.v1` / `xl.mind.score.receipt.v1`), honest `certified` propagation (`True` iff all C99 B&B components `|C|<=32` certify), optional RFC 8032 Ed25519 signatures.

## [2.4.0] - 2026-12-31

### Added
- **XENO-MIND v3 — unified CLI, trained adaptive loop, QUBO scaling, Fiat-Shamir PoT v2, and `Qwen3-0.6B` neuro-symbolic agent** ([`docs/XENO_MIND.md`](docs/XENO_MIND.md), [`docs/xeno_mind_demo.html`](docs/xeno_mind_demo.html), MIT, clean-room):
  - **Unified zero-dep CLI & API** ([`xlc_core/mind.py`](xlc_core/mind.py), [`xl_mind.py`](xl_mind.py), `xl-mind` console script in `pyproject.toml`, [`tests/test_xl_mind_cli.py`](tests/test_xl_mind_cli.py)): bare Python 3.10+ stdlib (zero NumPy/PyTorch), caches `.so` under `<tempdir>/xl_mind_cache`, subcommands `info`, `doctor`, `qubo`, `tans`, `lie`, `pot`.
  - **End-to-end trained `CertStop-K` + `tANS-11` loop** ([`runtime/xl_mind_loop.h`](runtime/xl_mind_loop.h), [`notebooks/xeno_mind_trained.py`](notebooks/xeno_mind_trained.py), [`tests/test_mind_trained.py`](tests/test_mind_trained.py)): strict ISO C99 combining global Cauchy-Schwarz `CertStop-K` and GPR-only `tANS-11` lag-XOR cycle halting (`XL_MIND_HALT_CERTSTOP=1`, `XL_MIND_HALT_CYCLE_TANS=2`, `XL_MIND_HALT_MAX_STEPS=3`).
  - **QUBO connected-component decomposition & Exact-Block LNS** ([`runtime/xl_qubo_decomp.h`](runtime/xl_qubo_decomp.h), [`notebooks/xeno_qubo_scale.py`](notebooks/xeno_qubo_scale.py), [`tests/test_qubo_decomp.py`](tests/test_qubo_decomp.py)): scales up to `N=256` (`4 x uint64_t` bitmask); exact `certified=1` iff every component has `|C| <= 32` and finishes within budget, honest `certified=0` monotone Exact-Block LNS (`B<=24`) for coupled `|C| > 32`.
  - **WASM32 SIMD128 Fiat-Shamir PoT v2 & interactive browser demo** ([`examples/proof_of_thought_v2_wasm.xl`](examples/proof_of_thought_v2_wasm.xl), [`notebooks/xeno_wasm_pot_v2.py`](notebooks/xeno_wasm_pot_v2.py), [`docs/assets/xeno_pot_v2.wasm`](docs/assets/xeno_pot_v2.wasm), [`docs/xeno_mind_demo.html`](docs/xeno_mind_demo.html), [`tests/test_wasm_pot_v2.py`](tests/test_wasm_pot_v2.py)): pure-XL FIPS 180-4 SHA-256 weight/transcript commitment, exact algebraic `y_m61` witness, dual non-zero challenges `(r1, r2) in F_{2^61-1}^*`, dual Freivalds verification, zero-CDN interactive replay/tamper demo.
  - **Local CPU neuro-symbolic agent** ([`notebooks/xeno_neuro_agent.py`](notebooks/xeno_neuro_agent.py), [`tests/test_neuro_agent.py`](tests/test_neuro_agent.py)): `XLQ8HModel` (`Q8H-VNNI`) + `xlvks-v2` `Q4-SPEAR` COW KV-fork + `xl_qubo_bnb.h` exact tool-call across `portfolio`, `placement`, and `scheduling` (`NQ in {16,20,24}`), tested both offline and live on local cached `Qwen/Qwen3-0.6B`.
- **XENO-MIND wild experiment suite** ([`notebooks/xeno_mind_lab.py`](notebooks/xeno_mind_lab.py), [`tests/test_xeno_mind_lab.py`](tests/test_xeno_mind_lab.py), MIT, clean-room, `D=64, NH=4, NKV=2, HD=64, QD=256, NL=2`, `149,824` params):
  - **Exp 1 (`CertStop-K`)**: global Cauchy-Schwarz certified early-halting radius `r_cert_global = min_{j != y1} (l[y1]-l[j]) / ||E[y1]-E[j]||_2` across `H1..OOD6` chains and `BR1..OOD_BR4` branching DAGs in compiled `XLModel`.
  - **Exp 2 (causal latent thought surgery)**: zero-leakage QR orthogonal rank-1/rank-2 erasure of `true` vs `trap` branches and counterfactual decoy `d0` steering inside compiled `XLModel`.
  - **Exp 3 (Pre-RoPE Gauge KV under superposition)**: `xlvks-v2` `Q4-SPEAR` (`4.25 bpe`) and `Q3-GAUSS` (`3.25 bpe`) via `runtime/xl_kv_gauge.h` (`use_c=True`), comparing `gauge_unwind=True` vs `False` before continuous `think_latent()`.
  - **Exp 4 (`XPv4` episodic latent memory)**: clean-room C99 wrapper over `runtime/xl_v04_bucket_xpv4.h` (`ABI 0x00040101u`, `AABB∩Ball`, `F_{2^61-1}` Freivalds) indexing `N=16,384` real `M2_br` latent vectors (`D=64`, `1,024` chunks, `64` Super-Pages), unsorted vs spherical k-means clustered.
- **Continuous latent-thought C99/XL exports & Python bindings** in [`notebooks/models_xl.py`](notebooks/models_xl.py) and [`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py):
  - Exported `forward_hidden_vec`, `forward_embed`, `lm_head_proj`, `think_latent` (plus `embed_token` for Q8H) with matching `embed_row()`, `project_logits()`, `step_embed()`, and `think_latent()` methods, bounds checks, and `restrict`-alias input copies when sharing memory with `self.hn`/`self.logits`. Preserved internal `forward_hidden` and `xl_generate_greedy_omega` contracts.
- **Latent-thought vs discrete CoT falsification lab** ([`notebooks/latent_thought_lab.py`](notebooks/latent_thought_lab.py), MIT, clean-room) and unit tests ([`tests/test_latent_thought.py`](tests/test_latent_thought.py)):
  - Experiment A (frozen `Qwen/Qwen3-0.6B`, `XL Q8H-VNNI 4T`): step latency (`step()` vs `think_latent(..., compute_logits=False)`) + 20-problem 2-shot benchmark (`A0_system1`, `A1_cot`, negative control `A2_raw_latent`, `A3_soft_top8`, `A4_cow_branch` via `KVCowFork`).
  - Experiment B (online zero-memorization `MicroXLTransformer`, `D=64, NH=4, NKV=4, HD=16, FF=128, V=32, NL=2, SMAX=64`, `84,288` params): B1 multi-hop chains (`M0`, `M2_scratch`, `M1`, COCONUT `M2_chains`), compute-matched B2 branching DAGs with dead-end traps off `src` + unreachable decoy `TOK_GOAL` (`1400` branching steps for `M1_br` vs `M2_br`), linear ridge BFS frontier superposition probe (`frontier`/`true_only`/`trap_only`), and compiled `XLModel` (`f32`) export parity + latency benchmark.

### Fixed
- **Q8H `embed_token` / `forward_hidden_vec` Hadamard domain alignment** in `notebooks/models_xl_q8h.py`: `EMB` is stored in the Hadamard-rotated domain for tied LM-head projection, so `embed_token` now delegates to `embed_q8h` (applying `fwht_vec`) and `forward_hidden_vec` no longer applies `fwht_vec` on entry, keeping `embed_row()` and fed-back `hn` vectors in standard unrotated space (`cos > 0.999` vs dequantized FP32 row).

### Verified
- **XENO-MIND v3 (`36` new targeted tests passing, `xl-mind doctor ok: true` in `43.90 ms`)**:
  - **Trained `CertStop-K` + `tANS-11` (`7 passed, 1 skipped` no-torch)**: `MicroXLTransformer` (`149,824` params, `total_train_s=26.47s`, `torch_threads=1`) exported to C99 `XLModel` (`max_abs_diff=1.93e-05`, `32/32` argmax, fused vs Python `k_mismatch=0`, **`1.90x`** speedup `310.5 us` vs `591.2 us`); val-calibrated `alpha_cert=8.0` (`H1: 0.984 @ 1.03`, `H2: 0.977 @ 2.03`, `H3: 0.969 @ 3.10`, `OOD4: 0.883 @ 4.04`, `OOD5: 0.391 @ 4.26`, `OOD6: 0.227 @ 4.40` vs fixed `K=6`: `0.812 / 0.789 / 0.859 / 0.820 / 0.594 / 0.336`); strict CS `alpha=1.0` `H1..H3 mean=0.880`; `xl_mind_loop.h`: `0/768` false cycle halts (`min_lag_ratio=3.14`), sterile 2-cycle halted @ `step=2` & 3-cycle @ `step=3` (`10 B`, ratio `0.15625`).
  - **QUBO Scaling (`16 passed`)**: exact multi-component `NQ=64` (`4x16`) & `NQ=128` (`8x16`, `6x20+8`) `9/9` `certified=1` (`mean=0.275 ms`, `max_err=2.27e-13`, `+33.48` vs greedy); dense coupled `NQ=64/128` `6/6` honest `certified=0`, `6/6` strictly monotone (`mean=3.581 ms`, `+1.78` vs warm start, `+4.49` vs independent `py_ls16`, `+49.58` vs greedy; `max_cond_field_err=2.49e-14`).
  - **WASM32 PoT v2 Fiat-Shamir (`3 passed`, Node `v22.23.5`)**: **`14,632 B`**, **`0` imports**, **`has_simd128=True`**; SHA-256 KAT bit-exact (`7/7` single-block, `3/3` `8192 B` weights, `256/256` `588 B` transcripts vs `hashlib.sha256`); **`256/256`** honest pass (FP32 err `<= 7.15e-7`); **`96/96`** forgery/replay attacks rejected (`0` false accepts); **`24.28 us`/prove**, **`67.76 us`/verify**.
  - **Neuro-Symbolic Agent (`3 passed` offline + live `Qwen/Qwen3-0.6B`)**: 90-instance benchmark (`portfolio`/`placement`/`scheduling`, `NQ in {16,20,24}`): `bnb` **`90/90` cert & feasible** (`mean=0.722 ms`, `max NQ=24 = 4.734 ms`) vs `greedy 0/90` & `ls16 37/90` exact opt (`beats_bnb=0`). Live local `Qwen/Qwen3-0.6B` (`Q8H-VNNI 4T`): `1.50 GB -> 633 MB`, `xlvks-v2` `Q4-SPEAR` **`6.08x`** file ratio (`kv_pack=7.53x`, `k_cos=0.99955`, `v_cos=0.99620`), `O(1)` COW KV-fork **`41.78 us`**, decode `37.27 / 3.98 / 36.68 tok/s`, **`3/3` direct JSON tool-call** (schema template in prompt).
  - **Unified `xl-mind` CLI (`7 passed`, bare Python — zero NumPy)**: `doctor ok: true` across all 6 C99 headers + `docs/assets/xeno_pot_v2.wasm` + WASM toolchain.
- **XENO-MIND v2 (`87` targeted tests across 5 pillars + `test_models_xl_parity.py`)**:
  - **CertStop-K Fused XL** (`30 passed` incl. `models_xl_parity`, `D=64, NH=4, NKV=2, HD=64, V=32, NL=2, k_max=7, alpha=0.5`, `64` prompts): `k_stop_match=64/64`, `max_abs_logit_diff=0.0`; end-to-end **`309.71 us/query`** vs Python `874.62 us` (**`2.82x`**); latent-cert-only **`107.21 us`** vs `613.97 us` (**`5.73x`**).
  - **QUBO/Ising System-2 (`runtime/xl_qubo_bnb.h`, `19 passed`)**: C99 `-std=c99 -Wall -Wextra -Wpedantic -Werror` + macro-hygiene OK; `NQ=16` (`20/20` cert, `20/20` BF, `0.307 ms`, `34.2x` BF, `71.75%` pruned); `NQ=20` (`10/10` cert, `10/10` BF, `3.022 ms`, `62.4x` BF, `92.39%` pruned); **`NQ=24` (`16.77M` states, `10/10` cert, `5.898 ms`, `98.71%` pruned, `greedy` feasible `0/10`, `ls16` suboptimal `3/10`, `beats_bnb=0`)**; frustrated AFM clique negative control (`max_nodes=50,000`) returns clean `certified=0` incumbent (`5.70 ms`, `E=-10.0`).
  - **Block-SO(3) RevNet (`runtime/xl_lie_so3.h`, `6 passed`)**: C99 strict + macro-hygiene OK; FP64 parity vs NumPy **`0.0`**, `K=500` norm drift `7.19e-14`, `K=100` RevNet backtrack (`scale=0.08`) `3.52e-13`, `401.1 ns/step` (`2484.4 ns` RevNet). Residual explodes (`norm ratio 37.55x` @ `K=500`, `6.14e7` iterated @ `K=100`); RevNet preserves `ratio=1.0` at all `K` (FP32 trained `K=3` multi-hop chains: `0.720` ID / `0.729` OOD4 vs Residual `0.740` / `0.748`). Lyapunov chaos sweep logged honestly (`scale=0.05..0.80`).
  - **tANS-11 Kolmogorov Halting (`runtime/xl_tans11.h`, `31 passed`)**: GPR-only (`-mno-sse -mno-mmx`, `objdump` `fp_or_simd_insn_count=0`), `320/320` lossless (`13.421 us` @ `1 KiB`, `177.18 MB/s` @ `64 KiB`). Separating sterile 2/3-cycles from active+noise: `L2-delta AUROC=0.426`, **`tANS-11` raw order-0 `0.9995`**, marginal gain `0.9905`, **lag-XOR (`p=1..3`) `1.000`** (`10 B` = `0.15625` ratio vs `259–262 B`).
  - **WASM32 SIMD128 Proof-of-Thought (`1 passed`, Node.js `v22.23.5`)**: **`8,525 B`**, **`0` imports**, **`has_simd128=True`**, FP32 parity `<= 7.15e-7`, `256/256` honest verify + exact `M61` oracle match, **`64/64` 1-LSB tampers detected (`0` false accepts)**, **`2.657 us/thought`**, **`0.840 us/verify`**.
- **XENO-MIND (`xeno-mind-g64`, `149,824` params, `test_xeno_mind_lab.py` `4 passed`, XL parity `M2_chains=1.91e-6`, `M2_br=4.29e-6`, `16/16` each)**:
  - **Exp 1 (`CertStop-K`, `alpha=0.5`, `128`/split)**: `M2_chains` trained on `H1..H3` extrapolates to **`OOD5=0.961` (`352 us`)** and **`OOD6=0.992` (`394 us`)** at `K=6` (`K=3` gives `0.000`); `CertStop-K` tracks graph depth monotonically (`H1: mean_k=2.00, 1.000`, `H2: 3.05, 1.000`, `H3: 4.05, 1.000`, `OOD4: 5.18, 0.938`, `OOD5: 6.12, 0.938`, `OOD6: 7.00, 0.977`). On `M2_br`, `K=3` reaches `1.000 / 1.000 / 1.000 / OOD_BR4=0.992`; entropy collapses sharply from `~0.60` nats (`k=0,1` superposition) to `0.024–0.038` nats (`k=2,3`).
  - **Exp 2 (causal surgery negative control, `BR3`, `180/76`)**: single-step QR erasure on `h_1` (`erase_true_r1/r2`, `erase_trap_r1/r2`, `erase_rand_r1/r2`, `cos=0.985..0.996`) leaves `acc_true=1.000`; `hijack_decoy` stays `true=1.000` at `beta=0.6/1.0` (`cos=0.852/0.703`) and flips only `1.3%` (`1/76`) at `beta=1.4` (`cos=0.579`) — showing strong multi-step KV residual self-healing redundancy and low-energy ridge directions (`<1.4%` of `||h_1||^2`).
  - **Exp 3 (`xlvks-v2` Gauge KV under superposition, `64`/split)**: `Q4-SPEAR` (`4.25 bpe`, `4.81x` file ratio) `BR2=1.000, BR3=1.000, OOD_BR4=0.984` (`K=21.24 dB` pre-RoPE vs `21.10 dB` post-RoPE, `V=21.11 dB`); `Q3-GAUSS` (`3.25 bpe`, `5.66x` file ratio) `BR2=1.000, BR3=1.000, OOD_BR4=0.984` (`K=15.67 dB` pre-RoPE vs `15.36 dB` post-RoPE, `V=15.22 dB`). At short `P<=30`, both pre- and post-RoPE stay near lossless (`post_rope` `OOD_BR4=1.000`, `1/64` delta).
  - **Exp 4 (C99 `XPv4` `ABI 0x00040101u`, `N=16,384` real `M2_br` thoughts, `D=64`, `64` queries)**: **`128/128` exact match (`0` false prunes)** and **`128/128` `F_{2^61-1}` Freivalds PASS** across both banks. Unsorted: `flat=72.4 us`, `soa=87.3 us` (`0.83x`, `0.6%` chunk prune), `adaptive=76.4 us` (`64/64` flat fallback). Clustered (`64` SPs, `0.08s` sort): `flat=71.1 us`, **`soa=18.2 us` (`3.91x`, `87.9%` chunks / `40.6%` SPs pruned)**, `adaptive=70.8 us` (`37/64` fallback).
- **Parity tests** (`test_latent_thought.py` + `test_models_xl_parity.py`): `32 passed` (incl. `f32`, `bf16`, `QD != D`, hybrid `("conv", "attn")`, Q8H scalar/VNNI/`omega_lm_head`, KV-cached `forward_latent` vs full recompute `< 1e-5`, and `MicroXLTransformer -> XLModel` `< 1e-4`).
- **Experiment A — Frozen `Qwen/Qwen3-0.6B` (`XL Q8H-VNNI 4T`, `P=32`, `24` steps, `ROUNDS=3`)**:
  - Step latency: `discrete=22.68 ms/step` vs **`latent=18.10 ms/step` (`1.25x` faster by skipping the 151,936-vocab LM head + FWHT)**.
  - 20-problem 2-shot accuracy: `A0_system1=9/20` (arith `0/10`, lookup `9/10`, `333.9 ms`), **`A1_cot=20/20`** (`10/10`, `10/10`, `893.6 ms`), `A2_raw_latent=6/20` (`0/10`, `6/10`, `428.0 ms`, `cos_h0_h4=0.773`, `norm_ratio=1.565` — degrades A0), `A3_soft_top8=0/20` (`572.9 ms`, `mean_entropy=0.697` — collapses), `A4_cow_branch=19/20` (`9/10`, `10/10`, `1887.5 ms`, `arith_8` truncated `'Answer: 17'` at 28-tok cap; `1680` COW copies, `280` max pool pages).
- **Experiment B — Trained `MicroXLTransformer` (`84,288` params, `torch_threads=1`, `bs=128`)**:
  - B1 multi-hop chains: `M0_chains` `H1..OOD4 = 0.176..0.207`, `M2_scratch` (no curriculum) `0.176..0.215`, `M1_chains` (CoT) `1.000 / 1.000 / 0.992 / OOD4=0.773`, **`M2_chains`** (COCONUT) `K=3`: **`1.000 / 1.000 / 1.000 / OOD4=0.980`**, `K=4`: **`OOD4=1.000`** (diagonal test-time `K` scaling: `K=0` solves `H1=1.000/H2=0.000`, `K=1` `H2=1.000/H3=0.000`, `K=2` `H3=0.980/OOD4=0.000`).
  - B2 branching DAGs (`1400` compute-matched branching steps): `M0_br` `0.512 / 0.484 / 0.480 / 0.488`, `M1_br` (CoT) `1.000 / 0.586 / 0.656 / OOD_BR4=0.598`, **`M2_br`** (COCONUT) `K=3`: **`1.000 / 0.988 / 0.992 / OOD_BR4=0.898`**, `K=4`: **`OOD_BR4=0.957`**.
  - BFS frontier linear probe AUROC (`ev_br3`, `180/76`): `hop_1` `frontier` `m2_h0=1.000 / m2_h1=1.000` (`true_only 0.952/0.944`, `trap_only 0.950/0.945`) vs `m0_h0=0.608..0.656`, `rand=0.630..0.689`; `hop_2` `frontier` `m2_h1=0.999 / m2_h2=0.968` (`true_only 0.943/0.892`, `trap_only 0.922/0.913`) vs `m0_h0=0.579..0.589`, `rand=0.542..0.591`; `hop_3` `frontier` `m2_h2=0.997 / m2_h3=1.000` (`m0_h0=0.959` tracks the two `TOK_GOAL` endpoints without resolving reachability).
  - Compiled `XLModel` (`f32`, `32` eval queries): `M0_br` `3.34e-6` (`32/32`, `198.4 us`), `M1_br` `1.34e-5` (`32/32`, `239.5 us`), `M2_br_k3` `1.24e-5` (`32/32`, `254.6 us`, `think_only=50.1 us`), `M2_chains_k4_ood4` `1.20e-5` (`32/32`, `218.0 us`, `think_only=54.0 us`).

## [2.3.0] - 2026-12-30

### Added
- **Standalone C99 KV gauge codec [`runtime/xl_kv_gauge.h`](runtime/xl_kv_gauge.h) & `xlvks-v2` Pre-RoPE Gauge snapshots ([`notebooks/xl_kv_snap.py`](notebooks/xl_kv_snap.py), [`tests/test_kv_gauge.py`](tests/test_kv_gauge.py))**:
  - Clean-room MIT zero-dep C99 header (adapted from `bahira/xeno` PR #120, registered in `pyproject.toml` `share/xl/runtime`, `-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off`, `-DA..-DW` macro-hygiene, ASan+UBSan, AVX2 + scalar fallback, Clang `#pragma STDC FP_CONTRACT OFF`). Omits `E8-240` and documents all 3 upstream negative controls.
  - Provides IEEE 754 `f32<->f16` RNE, partial-RoPE split-half apply/unwind, streaming FP64 mean accumulator, exact Identity-A Value restore, SplitMix64 Rademacher + orthonormal block-FWHT, packed `Q4-SPEAR` (`34 B / 64 = 4.25 bpe`) and `Q3-GAUSS` (`26 B / 64 = 3.25 bpe`) with FP16 `65504.0f` overflow clamping and non-finite guards, and hostile-input-safe Castagnoli CRC32C `XGV1` calibration format.
  - `xl_kv_snap.py`: preserves backward-compatible lossless `xlvks-v1` default (`codec="f32"`), adds `xlvks-v2` (`codec="q4_spear"|"q3_gauss"`, `gauge_unwind=True`, `rot_block=64`, optional `mu_k`/`mu_v`, lazy C99 wrapper with byte-exact pure-NumPy fallback, `zlib` + SHA-256 + RFC 8032 Ed25519), wraps `zlib.error` as `ValueError`, and adds `calibrate_kv_gauge()`, `save_xgv1()`, `load_xgv1()`.
- **Streaming OOM-proof `state_dict_to_q8h()`** in [`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py) (wired into `hf_run()` in [`notebooks/models_xl.py`](notebooks/models_xl.py)): row-chunked direct packing from `torch`/NumPy `state_dict` without allocating flat `w_f32`; bit-exact vs `f32_to_q8h(hf_weights(...))`.
- **Generalized `QD = NH * HD` (`QD != D`) attention support** in [`notebooks/models_xl.py`](notebooks/models_xl.py) and [`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py) (enabling real `Qwen/Qwen3-0.6B` where `D=1024, NH=16, HD=128, QD=2048`, plus `f32`/`bf16`/`q8h`/VNNI/`omega_lm_head`/`.q8h` cache/`xl_kv_snap`):
  - `layout()` / `layout_q8h()`, `f32_to_q8h()`, `dequantize_q8h_to_f32()`, `reference_step()`, `TEMPLATE`, `ATTN_LAYER`, `_prefill_batched_xl()`, `xl_source_q8h()`, and `_ensure_prefill_ws()` now size `WQ`/`WO`/`BQ`/`q_b`/`att_b`/`attention()` using `QD = NH * HD`; `config_from_hf()` validates positive dims, even `HD`, and `NH % NKV == 0`; `_check_q8_cfg()` checks `QD % group == 0` when attention layers exist.
  - Tests in [`tests/test_models_xl_parity.py`](tests/test_models_xl_parity.py) (`test_qd_ne_d_parity_f32_bf16_q8h_and_hybrid`) and [`tests/test_xl_kv_snap.py`](tests/test_xl_kv_snap.py) (`hc_wide` upgraded from expected rejection to full HF `Qwen3ForCausalLM` parity + VNNI + `XLVKS001` snapshot round-trip).

### Fixed
- **Hybrid conv+attn workspace aliasing when `QD != D`** in `notebooks/models_xl.py` and `notebooks/models_xl_q8h.py`: `prefill_conv_layer` previously aliased `att_b` as `cv_b`; once `att_b` becomes `[SMAX_P][QD]`, hybrid models now allocate a dedicated `cv_b: f32[SMAX_P][D]` buffer (`ws_n = 13` when `has_conv`, `11` otherwise).

### Verified
- **`Qwen/Qwen3-0.6B` (`D=1024, NH=16, NKV=8, HD=128, QD=2048, FF=3072, V=151936, NL=28, qk_norm=True, bias=False, tied=True`, `SMAX=144`) on 4-vCPU Intel Xeon (`torch 2.16.0+cpu`, `transformers 5.27.1`, `ROUNDS=3` median, `12` decode steps from `P=5`)**:
  - Weights RAM: `f32=2273.75 MiB`, `bf16=1136.88 MiB`, **`q8h=604.15 MiB` (`-46.9%` vs BF16, `-73.4%` vs FP32)**; `.q8h` cache `pack=24.65s`, `save=0.68s`, **`reload=0.75s` (`33.07x` vs pack)**.
  - All 6 runs matched **13/13 greedy tokens** with `PT FP32` (`greedy_match=True`), `argmax_match=True` across all `P in {5, 16, 32, 64, 128}`:
    - `PT FP32 4T`: decode `13.05 tok/s`, prefill `38.25 / 68.62 / 116.77 / 179.58 / 260.41 tok/s` (`P=5..128`).
    - `PT BF16 4T`: decode `15.63 tok/s`, prefill `55.36 / 121.07 / 147.92 / 190.36 / 216.82 tok/s`.
    - `XL BF16 4T` (`compile=4.96s`, `cos=1.0`, `max_abs=0.0000` rounded to 4dp): decode `25.88 tok/s`, prefill `74.41 / 152.05 / 204.14 / 252.57 / 254.39 tok/s`.
    - **`XL Q8H-VNNI 4T`** (`compile=4.93s`, `cos=0.999679..0.999834`): decode **`43.41 tok/s`** (`3.33x` PT FP32, `2.78x` PT BF16, `1.68x` XL BF16), prefill **`79.65 / 161.75 / 204.41 / 247.94 / 280.31 tok/s`** (wins vs both PyTorch baselines across all 5 lengths; `XL BF16` edges `P=64` at `252.57` vs `247.94`).
    - **`XL Q8H-VNNI 4T --omega-lm-head`** (`compile=5.56s`, `+79.4 MiB`): decode **`46.31 tok/s`** (`3.55x` PT FP32, `1.067x` vs standard Q8H-VNNI), prefill `74.93 / 152.72 / 201.08 / 241.40 / 247.77 tok/s`.
    - `XL Q8H-XL 4T` (`--no-vnni`, `compile=5.71s`, `cos=0.999669..0.999909`): decode `28.65 tok/s`, prefill `71.21 / 125.35 / 155.04 / 187.38 / 193.70 tok/s`.
  - **512-token teacher-forced PPL** (`PROSE` passage, `n_pred=511`): `PT FP32` **`5.0489`** vs **`XL Q8H-VNNI 4T`** **`5.0480`** (`-0.0009`), **`506/511` (`99.02%`)** top-1 agreement (`eval=18.02s`, `28.35 tok/s`).
- **`Qwen/Qwen3-1.7B` (`D=2048, NH=16, NKV=8, HD=128, QD=2048, FF=6144, V=151936, NL=28, qk_norm=True, bias=False, tied=True`, `SMAX=320`) on 4-vCPU Intel Xeon (`ROUNDS=3` median, native BF16 HF load, 12 decode steps from `P=5`)**:
  - Streaming `state_dict_to_q8h()`: **`q8h=1743.77 MiB`** (`-46.9%` vs theoretical BF16 `3281.74 MiB`, `-73.4%` vs theoretical FP32 `6563.47 MiB`), `pack=89.25s`, `py_peak=2034.8 MiB` (no flat `w_f32` alloc); `.q8h` cache `save=7.71s`, **`reload=8.37s` (`10.66x` vs pack)**.
  - `PT BF16 4T`: decode `7.06 tok/s`, prefill `23.77 / 48.53 / 63.48 / 76.08 / 83.38 tok/s` (`P=5..128`).
  - **`XL Q8H-VNNI 4T`** (`compile=4.94s`, **`13/13` greedy exact vs `PT BF16`**, `cos=0.998982..0.999813`, `argmax_match=True` across all 5 lengths): decode **`18.18 tok/s` (`2.58x` PT BF16)**, prefill **`31.37 / 69.89 / 81.79 / 99.60 / 102.96 tok/s` (`1.23x–1.44x` PT BF16)**.
  - `XL Q8H-VNNI 4T --omega-lm-head` (`compile=4.49s`, `+158.23 MiB`, `13/13` greedy exact vs `PT BF16` & standard Q8H-VNNI): decode `18.08 tok/s` (`-0.5%`, within noise — at `D=2048, NL=28`, transformer layers dominate over the LM head), prefill `29.73 / 64.43 / 79.53 / 97.31 / 99.90 tok/s`.
  - **`xlvks-v2` KV snapshots** (`256`-tok passkey `847291`, raw KV FP32 `57344.0 KiB`):
    - `q4_spear` post-RoPE naïve: `8512.6 KiB` (`6.74x`), `K=14.67 dB`, `V=20.47 dB`, `cos=0.349593`, `g16=0/16`, passkey **FAIL**.
    - **`q4_spear` Pre-RoPE+FWHT64+zlib**: **`7580.1 KiB` (`7.57x`)**, **`K=30.57 dB` (`+15.90 dB`)**, `V=21.04 dB`, `cos=0.989844`, `g16=4/16`, passkey **OK** (`'847291.\nThe answer is'`).
    - `q3_gauss` post-RoPE naïve: `6720.6 KiB` (`8.53x`), `K=4.68 dB`, `V=14.28 dB`, `cos=0.502299`, `g16=0/16`, passkey **FAIL**.
    - **`q3_gauss` Pre-RoPE+FWHT64+zlib**: **`5931.0 KiB` (`9.67x`)**, **`K=24.60 dB` (`+19.92 dB`)**, `V=15.28 dB`, `cos=0.656824`, `g16=4/16`, passkey **OK** (`'847291.  What is'`).

## [2.2.0] - 2026-12-29

### Added
- **Clean-room lossless KV/conv snapshot & `O(1)` COW fork ([`notebooks/xl_kv_snap.py`](notebooks/xl_kv_snap.py), [`tests/test_xl_kv_snap.py`](tests/test_xl_kv_snap.py))**:
  - Atomic `XLVKS001` binary snapshot format (zero `pickle`, active `[0..pos)` KV slice + conv state `cc`, optional lossless `zlib` compression, SHA-256 checksum, optional RFC 8032 Ed25519 receipt via `xlc_core.ed25519`, cross-`name`/`SMAX` restore, tail zeroing, tamper/pubkey/SMAX/config rejection) for both `XLModel` and `XLQ8HModel`.
  - `KVCowFork` (`from_model`, `fork`, `write_kv`, `read_kv`, `write_conv`, `capture_from_model`, `materialize`, `release`): `O(num_pages)` copy-on-write page table with zero KV buffer copies on fork and bit-exact branch isolation.
- **`Qwen3` (`model_type="qwen3"`, `q_norm`/`k_norm`) support in `notebooks/models_xl.py`**: unconditional `q_norm.weight`/`q_layernorm.weight` detection in `config_from_state_dict()`, `_first()` mapping in `hf_weights()`, and explicit `D != NH * HD` check in `config_from_hf()` (tiny `Qwen3ForCausalLM` parity verified; `Qwen3-0.6B` with `D=1024, NH=16, HD=128` requires future `QD != D` generalization).
- **Exact `Q8H` `omega` LM-head pruning ([`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py), [`tests/test_q8h_omega_head.py`](tests/test_q8h_omega_head.py))**:
  - `Q8HOmegaHead` (`OmegaResult`): exact FP32 `argmax`/`topk` via Q8H-FWHT-G + block-G Cauchy-Schwarz bound + Higham FP32 rounding slack (`2*gamma_N + gamma_ng + 2e-6`, `ng_mul`, subnormal floor `N*1e-36`, outward `lo`/`hi` rounding, NaN/Inf/overflow brute-force fallback) with portable C11 `i8->f32`, host-dispatched AVX-512 VNNI (`group=64`), and pure-NumPy backends.
  - Opt-in 2-tier exact `Q8H-VNNI` Split-4bit LM-head pruning (`XLQ8HModel(..., omega_lm_head=False)`, `lm_head_split4_argmax`, `omega_lm_head_nbytes`): packs `whi = (wq+128)>>4` centered at `16*whi-120.5` + BF16 ceiling-rounded residual norms (`+69.55 MiB`, `+13.9%` vs `500.79 MiB`), single-`dpbusd` Tier-1 bound, exact untouched `wq` Tier-2 (`xl_q8h_vnni_row_g64`). Kept opt-in to preserve `500.79 MiB` default footprint.
- **Freivalds OS CSPRNG, `xeno.freivalds.bf16.receipt.v1`, & `#pragma STDC FP_CONTRACT OFF` ([`runtime/xl_runtime.h`](runtime/xl_runtime.h), [`xlc_core/codegen_c.py`](xlc_core/codegen_c.py), [`xlc_core/certs.py`](xlc_core/certs.py), [`tests/test_freivalds_csprng.py`](tests/test_freivalds_csprng.py))**:
  - Default `seed == 0` seeding upgraded from deterministic counter `xl_fv_next_nonce()` to OS CSPRNG (`getrandom` w/ `EINTR` + `/dev/urandom`, `arc4random_buf`, runtime `bcrypt.dll` `BCryptGenRandom` on Windows; fresh entropy mixed on `probe > 0`; deterministic `seed != 0` and 0-import `__wasm__` fallback preserved) across all 6 Freivalds functions in both `xl_runtime.h` and `WASM_JEWELS_EXTENDED`.
  - Added `FREIVALDS_BF16_RECEIPT_SCHEMA`, `build_freivalds_bf16_receipt()`, and `validate_freivalds_bf16_receipt()` in `xlc_core/certs.py` (cross-checked against `bahira/superspear` `eval-gb10-receipt.py@1fc9fed` and `bahira/xeno-algebraic-jewels` `sample_prod_receipt.json@cf66b03`).
  - Added `#if defined(__clang__)` `#pragma STDC FP_CONTRACT OFF` guards inside exact/Kulisch/box/Welford compound blocks (`xl_runtime.h`, `codegen_c.py`, `certs.py`), avoiding GCC `-Werror=unknown-pragmas`.
- **Clean-room `DISK_SVD` quadratic Dinkelbach + exact MMR ([`runtime/xl_quad_mmr.h`](runtime/xl_quad_mmr.h)) & `MoEExpertPager` ([`notebooks/moe_expert_pager.py`](notebooks/moe_expert_pager.py), [`tests/test_quad_mmr_and_moe_pager.py`](tests/test_quad_mmr_and_moe_pager.py))**:
  - `xl_quad_mmr.h` (pure C99/C11, macro-hygiene `-DA..-DW`, `xl_qm_` prefix): scaled cyclic Jacobi SVD `xl_qm_matr_sigma_max` (`r<=32` stack, `33..128` heap, Frobenius fallback `>128`), `xl_qm_quad_index_{build,free}`, `xl_qm_quad_dinkelbach_bb_ex` (with FP32 slack `1.0f+1e-5f`, `1e-5f` and exclusion mask), `xl_qm_mmr_select`, and distinct-item `xl_qm_quad_mmr_topk` (fixing duplicate picks present upstream in `xeno-db` `plato_quad_mmr_topk`, also fixed in `xeno-db@b0f482d`).
  - `MoEExpertPager` + `CompressedExpertStore` (lossless `zlib_bp` byte-plane BF16 default, raw `zlib`, optional `xeno_py.v7`; strict LRU `peak_resident_bytes <= budget_bytes`; async prefetch) + exact dyadic BF16->`F_{2^61-1}` `freivalds_bf16_matvec_m61` with `secrets.randbelow(M61)`.
- Clean-room MIT `Q8H` backend ([`notebooks/models_xl_q8h.py`](notebooks/models_xl_q8h.py), `--dtype q8h --q8-group 64 --q8-cache PATH [--no-vnni] [--omega-lm-head]` in `notebooks/models_xl.py`):
  - Symmetric `int8` weights in the unnormalized block-`FWHT` Walsh-Hadamard basis (incl. tied `embed/lm_head`, folding `1/group` into `f32` per-group scales so runtime butterflies do zero multiplications), `MR=4` blocked `mv_q8h`, Order-B `MR=4 × TB=6` `mm_q8h` (`wtmp` per-4-row unpack), `silu_tpose_batch`, `attention_batch`, and hybrid `LFM2` support.
  - Host-dispatched AVX-512 VNNI (`vpdpbusd`) fast path (`q8h_vnni.h`, opt-out `XL_VNNI=0` / `--no-vnni`, guarded by `__AVX512VNNI__`, zero extra weight bytes by subtracting `dpbusd(v128, w)` once per weight group and reusing across `TB=4` tokens, `_Thread_local` reusable `u8` activation buffers, clean `rem` token/row tails).
  - Atomic SHA-256 verified `.q8h` disk cache (`XLQ8H001`, zero `pickle`, reusable across `name`/`SMAX`, rejects bad magic/truncation/config mismatch/1-bit tamper).
  - Existing `f32`/`bf16` ABIs stay unchanged.
- Pure-XL Order-B tiled batched prefill (`xl_prefill_batched`, `XLModel.prefill(..., batched=True)`) in `notebooks/models_xl.py`: `MR=4 × TB=6` `mm_batch` (`_smax_pad` breaks power-of-2 4K-aliasing strides, e.g. `128 -> 132`, single weight pass across prompt blocks, lazy heap workspace with zero C-stack growth), `@parallel_det` `silu_tpose_batch` (`16×16` unit-stride AVX-512 `xl_vsilu_fast_512` transpose), `@parallel_det` `attention_batch`, hoisted RoPE `inv_freq`, and unit-stride `t`-outer/`d`-inner `vc` accumulation with `exp_fast`/`inv_sum` in `attention()`. Existing `xl_forward`, `xl_prefill_tokens`, and `xl_generate_greedy` ABIs stay unchanged.
- `MR`-row register-blocked `matvec` (`MR=2` BF16, `MR=4` FP32 with exact remainder tail) and SIMD `swiglu_fast` in `MLP_LAYER` for faster `batch=1` decode (`XL FP32 4T`: `52.52 -> 36.33 ms/tok`, `-30.8%`).
- Native `@parallel_det` OpenMP (`--openmp`/`--threads`, `XLModel.set_threads`/`close`) and native `u16` BF16 weight mode (`--dtype bf16`, AVX-512 `_mm512_cvtepu16_epi32` unpack with `f32` activations/KV-cache and bounded-RAM chunked RNE `f32_to_bf16_u16` packer) in `notebooks/models_xl.py`.
- `forward_hidden()` factoring in `notebooks/models_xl.py` so `prefill_tokens()` computes the LM head only once after the prompt loop (`-21.1%` 5-token prefill latency on `Qwen/Qwen2.5-0.5B-Instruct`).
- Unit tests in `tests/test_models_xl_parity.py` (`pytest.importorskip("numpy")`) covering tied-weight detection, prefill LM-head skip, OpenMP `1T == 4T` bit-exact parity, BF16 attention/conv parity, `repetition_penalty=1.0`, chunked BF16 RNE/NaN/inf/overflow edge cases, `test_prefill_batched_parity_and_odd_shapes` (5 cases), `test_q8h_parity_omp_batched_and_hybrid` (`use_vnni=False`, 3 cases), `test_q8h_rejects_bad_group`, `test_q8h_vnni_parity` (odd `V=67` + hybrid `LFM2`, `1T == 4T` bit-exact, `cos > 0.9995` vs pure XL), and `test_q8h_cache_roundtrip_and_tamper` (cross-`SMAX` reuse, config mismatch, 1-bit SHA-256 tamper, truncation).

### Fixed
- `notebooks/models_xl.py`: added missing `from pathlib import Path` (fixes `NameError` on `--q8-cache`), exposed `--omega-lm-head` CLI flag (rejected outside `--dtype q8h`), and changed `--q8-group` default to `None` so loading `--q8-cache` explicitly rejects mismatched `--q8-group` while auto-accepting the cached group when omitted.
- `xl_hist_logsumexp_u8` in `xlc_core/codegen_c.py` (`WASM_PREAMBLE`): added `!codes || !lut256 || n == 0`, `isnan(v)` (`v != v`), and `isinf(m)` guards using `xl_from_bits_f64` (0-import WASM32 parity with `runtime/xl_runtime.h`).
- `xl_freivalds_verify_f32` (`runtime/xl_runtime.h`, `xlc_core/codegen_c.py`): closed `NaN` `rel_tol` / `inf/inf` false-pass bypass (`!(rel_tol >= 0.0f)`, `double` `diff`/`max_d`/`max_ref`, `!(max_d / (max_ref + 1e-6) <= (double)rel_tol)`).
- `SIZE_MAX / sizeof(...)` overflow guards before `malloc` in `runtime/xl_runtime.h` `>512` Freivalds paths (`verify_f32`, `matmul_m61`, `matvec_m61`, `bf16_matvec_m61`, `dist2_m61`).
- `xl_valuation_rbf_ucut` (`runtime/xl_runtime.h:2253`): added missing rounding slack `neg_l * (1.0 + 1e-10)` matching `xlc_core/codegen_c.py:5031`.
- GCC `-Werror=misleading-indentation` in `WASM_PREAMBLE` `xl_box_dot_ub`/`xl_box_abs_lb` and `WASM_JEWELS_EXTENDED` `xl_welford_bucket_f32`.
- `hf_run()` in `notebooks/models_xl.py` now passes `repetition_penalty=1.0` to `hf.generate(..., do_sample=False)`, preventing `generation_config.json` defaults (e.g., `1.1` in `Qwen/Qwen2.5-0.5B-Instruct`) from breaking greedy parity.
- `config_from_state_dict()` in `notebooks/models_xl.py` now checks `_tensors_tied()` when `lm_head.weight` is present in `state_dict` under `transformers 5.x`, saving `519.3 MiB` on `Qwen/Qwen2.5-0.5B-Instruct` (`2403.9 -> 1884.6 MiB` FP32, `942.3 MiB` BF16).

### Verified
- **Direct compiled C-binary 512-token teacher-forced PPL** (`Qwen/Qwen2.5-0.5B-Instruct`, `SMAX=512`, `n_pred=511`, float64 NLL, same `PROSE` passage):
  - `PT FP32 ref`: `PPL=8.7367`.
  - **`XL Q8H-VNNI C 4T`** (`vpdpbusd` binary): **`PPL=8.7335`** (`-0.0032` vs FP32), `top1=505/511` (`98.83%`), `mean_cos=0.9996446`, `min_cos=0.9817528`, `max|d|=2.897e+00`.
  - **`XL Q8H-XL pure 4T`** (`--no-vnni`): **`PPL=8.7331`** (`-0.0036` vs FP32), `top1=504/511` (`98.63%`), `mean_cos=0.9997447`, `min_cos=0.9830418`, `max|d|=2.645e+00`.
- **`Q8HOmegaHead` & opt-in `omega_lm_head`** (`Qwen/Qwen2.5-0.5B-Instruct` `V=151936, D=896`, 4-vCPU Xeon Platinum 8581C, 36 real hidden states):
  - `Q8HOmegaHead` FP32 exact `top-1`/`top-5` (`0/5,469,696` f32 violations, `0/911,616` f64 violations, `36/36` exact): `i8->f32` (`147.22 MiB`): `top-1` **`8.448 ms` (`1.38x`)** (`99.9990%` pruned, `cands=1.56`), `top-5` **`8.123 ms` (`1.44x`)** (`99.9950%` pruned, `cands=7.58`); `VNNI-g64` (`155.33 MiB`): `top-1` **`6.753 ms` (`1.72x`)** (`99.9985%` pruned, `cands=2.33`), `top-5` **`6.448 ms` (`1.80x`)** (`99.9928%` pruned, `cands=10.97`).
  - Opt-in `XLQ8HModel(use_vnni=True, omega_lm_head=True)` (`Split4(bf16)+wq`, `+69.55 MiB`, 21 interleaved A/B runs, `ngen=48`, 4T): `base med=19.439 ms/tok` (`51.44 tok/s`) -> **`omega med=18.699 ms/tok` (`53.48 tok/s`, min `17.938 ms/tok`, `1.040x`, `-0.740 ms/tok`)**, exact argmax match, `96.89%` pruned (`mean=4724.7, min=7, max=67766`). Negative controls rejected: SVD low-rank residual (`2.09%..2.51%`), K-means `C=512` (`0.11%`), Split 1/2/3-bit (`0.00%`/`0.24%`/`50.43%`), Split 4-bit `wlo`-delta (`19.498` vs `19.250 ms/tok`).
- **`xl_quad_mmr.h` & `MoEExpertPager`**:
  - Markowitz `N=16384, D=32, BS=64` (`gcc -O2`, 0 bound violations, exact optimum): `r=8` `DISK_SVD` **`159/768` blocks (`1.902 ms`)** vs `SEP_BALL` `373/768` (`4.193 ms`) vs BF `3.677 ms` (**`2.35x` fewer blocks**; honest negative at `r=33`: `407/512` blocks, `38.308 ms` vs BF `22.959 ms`). `QUAD_MMR4` distinct picks `[10645, 8865, 10679, 7788]` (`red=0.158086 < repeat_red=0.212948`).
  - `MoEExpertPager` (`32` cached `Qwen/Qwen2.5-0.5B-Instruct` BF16 `mlp.gate_proj` tiles `[512,896]`, budget `8` experts = `7,340,032 B`, Top-4 × 48 toks): `zlib_bp` **`20,789,974 B` (`ratio=0.7081` vs `zlib_raw=0.7966`)**, `hit_rate=0.8701`, `100%` bit-exact, `peak=7,340,032/7,340,032 B`, Freivalds M61 1-bit tamper caught.
- `Qwen/Qwen2.5-0.5B-Instruct` on 4-vCPU Intel Xeon Platinum 8581C (CPU-only, `torch 2.16.0+cpu`, `transformers 5.27.1`, `ROUNDS=3` median):
  - **`XL Q8H-VNNI 4T` (`group=64`, `500.8 MiB` = `-46.9%` vs BF16 / `-73.4%` vs FP32, `.q8h` cache `pack=24.16s`, `save=2.52s`, `load(sha256)=2.84s` = `8.5x` faster, `load(no-sha)=2.30s`)**: beats every baseline across all 5 prefill lengths AND decode:
    - Prefill: `P=5`: **`55.44 ms`** (`1.05x` XL BF16 / `2.19x` PT BF16 / `1.93x` PT FP32), `P=16`: **`90.20 ms`** (`1.04x` / `1.43x` / `1.49x`), `P=32`: **`126.77 ms`** (`1.58x` / `1.57x` / `1.70x`), `P=64`: **`207.50 ms`** (`1.20x` / `1.62x` / `1.54x`), `P=128`: **`400.23 ms`** (`1.16x` / `1.31x` / `1.33x`).
    - Decode (`batch=1`, 12 steps): **`19.31 ms/tok` (`51.79 tok/s`, C-loop `19.03 ms/tok` = `52.54 tok/s`)** (`1.68x` `XL Q8H-XL` `32.47 ms`, `1.85x` `XL BF16` `35.67 ms`, `2.92x` `PT BF16` `56.48 ms`, `3.28x` `PT FP32` `63.33 ms`).
    - Parity: `P=5`: `max|d|=5.499e-01`, `cos=0.999621650`, `argmax=True`, `13/13` greedy exact; `P=128`: `max|d|=6.335e-01`, `cos=0.999513864`, `argmax=True` (direct C-binary 512-tok `PPL=8.7335` vs FP32 `8.7367`; earlier Python `f16`-scale `A8` emulation `8.745`).
  - **`XL Q8H-XL 4T` (pure XL, `--no-vnni`, `500.8 MiB`)**: exact `PPL = 8.733` (`-0.004` vs `FP32` `8.737`), `cos=0.999708428`, `13/13` greedy exact, decode `32.47 ms/tok` (same run; `25.33 ms/tok` in earlier quieter run). (512-tok PPL ablation: `Q8_G128+A8+FWHT-128` keeps `g13=True` vs `no-FWHT` `g13=False`; `Q4_G64+FWHT-128` cuts `dPPL` `+1.634 -> +1.080` but `g13=False`; uncalibrated `Q2-H8-FWHT128` without `EQ` collapses to `PPL=91438.062`.)
  - **`XL BF16 4T`** (`942.3 MiB`, `cos=1.000000000`, `13/13` greedy exact, `max |xl - hf| = 2.289e-05` at `P=5` / `3.147e-05` at `P=128`, vs PyTorch BF16 `max|d|=4.203e-01`, `cos=0.999733250`, `greedy13=False`): decode `35.67 ms/tok` (`28.04 tok/s`), prefill `58.12/93.79/200.47/248.93/465.63 ms` (`P=5..128`; earlier run: `29.82 ms/tok`, `409.02 ms` at `P=128`).

## [2.1.0] - 2026-12-28

### Added
- **SIMD Turbo Boost & `TOP_10` #1/#2 (`xlc_core/codegen_c.py`, `runtime/xl_runtime.h`)**:
  - Branchless vectorized fast-math transcendentals (`xl_vexp_fast_*`, `xl_vtanh_fast_*`, `xl_vsigmoid_fast_*`, `xl_vsilu_fast_*`, `xl_vgelu_fast_*`) across AVX-512, AVX2, NEON, and WASM32 SIMD128 (`XL_SIMD_FN`, zero `-Wunused-function`), plus fused store-and-sum (`out[i]=e; s+=e`).
  - Compound stores (`-=`, `*=`, `/=`), non-zero loop starts (`start != 0`), single-var `argmax_f32` (`if a[i] > a[bi]`), `max/fmax/min/fmin` reductions, loop-invariant `Index` broadcast, in-register horizontal reductions (`_mm512_reduce_*`, `xl_vh*_256`, `xl_vh*`, `xl_vh*_wasm128`), clamped `i8` wraparound elision, aligned `@align(64)` loads/stores, 4-way FMA `@parallel_det` accumulators, Cody-Waite `xl_exp_fast`, 2-way FMA `xl_freivalds_verify_f32`, and AVX-512/AVX2 `xl_box_dot_ub`/`xl_box_abs_lb`.
  - Full `f64` SIMD (`VLANES_F64`), `f32<->f64` widening/narrowing, `i8->f32`, `u32>>`, `madd_epi16` (`i8*i8`), and bit-exact RNE `bf16` pack `u16`. Explicit SIMD on `bench/kernels.xl` rises from `46/79` -> **`67/79` direct / `70/79` direct+transitive** (`76/79` wins vs `-O2`, geomean `6.36x`, `0` parity/special-value fails).
- **GPU parallelizer & affine disjointness (`xlc_core/ir.py`, `xlc_gpu.py`, `tools/reduce2pass.{cu,wgsl}`)**:
  - Sound affine disjointness restoring `xeno_bf16_pack_unpack_f32` (`52/63` CUDA parallel) and `rope_half_f32` while keeping `racy_shift` and `out[i,0];out[1,i]` serial.
  - Uniform top-level early-return `if n == 0 { return }` guard unblocking `5/5` `lib/{nn,quant}.xl` kernels, `max/min` and fused store+sum reductions, WGSL `ptr<function>`/inlined helpers (`11->5` `bench/kernels.xl` failures), write-only H->D `cudaMemcpy` skip, dynamic `blocks`, `-I`/`include_dirs` forwarding, `auto_2pass` symbol namespacing, CUDA `xl_clamp` overloads (`f64`/`u32`/`i64`/`u64`/`usize`), `cudaGraphDestroy` cleanup, and `*_ws` Freivalds (`dim > 512`).
- **Native `xlc fmt`, `xlc bench`, `xlc test`, `Parser.parse_all()`, & array `@prop` (`xlc_core/{fmt,bench,cli,parser,checker,propcheck}.py`, `xlc.py`)**:
  - Canonical comment/string-safe `xlc fmt` (`--check`/`--diff`/`--write`), 64B-aligned `CLOCK_MONOTONIC` `xlc bench` emitting signed `xlc.bench.v1` receipts, and `xlc test` with `-I`/`--cert-*`/`--bounds-check`/detected `cc`.
  - `Parser.parse_all()` multi-error recovery, searched-paths missing-import diagnostics, self-import forwarding-shim skip (preserving solo cycles), `--target all` WGSL `stderr` warning, and static/dynamic array `@prop` testing with SIMD-tail-stratified generation + 2-stage shrinking.
- **Safe JS WASM bindings, `xlc.jit(Path)`, & signed receipts (`xlc_core/{bindings,jit,facts,certs}.py`, `docs/receipts/*.json`)**:
  - `xl_wasm_reset()` live-view snapshot (`alloc`/`reset`/`view`), 2D nested/flat JS shape inference, `BigInt` `i64`/`u64`, `_written_array_params` readback gating, `bool` tuple return, `%.17g`/`%llu` in `xlc run`, strict `_bind_array` validation, and `xlc.jit(Path)` with recursive import/runtime/`cc`/cert cache hashing + atomic `os.replace`.
  - `certs.py` preserves `kernel-forge` content-addressed `sha256` after Ed25519 signing (`xl-cert-v1:`), allowlists `kernelforge.bernstein_cert/1.0`, widens WGSL `f32` `sup_bound`, and signs `docs/receipts/*.json` (`receipt_sha256` verified by `xeno-audit-cli --verify-receipt`).
- **LSP Phase 2 & VS Code (`xl_lsp.py`, `editors/vscode/`)**:
  - UTF-16 delta `semanticTokens/full`, `inlayHint`, `foldingRange`, `workspace/symbol` (`<=256` files), in-scope param/local completion, `references`, `prepareRename`/`rename`, `signatureHelp`, `formatting` (`xlc_core.fmt`), `codeAction`, `119/119` `_BUILTIN_DOCS`, `name_line`/`name_col`, `shutdown_seen` rc `1`, `-32601`, `--help`/`--version`, `.vscodeignore`, `vscode-languageclient`, and `17/17` + `119/119` TextMate parity.
- **Stdlib, promoted runtime kernels, & live Jewels WASM (`lib/*.xl`, `examples/nn_quant_demo.xl`, `docs/playground.html`, `docs/assets/xl_unified.wasm`)**:
  - Added `lib/nn.xl` (`5,981 B` 0-import WASM) & `lib/quant.xl` (`3,602 B` 0-import WASM, bit-exact 65,536 `f16` unpack), promoted `{persistent_engine,loop_runtime,specializer_gates,dflash_tree,xvm6_xolap_kernels}.xl` from `tests/` into `lib/` (with 1-line `tests/` shims), added dynamic `xeno`/`xpv4` exports, 4 `lib/autodiff.xl` ops (`OP_ADD_ROW`, `OP_SCALE`, `OP_RMSNORM`, `OP_CROSS_ENTROPY`), `xlc_core/py.typed`, complete `xlc_core.__all__`, `tests/test_examples_smoke.py`, and `tests/test_dx_parity.py`.
  - Rebuilt 0-import `docs/assets/xl_unified.wasm` (`16,822 B`, `imports: 0`, `has_simd128: true`, 14 exports) with Card 5 live Algebraic Jewels (`Kulisch92`, `RBF 0-FN`, `M61 Freivalds 1-bit tamper catch`) and generic/`struct`/`view1d<T>` Studio parser fixes.
- **Freestanding WASM32 math parity (`xlc_core/codegen_c.py`) & `runtime/xl_runtime.h`**:
  - Added `atan`, `atan2`, `asin`, `acos`, `sinh`, `cosh`, `expm1`, `log1p`, `erfc`, `copysign`, `huber`, `smoothstep`, `smootherstep`, `lorentz`, `abs`, `xl_freivalds_verify_f32`, signed/NaN-safe `pow`, full double-precision `f64` math, `xl_clamp_u64` + C++17/C99 overloads, `isfinite`, and UB-free `xl_exp_fast`.
  - Verified **`408 passed, 1 skipped, 30 subtests passed`** (`XL_REQUIRE_WASM=1 pytest -q`), `shift_left.py` `errors=0 warnings=0`, `ecosystem_parity.py` `errors=0`, `W2_C_SANITIZERS_7_OF_7_PASS`, and `W2_CHROME_PLAYGROUND_5CARDS_OK`.

## [2.0.0] - 2026-12-28

### Added
- **Modular `xlc_core/` architecture + thin `xlc.py` v2.0.0 façade**: extracted `xlc_core/{paths,ed25519,ast_nodes,lexer,parser,ir,checker,codegen_c,bindings,cli}.py` alongside updated `xlc_core/{certs,wasm,superspear,__init__}.py`, re-exporting all legacy `xlc` symbols (`load_modules` searches file dir -> `include_dirs` -> `find_lib_dir()`).
- **Dynamic tensor shapes & 1-command CLI (`xlc_core/cli.py`, `xlc_core/bindings.py`, [`docs/CLI.md`](docs/CLI.md))**:
  - Support for dynamically shaped parameters (`f32[n]`, `f32[m, n]`) across C99, WASM32 SIMD128, and CUDA.
  - Subcommands: `xlc build --target python|js|c` (zero-dependency `ctypes` `.py` wrapper + `.so`/`.h` or 0-import `.wasm` + browser-safe `.mjs`/`.d.ts` exporting `loadModule` with dynamic `await import('node:fs/promises')` and `skipped_exports` `stderr` warning), `xlc run [--fn NAME -- ...]`, `xlc check`, `xlc info`, and `xlc cert` (`--cert-pubkey`, `--require-cert-sig`), plus `--line-directives` (`#line` emission).
- **In-process JIT & editor tooling (`xlc_core/jit.py`, `editors/vscode/`)**:
  - `xlc.jit` / `compile_and_load` supporting module, single-function, and `@xlc.jit` docstring-decorator modes with SHA-256 disk/in-process cache in `$TMPDIR/xl_jit_cache`.
  - VS Code extension scaffold (`editors/vscode/{package.json,language-configuration.json,syntaxes/xl.tmLanguage.json,extension.js,README.md}`) wired to `xl_lsp.py`.
- **Signed facts receipts, fine-grained capabilities & property shrinking (`xlc_core/{facts,propcheck}.py`, PR #60 `e00793b`)** preserved inside modular `xlc_core/`:
  - `--facts` emitting canonical SHA-256 signed `xlc.facts.v1` JSON receipts (compatible with `xeno-audit-cli --verify-receipt`) across C99, WASM32, CUDA, and WGSL.
  - `@no_alloc` and `@no_io` transitive capability enforcement (`Checker._check_capabilities`, `fn_effects`), capability comments, and manifest flags.
  - `@prop` scalar predicates and `--check-props [--prop-runs N] [--prop-seed S] [--prop-json PATH]` with deterministic counterexample shrinking (`xlc.propcheck.v1`).
- **Clean-room Algebraic Jewels (Parts 1 & 2) from `bahira/xeno-algebraic-jewels` (MIT)** in `runtime/xl_runtime.h` and `xlc_core/{ast_nodes,checker,codegen_c}.py` + `xlc_gpu.py` + `xl_lsp.py`:
  - Mersenne-61 exact arithmetic (`XL_MERSENNE61`, `xl_mul64_to_128`, `xl_add/sub/mul_m61`, `xl_i64_to_m61`, `xl_bf16_to_m61`, exact dyadic homomorphism `xl_bf16_dyadic_to_m61`, `freivalds_matmul_m61`, `freivalds_matvec_m61`, `freivalds_bf16_matvec_m61`, `O(nx+nw)` `freivalds_conv1d_m61`, `O((nq+nk)*dim+nq*nk)` `freivalds_dist2_m61`).
  - Exact zero-malloc superaccumulators: `kulisch92_dot_f64` (92x48-bit limbs, 0 ULP), `kulisch32_dot_f32` (16x48-bit limbs, 0 ULP, `f32` return), `xl_welford_bucket_f32/mean/var` (`welford_mean_f32`, `welford_var_f32`).
  - 0-mul IEEE-754 order-preserving Valuation RBF prefilter (`valuation_rbf_ucut`, `valuation_rbf_keep_f32`), sign-safe/box bounds (`up_signsafe`, `down_signsafe`, `box_dot_ub`, `box_abs_lb`), and 256-bin histogram thermodynamic Log-Sum-Exp (`hist_logsumexp_u8`).
  - Lazy freestanding `WASM_JEWELS_EXTENDED` (zero libc/malloc/`__multi3`, arena scratch for dims `> 512`) and lazy `_CUDA_JEWELS_EXTENDED` (`__device__ __forceinline__`, stack `<= 512`), emitted only when referenced; WGSL `xl_valuation_rbf_ucut` `+ 2u` SFU pad + `xl_up/down_signsafe`.
- **GPU backend v2.0 (`xlc_core/ir.py`, `xlc_gpu.py`)**:
  - Upgraded `LoopAnalyzer` (`fn_written_param_indices`, excludes loop-local array writes, disjoint-slice helper call tracking, `private_arrays`, `is_parallel_safe_outer`) lifting `bench/kernels.xl` void parallelism from **`21/63` -> `52/63`** (5 inherently serial kernels kept safely serial; `fp8_quant_f32` verified race-free behind reduction barrier).
  - Flattened 2D grid-stride (`elementwise_2d` with `if (_nc > 0u)` guard), hoisted top-level scratch arrays (`attention_f32`), non-zero reduction init (WGSL + CUDA), non-pow2 `blockDim.x` tree reduction, `@warp_reduce(16)` multi-warp folding + `__activemask()` guard, monomorphized generics emitted before callers, WGSL structs + scalar helpers + runtime-sized `array<T>` storage + clean `u32` indexing, CUDA dynamic-shape launchers, `auto_2pass` / `--auto-2pass`, `--skip-non-void` (`63` CUDA kernels emitted for `bench/kernels.xl`), strict CLI cert check (`require_certs=True`).
- **Cryptographic Ed25519 + exact-rational Bernstein certs (`xlc_core/ed25519.py`, `xlc_core/certs.py`, `examples/bench_certified_risk.py`)**:
  - RFC 8032 Ed25519 signing & verification (`Test 1` / `Test 2` vectors verified), strict `require_signature` / `expected_pubkey` checks, canonical `sha256` idempotency, WGSL NaN propagation guard (`if (x != x) { return x; }`).
  - Clean-room exact-rational `Fraction` Bernstein hull certifier (`_bernoulli_even`, `_tanh_series`, adaptive `_tanh_terms_for`, `_bernstein_hull`, upward-rounded `_ceil_fraction`) for `tanh` on `[-1.5, 1.5]` degree 15 (`sup_bound = 1.5341400000000005e-06`, `sha256 = 0934835e7ac40cc94d431d3f701ca5ab0c9e991045a9bc9414daab118f498fb1`).
- **`xl_lsp.py` v3 & XL v2.0 Studio playground (`docs/playground.html`)**:
  - `Checker.check_all()` multi-diagnostics, imported-error line mapping, RFC 8089 `file://` URI handling, `lib/` include discovery, `.` field completion for structs and generic/typed `view1d`/`view2d`, v2.0 + PR #60 (`@no_alloc`, `@no_io`, `@prop`) docs.
  - Zero-CDN editable `<textarea>` Studio with 5 presets, live JS lexer/parser/checker/preview (C99/WASM32/CUDA 2D/WGSL), and 4 live WASM32 SIMD128 runner buttons backed by rebuilt `docs/assets/xl_unified.wasm` (`8,638 B`, `imports: 0`, `has_simd128: true`).
- **CI workflows hardened (`.github/workflows/{ci,gpu-codegen,sanitizers}.yml`)**: wheel smoke covers `xlc info`/`build`/`run`/`xlc.jit`, `wasm32-simd128` and `v2.0 Integrity Suite` cover all `test_v20_*.py` + `test_facts_and_capabilities.py` + `test_certified_risk_demo.py`, `gpu-codegen.yml` adds v2.0 `nvcc` compile checks (`--skip-non-void`) + `wgsl-validate` (`naga-cli` on `webgpu_bench.xl`, `webgpu_demo.xl`, and `v20_wgsl.xl`), and `sanitizers.yml` removes `-Wno-parentheses-equality` from Clang `Plato's Key`.
- **New v2.0 test suites**: `tests/test_v20_algebraic_jewels.py`, `tests/test_v20_dynamic_shapes_and_build.py`, `tests/test_v20_gpu_2d_and_reductions.py`, `tests/test_v20_soundness_and_security.py`, `tests/test_v20_gap_closure.py`, `tests/test_certified_risk_demo.py`, and extended `tests/test_lsp.py` + `tests/test_runtime.c` (plus PR #60's `tests/test_facts_and_capabilities.py`).

### Fixed
- Overflow checks in `lib/tensor.xl:40` and `lib/autodiff.xl:64` (`if (rows > 0 && cols > TCAP / rows)`), plus overflow-safe `xl_view2d_{f32,f64}_subview` and `xl_bounds_check` in `runtime/xl_runtime.h`.
- Atomic Freivalds counters (`xl_freivalds_passed/failed/last_ok/nonce`) with nonce mixed into SplitMix64 seed and `malloc` fallback for dims `> 512`.
- UB-free 48-bit limb split in `xl_k_add_u128_at` (`runtime/xl_runtime.h`), eliminating shift-by-64 UB under GCC ASan+UBSan.
- `wasm-ld-18: undefined symbol: __multi3` in `WASM_PREAMBLE` `xl_mul_m61` replaced by portable 32-bit split multiply.
- WASM `xl_valuation_rbf_ucut` tightened with `xl_log_d((double)tau)` + `neg_l * (1.0 + 1e-10)` + upward rounding (**0/10,000 false negatives** in Node 22).
- CUDA `xl_popcount` helper added and non-export device helpers emitted as `static __device__` (without `__forceinline__`) with forward declarations, fixing `bench/kernels.xl --skip-non-void` (`ev_med5blocks` <-> `ev_sel` recursion).
- WGSL `_wgsl_index_parts` recursively flattens chained `out[i][j]` indexing into linear offsets instead of emitting invalid `][`.
- Fixed YAML heredoc indentation and WGSL `f64` input (`tests/unified_primitives.xl` -> `tools/webgpu_bench.xl`) in `.github/workflows/gpu-codegen.yml`.
- Stripped one balanced outer `(...)` pair in `Codegen._cond_expr` (`If`/`While`/`gen_else_if`), eliminating Clang `-Wparentheses-equality` across all 79 kernels of `bench/kernels.xl`.
- Eliminated single-letter uppercase macro collisions (`A/B/C/Q/K/D/W/L/U/E` -> `mat_c/mat_a/mat_b`, `w_bf16`, `q_mat/k_mat/d_mat`, `lo_box/hi_box`, `msb_bit/exp_val`) across v2.0 helpers in `runtime/xl_runtime.h`, `xlc_core/codegen_c.py`, and `xlc_gpu.py` (fixes `-DD=<int>` collisions in `test_gpt_forward.py` and `test_llama_tiny1m_prefill.py`).
- `xlc_core/bindings.py`: handled scalar params after defaulted array params, fixed nested quote `SyntaxError`, and removed top-level static `node:fs/promises` import from `.mjs` wrapper.
- `xlc_core/cli.py`: split `--` before `argparse.parse_args` so `argparse.REMAINDER` does not swallow `--fn`.
- `xlc_core/certs.py`: added `if (x != x) { return x; }` NaN guard in `emit_cert_wgsl`.
- `xl_lsp.py`: regex struct fallback for half-typed buffers and generic `view1d`/`view2d` keys in `_VIEW_FIELDS`.
- `runtime/xl_v04_bucket_xpv4.h` untouched (3-way MD5 `10b5527a6e657bc328ccb3bf6296fcba`, ABI `0x00040101u`).

### Verified (2026-12-28)
- `XL_REQUIRE_WASM=1 pytest -q`: **`275 passed, 1 skipped, 30 subtests passed`**.
- `tests/test_xlc.py`: **`65/65 OK`** (`10.822s`); `tests/test_facts_and_capabilities.py`: **`7/7 OK`** (`1.357s`); `bench/verify_codex.py`: **`31/31 PASS`**.
- `bench/run_bench.py --trials 3 --rounds 1 --no-native` (Linux x86_64, GCC 13.3): **`0/79` parity fails, `0/50` special fails**, `74/79 (5.47x)` vs C `-O2`, `54/79 (2.31x)` vs C equal-flags, `64/79 (2.50x)` vs C++, `1/3 (1.15x)` vs asm subset.
- `examples/bench_certified_risk.py --write-receipt`: **`PASS`**, `sup_bound = 1.5341400000000005e-06`, `1024/1024` parity, `xl_kulisch_result = 126.0` (`err = 0.0`), `python = 1570.67 us`, `xl_c99 = 20.63 us` (**`76.1x`**), `49,645,115 rows/s`, `wasm_bin_bytes = 2208`, `imports = 0`.
- `tools/verify_suite.py`: **`PASS`** (`hot_path_heap_allocs = 0`, `wasm_bin_imports = 0`).
- `notebooks/models_xl.py --self-test`: 6/6 models PASS (worst `3.776e-08` on `wide-gqa`); `examples/tiny_gpt_infer.py`: PASS.
- All 19 `.github/workflows/*.yml` `YAML OK` + `bash -n OK` (`gpu-codegen.yml`); mock `g++ -std=c++17 -fsyntax-only` PASS (`rc=0`) on `v20_gpu`, `kernels_v20` (`bench/kernels.xl --skip-non-void`), `unified_primitives`, `fitq2_dp4a`; WGSL `bench`, `demo`, `v20_wgsl` emit zero `][`.
- C sanitizers (`-std=c11 -O2 -Wall -Wextra -Werror`): all 6 GCC ASan+UBSan (`-fno-sanitize-recover=all`) and all 6 Clang `-Werror` builds PASS (**no `-Wno-parentheses-equality`**).
- Header macro-hygiene check (`#include "xl_runtime.h"`): PASS under GCC `-DA=1 -DB=2 -DC=3 -DD=64 -DK=6 -DQ=8 -DU=9 -DW=10` and Clang `-DC=3 -DD=64 -DK=6 -DQ=8 -DU=9 -DW=10` (note: pre-existing `xl_bucket_acc_value` uses `L`/`E`; Clang `avx512fp16intrin.h` uses `A`/`B`).
- Isolated wheel (`xl_lang-2.0.0-py3-none-any.whl`) + venv smoke: `xlc info` (`2.0.0`), `xlc build --target python`, `xlc run`, `--facts` + `--check-props`, `xlc.jit`, and `xl-lsp` PASS.

## [1.8.0] - 2026-12-25

### Added
- **Auto host SIMD activation & `xlc.default_c_flags()`**: `default_simd_flags()` now auto-enables `-mavx512f -mavx512dq -mavx512vl -mavx512bw` on capable Linux x86_64 CPUs (overrides: `XL_AVX512=0`, `XL_AVX2=0`); new `default_c_flags(fast_math=False, openmp=False)` centralizes `-O3 -fno-math-errno -fopenmp-simd` (plus `-ffast-math -fno-finite-math-only` when `fast_math=True`).
- **Explicit vector FMA/FMSUB/FNMADD/sqrt/min/max**: added `xl_vfmadd_ps_256` / `xl_vfmsub_ps_256` / `xl_vfnmadd_ps_256` (AVX2), `xl_vfmadd_f32` / `xl_vfmsub_f32` / `xl_vfnmadd_f32` / `xl_vsqrt_f32` (NEON), `Codegen.vfma`/`vfmsub`/`vfnmadd`, FMA fusion in `vexpr(Bin)` (with isolated `sub_pre`/`sub_luts`), `vplan` scalar sum reductions (`fma_ab`), and non-streaming `f32` `Index += a * b`, plus vector lowering for `fma`, `sqrt`, `fmin`/`min`, and `fmax`/`max` across AVX-512F, AVX2, NEON, and WASM128.
- **4-way multi-accumulator unrolling for single `sum`/`max` reductions** (`gen_vec_for`, `emit_plan`, `_emit_shard_f32_sum`): keeps multi-sum reductions unrolled 1x (`test_v16_ternary_multisum.py` invariants intact), skips ISAs wider than `const_end`, caps unroll to `const_end // VLANES[isa]`, and guards dynamic `_vu` accumulators/merges behind `if (_vns > 0)`.
- **Pure-XL batch hot loops (zero per-item FFI crossings)**:
  - `notebooks/models_xl.py`: `rope_sincos` precomputed once per token + `@export prefill_tokens` and `@export generate_greedy` (`smollm2-30` worst error improved `2.580e-08 -> 1.755e-08`).
  - `tests/persistent_engine.xl` + `tools/persistent_runner.py`: `@export persistent_tournament_best_i32` + reusable ctypes scratch buffers (`1000x8`: **`24.406 -> 7.045 ms`**, **`3.46x`** faster).
  - `tests/loop_runtime.xl` + `tools/loop_autotuner.py`: `@export loop_depth_prefix_all_i32` (NaN-safe, zero `-Werror` warnings) & `@export loop_pdl_exclusive_all_f64` wired into `PDLCriticalPathProfiler.analyze()` + reusable buffers (`depth_prefix 1000x8`: **`84.980 -> 17.205 ms`**, **`4.94x`** faster; `pdl_exclusive 1000x32`: **`433.797 -> 15.878 ms`**, **`27.32x`** faster).
  - `lib/xeno.xl`: cached `bfs: u32[B]` in `xeno_pack` to halve redundant `bf16_rne` calls (`262k` encode `2.492 -> 2.294 ms`, decode `0.804 -> 0.705 ms`).
- **CUDA backend max-perf (`xlc_gpu.py`)**: `__CUDA_ARCH__`-guarded SFU intrinsics (`__expf`, `__logf`, `__fdividef`) and warp-shuffle final-32-lane reduction tail (`__shfl_down_sync(0xffffffffu, _wval, _off)` with temporary `_wother` preventing double-shuffle UB on integer min/max) for `blockDim.x >= 32u`.
- **WASM32 `-mbulk-memory -fno-math-errno`**: enabled in `compile_wasm_binary` and `tools/verify_suite.py`; rebuilt `docs/assets/xl_unified.wasm` (`6,555 B`, `imports=0`, Node 22 PASS, `axpy_max_err=2.38e-7`) and regenerated `docs/receipts/blood_synergies_proof.json` (`PASS`, `hot_path_heap_allocs=0`).
- **Repo-wide compiler flag activation**: `default_c_flags(fast_math=False)` in `models_xl.py`, `lib/{xenopy.py,xpv4py.py,build_libxl.py}` (source+flags SHA-256 cache keys), `tools/{persistent_runner.py,loop_autotuner.py,state_gated_specializer.py}`, `examples/{build.py,tiny_gpt_infer.py,hf_tiny1m.py}`; `default_c_flags(fast_math=True)` in `bench/run_bench.py` and `tools/webgpu_sweep.py`; `-O3 *default_simd_flags()` in `tools/verify_suite.py`.
- Added `tests/test_v18_max_perf.py` (**237 passed, 1 skipped** in `XL_REQUIRE_WASM=1 pytest -q tests -rs`).

### Fixed & Measured Trade-Offs
- Fixed x86 `fmin`/`min`/`fmax`/`max` NaN operand order when `arg0` is a literal (`max(0.0, NaN) -> 0.0`, fixing `gemm_bias_relu_f32[special]`).
- Added `silu_f32` to `SPECIAL_FINITE` in `bench/run_bench.py` (matches `gelu_f32` finite-input contract under clamped `xl_exp_fast(+inf)`).
- Added `-fno-finite-math-only` to `default_c_flags(fast_math=True)` to eliminate glibc 2.39 AVX-512 finite-only libmvec drift on `rope_f32` / `rope_backward_f32` (**0/79 parity failures, 0/50 special-value failures**).
- **Measured 79-kernel `bench/run_bench.py` (Xeon 2.0 GHz AVX-512, GCC 13.3, `--trials 3 --rounds 1 --no-native`)**: `vs C equal flags` `46/79 (1.63x) -> 55/79 (2.56x)`, `vs C++` `47/79 (1.59x) -> 60/79 (2.59x)`, `vs asm subset` `2/3 (0.99x) -> 3/3 (1.45x)`, `vs C -O2` `76/79 (5.67x) -> 72/79 (5.67x)`; `dot_f32` `7.66 -> 3.39 us` (`2.01x` vs AVX2 asm), `dot(4096)` microbench `1.673 -> 1.259 us` (`1.33x`), `gemm_f32` `129.9 -> 98.3 us` (`1.32x`), `silu_f32` `34.8 -> 23.0 us` (`1.52x`).
- **Honest trade-offs**: `-fno-finite-math-only` disables glibc AVX-512 libmvec on `expf`/`cosf`/`sinf` calls (`softmax_scaling_large_f32` `334.7 -> 693.5 us`, `rope_f32` `18.4 -> 57.1 us` vs `v1.7.0` `-ffast-math` baseline), while on this 2.0 GHz Xeon VM `XL_AVX512=0` measured faster on small/medium Transformer shapes (`med-4L`: `1.149 ms` AVX2 vs `1.376 ms` AVX-512F; `smollm2-30` prefill: `1.022 -> 1.080 ms`).

## [1.7.0] - 2026-12-25

### Added
- `xlc_core/` modular package (`wasm.py`, `certs.py`, `superspear.py`) packaged alongside `xlc`, `xlc_gpu`, and `xl_lsp` with zero breaking changes.
- Cryptographic `@certified("name")` & `cert_eval("name", x)` (`xlc_core/certs.py`): enforces exact `kernel-forge` canonical SHA-256 verification (1-bit tamper rejection), rejects missing `--cert-json` in CLI, supports repeatable `--cert-json`, scopes manifest `certified` metadata strictly to `@certified` functions, and emits Horner polynomial evaluators across C99, WASM32, CUDA, and WGSL (all 6 hulls: `exp`, `erf`, `log1p`, `sqrt1p`, `tanh`, `gelu`).
- First-class dynamic strided tensor views (`view1d<f32|f64>`, `view2d<f32|f64>`) in parser/checker/codegen, `runtime/xl_runtime.h`, and freestanding WASM32 (`view1d_make/slice/get/set`, `view2d_make/transpose/subview/get/set`, `.len/.stride/.rows/.cols/.row_stride/.col_stride`, `#43`).
- `superspear -> xeno-lang` auto-lowering bridge (`bahira/xeno#73` / SSS #7): `xlc --from-superspear [--spear-fast] [--spear-n N] [--emit-xl path]` lowering `superspear` ledger/AST JSON with structural CSE across C99, WASM32, CUDA, and WGSL.
- FITQ 2.0 / EXL3 support: `@packed("fitq2"|"exl3")`, `dp4a_s8`, `dp4a_u8s8` (CUDA `__dp4a` on `sm_61+` + zero-UB C99/WASM/WGSL), and `fitq2_hash_u32` (frozen `FITQ2_K0`/`FITQ2_K1` constants from `bahira/xeno`).
- `xl_lsp.py` v2: multi-file `import` diagnostics for unsaved buffers, `textDocument/hover`, `textDocument/completion` (`@` attributes, types, builtins, symbols), `textDocument/definition`, and `textDocument/documentSymbol`.
- Live zero-import WASM32 SIMD128 Playground (`docs/playground.html` + `docs/assets/xl_unified.wasm`).
- Consolidated post-`v1.6.0` additions: `@pure`/`@soa` attributes, BMC/shrinker/SimDisk/zero-alloc proof suite (`tools/verify_suite.py`, `c9e083f`), universal DGX Spark / Colab T4 suite & notebook (`928045e`), `@packed`/`@warp_reduce`/`@kulisch`/CUDA Graphs/`wasm32 -msimd128` (`c759220`), 2-pass cross-block `sum/prod/max/min` reductions (`#38`), `XVM v6`/XOLAP/B243 kernels (`7122081`), cross-ecosystem synergy bench (`8817221`).

### Fixed
- `tools/verify_suite.py`: fixed latent `TypeError: object of type 'int' has no len()` on `info["imports"]` once `wasm-ld` is installed; regenerated `docs/receipts/blood_synergies_proof.json` with `wasm_bin_checked: true`.
- `notebooks/models_xl.py`: accumulated `rmsnorm`/`rmsnorm_hd` variance in `f64` and used exact `exp()` in attention/SwiGLU to eliminate multi-layer drift; added `smollm2-30` 30-layer GQA self-test (T4 hardware re-run for `#36` still pending).
- CI hardening (`.github/workflows/ci.yml`, `gpu-codegen.yml`, `publish.yml`): replaced static test loop with full `pytest -q tests` covering 100% of test suites, added dedicated `wasm32-simd128` CI gate (`clang` + `lld` + Node 22 + `XL_REQUIRE_WASM=1`), upgraded CUDA codegen CI to `nvidia/cuda:13.0.0-devel-ubuntu24.04` (`sm_75/80/90/121` + `compute_121` PTX), added `numpy`/`wasm-ld` skip guards for minimal local environments.
- Synced `REPO_MANIFEST.json`, `README.md`, `docs/index.html`, and `xlc.__version__` to `1.7.0`.

## [1.6.0] - 2026-12-24

### Added & Fixed
- `ci` (`dc8b7f6`): integrated `xeno-ci-guardian` for automated verification.
- `xlc.py` (`b89e348`, PR #53): **v1.6.0** AVX-512F codegen, `vpternlogd`, `@spear_fast`, `@parallel_det`, `@verify_freivalds`, Ternary SIMD (`_mm512_mask_mov_ps`), and multi-sum reductions.
- `tests/loop_runtime.xl`, `tools/loop_autotuner.py`, `tests/test_loop_runtime.py` (`7b77e49`): added 6 `@export` native XL looped-LLM kernels (`loop_depth_prefix_active_i32`, `loop_state_ckpt_rows_i64`, `loop_depth_head_choose_i32`, `loop_curriculum_prob_f64`, `loop_rank_override_i32`, `loop_pdl_exclusive_us_f64`), DP-synchronized SHA-256 `DepthPolicy` classes, `probe_hardware`, ABI `0x00040101u` `AutotuneCache`, `PDLCriticalPathProfiler`, and `ScaleRLTConsistencyGate`. `38/38` pytest PASS, Shift-Left `errors=0 warnings=0`, CI `50974691572`, sanitizers `50974691608`, Shift-Left Gate `50974692105`, Auto-Improve `50974691751` green.
- `tests/specializer_gates.xl`, `tools/state_gated_specializer.py`, `tests/test_state_gated_specializer.py` (`c63975a`): added 4 `@export` native XL Model Specializer governance kernels, `StateGatedPipeline`, `EvidenceGroundingAuditor`, `BaselineRetentionGate`, `check_entity_disjoint`, and 3-persona `AdversarialPersonaHarness` (`17/17` attacks blocked). `26/26` pytest PASS, Shift-Left `errors=0 warnings=0`, CI `50966555781`, sanitizers `50966555821`, Shift-Left Gate `50966556151`, Auto-Improve `50966555840` green.
- `xlc.py`, `tests/persistent_engine.xl`, `tools/persistent_runner.py`, `tests/test_persistent_mode.py`, `docs/PERSISTENT_MODE_AND_XVM_MAP.md` (`1c4db0b`): added first-class `@persistent(deadline_s)` compiler attribute (C99 `#define` + JSON manifest), upgraded to 10 exported native XL Persistent Mode v2.0 kernels, added `XVMPersistentArena` (`XVM v5` `zlib` cold slabs + `SHA-256` restore + bounded hot RAM), `ParetoFrontierArchive`, exhaustive `FalsifierOracle`, isolated speculative branch tournament, horizon guard, plateau restart temperature, and `SHA-256` hash-chained JSONL WAL (`verify_wal_chain`). `80/80` pytest PASS (`12` `test_persistent_mode`, `65` `test_xlc`, `3` `test_dflash_tree`), Shift-Left `errors=0`, CI `50963210131` & sanitizers `50963210061` green.
- `tests/persistent_engine.xl`, `tools/persistent_runner.py`, `tests/test_persistent_mode.py` (`9d153e1`): initial native XL deadline-driven Persistent Mode engine (6 kernels + JSONL WAL resume).
- `tests/dflash_tree.xl`, `tests/dflash_tree.py` (`82ddf07`): XL ancestor-masked tree attention and hybrid depthwise causal conv DFlash2 kernels.
- `xlc.py`, `tests/test_simd_codegen.py`: added general `u16 -> f32` BF16 bit-unpack vectorization (`from_bits_f32(u32(in[i]) << 16)`, `bf16_unpack_f32` **1.00x** equal flags / **5.69x** vs native) on top of pure `u8 -> f32` stack-LUT hoisting (`fp8_dequant_f32` **30.46x** vs C `-O2`), AVX2/NEON mask-guarded running `argmax` (`sparse_loco_f32` **7.06x**), and threshold-guarded `top-k` pre-filtering (`top_k_f32` **7.10x**, `top_k16_f32` **6.83x**), pushing CI (`#49662063428`, `c9dc85f`) to **75/77** wins vs `-O2` (**5.69x** geomean, **1.61x** equal flags `54/77`, **1.61x** C++ `54/77`, **5.90x** `77/77` vs C native, `0` parity failures).
- `runtime/xl_runtime.h`, `xlc.py`, `xlc_gpu.py`: vectorized `xl_sigmoid_f`, `xl_softplus`, `xl_mish`, `xl_swiglu`, `xl_normcdf` (`#ifdef XL_STRICT_LIBM` fallback) and added `xl_log_fast`, `xl_erf_fast` (A&S 7.1.26), and 8 pure-ALU SPEAR fast-slots (`spear_fast_*`, `FAST1`/`FAST2` in C99/WGSL/CUDA).
- `xlc.py`: fixed `_infer` (`_is_local`) and `expr()` lexical shadowing bug where global `const N` overwrote local `let N` inside imported `autodiff` functions such as `ad_matmul`.
- `lib/autodiff.xl`, `examples/train_spear_fast.xl`, `tests/test_autodiff.py`, `tests/test_train.py`: added `ad_silu`, `ad_spear_silu`, and `ad_spear_sigmoid` VJPs (<1e-4 gradcheck) plus zero-transcendental tiny-dataset MLP training (`1.76671827 -> 0.0435107872` loss).
- `docs/RESULTS_50.md`, `docs/ci/full_bench_ubuntu_b16c7a0.md`, `docs/ci/2026-12-15_RUNS.md`, `docs/CI.md`: archived verbatim GitHub Actions outputs (`77` kernels, `0` parity fails, **`5.13x`** geomean vs `gcc -O2`, `1.47x` equal flags, `1.48x` C++, `5.32x` C native in `#49650092153`; `65` compiler tests in `#49652475260`).
- `tools/cross_adam.{xl,py}`: the Adam step of `examples/train_mlp.xl` cross-checked against SpearVM's `spur_math.nn.Adam` (itself equivalent to `torch.optim.Adam`) on the same fixed gradient stream. Max abs diff after 50 steps: 3.28e-06 (f32 on both sides). Recorded in `docs/VERIFIED.md` §10; not in CI (needs an external checkout).
- `examples/train_mlp.xl` (+ `tests/test_train.py`): a 2-layer MLP (`[8,4] -> [4,16] -> relu -> [16,1]`) trained end to end on the autodiff tape with Adam written in XL. Loss 4.61 -> 1.55 in 2000 steps. The test fails if training does not at least halve the loss, so a forward that runs but does not learn is caught.

### Fixed
- `examples/tiny_gpt_infer.py` crashed on Windows at exit (`PermissionError` / `NotADirectoryError` while deleting the still-loaded `tiny_gpt.dll` from its temp dir), so it printed nothing. The temp dir now uses `ignore_cleanup_errors=True`, as `hf_tiny1m_kv.py` already did; the demo prints its decode again.

## [1.4.2] - 2026-12-15

### Fixed
- `docs/dashboard.svg` was stale (73 kernels, 59 compiler tests, 6.29x/2.37x/2.33x/5.65x vs -O2/same-flags/C++/native, the 2-core laptop, 37% spread). Regenerated from `docs/RESULTS_50.md` and the current test run: 77 kernels, 64 compiler tests, 4.91x/1.43x/1.43x/5.01x, the GitHub runner, 0% spread.
- Every relative link in README.md (LICENSE, bench/kernels.xl, docs/*.md, examples/README.md) is now an absolute `github.com/bahira/xeno-lang/blob/main/...` URL: PyPI drops relative targets, so those links were dead on the project page. All 15 targets checked with HTTP 200.

## [1.4.1] - 2026-12-15

### Fixed
- The DOI badge on PyPI was intermittently broken: `pypi-camo` proxies the image and Zenodo sometimes answers too slowly, so camo returned `504` (measured once, then `200` three times - it is flaky, not permanently down). The badge is now a static `img.shields.io` one with the same DOI and the same `doi.org` link; shields.io is served reliably by camo on the same page. The DOI link itself resolves (`doi.org` -> `zenodo.org/records/25120894`, HTTP 200).

## [1.4.0] - 2026-12-15

### Added
- `notebooks/t4_model_gpu.py` (+ `t4_model_gpu.ipynb`): a T4/Colab benchmark of model-shaped XL kernels (SwiGLU, row RMSNorm, row softmax at Qwen2.5-0.5B-like shapes) compiled to CUDA for the GPU and C99 for the CPU, checked for parity and timed on both. Verified locally without a GPU: `--emit-only` generates all three kernels and the CPU reference compiles with gcc. The GPU timings are unverified until it runs on a T4 - and the generated CUDA shows the current gap: only the flat elementwise loop gets the parallel mapping, the two row-reduction kernels fall back to one thread. `tools/webgpu_bench.xl` (`.html`, `_cpu.c`, `webgpu_sweep.py`): the same XL kernels (`vadd`, `vscale`) compiled to C for the CPU and to WGSL for WebGPU, at N = 64K, 256K and 1M, checked against a reference before timing. Measured on this laptop's iGPU: the CPU wins every size - vadd converges toward parity (2.9x -> 1.3x slower on the GPU as N grows), vscale is 23-37x slower on the GPU because the WGSL reduction is a single workgroup. Ratios are indicative (GPU repeats differ by up to 27%). Details in `docs/VERIFIED.md` §9.
- Zero-fill loop nests lower to one `memset`: `for r in 0..R { for c in 0..C { x[r, c] = 0.0 } }` covering exactly a whole array becomes `memset(x, 0, R*C*sizeof(*x))`, which is what gcc turns the same C into. Partial ranges or non-zero values keep their loop.
- `bench/run_bench.py --kernel NAME` (repeatable): measure only the named kernels; same builds and report, so a single ratio can be re-measured without a 10-minute full run.
- `bench/fuzz_smoke.py`: mutation fuzz smoke for the compiler - it may only ever raise `XLError`. 600 mutated programs, 0 crashes.
- `tools/webgpu_demo.html` (+ `tools/webgpu_demo.xl`): a runnable WebGPU demo for the WGSL emitted by `xlc_gpu.py` - shader module, bind groups, workgroup dispatch, readback, checked against a CPU reference. The page shows a card per kernel (GPU output vs reference for sampled indices, max relative error, PASS/FAIL), the adapter and device limits, the highlighted WGSL and XL source, and a run log. Executed on a WebGPU device: `ALL PASS` (elementwise with 4 workgroups, max reduction with 1).
- `x[a..b]`: a contiguous, zero-copy view with a static length (`&T[b-a]`, the remaining dims kept), the first slice of the view/slice work (#43). Bounds are compile-time constants and checked; a view can be an argument, indexed, sliced again and stored in a `let`. Parameters may declare `&T[N]`, and the `restrict` check now compares ranges: `f(x[0..64], x[64..128])` is accepted, `f(x, x[0..64])` and `f(x[0..4], x[2..6])` are rejected.
- `moe_packed_f32` benchmark kernel: packed 3D expert MoE (SwiGLU per expert over `[E][F][D]` weights, weighted scatter back), ported from the routed-MoE kernel of Miyamoto-Renya/Why with an independent direct C reference.
- `fp8_quant_f32` / `fp8_dequant_f32` benchmark kernels: FP8 E4M3 activation compression with one exact power-of-two scale per buffer, plus exhaustive nearest-code C references.
- `sparse_loco_f32` benchmark kernel: top-k gradient compression with error feedback (residual carries the dropped mass to the next step).
- `examples/llama_tiny1m_kv.xl`: `forward` now also fills the K/V cache, so one batched prefill pass can be followed by `decode`. `examples/hf_tiny1m_kv.py` uses it for prefill, and `tests/test_llama_tiny1m_prefill.py` checks the prefill logits and cache against sequential decode.

### Fixed
- The PyPI project page showed a broken dashboard image: PyPI proxies every image through `pypi-camo`, which cannot fetch a relative path, so `docs/dashboard.svg` returned 404 there. The README now points at the absolute `raw.githubusercontent.com` URL (verified `200 image/svg+xml` through camo).
- `let v: &T[N] = x[a..b]` emitted an array of pointers plus a `memcpy`; a view binding is now the single pointer it is (`float *v = (x + a);`).
- The `restrict` alias check treated a let-bound view as a fresh array; it now follows the view back to its base (and through nested bindings), so `f(v, x)` is rejected while `f(v, x[4..8])` stays legal.
- README still announced v1.2.0 while the CLI, the changelog and the release commit are v1.3.0; its dashboard, showcase table and charts now come from the 77-kernel run (`docs/RESULTS_50.md`).
- `examples/hf_tiny1m_kv.py` crashed on Windows when the temporary directory tried to delete the loaded shared library; cleanup errors are now ignored (the library is reloaded from a fresh directory on every run).
- `docs/codegraph/` was stale (201 definitions in 10 files, now 235 in 12); regenerated with `docs/codegraph/build_graph.py`.

### Changed
- The published 77-kernel report (`docs/RESULTS_50.md`), README dashboard and showcase now come from a GitHub Actions runner (`Full Kernel Benchmark`, x86_64 Linux, 4 vCPUs, gcc 15.2.0) instead of the 2-core laptop: median run-to-run spread 0%, 72/77 vs C `-O2` (4.91x), 39/77 at equal flags (1.43x), 43/77 C++ (1.43x), 75/77 native (5.01x), 0 parity failures. `embedding_backward_f32` is 1.00x at equal flags there, confirming the memset lowering. Ratios are machine-dependent and the report records the machine; softmax at equal flags is 0.88x on this runner and is reported as a loss.
- `groupnorm_f32`: the 1024-element group is reduced as one flat range (`&in[n, g*4, 0, 0]` + pointer indexing) instead of 64 short loops, and the normalization uses the C reference's reciprocal. Parity PASS; full run XL 25.6 us (45.0 us before), equal-flags 0.65x -> 0.85x, vs C `-O2` 8.36x. The machine's spread (7% this run, 17% before) makes the size of the win imprecise.
- Docs refreshed to the current state: `PLAN.md` (77 kernels, real phase statuses, 15 trials, rolling must-have backlog), `INFERENCE.md` (the tiny-GPT prefill is one pass through `forward`), `examples/README.md` (the Tiny1M Llama examples and their HF harnesses), `LANGUAGE.md` (restrict provenance through let-bound views), `API.md` (every lib function named or covered by a section note).
- The benchmark report header says its file name is historical: the suite has grown past 50 kernels.

## [1.3.0] - 2026-12-15

### Added
- Incremental tiny-GPT inference example with learned position embeddings and per-layer K/V cache (`examples/tiny_gpt.xl`, `examples/tiny_gpt_infer.py`). Full prefill and cached decode are compared against an independent NumPy reference at every prefix length.
- Installable `xlc-gpu` and `xl-lsp` console commands, with CI coverage for the wheel contents and command startup.
- `xlc_gpu --target cuda --host`: the emitted CUDA now includes an `xl_launch_<kernel>` host wrapper per kernel (allocate, copy in, launch, synchronize, copy back, free; returns 0 on success), with the grid planned from the kernel (one block for reductions). The GPU codegen workflow compiles the launcher with the real nvcc, and the T4 verifier checks the launcher against the CPU kernel.

### Fixed
- `xlc_gpu.py`: `_fn_writes_params` crashed on `Block` loop bodies (`TypeError: 'Block' object is not iterable`) and the reduction counter was not reset between functions, which could force a later kernel to one block.
- Removed stale Git conflict markers from the README and aligned the supported-version/security metadata with v1.2.x.

## [1.2.2] - 2026-12-15

### Fixed
- `models_xl.py`: the unrolled per-layer XL variable names collided above 20
  layers (`n_2` + `n2_0` both spelled `n20`), so Qwen2.5-0.5B (24 layers) and
  SmolLM2 (30 layers) failed to compile. Names are now separated, with a
  24-layer self-test, and the self-tests run in CI.
- `models_xl.py`: LFM2 hybrid support (conv blocks with their own cache, per
  head q/k RMSNorm, per-layer conv/attention types), verified against a tiny
  random `Lfm2ForCausalLM` (1.3e-07) and against `LiquidAI/LFM2-350M` on a T4
  (prefill max diff 2.1e-05 on an 11.5 scale, 4/4 greedy tokens identical).

## [1.2.1] - 2026-12-15

### Added
- README showcase: animated autodiff demo, XENO codec card and the PNG
  benchmark charts (all rendered from real output by `tools/make_showcase.py`
  and `bench/showcase_png.py`), plus the `autodiff_demo` / `xeno_demo`
  examples.

## [1.2.0] - 2026-12-14

### Added
- LSP server `xl_lsp.py` (live diagnostics from the real parser/checker),
  tested by `tests/test_lsp.py`, with editor setup in `docs/LSP.md`.
- PyPI packaging: the wheel installs in a clean virtualenv (`xlc 1.2.0` was
  checked; the runtime header and the libraries ship under `share/xl/`), and
  `.github/workflows/publish.yml` publishes on tags with trusted publishing.
- `examples/tensor_demo.xl`.
- Compiler robustness: invalid UTF-8 and too-deeply-nested input now produce a
  diagnostic instead of an internal error (`docs/v1.0/ROBUSTNESS.md`).

## [1.1.0] - 2026-12-14

### Added
- GPU codegen (`xlc_gpu.py`) now emits real parallel kernels instead of
  one-thread kernels: grid-stride loops, block/workgroup tree reductions with
  the result broadcast, a conservative independence proof and an explicit
  single-thread fallback with the reason, per-kernel WGSL binding names, and
  CUDA device math. The generated CUDA is compiled as host C++ against a shim
  in `tests/test_gpu_and_simd.py`; it is not executed (no GPU here).
- `docs/showcase/`: three popular kernels where XL beats C (attention, GEMM,
  softmax) with charts generated from `docs/RESULTS_50.md`
  (`bench/showcase_charts.py`).
- `docs/v1.0/GPU.md`, `docs/v1.0/ROBUSTNESS.md`, `docs/v1.0/TEST_AUDIT.md`,
  `docs/v1.0/CI_AUDIT.md`.

## [1.0.0] - 2026-12-14

First production release. Every feature below exists in the repository and is
covered by the test suite (`python tests/test_xlc.py` and the library tests in
`tests/`); measured performance lives in `docs/RESULTS_50.md` and the release
notes `docs/RELEASE_v1.0.md`.

### Language
- Statically shaped tensors: flat, row-major arrays of any rank with
  compile-time dimensions, slicing and prefix indexing (`docs/LANGUAGE.md`).
- Scalars `f32 f64 i8..i64 u8..u64 usize bool str`, structs/records (nested,
  array fields, `&T` pointers), array literals, `extern fn` FFI declarations.
- Heap and strings: `alloc`/`free` with manual ownership, immutable `str`.
- Shape generics: `fn f<S: usize>` monomorphizes over dimensions.
- Modules: `import name` compiles several `.xl` files into one unit.
- `@export` kernels plus a JSON manifest of their signatures.

### Compiler and backends
- `xlc.py` emits C99; SIMD codegen with `@align(64)` SoA layouts.
- `xlc_gpu.py` emits CUDA and WGSL targets (compile-checked by
  `tests/test_gpu_and_simd.py`; no GPU executes them in CI).
- `xlc --version`, installable package (`pyproject.toml`, console script).

### Libraries
- `lib/xeno.xl`: bf16 and 9-bit block codec; Python binding `lib/xenopy.py`.
- `lib/xpv4.xl`: exact top-k branch-and-bound retrieval; binding `lib/xpv4py.py`.
- `lib/tensor.xl` and `lib/autodiff.xl`: tensor ops and reverse-mode AD.
- `lib/spear.xl`: SuperSpear-derived primitives.
- `libxl`: versioned public header `lib/xl.h` + static archive (`XL_VERSION_STRING "1.0.0"`).

### Tooling and CI
- 73-kernel benchmark (`bench/kernels.xl`, `bench/run_bench.py`) with parity,
  provenance and variance reporting; `bench/verify_codex.py` checks the codex
  claims.
- GitHub Actions: `CI` (compiler/library tests, codex claims, bench smoke),
  `XENO Synthetic Parity CI` (gcc/clang x portable-c99/avx2-fma matrix,
  60 cases per configuration, parity logs uploaded as artifacts),
  `XPv4 SIMD & Use-Case Benchmark`, and the Pages deployment.
- Docs site (`docs/site.py`), examples (`examples/`).

### Fixed (since 0.1)
See `docs/goal/QUESTS.md` and `docs/goal/FIXES.md` for the verified list:
checker soundness holes (array copy over-read, unsound `returns()`, scalar
from array), internal exceptions leaking instead of diagnostics, hex literal
with an `e` digit, duplicate declarations, keyword identifiers, and more.

## [0.1.0] - 2026-12-10

First public version: compiler, runtime, 73-kernel benchmark and docs.
See `docs/RELEASE_v0.1.md` for the full description, the measured numbers and
the known limits at that time.
