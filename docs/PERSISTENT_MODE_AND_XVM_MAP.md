# Persistent Mode XL (v2.0) & Carte XVM de l’écosystème `bahira`

Ce document référence :
1. Les **Top 10 primitives natives XL Persistent Mode** (exécutées par deadline temporelle, sans plafond d’effort fixe).
2. La **Carte XVM complète** (`XVM v1` → `XVM v6 + XVM-CERT` + 3 VM/noyaux adjacents).
3. La **matrice d’extension XVM** dans le reste de l’écosystème `bahira/*`.

---

## 1. Top 10 Must-Have Inédits — Persistent Mode XL v2.0

Sources :
- Compilateur : `xlc.py` (`@persistent(deadline_s)`)
- Noyaux C99 natifs compilés XL : `tests/persistent_engine.xl` (10 fonctions `@export`)
- Orchestrateur & arène `XVM v5` : `tools/persistent_runner.py`
- Tests de falsification : `tests/test_persistent_mode.py`

| # | Primitive | Symbole / Source | Garantie vérifiée | Check de falsification |
| :- | :--- | :--- | :--- | :--- |
| 1 | **Attribut `@persistent(deadline_s)` de 1re classe** | `ATTRS` + `_persistent_deadline` (`xlc.py`) | Défaut `86400.0` s (24h), émet `#define XL_PERSISTENT_<FN>_DEADLINE_S` + champ JSON `manifest["persistent"]` | Rejette `@persistent(0)`, `@persistent(-5)`, `@persistent(1, 2)` avec `XLError` |
| 2 | **Machine de phases pilotée par horloge** | `xl_persistent_clock_phase_i32` (`persistent_engine.xl`) | `EXPLORE(0) → EXPLOIT(1) → VERIFY_HARDEN(2) → SAFE_LAND(3) → STOP(4)` (bascule plateau → `EXPLORE`) | Parité exacte frontières `0.0`, `0.35`, `0.75`, `0.92`, `1.0` |
| 3 | **Garde d’horizon anti-dépassement** | `xl_persistent_should_launch_step_i32` (`persistent_engine.xl`) | Refuse un nouveau pas si `elapsed + step_ewma + safety_margin >= deadline` et déclenche `SAFE_LAND` | `test_horizon_guard_prevents_deadline_overshoot` |
| 4 | **Sélection de stratégie UCB1 déterministe** | `xl_persistent_ucb1_select_i32` (`persistent_engine.xl`) | Explore chaque bras non visité, puis maximise `mean + explore_c * sqrt(log(T)/visits)` | Priorité bras `visits == 0` et bras optimal déterministe |
| 5 | **Température de redémarrage sur plateau** | `xl_persistent_restart_temp_f64` (`persistent_engine.xl`) | Augmente l’exploration lors d’un plateau précoce/médian (`excess ∈ [0, 2]`), refroidit à `0.0` dès `progress >= 0.75` | `temp == 0.0` en `VERIFY_HARDEN`/`SAFE_LAND` |
| 6 | **Arène de checkpoints compressée `XVM v5`** | `XVMPersistentArena` + `xl_persistent_xvm_arena_evict_i32` | RAM chaude bornée (`max_slots` + `ram_budget_bytes`), slabs froids `zlib` + `SHA-256`, champion `pinned` jamais évincé | `hot_bytes <= ram_budget_bytes`, ratio `< 0.3`, piège 1-bit sur slab froid -> `ValueError` |
| 7 | **Archive de frontière de Pareto non dominée** | `ParetoFrontierArchive` + `xl_persistent_pareto_dominates_i32` | Maintient uniquement les couples `(score, cost)` non dominés et vérifiés | Élague les points dominés et rejette les régressions |
| 8 | **Oracle Σ-Falsifier exhaustif** | `FalsifierOracle` (`persistent_runner.py`) | Exécute **tous** les prédicats et retourne la liste complète des échecs ; bloque toute promotion même si `tests_ok=True` | `test_falsifier_oracle_exhaustive_and_blocks_false_champion` (3/3 défauts listés) |
| 9 | **Tournoi spéculatif multi-branches isolé** | `run_tournament_round` + `xl_persistent_branch_score_f64` | `deepcopy` du champion par branche, score `score - risk_penalty * cost` (`-1e30` si échec), seul le vainqueur vérifié est commité | Les mutations des branches perdantes laissent `champion_payload` intact |
| 10 | **WAL JSONL chaîné par SHA-256 & reprise sûre** | `verify_wal_chain` + `resume_from_journal` | Chaque ligne porte `prev_sha256` et `record_sha256` depuis `0*64` ; vérifie la chaîne avant reprise et poursuit le chaînage | Inversion d’un seul octet en milieu de WAL -> `ValueError` |

---

## 2. Carte XVM complète (`XVM v1` → `XVM v6 + XVM-CERT` + projets adjacents)

| Génération | Repo / Modules | Mécanisme réel | Budget / Garanties | Limite / Scope |
| :--- | :--- | :--- | :--- | :--- |
| **`XVM v1`** | `bahira/xeno-browser` (`xvm_arena.py`, `xvm_mmap_vault.py`, `kernels/xvm_evict.xl`) | Arène pages JSON `zlib` + vault `mmap` append-only + helpers layout/cull | Fenêtre décompressée `2 MiB` + vérification `SHA-256` | Userspace Python/C99 navigateur |
| **`XVM v2`** | `bahira/xeno` (`tools/xvm_dashboard_core.py`, `tools/kernels/dashboard_xl_runtime.c`) | `XVMEventArena` pour dashboard live : slabs `zlib` + `xl_xvm_pick_victim` | Fenêtre `2 MiB` + `SHA-256` + parité IEEE-754 Python | Événements observabilité uniquement |
| **`XVM v3`** | `bahira/xeno` (upstream) / `bahira/xeno-osfs` (`osfs/libxenofs.c`, `osfs/win/xenofs_win.c`) | VFS compressé transparent (`LD_PRELOAD` `PROT_NONE`/`SIGSEGV` + `FALLOC_FL_PUNCH_HOLE` sur Linux ; IAT Win32 sur Windows) | FIFO / LFU / aging-LFU memfd window ; piège `EIO`/`SIGBUS` sur corruption | Transparent POSIX/Win32 ; ~13× plus lent que `mmap` chaud sur petite banque 36 MiB / fenêtre 2 MiB |
| **`XVM v4`** | `bahira/xeno-osfs` (`osfs/vm/{xvm.h,xvm.c,xvm_cli.c,xvm_kernels.xl,xvm_kernels.c}`) | VM bytecode tensorielle (8 opcodes : `NOP`, `RMSNORM`, `GEMV_BF16`, `ACT`, `SWIGLU`, `ADD`, `SOFTMAX_ARGMAX`, `HALT`) + tile-skip Cauchy-Schwarz `XVMI` | Exécute des banques `.xeno` (`XNF2`) > RAM via `XENO-OS` | Mode `spear_fast` = ReLU décalés / rationnelle non bornée (`spear_fast != xl_exact`) |
| **`XVM v5`** | `bahira/xeno-lang` (`tests/persistent_engine.xl`, `tools/persistent_runner.py`) | `XVMPersistentArena` pour runs Persistent Mode : slabs `zlib` + `SHA-256` + `xl_persistent_xvm_arena_evict_i32` | `max_slots` + `ram_budget_bytes` ; champion `pinned` protégé | Checkpoints d’optimisation JSON/Python |
| **`XVM v6 + XVM-CERT`** | `bahira/xeno-osfs` (`tests/test_xvm_v6_cert.c`, `xvm.h`) + `bahira/xeno-lang` (`tests/xvm6_xolap_kernels.xl`) | `XBT1` BF16 sans dépaquetage, `TCQ8` Hadamard-128 trellis (2.375 bpp), `Q4-SPEAR` (4.25 bpp), SuperPage Cauchy-Schwarz `xvm6_superpage_skip_i32`, `XOLAP` zone-map pruning, guérison Lazarus-ECC (1–4 octets) et reçu Merkle SHA-256 + Freivalds `F_{2^61-1}` | Rejet contrôle négatif 5 octets (`rc == -5`) et altération 1 bit | Suite de référence C/XL (`test_xvm_v6_cert.c` / `tests/test_xvm6_xolap.py`) |

### Projets VM / bare-metal adjacents (non « XVM »)
- **`bahira/SpearVM` (`SPUR-64`)** : VM bytecode à registres + JIT W^X x86-64 (`src/spur_posix.c`) + maths SIMD.
- **`bahira/kernel-forge`** : VM bytecode à pile (`float64`, `Fraction`, intervalles) + certificats polynomiaux de Bernstein.
- **`bahira/xeno-kernel`** : noyau UEFI bare-metal x86-64 (tourne *dans* QEMU+OVMF).

---

## 3. Où d’autres les XVMs apportent un vrai levier dans `bahira/*`

| Repo cible | Pattern XVM recommandé | Gain concret attendu |
| :--- | :--- | :--- |
| **`bahira/xeno-db`** | `XVM v3/v5` (slabs froids + `O_DIRECT` + `SHA-256`) | Paging borné de segments vecteurs/colonnes avec détection de corruption silencieuse |
| **`bahira/xeno-jepa` / `bahira/xeno-arch`** | `XVM v5` (`XVMPersistentArena` + WAL chaîné) | Checkpoints latents et états d’entraînement multi-heures sous plafond RAM strict |
| **`bahira/xeno-video`** | `XVM v1/v5` (fenêtre glissante GOP compressée) | Décodage/édition de séquences longues sans explosion RSS |
| **`bahira/xeno-llamacpp` / `bahira/omega-inference`** | `XNF8` `O_DIRECT` + `XVM v4` tile-skip `XVMI` | Streaming d’Engram et d’experts MoE froids sans polluer le page cache en mémoire unifiée |
| **`bahira/xeno-audit-cli`** | WAL chaîné `SHA-256` + `FalsifierOracle` | Journaux d’audit longue durée infalsifiables (1 octet altéré = rejet) |
| **`bahira/superspear`** | `XVM v2` (`XVMEventArena` + `ParetoFrontierArchive`) | Historique replayable de métriques live et frontières de Pareto 143 noyaux SPEAR |
