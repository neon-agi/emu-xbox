# Credits & Licenses

MERLIN is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE).

## GPL-3.0 / LGPL-2.1-or-Later Upstreams & Contributors
- **Base runtime lineage & larp-more-better** (https://github.com/larp-more-better/larp-more-better, `GPL-3.0-or-later`): Core compatibility layer lineage and adapted runtime, CPU, audio, memory-pool, mip-pacing, shadow-isolation, async-compute, and fused-character-network improvements (`buffer_deadline`, `MERLIN_LOADING_FPS`, `release-znver5` + `cpu_guard`, `worker_poll`, `audio_cmd_ring`, `poolfix` + `material_pool`, `MERLIN_MIPS_FRAME_BUDGET_US`, `merlin-mip-sent` background drain, incomplete-mip refusal, `MERLIN_KEPT_MIP_TTL_S` calm eviction, `local_shadow`, compute barrier/readback hardening + `MERLIN_ASYNC_PRELUDE_SPLIT`, and `char_graph` fused character-network scheduling).
- **Darner** (https://radicle.network/nodes/oak.radicle.garden/rad:z3ULDktgDAGeQZNxJa1e6gfoNzFzt, `GPL-3.0-or-later`): Adapted runtime, memory-pressure and compaction safeguards (`memguard`, `compilemem`, `ramtrim`, `texheap` compaction), audio decode worker threading, raw mouse input threading, CAS/RCAS sharpening, replacement shader refinements, DXIL optimizer passes (`opt/guards`, `opt/more`), and rooted CBV/list binding (`HostShader::rooted`).
- **DarlingLucia** (https://github.com/Praisser/DarlingLucia, `GPL-3.0-or-later`): Adapted deferred parallel command-list recording and sharded persistent-table rewrite locking (`list/thin.rs`, `MERLIN_DEFER_LISTS`), fed graphics heap small-write coalescing and thread-local write batching (`heapfeed.rs`, `MERLIN_HEAP_COALESCE` / `MERLIN_HEAP_TLS_BATCH`), 2-way L1 staged descriptor memo and steady-read deduplication cache (`draw.rs`, `MERLIN_STAGED_MEMO` / `MERLIN_READ_DEDUP`), and `fence_wait` `WaitOnAddress` timeout tuning (`apps/merlin/src/hooks.rs`).
- **Hustler by CoinTosser** (https://git.gtahub.st/skodar/CoinTosser, `GPL-3.0-or-later`): Shader compiler optimization research and reference designs studied and adapted (including `opt/more` optimization pass concepts, ray-query hit-guard patterns, and related shader lowering ideas).
- **MrEikka/jaxe** (`GPL-3.0`): Intel XeSS frame generation proxy swap chain (`xefg.rs`) and RDNA 2 descriptor/stability fixes.
- **FFmpeg** (`LGPL-2.1-or-later`, used under `GPL-3.0-or-later`): `libavcodec/wmaprodec.c` and `libavcodec/wmaprodata.h` adapted for XMA audio decoding (`crates/merlin-formats/src/xma.rs` and `xma/tables.rs`).
- **Community GPL-3.0 contributors**:
  - **vMohammad24** (PR `#466`, `GPL-3.0-or-later`): Range allocator lock/bounds fix (`crates/merlin-game/src/hooks.rs`).
  - **blueoutpost** (`GPL-3.0-or-later`): `coherent_views` AMD RDNA WGP barrier coherence fix (`crates/merlin-shader/src/emit/lower.rs`).

## Embedded MIT / Permissive Code Notices
- **AMD D3D12MemoryAllocator (D3D12MA)** (`MIT`, Copyright (c) 2019–2026 Advanced Micro Devices, Inc. & Microsoft Corporation): Texture heap allocator and sparse compaction (`crates/merlin-gpu/d3d12ma/`).
- **AMD Mesa `addrlib`** (`MIT`, Copyright (c) 2007–2026 Advanced Micro Devices, Inc.): RDNA2 texture swizzling and tiling layouts (`crates/merlin-formats/src/texture.rs`).
- **AMD FidelityFX CAS & RCAS** (`MIT`, Copyright (c) 2020–2021 Advanced Micro Devices, Inc.): Post-upscale compute sharpening shaders (`crates/merlin-gpu/src/sharpen/`).
- **Valve Mesa ACO (`aco_opcodes.py`)** (`MIT`, Copyright (c) 2018 Valve Corporation): GFX10 opcode name tables (`crates/merlin-shader/src/gfx10/opcodes.rs`).
- **Microsoft `mimalloc`** (`MIT`): Global allocator (`Cargo.toml`).

## Optional & Bundled Runtime Components
- **DittoSR 0.7.1** (https://github.com/Vancete/DittoSR): Lightweight temporal FidelityFX-compatible upscaler provider loaded optionally from `runner\bin\dittosr\`.
- **VIrage** (https://github.com/VIrage-bench/VIrage, `GPL-3.0-or-later`): Reproducible benchmark harness and optional headless DLL launcher integration (`runner\virage\`, `port.json` manifest, `metrics/merlin.jsonl` collector, `--port-info` / `--port-prepare`).
- **AMD FidelityFX SDK**, **Intel XeSS SDK**, **Microsoft DirectX 12 Agility SDK**, and **SDL3** (`zlib`).

## MERLIN
- MERLIN Strix Halo Direct-UMA engine, RDNA 3.5 shader overrides, pacing, launcher, and native installer: **[neon-agi/merlin](https://github.com/neon-agi/merlin)**.
