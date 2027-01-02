# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [v0.0.8 — MERLIN] - 2027-01-03

### Added
- **Generic Hardware DXR 1.1 `RayQuery` Compiler Lowering (`crates/merlin-shader/src/emit/sites/`, `rayquery.rs`, `lower.rs`, `resource.rs`, `structure.rs`):**
  - Replaced all 64 ray-tracing shader overrides (59 table-bound BVH walks + 5 `.interface` heap-indexed RTAS walks) with generic structural BVH-walk discovery and DXR 1.1 `RayQuery` lowering across both **Wave32** and **Wave64** console shaders.
  - Added generic multi-site `Site::group` handling with interference-graph-colored committed-field VGPRs, dynamic ray flags/instance masks, Pattern B candidate bodies, view deduplication, active-lane `v_readlane_b32`, and per-lane `NonUniformResourceIndex` (`mark_body_per_lane`) for candidate-body descriptor loads across AMD, NVIDIA, and Intel GPUs.
  - Added native compiler support for triangle vertex `positions` pool lookups (`u254`, `u<248+k>`) and `CommittedObjectToWorld3x4` (`dx.op.rayQuery_StateMatrix.f32`), plus `FrontFaceBit` `Val::Bit` selection and `s_cbranch_vcc{z,nz}` `implies_with` condition simplification.
  - Added generic heap-indexed RTAS lowering (`Site::heap_view`, `HostShader::heap_structures`, backward-compatible `shader_cache.rs` flag, `SHIFT_STRUCTURE` (`0x80`) `t253` guard with guarded `createHandleFromHeap`/`annotateHandle`), `accept_first` commit-and-terminate candidate handling, and SSA/BDD `counted_loop_kills` analysis across `lane_live_in`, `Kept::derive`, `pointer_uses`, and `unknown_bits`.
- **Cross-Vendor Single-Wave Compute LDS Synchronization & Entry Zero-Init (`crates/merlin-shader/src/emit/lower.rs`):**
  - Added generic compute-entry LDS zero-init prologue, walk-only LDS pruning, exact cross-lane liveness (`carry_back_anywhere`), and uniform `GroupMemoryBarrierWithGroupSync` (`dx.op.barrier(80, 9)`) insertion for single-wave compute groups (`group <= wave`) via `lds_meetings` + `lds_left_out`, eliminating unsynchronized `addrspace(3)` intra-wave data races on AMD, NVIDIA Independent Thread Scheduling, and Intel SLM.

### Removed
- **Zero Shipped Shader Overrides (`shaders/replace/` — `99 → 0` `.hlsl` files, `-43.26 MB`):**
  - Removed all 99 handwritten/decompiled `.hlsl` overrides along with all `.hlsli`, `.views`, and `.interface` sidecars (`180` files total). Every ray-tracing and non-RT shader now translates natively through `merlin-shader` and builds validated DXIL + real GPU pipelines on both Wave64 and Wave32 hosts.

## [v0.0.7 — MERLIN] - 2027-01-02

### Added
- **Deferred Parallel Command-List Recording & Sharded Persistent-Table Locks (`crates/merlin-gpu/src/list/thin.rs`, `MERLIN_DEFER_LISTS`):**
  - Buffered command-list calls on title recording threads and translated them in parallel across a dedicated `merlin-list-*` worker pool (4 workers on >12 logical CPUs), with `CaptureShadow` deduplication, per-table sharded `RwLock` synchronization (`LOCKS[128][33]`), and small-submission front coalescing (`MERLIN_MERGE_SUBMIT_LISTS=1`) while respecting Intel `list_cut()` and mesh-shader boundaries.
- **Fed Graphics Heap Small-Write Coalescing & Thread-Local Batching (`crates/merlin-gpu/src/heapfeed.rs`):**
  - Added small-write span coalescing (`MERLIN_HEAP_COALESCE`, `MERLIN_HEAP_COALESCE_GAP`), thread-local write batching (`MERLIN_HEAP_TLS_BATCH`), and lock-free staging write-combining copies with `_mm_sfence()` for discrete NVIDIA/AMD/Intel GPUs, dramatically reducing copy-queue submission overhead while preserving MERLIN's direct-mapped parallel UMA `GPU_UPLOAD` fast path on Strix Halo / UMA APUs.
- **L1 Descriptor Stage Memo & Steady-Read Deduplication (`crates/merlin-gpu/src/draw.rs`):**
  - Added a 2-way set-associative 16 KiB `StagedMemo` (`MERLIN_STAGED_MEMO=1`, preserving packed `t252` shift bits) and a 256-entry L1 `ReadDedup` cache (`MERLIN_READ_DEDUP=1`) for steady `readable()` calls within active command-list epochs, lowering CPU frame-preparation time on both discrete and UMA systems.
- **Universal Dynamic UMA & Strict Discrete `L1` VRAM Budget Policy (`cardmem.rs`, `mips.rs`, `ownedslab.rs`, `shadow.rs`, `host.rs`, `tools/safeguards.rs`):**
  - Unified UMA VRAM sizing across 16 GB, 32 GB, 64 GB, and 128 GB+ systems: guaranteed physical `L1` carveout plus dynamic `L0` bounded by live free OS RAM (minus a spike reserve) up to a 50% total-UMA ceiling, preventing OS RAM starvation under `UMA Auto` and split carveouts.
  - Enforced strict dedicated `L1` VRAM ceilings on discrete GPUs (`>= 8 GB` cards disable slow `L0` shared-VRAM spillover by default and scale `kept_mips` caps tightly to `256 MiB` on 6–8 GB and `512 MiB` on 10–12 GB cards).
- **Wave32 Fallback Shaders for NVIDIA & Intel Arc (`apps/merlin/build.rs`, `shader_replace.rs`):**
  - Compiled `[WaveSize(32)]` `.w32.dxil` fallback containers alongside the untouched Wave64 `.dxil` overrides for the 3 verified Wave32-safe compute shaders (`93cbd0fbe56c13e3`, `f0c91b4d2578f5bf`, `fd46520032208bed`), enabling all 99/99 shader replacements on Wave32-only GPUs while keeping AMD RDNA 3.5 byte-identical on Wave64.

### Changed
- **GPU Fence Wait Timeout Tuning (`apps/merlin/src/hooks.rs`):**
  - Increased `fence_wait_hook` `WaitOnAddress` timeout from `1 ms` to `100 ms` (`FENCE_WAIT_TIMEOUT_MS`) to eliminate 1 kHz idle-thread wakeup churn on GPU-bound discrete and UMA systems, and hardened `global_table_bound` with `thin_drain()` + double-checked `GLOBAL_TABLE_LOCK`.
- **Attribution (`CREDITS.md`):**
  - Credited [DarlingLucia](https://github.com/Praisser/DarlingLucia) (`GPL-3.0-or-later`) for adapted deferred command-list recording, fed graphics heap small-write coalescing/TLS batching, `StagedMemo`/`ReadDedup` caches, and `fence_wait` timeout tuning.

## [v0.0.6 — MERLIN] - 2026-12-31

### Added
- **Bundled VIrage `v1.1.2` Upgrade & Rated Short PortWatch Presets:**
  - Upgraded the bundled headless **VIrage** package in `runner\virage\` to **`v1.1.2`** (`GPL-3.0-or-later`, aligning PortWatch Series X with console `low` RT shadows `#229`, adding the ~4-minute rated 1-pass `portwatch-short` track `#228`, and giving post-run verification snapshots extra scene-load settling time `#192`).
  - Added **`PortWatch X 4K (Short)`** and **`PortWatch S 1080p (Short)`** benchmark modes in `GameSetup.exe` and **`--benchmark-portwatch-x-short`** / **`--benchmark-portwatch-s-short`** in `launch.exe` (wired to `VIRAGE_PRESET=portwatch-short-series-x` / `portwatch-short-series-s`, `VIRAGE_ROUTE=tracks/portwatch-short.toml`, `1` prewarm + `1` measured run, and `VIrage-App.exe verify` + `track_sha256` validation).
  - Updated `tools\package-release.ps1` to validate `mods\tracks\portwatch-short.toml` alongside `virage-reference.toml` when staging `runner\virage\`.

## [v0.0.5 — MERLIN] - 2026-12-31

### Added
- **Bundled VIrage `v1.1.1` Upgrade & GPU-Filtered PortWatch Upscaler Selector:**
  - Upgraded the bundled headless **VIrage** package in `runner\virage\` to **`v1.1.1`** (`GPL-3.0-or-later`, including the `#222` per-frame timer check CPU optimization and the `v1.1.0` `VIrage-App.exe` 20-build comparison workspace, interactive HTML graphs, and sanitized `export-zip` tooling).
  - Added a GPU-filtered benchmark upscaler selector (`Native`, `DLSS` on NVIDIA RTX, `FSR`, `XeSS`, `DittoSR`) beside the PortWatch / Custom preset selector in `GameSetup.exe` and `--bench-upscaler=<native|dlss|fsr|xess|dittosr>` in `launch.exe`, defaulting PortWatch runs to the title's built-in native upscaler and retail `low` RT shadow defaults.
  - Added multi-pass `pass_*` verification and combined `<run_dir>\report.html` generation outside `series\` in `launch.exe`, plus `--no-open-report` for unattended CLI runs.

### Fixed
- **UMA `L1` & Split OS-RAM Budget Management (`crates/merlin-gpu/src/cardmem.rs`):**
  - Added an invariant real-time OS-RAM budget clamp (`clamp_uma_budget_by_os_ram`) so `kept_mips` cache and empty spare D3D12 heaps trim smoothly whenever UMA allocations spill into OS RAM, preserving `>= 2.5–2.75 GiB` free OS RAM and `>= 10.5 GiB` active 4K pool headroom without WDDM `CreateHeap` page-reclaim stalls.
  - Reserved `1,792 MiB` inside `12..=24 GiB` BIOS UMA carveouts for Windows 11 4K DWM/desktop framebuffers so `MERLIN + DWM` stays inside physical `L1`, and widened `maybe_release_low_os_ram_spares` to all UMA and `<= 24 GiB` OS-RAM partitions.
- **Process-Wide `PER_MONITOR_AWARE_V2` High-DPI, Foreground Focus & Virtual-Address Layout:**
  - Enabled `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` at `merlin.exe` startup and on window/borderless transitions so 200%–300% DPI 4K displays create true `1:1` physical-pixel borderless windows and post-run verification PNGs.
  - Added `AllowSetForegroundWindow` + `BringWindowToTop` / `SetForegroundWindow` across `GameSetup.exe`, `launch.exe`, and `merlin.exe` so benchmark launches claim foreground focus automatically, and disabled redundant mid-run 10-second interval readbacks by default during VIrage benchmarks.
  - Linked `merlin.exe` with `/HIGHENTROPYVA:NO` to reduce host DLL ASLR scatter in the low virtual address range.
- **Performance Overlay (`F8`) Stability & Partition Readouts (`crates/merlin-gpu/src/overlay`):**
  - Widened panel width to `38` columns with a guaranteed 2-space gap so long GPU names never clip at `100%` utilization and `>= 10 GB` VRAM, replaced per-tick pool-size sorting with a canonical sticky display order so memory rows never jump, displayed the real OS-visible RAM partition (`OS RAM (24 GB)` / `OS RAM (16 GB)` on split UMA carveouts), and capped 4K HUD scale to `1.625x`.

## [v0.0.4 — MERLIN] - 2026-12-30

### Added
- **Bundled VIrage `v1.0.1` Benchmark Integration & Standardized Port Harness:**
  - Bundled unmodified **VIrage `v1.0.1`** headless package (`VIrage-App.exe`, `mods\VIrage.asi`, `mods\VIrage.ini`, `LICENSE`, `THIRD_PARTY_LICENSES.txt`, `SOURCE.txt`) in `runner\virage\` for zero-dependency benchmarking (`GPL-3.0-or-later`), replacing the legacy internal `benchmark.exe` / PresentMon / golden-save harness.
  - Added dedicated isolated benchmark modes in `GameSetup.exe`, `launch.exe` (`--benchmark-portwatch-x`, `--benchmark-portwatch-s`, `--benchmark`, and `-ref` 7-pass reference tracks), and the in-game `F9` Run Menu. Every benchmark run stages an isolated `<run_dir>\data\` copy via `MERLIN_DATA_DIR` and isolated `MERLIN_MODS_DIR` so user gameplay settings and saves are never touched.
  - Implemented `sdk/virage.h` lifecycle callbacks (`virage_expect_title_mapped`, `virage_on_title_mapped`, and `virage_set_pre_exit_callback`), `port.json` manifest output (`BENCHMARK_PORT_MANIFEST` / `BENCHMARK_METRICS_DIR`), `metrics/merlin.jsonl` collector (`render.pipelines_compiled`, `render.pending_pipelines`, and authoritative monotonic `render.dropped_draws`), `--port-info` and `--port-prepare` CLI flags, and portable `runner\` auto-discovery in `merlin-core`.
- **Full-Resolution Zero-Stutter PNG Screenshots (`F12`, `F9` Menu & 10 s Benchmark Intervals):**
  - Added post-overlay swap-chain back-buffer PNG capture (`crates/merlin-gpu/src/screenshots.rs`) via `F12`, the `F9` Run Menu (`Screenshot (F12)`), and automatic 10-second intervals during benchmarks (`<run_dir>\screenshots\`) alongside `VIRAGE_SNAPSHOTS=1` (`series\run_01_snap_*.png`), using async fence-retired GPU readback and background PNG compression with zero frame-time stalls.
- **MERLIN Branding & Native Application Icons:**
  - Added multi-resolution PE icon resources (`assets\merlin.ico` / `merlin.rc`), DPI-aware Win32 window icons across `merlin.exe`, `launch.exe`, `GameSetup.exe`, `uninstall.exe`, and `MERLIN-Setup.exe`, and the `README.md` hero banner.

### Fixed
- **Performance Overlay (`F8`) Readouts:** Widened panel columns so `"version"` never clips on long version strings, displayed internal render scale and resolution (`2/3 1.50x`, `render > output`) when using the title's built-in upscaler, and reset rolling `1% / 0.1% / longest` frame-time windows after initial 3D world-entry load stalls settle.

## [v0.0.3 — MERLIN] - 2026-12-30

### Added
- **Ray-Tracing Procedural AABBs & `ARRAY_OF_POINTERS` Inputs:** `crates/merlin-gpu/src/rt.rs` now supports procedural AABB (`type == 1`) bottom-level geometries (with stride and 8-byte alignment validation) and `ARRAY_OF_POINTERS` indirection for both bottom-level geometry arrays and top-level instance arrays.

### Changed
- **Pure Offline Networking Stubs:** Replaced all host `ws2_32.dll` and `winhttp.dll` forwarding in `crates/merlin-hle/src/modules/net.rs` with pure-Rust in-process offline stubs (synthetic socket table, loopback-only bind normalization, clamped `select`/`WSAPoll`, Winsock 1.1 ordinals, and in-process `WinHttpCrackUrl`), and removed `ws2_32.dll`, `winhttp.dll`, and `iphlpapi.dll` from `HostPolicy::default()` in `crates/merlin-hle/src/host.rs` so host networking DLLs are never loaded.

## [v0.0.2 — MERLIN] - 2026-12-30

### Changed
- **Opt-In Memory Safeguards:** `safeguards` now defaults to `off` for native console fidelity. Added a positive **Safeguards** checkbox in `GameSetup.exe` and `MERLIN-Setup.exe` (unchecked by default), plus a one-time launch prompt in `launch.exe` when tight hardware is detected (`<= 8 GB` discrete VRAM, `<= 16 GB` discrete OS RAM, or `< 24 GB` unified memory).
- **Adaptive Mip Residency Streaming Budget:** `DEFAULT_FRAME_BUDGET_US` now defaults to `0` (unlimited native streaming rate). When Safeguards is enabled, startup automatically tunes `MERLIN_MIPS_FRAME_BUDGET_US` (`3_000` µs on tight hardware, `4_000` µs on 12 GB discrete / 24–27 GB UMA, `6_000` µs on 16 GB+ discrete / 28 GB+ UMA).
- **Streamlined Runtime & Attribution:** Removed optional HDR tone mapping, Anti-Lag 2, PlayStation HID, NIS, and optional weather/ultrawide modules; updated `CREDITS.md` (now bundled in releases) and cleaned leftover identifier and documentation references.

### Fixed
- **Console Secondary Mip LOD Bias Parity:** `sampler.rs` now honors finite console secondary mip bias (`words[12]`) in `default` and `16x` filtering modes while keeping the extra `-0.5` sharp upscaler fallback exclusive to `16x-sharp`.
- **Source-Built `char_graph` Compute Shaders:** Replaced precompiled `trunk.dxil` and `wide.dxil` with full HLSL source (`crates/merlin-gpu/src/char_graph/char_graph.hlsl`) compiled at build time via `dxc`.
- **Auditable Pipeline Variant Manifest:** Replaced opaque `known-variants.bin` with plain-text `known-variants.txt` (626 shader-hash and D3D12 PSO state records), encoded byte-for-byte into `OUT_DIR` at build time.

## [v0.0.1 — MERLIN] - 2026-12-29

Initial public release of **MERLIN** (`merlin`), a multi-vendor DirectX 12 & Direct-UMA compatibility runtime for Windows 11 x64.

### Highlights
- **Multi-Vendor DirectX 12 & Direct-UMA Runtime (`merlin.exe`, `crates/merlin-*`):**
  - Supports NVIDIA RTX 20/30/40/50, AMD Radeon RDNA 2/3/3.5/4 & Strix Halo APUs, and Intel Arc (Alchemist / Battlemage / Core Ultra) on Windows 11 x64.
  - Lossless Xbox Series X visuals on `>= 8 GB` discrete and `>= 24 GB` UMA systems; safe `series-s` entry tier for `6 GB` discrete / `16 GB` UMA GPUs.
  - Bundled Agility SDK, optimized HLSL shader overrides (`shader-replace\`), hardware ACE compute queue, Wave32/Intel/AMD shader lowering passes, `t252` descriptor table LCA hoisting (`MERLIN_OPT_HOIST_T252`), SEH PSO creation guard, and pre-CRT CPU ISA feature guard.
- **Upscaling, Frame Generation & HUD Readouts:**
  - Supports **DittoSR 0.7.1** (isolated FidelityFX provider in `runner\bin\dittosr\`), **AMD FSR 3.1.6 / 4-int8 / 4**, **Intel XeSS 2.0.2**, and **NVIDIA DLSS**, all live-switchable via `F10` and selectable in `GameSetup.exe`.
  - Supports **Intel XeSS FG** (3-slot input ring with resume hysteresis), **AMD FSR 3.1 FG**, and **NVIDIA DLSS-G**, with accurate generated framerate readouts in both Full (`23 (46) fps`) and Mini (`FG 46`) performance HUDs and concise `DittoSR 0.7.1` HUD/status labels.
  - Fixed `GameSetup.exe` `Auto` / `XeSS FG` / `FSR FG` switching and persistence.
- **Native RenoDX HDR Tone Mapping & Live F10 Grading:**
  - Runtime RenoDX DXIL join (`b13/space50` root CBV, finite bloom clamp, PQ output dither), 8 tone mappers (`RenoDX`, `PsychoV-22`, `RenoDRT`, `ACES`, `DICE`, `Reinhard`, `Vanilla`, `Off`), HDR10 static metadata refresh, 23 live `F10` HDR/grading controls, and launcher/`options.ini` HDR options.
- **Performance, GPU Pool Hardening & Visual Parity:**
  - Fused character compute network (`MERLIN_CHARGRAPH_FUSE=1`), per-kind `CreateHeap` serialization, 32 MiB UMA upload slabs, dual-ended bitmap material pool, local shadow map isolation, hardened async compute barriers/readbacks, per-frame mip residency budgeting, 8-slot audio command ring, and `settings-ps5-pro.ini` preset.
  - Bounded stride-64 RT paint SRVs, live DOF toggle, `16x-sharp` negative mip LOD bias, live sun shadow sharpness (`100%–2000%`), hair tile shadows, extended tree LOD, water disturber order fix, auto-exposure & weather fixes, and `worker_poll_us` passthrough in `benchmark.exe`.
- **Memory Safeguards, Unbuffered SSD Streaming & Installer Suite:**
  - Shared VRAM/RAM safeguard engine (`tools/safeguards.rs`), live WDDM memory watchdog with hysteresis recovery, `memguard` / `compilemem` throttling, sparse `texheap` compaction, and 4 KiB-aligned `FILE_FLAG_NO_BUFFERING` SSD streaming reads.
  - Zero-dependency native Windows installer (`MERLIN-v0.0.1-Setup.exe`), `GameSetup.exe`, `launch.exe`, `uninstall.exe`, translucent obsidian-glass `F8`/`F9`/`F10` HUD, and automated `benchmark.exe` with bundled PresentMon `2.6.0`.
