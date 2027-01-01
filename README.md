<p align="center">
  <img src="assets/merlin-banner.png" alt="MERLIN — High-Performance Windows x64 D3D12 Runtime Layer" width="100%">
</p>

# MERLIN

**A multi-vendor DirectX 12 & Direct-UMA Xbox Series compatibility runtime for NVIDIA RTX, AMD Radeon (RDNA 2–4 / Strix Halo / handheld APUs), and Intel Arc GPUs on Windows 11.**

> **Disclaimer:** This repository, its installer, and its releases contain **no third-party application files, code, or copyrighted assets**. You must supply your own legally obtained files. MERLIN is an independent open-source project (`GPL-3.0-or-later`).

**[⬇ Download v0.0.7](https://github.com/neon-agi/merlin/releases)**: standalone installer (**`MERLIN-v0.0.7-Setup.exe`**) or portable ZIP (**`MERLIN-v0.0.7-portable-windows-x64.zip`**).

**Contents:** [Quick start](#quick-start) · [Supported hardware](#supported-hardware) · [Automated benchmarking](#automated-benchmarking) · [Hotkeys & configuration](#hotkeys--configuration) · [Build from source](#build-from-source)

- **Multi-vendor auto-tuning:** detects GPU vendor, architecture, DXR 1.1 / Enhanced Barriers, VRAM/RAM budgets, and CPU topology automatically.
- **Lossless Xbox Series X visuals:** full fidelity defaults on all `>= 8 GB` discrete and `>= 24 GB` UMA systems, with safe entry profiles for `6 GB` discrete / `16 GB` UMA GPUs.
- **VRAM/RAM safeguards & unbuffered SSD I/O:** live WDDM memory watchdog with hysteresis recovery and `FILE_FLAG_NO_BUFFERING` SSD streaming reads to keep OS RAM free during long sessions.
- **Translucent obsidian-glass HUD:** 8 screen placements, live opacity slider, and streamlined `F10` settings menu.
- **Self-contained install folder:** shaders, pipeline blobs, asset caches, NGX data, logs, and benchmark reports stay strictly inside `<InstallDir>\`.
- **Automated benchmarking (VIrage):** standardized `port.json` manifest, `MERLIN_MODS_DIR` isolation, `metrics/merlin.jsonl` collector, `--port-info` / `--port-prepare` CLI flags, and optional launcher integration for the headless [VIrage](https://github.com/VIrage-bench/VIrage) runner (`GPL-3.0-or-later`).

---

## Quick start

| Requirement | Minimum |
| :-- | :-- |
| **OS** | Windows 11 x64 |
| **CPU** | x86-64-v3 (`AVX2`): AMD Zen 2–5 or Intel Core (AVX-512 auto-enabled on Zen 4 / 5) |
| **GPU** | DirectX 12 Ultimate (**Ray Tracing Tier 1.1** + **Enhanced Barriers**): `6 GB+` VRAM discrete GPU or `16 GB+` UMA APU |
| **Drivers** | AMD Adrenalin **26.11+**, current NVIDIA Game Ready, or current Intel Arc driver |

**Installer (recommended):**
1. Download and run **`MERLIN-v0.0.7-Setup.exe`** from [Releases](https://github.com/neon-agi/merlin/releases).
2. It detects your GPU/CPU, links your game folder without copying (`runner\game_dir.txt`), preserves existing saves and warm shader caches on upgrades, and offers the optional NVIDIA 2 GB Shader Heap Profile.
3. Launch via **`launch.exe`** (or **Save & Launch** in `GameSetup.exe`).

**Portable ZIP:**
1. Extract **`MERLIN-v0.0.7-portable-windows-x64.zip`** (e.g. `D:\Games\MERLIN\`).
2. Run **`GameSetup.exe`**, select your game folder and preset, then start **`launch.exe`**.

> **First launch:** shaders compile once (~10–25 min, progress on screen). Subsequent launches boot in ~8 seconds.

<details>
<summary>Unattended CLI install & self-contained folder layout</summary>

```powershell
# Print detected GPU, CPU topology, DXR/EB status, and recommended preset
.\MERLIN-v0.0.7-Setup.exe --probe

# Unattended install with auto preset and optional NVIDIA 2 GB shader heap profile
.\MERLIN-v0.0.7-Setup.exe --install-dir "D:\Games\MERLIN" --game-dir "D:\Games\MyApp\game" --preset auto --nv-profile
```

Valid `--preset` values: `auto`, `uma-auto`, `6gb`, `8gb`, `8gb-quality`, `12gb`, `16gb`, `4k`, `keep`.

*Upgrading a portable install: overwrite `launch.exe`, `GameSetup.exe`, `uninstall.exe`, `presets\`, `runner\bin\`, and `runner\virage\`; keep `runner\cache\`, `runner\data\`, and `runner\options.ini`.*

```text
<InstallDir>\
├── launch.exe            # Launcher (reads runner\options.ini, manages restarts, logs & VIrage runs)
├── GameSetup.exe         # Hardware detector & multi-vendor options configurator
├── uninstall.exe         # Surgical uninstaller (never touches game\ or unrelated files)
├── presets\              # Lossless Xbox Series X & 6 GB entry preset templates
└── runner\
    ├── bin\              # merlin.exe, Agility SDK (D3D12\), fsr\, xess\, dittosr\, shader-replace\ (99 .dxil + 3 .w32.dxil)
    ├── cache\            # Shader cache, pipeline blobs, dstorage, images, and ngx\ (DLSS data)
    ├── data\             # Saves & in-game settings.ini
    ├── logs\             # Per-run logs, latest play.log, runs.tsv
    ├── virage\           # Bundled VIrage headless package (v1.1.2+, GPL-3.0-or-later)
    ├── benchmarks\       # Isolated VIrage benchmark runs, series & report.html
    ├── options.ini       # Runtime & overlay configuration
    ├── controls.ini      # Mouse, keyboard & right-stick bindings
    └── bindings.ini      # Custom key mappings
```

</details>

---

## Supported hardware

All **`>= 8 GB` discrete** and **`>= 24 GB` UMA** presets use **lossless Xbox Series X settings** (`rt_dynamic_shadows = on`, `global_illumination_quality = medium`, `texture_detail = full`, `upscaler_sharpening = off`). Only the **`6 GB` discrete / `16 GB` UMA entry tier** uses `console = series-s` and `texture_detail = 1 level down`.

| GPU Family | Default Upscaler | Default Frame Gen | Notes |
| :-- | :-- | :-- | :-- |
| **NVIDIA RTX 20 / 30 / 40 / 50** | DLSS | FSR 3.1 (20/30) · DLSS-G (40/50) | `reflex = on`, `nvapi_cvv = on` (Turing), optional 2 GB shader heap profile |
| **AMD RDNA 2 / 3 / 3.5 & APUs** | FSR `3.1.6` | FSR `3.1` FG | `fg_proxy = off`, `uma_mode = on` on `>= 24 GB` UMA |
| **AMD RDNA 4 (RX 9000)** | FSR Auto (`FSR 4`) | FSR Auto | `fg_proxy = off`, RDNA 4 defaults |
| **Intel Arc (Alchemist / Battlemage / Core Ultra)** | FSR `3.1.6` | FSR `3.1` FG (or optional `XeSS FG`) | `MERLIN_XESS_PATH` pinned to `runner\bin\xess\` |

<details>
<summary>CPU topology auto-tuning & Strix Halo BIOS UMA guide</summary>

| CPU Topology | `cpu_cores` | `recording_threads` | `compile_threads` |
| :-- | :---: | :---: | :---: |
| **4 physical cores** | `fast` | `5` (with async compute) | `4` (if `<= 8T`) / `default` |
| **6 physical cores (non-hybrid or `<= 4` P-cores)** | `fast` | `6` | `4` (if `<= 8T`) / `default` |
| **8+ cores / hybrid P+E / dual-CCD / X3D** | `fast` | `default` (`8T-SQ`) | `default` |

**Strix Halo 32 GB BIOS UMA guide:**
- **`Auto` (no BIOS change):** choose **UMA Auto** in `GameSetup.exe` (scales up to `15 GiB` on 32 GB / `20 GiB` on 64 GB+; auto-picks `1920x1080` on 1080p panels and `2560x1440` on 1440p/4K displays).
- **`16 GB`:** recommended for dedicated 4K so the full working set fits inside dedicated `L1`.
- **`Auto` or `8 GB`:** leaves 24+ GB for Windows when multitasking at 1080p / 1440p.

</details>

---

## Automated benchmarking (Powered by VIrage)

Benchmarking is **Powered by [VIrage](https://github.com/VIrage-bench/VIrage)** (`GPL-3.0-or-later`). Official MERLIN releases bundle the unmodified VIrage headless package (`v1.1.2+`, including `LICENSE`, `THIRD_PARTY_LICENSES.txt`, and `SOURCE.txt`) out of the box in `runner\virage\` (source builds can unpack `virage-v<version>-headless-win-x64.zip` there, and users can overwrite `runner\virage\` anytime VIrage ships a newer release). Launch via the **Benchmark (VIrage)** profile selector in `GameSetup.exe`, **`launch.exe --benchmark-portwatch-x-short`** / **`--benchmark-portwatch-s-short`** (rated 1-pass short PortWatch runs), **`--benchmark-portwatch-x-ref`** / **`--benchmark-portwatch-s-ref`** (7-pass reference tracks), **`--benchmark-portwatch-x`** / **`--benchmark-portwatch-s`** (quick 60 s runs), **`launch.exe --benchmark`** / **`--benchmark-reference`** (isolated custom copy of your active settings), or the in-game **`F9`** menu. Every benchmark run stages an isolated `<run_dir>\data\` copy so your gameplay `settings.ini` and saves are never touched, enables the full `F8` performance HUD, and captures VIrage's post-run verified `1:1` native-resolution `run_01_snap_*.png` snapshots (`VIRAGE_SNAPSHOTS=1`) with zero impact on measured frame times (optional mid-run interval shots can also be enabled via `screenshot_interval` in `options.ini`).

`merlin.exe` also exposes the standardized benchmark harness contract directly:
- **Isolated mods:** `MERLIN_MODS_DIR=<dir>` loads `.dll`/`.asi` exclusively from `<dir>` (user mods are skipped).
- **Manifest & metrics:** writes `port.json` (`schema_version: 1`, effective settings, version, commit) when `BENCHMARK_PORT_MANIFEST` or `BENCHMARK_METRICS_DIR` is set, and streams `metrics/merlin.jsonl` (`render.pipelines_compiled`, `render.pending_pipelines`, `render.dropped_draws`) with overflow-safe QPC timestamps.
- **CLI probes:** `merlin.exe --port-info` (single-line JSON on `stdout`, exits `0` without starting the game) and `merlin.exe --port-prepare` (headless shader & pipeline cache warmup with JSON progress every 5 s; resumable).

---

## Hotkeys & configuration

| Key | Action |
| :-- | :-- |
| **`F8`** | Cycle translucent obsidian-glass **Performance HUD** (`Full` → `Mini` → `Off`) |
| **`F9`** | Run menu (HUD placement, marker, queue/ACE/fence controls, Restart & VIrage Benchmark) |
| **`F10`** | 2-tab **Settings** menu (`Picture` with live HUD Position & Opacity, `Controls` with live rebinding) |
| **`F12`** | Save 1-click full-resolution lossless PNG screenshot (includes active `F8` HUD) to `runner\screenshots\` |
| **`F6`** | Capture / release 1:1 mouse camera (`[` / `]` adjust sensitivity) |
| **`F7`** | Toggle first-person view |

<details>
<summary>Key runtime settings & stability notes</summary>

**Launcher flags:** `.\launch.exe` (normal start), `.\launch.exe --profile` (pass telemetry), `.\launch.exe --benchmark` (VIrage quick), `.\launch.exe --benchmark-reference` (VIrage reference).

| Setting | File / Menu | Default | Description |
| :--- | :--- | :---: | :--- |
| **`panel_corner`** | `options.ini` / `F10` / `F9` / `GameSetup` | `top-left` | 8 placements: `top-left/center/right`, `left-center`, `right-center`, `bottom-left/center/right` |
| **`panel_opacity`** | `options.ini` / `F10` / `GameSetup` | `75` | Translucent glass card opacity (`0`, `25`, `50`, `75`, `85`, `100`) |
| **`upscaler`** | `settings.ini` / `F10` / `GameSetup` | Vendor auto | `dlss` (NVIDIA), `fsr` (`3.1.6` / `4-int8` / `4`), `xess` (Intel XeSS `2.0.2`), or `off` |
| **`frame_generator`** | `settings.ini` / `F10` / `GameSetup` | Vendor auto | `dlss` (RTX 40/50), `fsr`, or `xess` (`runner\bin\xess\`) |
| **`xess_fg`** | `options.ini` / `GameSetup` | `off` | Intel XeSS Frame Generation multiplier (`off`, `2`, `3`, `4`) |
| **`fsr_version` / `fsr_fg_version`** | `options.ini` / `GameSetup` | `default` | `default` (FSR 4 on RDNA 4, `3.1.6` on RDNA 1–3.5 & APUs), `3.1.6`, `4-int8` (`runner\bin\fsr4-int8\`), or `4` |
| **`amd_fast_fp`** | `options.ini` | `default` | AMD RDNA fast FP (`default`/`0` = safe `0x19`, `1` = opt-in `0x1f`) |
| **`tlas_fast_build`** | `options.ini` | `off` | Optional fast TLAS ray-tracing build mode |
| **`gpu_pacer`** | `options.ini` | `off` | Optional title-frame GPU pacer when Anti-Lag 2 & FG are off |
| **`ace_compute` / `fence_wait`** | `options.ini` / `F9` | `default` | Hardware ACE compute queue & blocking `WaitOnAddress` fence wait |
| **`recording_threads`** | `options.ini` / `F9` / `GameSetup` | `default` | `default` (`8T-SQ`), `5` (with async compute), `6`, `7`, or `8` |
| **`safeguards`** | `options.ini` / `GameSetup` | `off` | Opt-in WDDM VRAM/RAM startup clamp, mip-streaming frame pacing, and live watchdog (prompted once on tight hardware; skips VRAM downgrades when dedicated VRAM has headroom) |

**Stability notes (verified on AMD Strix Halo / Radeon 8060S):**
- Keep `fsr_version = default` (or `3.1.6` on RDNA 1–3.5 APUs) to avoid slow FP8 fallback.
- Keep `fg_proxy = off` (prevents alternating black frames with 2x FG).
- Keep `global_illumination_quality` at `medium` or `high` (`low` causes lighting flicker).
- Keep `alias_share = off` on `>= 8 GB` discrete & `>= 24 GB` UMA systems and `uma_zerocopy = off`.
- Never enable `vrs_enabled = on` or bulk-enable untested settings in `settings.ini`.

</details>

---

## Build from source

**Prerequisites:** Windows 11 x64, Rust toolchain from `rust-toolchain.toml`, VS 2022 C++ Build Tools (MSVC), and Windows 10/11 SDK (`dxc.exe` & `rc.exe`).

```powershell
# 1. Runtime (embeds assets\merlin.ico via build.rs) + 99 HLSL shader overrides
cargo build --offline --locked --release -p merlin
Copy-Item target\release\merlin.exe ..\installed\runner\bin\merlin.exe -Force
Copy-Item target\shader-replace\* ..\installed\runner\bin\shader-replace\ -Force

# 2. Standalone tools (with embedded Windows icon resource)
New-Item -ItemType Directory -Path target\installer -Force | Out-Null
rc.exe /nologo /fo target\merlin.res assets\merlin.rc
$flags = "--edition","2024","-C","opt-level=3","-C","target-cpu=x86-64-v3","-C","strip=symbols","-C","link-arg=/DEBUG:NONE","-C","link-arg=target\merlin.res","-D","warnings"
rustc @flags launcher\main.rs    -o ..\installed\launch.exe
rustc @flags gamesetup\main.rs   -o ..\installed\GameSetup.exe
rustc @flags uninstaller\main.rs -o ..\installed\uninstall.exe
rustc @flags installer\main.rs   -o target\installer\MERLIN-Setup.exe

# 3. Assemble a source portable folder (auto-configures on first launch)
powershell -ExecutionPolicy Bypass -File .\tools\make-portable.ps1

# 4. Package installer, portable ZIP & SHA-256 checksums
powershell -ExecutionPolicy Bypass -File .\tools\package-release.ps1 -Version v0.0.7
```

---

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
