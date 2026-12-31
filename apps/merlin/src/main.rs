//! `xbox`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod advisor;
mod agility;
mod audio_cmd_ring;
mod buffer_deadline;
mod census;
mod char_graph;
mod copyback;
mod cpu_guard;
mod hair;
mod heap_events;
mod hooks;
mod inspect;
mod job_contexts;
mod material_pool;
mod metrics;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
mod phase_room;
mod phone_exposure;
mod pieces;
mod poolfix;
mod port_cli;
mod port_manifest;
mod queue_put;
mod run;
mod shader;
mod subrender;
mod sunshadow;
mod translate;
mod tree_quality;
mod weather;
mod worker_poll;
mod ziplogs;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// Process global allocator: mimalloc v3 (ported from v1.3.0) keeps per-thread
/// heaps for recording & worker threads off the Windows system heap locks.
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(
    name = "MERLIN",
    version = option_env!("MERLIN_VERSION").unwrap_or(env!("CARGO_PKG_VERSION")),
    about = "MERLIN — Multi-vendor DirectX 12 & Direct-UMA Xbox Series compatibility runtime"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, pl, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    /// Print port identity, effective settings, and shader/pipeline preparation state as JSON on stdout, then exit.
    #[arg(long, global = true)]
    port_info: bool,
    /// Prepare shaders and pipelines headlessly into the active cache, streaming JSON progress on stdout, then exit.
    #[arg(long, global = true)]
    port_prepare: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`MERLIN_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`MERLIN_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB")]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`MERLIN_GAME_DIR`,
    /// `MERLIN_CACHE_DIR`, `MERLIN_DATA_DIR`) and check them.
    Config,
    /// Bundle the latest logs and settings into a `.zip` with the Windows
    /// username stripped out for safe bug reports.
    ZipLogs,
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Remove the "MERLIN (shader heap)" profile (requires Administrator).
        #[arg(long)]
        remove: bool,
        /// Extra executable names to include alongside `merlin.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

#[cfg(windows)]
fn enable_per_monitor_dpi_v2() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> *const core::ffi::c_void;
    }
    // SAFETY: standard user32 DPI-awareness exports invoked before any window is created.
    unsafe {
        let user32 = LoadLibraryA(c"user32.dll".as_ptr().cast());
        if user32.is_null() {
            return;
        }
        let p_ctx = GetProcAddress(user32, c"SetProcessDpiAwarenessContext".as_ptr().cast());
        if !p_ctx.is_null() {
            let set_ctx: unsafe extern "system" fn(isize) -> i32 = core::mem::transmute(p_ctx);
            // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (-4), fallback PER_MONITOR_AWARE (-3).
            if set_ctx(-4) != 0 || set_ctx(-3) != 0 {
                return;
            }
        }
        let p_dpi = GetProcAddress(user32, c"SetProcessDPIAware".as_ptr().cast());
        if !p_dpi.is_null() {
            let set_aware: unsafe extern "system" fn() -> i32 = core::mem::transmute(p_dpi);
            let _ = set_aware();
        }
    }
}

fn main() -> Result<()> {
    #[cfg(windows)]
    enable_per_monitor_dpi_v2();
    merlin_core::logging::init();
    merlin_tracy::thread_name("merlin-main");
    merlin_tracy::wait_for_profiler();
    let cli = Cli::parse();
    merlin_core::i18n::initialize(cli.lang.as_deref());
    if cli.port_info && cli.port_prepare {
        eprintln!("merlin: cannot combine --port-info and --port-prepare");
        std::process::exit(2);
    }
    if cli.port_info {
        let (exe, console, stream_budget, card_budget) = match &cli.command {
            Some(Command::Run {
                exe,
                console,
                stream_budget,
                card_budget,
                ..
            }) => (Some(exe.as_path()), *console, *stream_budget, *card_budget),
            _ => (None, Console::SeriesX, None, None),
        };
        std::process::exit(port_cli::run_port_info(exe, console, stream_budget, card_budget));
    }
    if cli.port_prepare {
        let exe = match &cli.command {
            Some(Command::Run { exe, .. }) => Some(exe.as_path()),
            _ => None,
        };
        std::process::exit(port_cli::run_port_prepare(exe));
    }
    let Some(command) = cli.command else {
        eprintln!("merlin: missing subcommand (run --help for usage)");
        std::process::exit(2);
    };
    match command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `MERLIN_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = view_limit_from_env(std::env::var("MERLIN_VIEW_LIMIT").ok().as_deref()) {
                merlin_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => {
            let (stream_budget, card_budget) = if execute {
                let budgets = run::menu_choices(&exe, stream_budget, card_budget);
                advisor::check();
                mods::load_mfg();
                mods::load_mods();
                budgets
            } else {
                (stream_budget, card_budget)
            };
            run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
            )
        }
        Command::Config => show_config(),
        Command::ZipLogs => ziplogs::run(),
        #[cfg(windows)]
        Command::NvProfile { mb, remove, exes } => {
            let own = std::env::current_exe()
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
            let names = nvprofile::exe_names(own.as_deref(), &exes);
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = mb {
                nvprofile::install(mb, &names)
            } else {
                nvprofile::status(&names)
            }
        }
    }
}

fn show_config() -> Result<()> {
    let cfg = merlin_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    let tag = merlin_core::i18n::language();
    let lang_name = merlin_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = merlin_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the game directory (`MERLIN_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let game = merlin_core::Config::load()?.game_dir;
    anyhow::ensure!(game.is_some(), "no paths given and MERLIN_GAME_DIR is not set");
    Ok(game.into_iter().collect())
}

/// Parses the diagnostic null-slot override. Trim shell-added whitespace, as other MERLIN switches do.
fn view_limit_from_env(value: Option<&str>) -> Option<u32> {
    value.and_then(|value| value.trim().parse().ok())
}

#[cfg(test)]
mod view_limit_tests {
    use super::view_limit_from_env;

    #[test]
    fn view_limit_accepts_shell_whitespace() {
        assert_eq!(view_limit_from_env(Some(" 1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("\t1024\n")), Some(1024));
    }

    #[test]
    fn view_limit_ignores_missing_or_invalid_values() {
        for value in [None, Some(""), Some("   "), Some("abc"), Some("4294967296")] {
            assert_eq!(view_limit_from_env(value), None, "{value:?}");
        }
    }
}
