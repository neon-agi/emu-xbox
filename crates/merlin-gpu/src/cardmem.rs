//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`xbox run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool
        | Pool::DescriptorHeaps => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// Optional game process RAM target (`MERLIN_RAM_BUDGET_MB`) set by a hardware
/// preset so the F9 performance overlay and startup working-set trim can keep
/// and display process RAM against the preset's claimed system-RAM tier.
static RAM_BUDGET: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`xbox run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// Returns true when `--card-budget` explicitly pinned a GPU VRAM ceiling for
/// this run (e.g. a 4 GB / 6 GB / 8 GB / 12 GB / 16 GB preset).
pub(crate) fn has_explicit_budget() -> bool {
    ASKED.load(Relaxed) > 0
}

/// Optional process-RAM ceiling in bytes (`MERLIN_RAM_BUDGET_MB`), if active.
pub(crate) fn ram_budget_bytes() -> Option<u64> {
    let cached = RAM_BUDGET.load(Relaxed);
    if cached != 0 {
        return (cached != u64::MAX).then_some(cached);
    }
    let parsed = std::env::var("MERLIN_RAM_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .map(|mb| mb.saturating_mul(1 << 20));
    RAM_BUDGET.store(parsed.unwrap_or(u64::MAX), Relaxed);
    parsed
}

/// Whether `UMA Auto / Full Potential Mode` (`MERLIN_UMA_MODE=1|on|true`) is
/// active on a unified-memory host: allows MERLIN to utilize the full safe
/// unified memory pool dynamically even when BIOS UMA Frame Buffer is left at
/// `Auto` or `512 MB`. Explicitly off (`0|off|false`) whenever a fixed-tier
/// GPU preset (`4 GB`, `6 GB`, `8 GB`, `12 GB`, `16 GB`) is selected so preset
/// VRAM/RAM limits are strictly enforced on both UMA and discrete GPUs.
pub fn uma_mode() -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let explicit = *MODE.get_or_init(|| {
        std::env::var("MERLIN_UMA_MODE").ok().and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "auto" => Some(true),
            "0" | "off" | "false" => Some(false),
            _ => None,
        })
    });
    let is_uma = crate::host::host().is_some_and(|h| h.is_uma());
    if !is_uma {
        return false;
    }
    match explicit {
        Some(on) => on,
        None => !has_explicit_budget(),
    }
}

/// Effective GPU card VRAM in use (`bytes`): on Windows UMA where DXGI folds
/// `L0` (`Place::Pc`: `UPLOAD`, `READBACK`, and system-RAM `WB L0` buffers that
/// Windows already counts in `PrivateWorkingSetSize` / `RAM`) into `own_used`
/// (`shared_budget == 0`), subtracts `Place::Pc` when running a fixed-tier GPU
/// preset (`!uma_mode()`) so system-RAM staging/spilled buffers are never
/// double-counted in both `RAM` and `VRAM`.
pub(crate) fn effective_vram_used(own_used: u64, shared_budget: u64) -> u64 {
    let is_uma = crate::host::host().is_some_and(|h| h.is_uma());
    if is_uma && shared_budget == 0 && !uma_mode() {
        let pc_bytes = crate::hostmem::now().total(crate::hostmem::Place::Pc);
        own_used.saturating_sub(pc_bytes)
    } else {
        own_used
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        if crate::host::host().is_some_and(|h| h.is_uma()) {
            return 128 << 20;
        }
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }

    pub(crate) fn free_asked(&self) -> u64 {
        self.used.saturating_add(self.reserve()).saturating_sub(self.target())
    }
}

static NEAR_USED: AtomicU64 = AtomicU64::new(0);
static NEAR_BUDGET: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pressure_figures() -> (u64, u64) {
    (NEAR_USED.load(Relaxed), NEAR_BUDGET.load(Relaxed))
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
fn look() -> (Option<Figures>, u64) {
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    let mut ctx = WatchdogContext::default();
    l.figures = crate::host::host().and_then(|h| {
        let [own_budget, own_used, shared_budget, shared_used] = h.video_memory()?;
        let (os_total, os_avail) = crate::host::os_memory_bytes().unwrap_or((0, 0));
        let dedicated = h.adapter_memory();
        let (system, used) = if h.is_uma() {
            let dxgi_limit = own_budget.saturating_add(shared_budget);
            let raw_used = own_used.saturating_add(shared_used);
            let budget = if asked > 0 && !uma_mode() {
                // Fixed-tier GPU preset (`--card-budget`): honor the preset's exact ceiling
                // up to the OS DXGI unified limit so fixed presets stay pinned to their tier.
                dxgi_limit
            } else {
                compute_uma_budget(
                    dxgi_limit,
                    dedicated,
                    h.adapter_shared_memory(),
                    raw_used,
                    shared_used,
                    os_total,
                    os_avail,
                    uma_mode(),
                )
            };
            log_policy_once(true, dedicated, os_total, os_avail, dxgi_limit, budget);
            (budget, effective_vram_used(raw_used, shared_budget))
        } else {
            let strict_l1 = discrete_vram_budget(own_budget, dedicated);
            log_policy_once(false, dedicated, os_total, os_avail, own_budget, strict_l1);
            (strict_l1, own_used)
        };
        ctx = WatchdogContext {
            is_uma: h.is_uma(),
            dedicated,
            shared_used,
            os_total,
            os_avail,
        };
        Some(Figures {
            budget: if asked == 0 { system } else { system.min(asked) },
            system,
            used,
        })
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    let figs = l.figures;
    let heaps = l.heaps;
    if let Some(f) = figs {
        NEAR_USED.store(f.used, Relaxed);
        NEAR_BUDGET.store(f.budget, Relaxed);
    } else {
        NEAR_USED.store(0, Relaxed);
        NEAR_BUDGET.store(0, Relaxed);
    }
    if figs.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    drop(l);
    if let Some(f) = figs {
        maybe_release_low_os_ram_spares(f, ctx);
        watchdog_tick(f, ctx);
    }
    (figs, heaps)
}

/// Always-on lossless spare-heap trim for UMA hosts and <= 24 GiB OS-RAM partitions
/// (e.g. 32 GB UMA configured with an 8 GB or 16 GB BIOS `L1` carveout + 24 GB / 16 GB
/// Windows OS RAM): returns idle empty `heaps.rs` and `directslab` blocks to the OS
/// whenever free physical RAM dips below 2.75 GiB, preventing WDDM `CreateHeap` stalls
/// and OS working-set thrashing without altering any graphics or texture-detail setting.
fn maybe_release_low_os_ram_spares(f: Figures, ctx: WatchdogContext) {
    if ctx.os_total == 0 || (!ctx.is_uma && ctx.os_total > (24 << 30)) {
        return;
    }
    static LAST_TRIM: Mutex<Option<Instant>> = Mutex::new(None);
    let avail_ram = if ctx.os_avail > 0 {
        ctx.os_avail
    } else if let Some(a) = crate::host::available_physical_ram() {
        a
    } else {
        return;
    };
    if avail_ram >= (2816 << 20) {
        return;
    }
    let now = Instant::now();
    {
        let mut last = LAST_TRIM.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if last.is_some_and(|t| now.duration_since(t) < Duration::from_secs(4)) {
            return;
        }
        *last = Some(now);
    }
    let dropped = crate::heaps::let_go_empty_spares();
    let (slabs_freed, slab_bytes) = crate::directslab::trim();
    if dropped > 0 || slabs_freed > 0 {
        tracing::info!(
            dropped,
            slabs_freed,
            slab_mb = slab_bytes >> 20,
            avail_ram_mb = avail_ram >> 20,
            used_mb = f.used >> 20,
            budget_mb = f.budget >> 20,
            "cardmem: low OS RAM on split partition; returned idle empty spare heaps/slabs"
        );
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct WatchdogContext {
    is_uma: bool,
    dedicated: u64,
    shared_used: u64,
    os_total: u64,
    os_avail: u64,
}

/// Whether reducing dedicated VRAM textures (`kept_mips`, `texture_drop`) can
/// plausibly relieve host OS RAM pressure.
///
/// On UMA hosts with a large BIOS carveout (>= 8 GiB) and headroom left inside
/// dedicated `L1`, or on discrete GPUs with negligible `L0` spill, dropping
/// VRAM textures frees 0 MB of OS RAM.
fn gpu_textures_use_os_ram(is_uma: bool, dedicated: u64, used: u64, shared_used: u64) -> bool {
    if is_uma {
        dedicated < (8 << 30) || used.saturating_add(512 << 20) >= dedicated
    } else {
        shared_used >= (256 << 20)
    }
}

/// Minimum free OS RAM required before stepping the safeguard stage back down.
fn ram_recover_floor(os_total: u64) -> u64 {
    if os_total > 0 && os_total <= (18 << 30) {
        1536 << 20
    } else {
        2560 << 20
    }
}

#[derive(Default)]
struct WatchdogState {
    over_streak: u32,
    under_streak: u32,
    stage: u8,
    last_check: Option<Instant>,
    last_action: Option<Instant>,
    last_spare_trim: Option<Instant>,
}

impl WatchdogState {
    /// Returns `Some(new_stage)` (1, 2, or 3) when memory pressure persists for
    /// 3 consecutive checks (~6 s) with a 20 s cooldown between escalations.
    fn step(&mut self, now: Instant, over_budget: bool) -> Option<u8> {
        if self.last_check.is_some_and(|t| now.duration_since(t) < Duration::from_secs(2)) {
            return None;
        }
        self.last_check = Some(now);
        if !over_budget {
            self.over_streak = 0;
            return None;
        }
        self.under_streak = 0;
        self.over_streak = self.over_streak.saturating_add(1);
        if self.over_streak < 3 || self.stage >= 3 {
            return None;
        }
        if self.last_action.is_some_and(|t| now.duration_since(t) < Duration::from_secs(20)) {
            return None;
        }
        self.stage += 1;
        self.over_streak = 0;
        self.last_action = Some(now);
        Some(self.stage)
    }

    /// Hysteresis recovery: on budgets >= 11.5 GiB, after 30 consecutive 2-second
    /// ticks (~60 s) with >= 512 MiB VRAM headroom and >= 2.5 GiB free OS RAM,
    /// step the safeguard stage down by 1.
    fn step_recovery(&mut self, can_recover: bool) -> Option<u8> {
        if !can_recover || self.stage == 0 {
            self.under_streak = 0;
            return None;
        }
        self.under_streak = self.under_streak.saturating_add(1);
        if self.under_streak < 30 {
            return None;
        }
        self.under_streak = 0;
        self.stage -= 1;
        Some(self.stage)
    }
}

/// Releases empty spare GPU heaps before a live upscaler/FG context switch.
pub(crate) fn trim_for_upscaler_switch() {
    let dropped = crate::heaps::let_go_empty_spares();
    if dropped > 0 {
        tracing::info!(dropped, "cardmem: released empty spare heaps before upscaler switch");
    }
}

fn watchdog_tick(f: Figures, ctx: WatchdogContext) {
    if !crate::run_info::safeguards_enabled() {
        return;
    }
    static STATE: Mutex<WatchdogState> = Mutex::new(WatchdogState {
        over_streak: 0,
        under_streak: 0,
        stage: 0,
        last_check: None,
        last_action: None,
        last_spare_trim: None,
    });
    let avail_ram = crate::host::available_physical_ram();
    let vram_over = f.budget > 0 && f.used > f.budget;
    let ram_over = avail_ram.is_some_and(|avail| avail < (1024 << 20));
    let textures_affect_ram = gpu_textures_use_os_ram(ctx.is_uma, ctx.dedicated, f.used, ctx.shared_used);
    let effective_over = vram_over || (ram_over && textures_affect_ram);
    let recover_ram_ok =
        !textures_affect_ram || avail_ram.is_none_or(|avail| avail >= ram_recover_floor(ctx.os_total));
    let can_recover = f.budget >= (23 << 29)
        && f.used.saturating_add(512 << 20) < f.target()
        && recover_ram_ok;
    let now = Instant::now();
    let (action, recovered, trim_spares) = {
        let mut st = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = st.last_check;
        let act = st.step(now, effective_over);
        let rec = if act.is_none() && st.last_check != prev {
            st.step_recovery(can_recover)
        } else {
            None
        };
        let do_trim = !effective_over
            && ram_over
            && st.last_spare_trim.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(30));
        if do_trim {
            st.last_spare_trim = Some(now);
        }
        (act, rec, do_trim)
    };
    if trim_spares {
        let dropped = crate::heaps::let_go_empty_spares();
        let (slabs_freed, slab_bytes) = crate::directslab::trim();
        if dropped > 0 || slabs_freed > 0 {
            tracing::info!(
                dropped,
                slabs_freed,
                slab_mb = slab_bytes >> 20,
                avail_ram_mb = avail_ram.unwrap_or(0) >> 20,
                used_mb = f.used >> 20,
                dedicated_mb = ctx.dedicated >> 20,
                "cardmem: low OS RAM while VRAM has headroom; released empty spare heaps/slabs without lowering texture detail"
            );
        } else {
            tracing::debug!(
                avail_ram_mb = avail_ram.unwrap_or(0) >> 20,
                used_mb = f.used >> 20,
                dedicated_mb = ctx.dedicated >> 20,
                "cardmem: low OS RAM while VRAM has headroom; skipping texture downgrade"
            );
        }
    }
    if let Some(new_stage) = recovered {
        match new_stage {
            0 => {
                crate::mips::restore_watchdog_cap_mb(u64::MAX);
                ask_texture_drop(0);
            }
            1 => {
                crate::mips::restore_watchdog_cap_mb(128);
                ask_texture_drop(0);
            }
            _ => {
                let next = texture_drop().saturating_sub(1);
                ask_texture_drop(next);
            }
        }
        tracing::info!(
            stage = new_stage,
            used_mb = f.used >> 20,
            budget_mb = f.budget >> 20,
            "cardmem: memory headroom restored; stepped safeguard down"
        );
        return;
    }
    let Some(stage) = action else { return };
    let reason = if vram_over && ram_over {
        "VRAM & RAM pressure"
    } else if vram_over {
        format_vram_pressure()
    } else {
        "low OS RAM (<1 GB free)"
    };
    let msg = match stage {
        1 => {
            crate::mips::set_watchdog_cap_mb(128);
            "Lowered kept mip cache to 128 MB".to_owned()
        }
        2 => {
            crate::mips::set_watchdog_cap_mb(0);
            let next = (texture_drop() + 1).min(MOST_TEXTURE_DROP);
            ask_texture_drop(next);
            format!("Cleared mip cache & lowered texture detail (-{next} mip)")
        }
        _ => {
            ask_texture_drop(MOST_TEXTURE_DROP);
            "Lowered texture detail to minimum (-2 mip)".to_owned()
        }
    };
    tracing::warn!(stage, reason, used_mb = f.used >> 20, budget_mb = f.budget >> 20, "{msg}");
    crate::overlay::show_notice(
        "MEMORY SAFEGUARD",
        &[
            format!("{reason}: {msg}"),
            "Set safeguards = off in options.ini to disable.".to_owned(),
        ],
        Duration::from_secs(8),
    );
}

fn format_vram_pressure() -> &'static str {
    "VRAM over budget"
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`merlin_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/merlin` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        merlin_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Minimum dedicated VRAM on a discrete GPU (`7.5 GiB` -> covers all 8 GB, 12 GB,
/// 16 GB+ cards) above which the layer stays strictly inside dedicated `L1` VRAM and
/// does not voluntarily offload `Copies` / `ownedslab` buffers into slow PCIe `L0`
/// shared system RAM.
const DISCRETE_STRICT_L1_MIN: u64 = 7_500 << 20;

/// Strict dedicated `L1` VRAM ceiling on discrete GPUs: never adds `L0` shared system
/// memory and never exceeds the physical dedicated VRAM reported by the adapter.
fn discrete_vram_budget(own_budget: u64, dedicated: u64) -> u64 {
    if dedicated > 0 && own_budget > 0 {
        own_budget.min(dedicated)
    } else if own_budget > 0 {
        own_budget
    } else {
        dedicated
    }
}

/// Whether a discrete GPU may voluntarily spill placeable buffers (`Copies`, `ownedslab`)
/// into `L0` shared system RAM when `L1` is tight:
/// - `>= 8 GB` discrete GPUs (8 GB, 12 GB, 16 GB+): **false** — stay strictly within
///   dedicated `L1` VRAM and avoid slow PCIe shared-memory offloads.
/// - `< 8 GB` discrete GPUs (4 GB / 6 GB): allowed **only** when free OS RAM stays above
///   the spike safety reserve so Windows never starves.
fn discrete_l0_spill_allowed(dedicated: u64, explicit_budget: u64, os_total: u64, os_avail: u64) -> bool {
    let effective_l1 = if explicit_budget > 0 && dedicated > 0 {
        dedicated.min(explicit_budget)
    } else if explicit_budget > 0 {
        explicit_budget
    } else {
        dedicated
    };
    if effective_l1 == 0 || effective_l1 >= DISCRETE_STRICT_L1_MIN {
        return false;
    }
    if os_avail == 0 {
        return true;
    }
    os_avail > uma_ram_spike_reserve(os_total)
}

/// Live query used by `shadow.rs` and `ownedslab.rs` before spilling a buffer to `L0`
/// on a discrete GPU.
pub(crate) fn allow_discrete_l0_spill() -> bool {
    let Some(h) = crate::host::host() else { return false };
    if h.is_uma() {
        return true;
    }
    let (os_total, os_avail) = crate::host::os_memory_bytes().unwrap_or((0, 0));
    discrete_l0_spill_allowed(h.adapter_memory(), ASKED.load(Relaxed), os_total, os_avail)
}

fn log_policy_once(is_uma: bool, dedicated: u64, os_total: u64, os_avail: u64, raw_budget: u64, effective: u64) {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        if is_uma {
            let total_uma = dedicated.saturating_add(os_total);
            tracing::info!(
                total_uma_mb = total_uma >> 20,
                l1_dedicated_mb = dedicated >> 20,
                max_50pct_mb = (total_uma / 2) >> 20,
                os_free_mb = os_avail >> 20,
                spike_reserve_mb = uma_ram_spike_reserve(os_total) >> 20,
                dxgi_limit_mb = raw_budget >> 20,
                effective_budget_mb = effective >> 20,
                "card memory: UMA dynamic VRAM policy active (L1 guaranteed + L0 from free RAM up to 50% total UMA)"
            );
        } else {
            let strict_no_l0 = dedicated >= DISCRETE_STRICT_L1_MIN;
            tracing::info!(
                l1_dedicated_mb = dedicated >> 20,
                dxgi_l1_budget_mb = raw_budget >> 20,
                effective_budget_mb = effective >> 20,
                strict_no_l0,
                "card memory: discrete GPU strict L1 VRAM policy active"
            );
        }
    });
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`):
/// - UMA (`uma_mode`): up to `f.target()` (dynamic `L1 + free-RAM L0 <= 50% UMA`).
/// - Discrete `>= 8 GB` (strict `L1` policy): up to `f.target()`, avoiding premature
///   PCIe `L0` spills while dedicated `L1` headroom remains.
/// - Constrained `4 GB` / `6 GB` tiers (`< 7 GiB`): reserve headroom for streamed
///   textures and RT pools before spilling Copies to `L0` (when free OS RAM permits).
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let is_strict_discrete = crate::host::host()
        .is_some_and(|h| !h.is_uma() && h.adapter_memory() >= DISCRETE_STRICT_L1_MIN)
        && !has_explicit_budget();
    let limit = if (uma_mode() && !has_explicit_budget()) || is_strict_discrete {
        f.target()
    } else if f.budget <= (4608 << 20) {
        // <= 4.5 GiB preset (4 GB tier): Copies are allocated early during world load before
        // streamed textures, geometry tiles, and RT pools arrive (~2.0+ GiB). Spill Copies
        // to `Place::Pc` (`L0`) past 35% (~1.43 GiB) so total VRAM stays <= 3.6 / 4.0 GB.
        f.budget * 35 / 100
    } else if f.budget < (7 << 30) {
        // 6 GB tier: spill Copies to `Place::Pc` past 55% (~3.38 GiB) so total VRAM stays <= 5.4 / 6.0 GB.
        f.budget * 55 / 100
    } else {
        f.target()
    };
    reserve_placement(&PLACED_SINCE, f.used, limit, bytes)
}

fn reserve_placement(placed: &AtomicU64, used: u64, limit: u64, bytes: u64) -> bool {
    placed.fetch_update(Relaxed, Relaxed, |current| {
        let next = current.checked_add(bytes)?;
        (next <= limit.checked_sub(used)?).then_some(next)
    }).is_ok()
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `MERLIN_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("MERLIN_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        // Keep alias-pool texture sharing off on >10 GiB UMA (e.g. Strix Halo 32 GB)
        // to avoid RDNA 3.5 aliased RT/DCC blue edge halos; `pack_copies` still packs
        // small non-overlapping buffers.
        None => figures().is_some_and(|f| {
            *BY_BUDGET.get_or_init(|| {
                let eff = if has_explicit_budget() {
                    f.budget
                } else {
                    crate::host::host()
                        .filter(|h| h.is_uma())
                        .map_or(f.budget, |h| h.effective_gpu_memory().max(f.budget))
                };
                eff < SHARE_UNDER
            })
        }),
    })
}

/// Whether small host copies are packed into shared 256 KiB heaps (`crate::copyheaps`,
/// ported from v1.3.0 #3169): active on Windows AMD cards with <10 GiB budget (or UMA
/// with <10 GiB dedicated carveout) unless overridden by `MERLIN_PACK_COPIES=0|1`.
pub(crate) fn pack_copies() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("MERLIN_PACK_COPIES").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    static BY_CARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_CARD.get() {
        Some(&pack) => pack,
        None => figures().is_some_and(|f| {
            *BY_CARD.get_or_init(|| {
                let host = crate::host::host();
                let is_amd = host.is_some_and(|h| h.is_amd());
                let is_uma = host.is_some_and(|h| h.is_uma());
                if is_amd && is_uma && !crate::host::on_wine() {
                    true
                } else {
                    packs_on(is_amd, crate::host::on_wine(), f.budget)
                }
            })
        }),
    })
}

fn packs_on(amd: bool, wine: bool, budget: u64) -> bool {
    amd && !wine && budget < SHARE_UNDER
}

/// Physical `L1` headroom reserved on `12..=24 GiB` BIOS UMA carveouts for Windows 11
/// 4K DWM desktop framebuffers, browser, and background processes (`~1.5–1.65 GiB`
/// measured on 4K displays). Unlike discrete GPUs, Windows DXGI on UMA reports a
/// combined `L1 + L0` `LOCAL` budget (`~23.5 GiB` on 32 GB UMA) and does not subtract
/// other processes' `L1` usage from `adapter_memory()`. Reserving `1,792 MiB` keeps
/// `MERLIN + DWM` strictly inside physical `L1` (`14.08 GiB` budget / `13.20 GiB`
/// target on a `16,206 MiB` carveout), preventing `L1 -> L0` OS-RAM spillover while
/// keeping 1080p (`~8.4 GiB`) and 1440p (`~12.1 GiB`) completely untrimmed.
const UMA_CARVEOUT_SYSTEM_RESERVE: u64 = 1792 << 20;
const UMA_OS_RAM_RESERVE_MIN: u64 = 1536 << 20;
const UMA_OS_RAM_RESERVE_MAX: u64 = 2560 << 20;
/// Minimal bootable UMA floor used only when BIOS UMA is set to Auto (`< 2 GiB` `L1`)
/// so swapchain and core render targets can still initialize under extreme OS RAM pressure.
const UMA_AUTO_MIN_FLOOR: u64 = 2 << 30;

fn usable_uma_carveout(dedicated: u64) -> u64 {
    if (12 << 30..=24 << 30).contains(&dedicated) {
        dedicated.saturating_sub(UMA_CARVEOUT_SYSTEM_RESERVE)
    } else {
        dedicated
    }
}

/// Dynamic RAM-spike safety reserve kept free in Windows OS RAM when sizing `L0`
/// shared VRAM on UMA (or `< 8 GB` discrete overflow): scales from `1.5 GiB` on
/// 16 GB systems up to `2.5 GiB` on 24 GB–128 GB+ systems.
fn uma_ram_spike_reserve(os_total: u64) -> u64 {
    if os_total == 0 {
        return UMA_OS_RAM_RESERVE_MAX;
    }
    (os_total / 8).clamp(UMA_OS_RAM_RESERVE_MIN, UMA_OS_RAM_RESERVE_MAX)
}

/// Maximum static UMA VRAM ceiling (`L1 + L0`) for any total unified memory size
/// (16 GB, 24 GB, 32 GB, 64 GB, 128 GB, or more):
/// - Guarantees at least dedicated `L1` (`usable_uma_carveout(dedicated)`).
/// - Caps unified `L1 + L0` at `50%` of total UMA memory (`total_uma / 2`) when
///   `dedicated < total_uma / 2`; when the user already allocated `>= 50%` as
///   dedicated BIOS `L1` (e.g. `16 GB L1 + 16 GB OS` or `96 GB L1 + 32 GB OS`),
///   stays strictly inside `usable_uma_carveout(dedicated)` with zero `L0` borrowing.
fn uma_budget_cap_for(dedicated: u64, shared: u64, os_total: u64, full_uma_mode: bool) -> u64 {
    if dedicated == 0 && shared == 0 && os_total == 0 {
        return 0;
    }
    if full_uma_mode && os_total > 0 {
        let total_uma = dedicated.saturating_add(os_total);
        let half_uma = total_uma / 2;
        let l1_floor = usable_uma_carveout(dedicated);
        if dedicated >= half_uma {
            return l1_floor;
        }
        return half_uma.max(l1_floor);
    }
    uma_budget_cap(dedicated, shared)
}

/// Universal live UMA VRAM budget (`L1 + dynamic free-RAM L0 <= 50% total UMA`):
/// 1. Dedicated `L1` (`l1_floor`) is ALWAYS guaranteed regardless of OS RAM consumption.
/// 2. `L0` above `l1_floor` is capped by live free OS RAM minus the RAM-spike cushion
///    (`l0_used + os_avail - spike_reserve`), which is invariant as `L0`-backed
///    `kept_mips` / spare heaps grow or trim so the budget never oscillates.
/// 3. Total `L1 + L0` never exceeds `uma_budget_cap_for` (`50%` of total UMA, or
///    `l1_floor` when `dedicated >= 50%`) nor the OS DXGI limit.
#[allow(clippy::too_many_arguments)]
fn compute_uma_budget(
    dxgi_limit: u64,
    dedicated: u64,
    adapter_shared: u64,
    raw_used: u64,
    shared_used: u64,
    os_total: u64,
    os_avail: u64,
    full_uma_mode: bool,
) -> u64 {
    let static_cap = uma_budget_cap_for(dedicated, adapter_shared, os_total, full_uma_mode);
    let capped = if static_cap > 0 { dxgi_limit.min(static_cap) } else { dxgi_limit };
    let l1_floor = usable_uma_carveout(dedicated);
    // If OS RAM query is unavailable or the BIOS carveout already covers the entire
    // static cap (e.g. 16 GB L1 + 16 GB OS), no L0 is borrowed from OS RAM.
    if os_avail == 0 || capped <= l1_floor {
        return capped;
    }
    // Any GPU usage above dedicated `l1_floor` (or explicitly reported `shared_used`)
    // resides in OS RAM (`L0`). Adding `l0_used + os_avail` makes the bound invariant
    // under cache trims so trimming `kept_mips` frees OS RAM without oscillating.
    let l0_used = raw_used.saturating_sub(l1_floor).max(shared_used);
    let spike_reserve = uma_ram_spike_reserve(os_total);
    let l0_allowance = l0_used.saturating_add(os_avail).saturating_sub(spike_reserve);
    let min_floor = l1_floor.max(UMA_AUTO_MIN_FLOOR.min(capped));
    let dynamic_cap = l1_floor.saturating_add(l0_allowance).max(min_floor);
    capped.min(dynamic_cap)
}

fn uma_budget_cap(dedicated: u64, shared: u64) -> u64 {
    if dedicated == 0 && shared == 0 {
        return 0;
    }
    // Fallback when `os_total` is unavailable: `shared` on Windows WDDM is ~50% of OS RAM,
    // so `dedicated + shared` approximates `L1 + 50% OS RAM`; cap to `dedicated + shared / 2`
    // (or `usable_uma_carveout(dedicated)` when larger).
    let l1_floor = usable_uma_carveout(dedicated);
    if dedicated < (2 << 30) {
        return dedicated.saturating_add(shared);
    }
    l1_floor.max(dedicated.saturating_add(shared / 2))
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
/// Textures moved out of nearly empty heaps (`crate::mips::compact`), and their bytes.
pub(crate) const MOVED: usize = 9;
pub(crate) const MOVED_BYTES: usize = 10;
const COUNTS: usize = 11;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let block_mb = crate::host::host().map_or(mb(crate::texheap::BLOCK), |h| mb(crate::texheap::block_bytes(h)));
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {block_mb} MB, {} MB in heaps of one texture",
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod placement_budget_tests {
    use super::*;

    #[test]
    fn only_one_racing_request_can_take_the_last_bytes() {
        let placed = AtomicU64::new(0);
        let barrier = std::sync::Barrier::new(8);
        let winners = std::thread::scope(|s| {
            let workers: Vec<_> = (0..8).map(|_| s.spawn(|| {
                barrier.wait();
                reserve_placement(&placed, 16, 24, 8)
            })).collect();
            workers.into_iter().map(|w| usize::from(w.join().unwrap())).sum::<usize>()
        });
        assert_eq!(winners, 1);
        assert_eq!(placed.load(Relaxed), 8);
        assert!(!reserve_placement(&placed, 25, 24, 0));
        assert!(!reserve_placement(&placed, 0, u64::MAX, u64::MAX));
        assert_eq!(placed.load(Relaxed), 8);
    }

    #[test]
    fn uma_auto_cap_scales_universally_to_50pct_across_all_uma_sizes() {
        const MB: u64 = 1 << 20;
        const GB: u64 = 1 << 30;
        // 16 GB UMA (Auto 512 MB or 4 GB carve-out): 50% = 8 GiB
        assert_eq!(uma_budget_cap_for(512 * MB, 7_680 * MB, 15_872 * MB, true), 8 * GB);
        assert_eq!(uma_budget_cap_for(4 * GB, 6 * GB, 12 * GB, true), 8 * GB);
        // 24 GB UMA: 50% = 12 GiB
        assert_eq!(uma_budget_cap_for(512 * MB, 11_776 * MB, 24_064 * MB, true), 12 * GB);
        // 32 GB UMA (BIOS Auto 512 MB + 31.5 GB OS RAM): 50% = 16 GiB
        assert_eq!(uma_budget_cap_for(512 * MB, 15_872 * MB, 32_256 * MB, true), 16 * GB);
        // 32 GB UMA (8 GB L1 + 24 GB OS RAM): 50% = 16 GiB
        assert_eq!(uma_budget_cap_for(8 * GB, 12 * GB, 24 * GB, true), 16 * GB);
        // 32 GB UMA (16 GB carve-out + ~15.8 GB OS RAM): dedicated >= 50%, stays inside usable L1
        assert_eq!(uma_budget_cap_for(16_206 * MB, 8_000 * MB, 15_800 * MB, true), (16_206 - 1_792) * MB);
        // 64 GB UMA (Auto 512 MB): 50% = 32 GiB
        assert_eq!(uma_budget_cap_for(512 * MB, 32_256 * MB, 65_024 * MB, true), 32 * GB);
        // 128 GB UMA (Auto 512 MB): 50% = 64 GiB; 96 GB BIOS carve-out keeps full 96 GB L1
        assert_eq!(uma_budget_cap_for(512 * MB, 65_024 * MB, 130_560 * MB, true), 64 * GB);
        assert_eq!(uma_budget_cap_for(96 * GB, 16 * GB, 32 * GB, true), 96 * GB);
    }

    #[test]
    fn uma_dynamic_budget_caps_l0_by_free_ram_and_always_guarantees_l1() {
        const MB: u64 = 1 << 20;
        const GB: u64 = 1 << 30;
        // 1) 32 GB UMA Auto (512 MB L1 + 31.5 GB OS RAM):
        // Plenty of free RAM (20 GB free, 0 L0 used) -> hits 50% ceiling = 16 GiB.
        assert_eq!(
            compute_uma_budget(24 * GB, 512 * MB, 15_872 * MB, 512 * MB, 0, 32_256 * MB, 20 * GB, true),
            16 * GB
        );
        // Heavy RAM usage (20 GB used by other apps -> 11.5 GB free, 0 L0 used, 2.5 GB spike reserve):
        // L0 allowance = 11.5 - 2.5 = 9.0 GiB -> total budget = 0.5 + 9.0 = 9.5 GiB.
        assert_eq!(
            compute_uma_budget(24 * GB, 512 * MB, 15_872 * MB, 512 * MB, 0, 32_256 * MB, 11_776 * MB, true),
            (512 + 11_776 - 2_560) * MB
        );
        // 2) 32 GB UMA Split (8 GB L1 + 24 GB OS RAM):
        // Even when OS RAM is almost completely full (only 1 GB free), dedicated 8 GB L1 is ALWAYS guaranteed!
        assert_eq!(
            compute_uma_budget(24 * GB, 8 * GB, 12 * GB, 8 * GB, 0, 24 * GB, 1 * GB, true),
            8 * GB
        );
        // When OS RAM has 12 GB free, game gets 8 GB L1 + up to 8 GB L0 = 16 GB (50% cap).
        assert_eq!(
            compute_uma_budget(24 * GB, 8 * GB, 12 * GB, 8 * GB, 0, 24 * GB, 12 * GB, true),
            16 * GB
        );
        // 3) Invariance check: freeing 1,200 MB of L0 kept_mips raises os_avail by 1,200 MB
        // and leaves the computed UMA budget completely unchanged (zero oscillation).
        let before = compute_uma_budget(24 * GB, 8 * GB, 12 * GB, 13_000 * MB, 0, 24 * GB, 1_400 * MB, true);
        let after = compute_uma_budget(24 * GB, 8 * GB, 12 * GB, 11_800 * MB, 0, 24 * GB, 2_600 * MB, true);
        assert_eq!(before, after);
        assert_eq!(before, (13_000 + 1_400 - 2_560) * MB);
    }

    #[test]
    fn discrete_gpu_uses_strict_l1_and_disables_l0_spill_on_8gb_plus() {
        const MB: u64 = 1 << 20;
        const GB: u64 = 1 << 30;
        // Strict L1 never exceeds dedicated VRAM or DXGI L1 budget.
        assert_eq!(discrete_vram_budget(7_174 * MB, 8_018 * MB), 7_174 * MB);
        assert_eq!(discrete_vram_budget(16 * GB, 12 * GB), 12 * GB);
        // >= 8 GB discrete GPUs (8 GB, 12 GB, 16 GB): NEVER spill to slow L0 shared VRAM.
        assert!(!discrete_l0_spill_allowed(8_018 * MB, 0, 16 * GB, 10 * GB));
        assert!(!discrete_l0_spill_allowed(12 * GB, 0, 32 * GB, 20 * GB));
        assert!(!discrete_l0_spill_allowed(16 * GB, 0, 32 * GB, 20 * GB));
        // < 8 GB discrete GPUs (4 GB / 6 GB): allow L0 only when free RAM exceeds spike reserve.
        assert!(discrete_l0_spill_allowed(6 * GB, 0, 16 * GB, 6 * GB));
        assert!(!discrete_l0_spill_allowed(6 * GB, 0, 16 * GB, 1 * GB));
    }

    #[test]
    fn watchdog_requires_three_ticks_and_respects_cooldown() {
        let mut st = WatchdogState::default();
        let t0 = Instant::now();
        // Transient 2-tick spike must not fire.
        assert_eq!(st.step(t0, true), None);
        assert_eq!(st.step(t0 + Duration::from_secs(3), true), None);
        // Recovery resets streak.
        assert_eq!(st.step(t0 + Duration::from_secs(6), false), None);
        // 3 consecutive over-budget ticks fire Stage 1.
        assert_eq!(st.step(t0 + Duration::from_secs(9), true), None);
        assert_eq!(st.step(t0 + Duration::from_secs(12), true), None);
        assert_eq!(st.step(t0 + Duration::from_secs(15), true), Some(1));
        // Cooldown blocks immediate Stage 2.
        assert_eq!(st.step(t0 + Duration::from_secs(18), true), None);
        assert_eq!(st.step(t0 + Duration::from_secs(21), true), None);
        assert_eq!(st.step(t0 + Duration::from_secs(24), true), None);
        // After 20s cooldown, fires Stage 2.
        assert_eq!(st.step(t0 + Duration::from_secs(36), true), Some(2));
    }

    #[test]
    fn watchdog_recovers_after_sustained_headroom() {
        let mut st = WatchdogState::default();
        st.stage = 2;
        for _ in 0..29 {
            assert_eq!(st.step_recovery(true), None);
        }
        assert_eq!(st.step_recovery(true), Some(1));
        assert_eq!(st.step_recovery(false), None);
        assert_eq!(st.under_streak, 0);
    }

    #[test]
    fn gpu_textures_use_os_ram_distinguishes_carveout_headroom_and_spill() {
        const MB: u64 = 1 << 20;
        const GB: u64 = 1 << 30;
        // 16 GB BIOS UMA carveout with 12 GB used: textures stay in dedicated L1.
        assert!(!gpu_textures_use_os_ram(true, 16 * GB, 12 * GB, 0));
        // 16 GB BIOS UMA carveout nearly full (15.6 GiB / 16,000 MiB used): affects OS RAM.
        assert!(gpu_textures_use_os_ram(true, 16 * GB, 16_000 * MB, 0));
        // Small UMA carveouts (BIOS Auto 512 MB or 4 GB): textures affect OS RAM.
        assert!(gpu_textures_use_os_ram(true, 512 * MB, 256 * MB, 0));
        assert!(gpu_textures_use_os_ram(true, 4 * GB, 2 * GB, 0));
        // Discrete 8 GB GPU: only when shared L0 spill is significant.
        assert!(!gpu_textures_use_os_ram(false, 8 * GB, 7 * GB, 0));
        assert!(gpu_textures_use_os_ram(false, 8 * GB, 8 * GB, 512 * MB));
    }

    #[test]
    fn ram_recover_floor_scales_with_os_ram_partition() {
        const MB: u64 = 1 << 20;
        const GB: u64 = 1 << 30;
        assert_eq!(ram_recover_floor(16 * GB), 1536 * MB);
        assert_eq!(ram_recover_floor(32 * GB), 2560 * MB);
        assert_eq!(ram_recover_floor(0), 2560 * MB);
    }
}
