#![windows_subsystem = "windows"]

#[path = "../tools/hw_detect.rs"]
mod hw_detect;
#[path = "../tools/safeguards.rs"]
mod safeguards;

fn caps_from_hw(hw: &hw_detect::HardwareReport) -> safeguards::HardwareCaps {
    safeguards::HardwareCaps {
        is_uma: hw.gpu.is_uma,
        dedicated_mb: hw.gpu.dedicated_mb,
        wddm_budget_mb: hw.gpu.wddm_budget_mb,
        os_ram_mb: hw.os_ram_mb,
        total_uma_mb: hw.total_uma_mb,
        is_nvidia_rtx: hw.gpu.vendor.is_nvidia(),
        is_amd: hw.gpu.vendor.is_amd(),
        is_rdna4: hw.gpu.vendor.is_rdna4(),
        is_intel: hw.gpu.vendor.is_intel(),
    }
}

fn upsert_ini_key(path: &Path, key: &str, value: &str) {
    let text = fs::read_to_string(path).unwrap_or_default();
    let mut found = false;
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with(';')
            && !trimmed.starts_with('#')
            && let Some((k, _)) = trimmed.split_once('=')
            && k.trim().eq_ignore_ascii_case(key)
        {
            out.push(format!("{key} = {value}"));
            found = true;
            continue;
        }
        out.push(line.to_owned());
    }
    if !found {
        out.push(format!("{key} = {value}"));
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(path, out.join("\r\n") + "\r\n");
}

/// Portable ZIP and source-build parity: on first launch with no `configured = 1`
/// stamp in `runner\options.ini`, detect hardware and write the exact same
/// safe RAM/VRAM/Resolution combo that the installer would apply.
fn ensure_first_run_configured(runner_dir: &Path, data_dir: &Path, hw: &hw_detect::HardwareReport) {
    let opts_path = runner_dir.join("options.ini");
    let opts = parse_options(&opts_path);
    if opt(&opts, "configured", "0") == "1" {
        return;
    }
    let caps = caps_from_hw(hw);
    let ram = safeguards::RamTier::detect(caps.os_ram_mb);
    let vram = safeguards::VramTier::detect(caps.is_uma, caps.dedicated_mb, caps.total_uma_mb);
    let total_uma = if caps.total_uma_mb > 0 { caps.total_uma_mb } else { caps.os_ram_mb };
    let res = safeguards::max_resolution_for(vram, total_uma);
    let plan = safeguards::derive_plan(&caps, ram, vram, res);
    let (vendor_opts, vendor_settings) = hw_detect::vendor_and_cpu_overrides(&hw.gpu, hw.cpu_tuning);

    upsert_ini_key(&opts_path, "configured", "1");
    upsert_ini_key(&opts_path, "safeguards", "off");
    upsert_ini_key(&opts_path, "ram_tier", ram.key());
    upsert_ini_key(&opts_path, "vram_tier", vram.key());
    upsert_ini_key(&opts_path, "console", plan.console);
    upsert_ini_key(&opts_path, "uma_mode", plan.uma_mode);
    upsert_ini_key(
        &opts_path,
        "card_budget",
        &if plan.card_budget_mb > 0 { plan.card_budget_mb.to_string() } else { "default".to_owned() },
    );
    upsert_ini_key(
        &opts_path,
        "stream_budget",
        &if plan.stream_budget_mb > 0 { plan.stream_budget_mb.to_string() } else { "default".to_owned() },
    );
    upsert_ini_key(
        &opts_path,
        "ram_budget",
        &if plan.ram_budget_mb > 0 { plan.ram_budget_mb.to_string() } else { "default".to_owned() },
    );
    upsert_ini_key(
        &opts_path,
        "kept_mips_mb",
        &if plan.kept_mips_mb > 0 { plan.kept_mips_mb.to_string() } else { "default".to_owned() },
    );
    upsert_ini_key(&opts_path, "alias_share", plan.alias_share);
    upsert_ini_key(&opts_path, "drawn_cap", &plan.drawn_cap.to_string());
    upsert_ini_key(&opts_path, "purge_dxil", plan.purge_dxil);
    for (k, v) in vendor_opts {
        upsert_ini_key(&opts_path, k, v);
    }

    let settings_path = data_dir.join("7952987A").join("settings.ini");
    if !settings_path.is_file() {
        let mut lines = vec![
            "[picture]".to_owned(),
            format!("resolution = {}", plan.resolution.resolution_str()),
            format!("upscaler_mode = {}", plan.upscaler_mode),
            "frame_generation = off".to_owned(),
            format!("texture_detail = {}", match plan.texture_drop { 0 => "full", 1 => "-1", _ => "-2" }),
            "global_illumination_quality = medium".to_owned(),
        ];
        for (k, v) in vendor_settings {
            lines.push(format!("{k} = {v}"));
        }
        if let Some(parent) = settings_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&settings_path, lines.join("\r\n") + "\r\n");
    }
}

use std::collections::HashMap;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const EXIT_RELAUNCH: i32 = 75;
const EXIT_BENCHMARK: i32 = 76;
const EXIT_BENCHMARK_PORTWATCH_X: i32 = 77;
const EXIT_BENCHMARK_PORTWATCH_S: i32 = 78;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BenchProfile {
    Custom,
    PortWatchSeriesX,
    PortWatchSeriesS,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BenchTrack {
    Quick60s,
    PortWatchShort,
    Reference7Pass,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BenchUpscaler {
    Auto,
    Fsr,
    Xess,
    Dlss,
    DittoSr,
    Native,
}

impl BenchUpscaler {
    fn from_arg(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "fsr" => Some(Self::Fsr),
            "xess" => Some(Self::Xess),
            "dlss" => Some(Self::Dlss),
            "dittosr" | "ditto" => Some(Self::DittoSr),
            "native" | "off" | "taau" | "title" => Some(Self::Native),
            _ => None,
        }
    }

    fn resolve(self) -> Self {
        match self {
            Self::Auto => Self::Native,
            explicit => explicit,
        }
    }
}

fn stage_isolated_benchmark_settings(
    root: &Path,
    runner_dir: &Path,
    iso_data_dir: &Path,
    profile: BenchProfile,
    upscaler_choice: BenchUpscaler,
) -> Result<(), String> {
    let user_settings_path = runner_dir.join("data").join("7952987A").join("settings.ini");
    let iso_settings_path = iso_data_dir.join("7952987A").join("settings.ini");
    if let Some(parent) = iso_settings_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }

    match profile {
        BenchProfile::Custom => {
            if user_settings_path.is_file() {
                fs::copy(&user_settings_path, &iso_settings_path)
                    .map_err(|e| format!("Failed to stage isolated settings.ini: {e}"))?;
            } else {
                fs::write(&iso_settings_path, "[picture]\r\nframe_generation = off\r\n")
                    .map_err(|e| format!("Failed to write isolated settings.ini: {e}"))?;
            }
            // VIrage and PortWatch require Frame Generation OFF for measured runs.
            upsert_ini_key(&iso_settings_path, "frame_generation", "off");
        }
        BenchProfile::PortWatchSeriesX | BenchProfile::PortWatchSeriesS => {
            let template_name = if profile == BenchProfile::PortWatchSeriesS {
                "settings-series-s.ini"
            } else {
                "settings-series-x-true.ini"
            };
            let preset_src = root.join("presets").join(template_name);
            let fallback_src = root.join("presets").join("settings-series-x-true.ini");
            if preset_src.is_file() {
                fs::copy(&preset_src, &iso_settings_path)
                    .map_err(|e| format!("Failed to stage {}: {e}", preset_src.display()))?;
            } else if fallback_src.is_file() {
                fs::copy(&fallback_src, &iso_settings_path)
                    .map_err(|e| format!("Failed to stage {}: {e}", fallback_src.display()))?;
            } else {
                fs::write(&iso_settings_path, "[picture]\r\n\r\n[untested]\r\n")
                    .map_err(|e| format!("Failed to create isolated settings.ini: {e}"))?;
            }

            let resolved_up = upscaler_choice.resolve();

            let res = if profile == BenchProfile::PortWatchSeriesX {
                "3840x2160"
            } else {
                "1920x1080"
            };

            upsert_ini_key(&iso_settings_path, "resolution", res);
            upsert_ini_key(&iso_settings_path, "frame_rate", "60");
            upsert_ini_key(&iso_settings_path, "borderless", "on");
            upsert_ini_key(&iso_settings_path, "frame_generation", "off");
            upsert_ini_key(&iso_settings_path, "upscaler_sharpening", "off");
            upsert_ini_key(&iso_settings_path, "texture_detail", "full");
            upsert_ini_key(&iso_settings_path, "motion_blur", "off");
            upsert_ini_key(&iso_settings_path, "scaling_mode", "2/3");
            upsert_ini_key(&iso_settings_path, "taa", "default");
            upsert_ini_key(&iso_settings_path, "global_illumination_quality", "medium");
            upsert_ini_key(&iso_settings_path, "rt_directional_shadows", "low");
            upsert_ini_key(&iso_settings_path, "rt_local_shadows", "low");
            upsert_ini_key(&iso_settings_path, "rt_dynamic_shadows", "on");

            match resolved_up {
                BenchUpscaler::Fsr => {
                    upsert_ini_key(&iso_settings_path, "upscaler", "fsr");
                    upsert_ini_key(&iso_settings_path, "upscaler_mode", "quality");
                }
                BenchUpscaler::Xess => {
                    // MERLIN maps `upscaler = xess` + `upscaler_mode = quality` (0.667 / 1.50x)
                    // directly to Intel XeSS SDK `UltraQuality` (2560x1440 -> 3840x2160, 1280x720 -> 1920x1080).
                    upsert_ini_key(&iso_settings_path, "upscaler", "xess");
                    upsert_ini_key(&iso_settings_path, "upscaler_mode", "quality");
                }
                BenchUpscaler::Dlss => {
                    upsert_ini_key(&iso_settings_path, "upscaler", "dlss");
                    upsert_ini_key(&iso_settings_path, "upscaler_mode", "quality");
                }
                BenchUpscaler::DittoSr => {
                    upsert_ini_key(&iso_settings_path, "upscaler", "dittosr");
                    upsert_ini_key(&iso_settings_path, "upscaler_mode", "quality");
                }
                BenchUpscaler::Native | BenchUpscaler::Auto => {
                    upsert_ini_key(&iso_settings_path, "upscaler", "off");
                    upsert_ini_key(&iso_settings_path, "upscaler_mode", "quality");
                }
            }
        }
    }
    Ok(())
}
const MB_OK: u32 = 0x0000_0000;
const MB_YESNO: u32 = 0x0000_0004;
const MB_ICONERROR: u32 = 0x0000_0010;
const MB_ICONWARNING: u32 = 0x0000_0030;
const MB_ICONINFORMATION: u32 = 0x0000_0040;
const MB_DEFBUTTON1: u32 = 0x0000_0000;
const IDYES: i32 = 6;
const SW_SHOWNORMAL: i32 = 1;

#[link(name = "user32")]
unsafe extern "system" {
    fn MessageBoxW(hwnd: *mut core::ffi::c_void, text: *const u16, caption: *const u16, flags: u32) -> i32;
    fn AllowSetForegroundWindow(dw_process_id: u32) -> i32;
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        hwnd: *mut core::ffi::c_void,
        op: *const u16,
        file: *const u16,
        params: *const u16,
        dir: *const u16,
        show: i32,
    ) -> isize;
}

#[repr(C)]
#[derive(Default)]
struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemTime(st: *mut SystemTime);
}

fn utc_stamp() -> String {
    let mut st = SystemTime::default();
    // SAFETY: valid stack struct filled by GetSystemTime.
    unsafe { GetSystemTime(&mut st) };
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}Z",
        st.year, st.month, st.day, st.hour, st.minute, st.second
    )
}

fn show_info(title: &str, message: &str) {
    let mut t: Vec<u16> = std::ffi::OsStr::new(title).encode_wide().collect();
    t.push(0);
    let mut m: Vec<u16> = std::ffi::OsStr::new(message).encode_wide().collect();
    m.push(0);
    // SAFETY: null-terminated UTF-16 buffers valid for the duration of the call.
    unsafe {
        MessageBoxW(core::ptr::null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
    }
}

fn open_file_shell(path: &Path) {
    let mut op: Vec<u16> = std::ffi::OsStr::new("open").encode_wide().collect();
    op.push(0);
    let mut file: Vec<u16> = path.as_os_str().encode_wide().collect();
    file.push(0);
    // SAFETY: null-terminated UTF-16 buffers valid for the duration of the call.
    unsafe {
        let _ = ShellExecuteW(
            core::ptr::null_mut(),
            op.as_ptr(),
            file.as_ptr(),
            core::ptr::null(),
            core::ptr::null(),
            SW_SHOWNORMAL,
        );
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?.flatten() {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if from.is_file() {
            fs::copy(&from, &to).map_err(|e| format!("copy {} -> {}: {e}", from.display(), to.display()))?;
        }
    }
    Ok(())
}

fn collect_pass_dirs(series_dir: &Path) -> Vec<std::path::PathBuf> {
    let Ok(rd) = fs::read_dir(series_dir) else {
        return Vec::new();
    };
    let mut dirs: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("pass_"))
        })
        .collect();
    dirs.sort();
    dirs
}

fn extract_json_str(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = text[pos + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn apply_options_env(
    cmd: &mut Command,
    opts: &HashMap<String, String>,
    hw: &hw_detect::HardwareReport,
    caps: &safeguards::HardwareCaps,
    runner_dir: &Path,
    bin_dir: &Path,
    safeguards_on: bool,
    profile: bool,
) {
    cmd.env("MERLIN_SAFEGUARDS", if safeguards_on { "on" } else { "off" });
    cmd.env("MERLIN_CACHE_DIR", runner_dir.join("cache"));
    cmd.env("MERLIN_DATA_DIR", runner_dir.join("data"));
    cmd.env("MERLIN_CONTROLS_INI", runner_dir.join("controls.ini"));
    cmd.env("MERLIN_OPTIONS_INI", runner_dir.join("options.ini"));
    cmd.env("MERLIN_FSR_PATH", bin_dir.join("fsr"));
    let xess_dir = bin_dir.join("xess");
    if xess_dir.is_dir() {
        cmd.env("MERLIN_XESS_PATH", xess_dir);
    }
    let dittosr_dir = bin_dir.join("dittosr");
    if dittosr_dir.is_dir() {
        cmd.env("MERLIN_DITTOSR_PATH", dittosr_dir);
    }
    cmd.env("MERLIN_DISPLAY_MODE", "borderless");
    cmd.env("MERLIN_BORDERLESS_EXACT", "1");
    cmd.env("MERLIN_PACK_COPIES", "1");
    cmd.env("MERLIN_DESCRIPTOR_STRIPES", "1");
    cmd.env("MERLIN_COPY_MEMO", "1");
    cmd.env("MERLIN_TEXTURE_AT_CACHE", "1");
    match opt(opts, "alias_share", "default") {
        "on" | "1" | "true" => { cmd.env("MERLIN_ALIAS_SHARE", "1"); }
        "off" | "0" | "false" => { cmd.env("MERLIN_ALIAS_SHARE", "0"); }
        _ => {}
    }
    match opt(opts, "uma_mode", "default") {
        "on" | "1" | "true" | "auto" => { cmd.env("MERLIN_UMA_MODE", "1"); }
        "off" | "0" | "false" => { cmd.env("MERLIN_UMA_MODE", "0"); }
        _ => {}
    }
    match opt(opts, "purge_dxil", "default") {
        "on" | "1" | "true" => { cmd.env("MERLIN_PURGE_DXIL", "1"); }
        "off" | "0" | "false" => { cmd.env("MERLIN_PURGE_DXIL", "0"); }
        _ => {}
    }
    match opt(opts, "large_pages", "default") {
        "on" | "1" | "true" => { cmd.env("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1"); }
        "off" | "0" | "false" => {}
        _ => {
            if caps.os_ram_mb >= 28 * 1024 {
                cmd.env("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1");
            }
        }
    }
    let tex_filter = opt(opts, "texture_filtering", "default");
    if matches!(tex_filter, "16x" | "16x-sharp") {
        cmd.env("MERLIN_TEXTURE_FILTERING", tex_filter);
    }
    cmd.env("MERLIN_MOUSE_CAMERA", "direct");
    cmd.env("MERLIN_KEYBOARD_DRIVING", "1");
    cmd.env("MERLIN_VEHICLE_AUTO_CENTER", "0");
    if opt(opts, "shader_replace", "on") == "off" {
        let none_dir = bin_dir.join("shader-replace-none");
        let _ = fs::create_dir_all(&none_dir);
        cmd.env("MERLIN_SHADER_REPLACE", none_dir);
    } else {
        let sr_dir = bin_dir.join("shader-replace");
        if sr_dir.is_dir() {
            cmd.env("MERLIN_SHADER_REPLACE", sr_dir);
        }
    }
    if profile {
        cmd.env("MERLIN_CARD_TIMES", "1");
    }
    let set_if_not_default = |cmd: &mut Command, key: &str, env_name: &str, default: &str| {
        let v = opt(opts, key, default);
        if v != "default" {
            cmd.env(env_name, v);
        }
    };
    set_if_not_default(cmd, "frame_rate", "MERLIN_FRAME_RATE", "default");
    set_if_not_default(cmd, "wave_lanes", "MERLIN_HOST_MAX_WAVE", "default");
    set_if_not_default(cmd, "fsr_version", "MERLIN_FSR_VERSION", hw.default_fsr_version());
    set_if_not_default(cmd, "fsr_fg_version", "MERLIN_FSR_FG_VERSION", hw.default_fsr_fg_version());
    set_if_not_default(cmd, "xess_fg", "MERLIN_XESS_FG", "off");
    set_if_not_default(cmd, "kept_mips_mb", "MERLIN_KEPT_MIPS_MB", "default");
    set_if_not_default(cmd, "ram_budget", "MERLIN_RAM_BUDGET_MB", "default");
    set_if_not_default(cmd, "drawn_cap", "MERLIN_DRAWN_CAP", "default");
    set_if_not_default(cmd, "compile_threads", "MERLIN_PRELOAD_THREADS", "default");
    set_if_not_default(cmd, "heap_nonuniform", "MERLIN_HEAP_NONUNIFORM", "default");
    set_if_not_default(cmd, "amd_leave_out", "MERLIN_AMD_LEAVE_OUT", "default");
    set_if_not_default(cmd, "amd_fast_lower", "MERLIN_AMD_FAST_LOWER", "default");
    set_if_not_default(cmd, "amd_fast_fp", "MERLIN_AMD_FAST_FP", "default");
    set_if_not_default(cmd, "panel_corner", "MERLIN_PANEL_CORNER", "default");
    set_if_not_default(cmd, "panel_opacity", "MERLIN_PANEL_OPACITY", "default");
    set_if_not_default(cmd, "audio_gain", "MERLIN_DSP_GAIN", "default");
    set_if_not_default(cmd, "shader_save", "MERLIN_SHADER_SAVE", "default");
    set_if_not_default(cmd, "shader_save_only", "MERLIN_SHADER_SAVE_ONLY", "default");
    set_if_not_default(cmd, "recording_threads", "MERLIN_SUBRENDER_WORKERS", "default");
    match opt(opts, "ace_compute", "default") {
        "off" | "0" => { cmd.env("MERLIN_OPT_ACE_COMPUTE", "0"); }
        "on" | "1" => { cmd.env("MERLIN_OPT_ACE_COMPUTE", "1"); }
        _ => {}
    }
    match opt(opts, "fence_wait", "default") {
        "off" | "0" => { cmd.env("MERLIN_OPT_FENCE_WAIT", "0"); }
        "on" | "1" => { cmd.env("MERLIN_OPT_FENCE_WAIT", "1"); }
        _ => {}
    }
    match opt(opts, "gpu_pacer", "default") {
        "off" | "0" => { cmd.env("MERLIN_OPT_GPU_PACER", "0"); }
        "on" | "1" => { cmd.env("MERLIN_OPT_GPU_PACER", "1"); }
        _ => {}
    }
    let late_most = opt(opts, "late_most", "default");
    if late_most != "default" && late_most.parse::<usize>().is_ok_and(|n| n >= 64) {
        cmd.env("MERLIN_LATE_MOST", late_most);
    }
    match opt(opts, "pace_present", "default") {
        "off" | "0" => { cmd.env("MERLIN_OPT_PACE_PRESENT", "0"); }
        "on" | "1" => { cmd.env("MERLIN_OPT_PACE_PRESENT", "1"); }
        _ => {}
    }
    match opt(opts, "tlas_fast_build", "off") {
        "off" | "0" => { cmd.env("MERLIN_OPT_TLAS_FAST_BUILD", "0"); }
        "on" | "1" => { cmd.env("MERLIN_OPT_TLAS_FAST_BUILD", "1"); }
        _ => {}
    }
    match opt(opts, "controls", "default") {
        "mnk" => { cmd.env("MERLIN_CONTROLS", "mnk"); }
        "pad" => { cmd.env("MERLIN_CONTROLS", "pad"); }
        "auto" => { cmd.env("MERLIN_CONTROLS", "auto"); }
        _ => {}
    }
    match opt(opts, "mouse_camera", "default") {
        "stick" => { cmd.env("MERLIN_MOUSE_CAMERA", "stick"); }
        "direct" => { cmd.env("MERLIN_MOUSE_CAMERA", "direct"); }
        _ => {}
    }
    match opt(opts, "keyboard_driving", "default") {
        "off" | "0" => { cmd.env("MERLIN_KEYBOARD_DRIVING", "0"); }
        "on" | "1" => { cmd.env("MERLIN_KEYBOARD_DRIVING", "1"); }
        _ => {}
    }
    match opt(opts, "vehicle_auto_center", "default") {
        "on" | "1" => { cmd.env("MERLIN_VEHICLE_AUTO_CENTER", "1"); }
        "off" | "0" => { cmd.env("MERLIN_VEHICLE_AUTO_CENTER", "0"); }
        _ => {}
    }
    if opt(opts, "uma_zerocopy", "off") == "on" {
        cmd.env("MERLIN_UMA_ZEROCOPY", "1");
    }
    if opt(opts, "gpu_debug", "off") == "on" {
        cmd.env("MERLIN_D3D12_DRED", "1");
    }
    let pipeline_wait = opt(opts, "pipeline_wait", "4");
    if pipeline_wait != "full" {
        cmd.env("MERLIN_PIPELINE_WAIT_MS", pipeline_wait);
    }
    let cpu_cores = opt(opts, "cpu_cores", "fast");
    if cpu_cores != "fast" {
        cmd.env("MERLIN_CORES", cpu_cores);
    }
    let leave_out = opt(opts, "leave_out", "none");
    if leave_out != "none" {
        cmd.env("MERLIN_LEAVE_OUT", leave_out);
    }
    if opt(opts, "fg_hudless", "on") == "off" {
        cmd.env("MERLIN_FG_HUDLESS", "0");
    }
    if opt(opts, "mesh_counts", "default") == "exact" {
        cmd.env("MERLIN_MESH_COUNTS", "exact");
    }
    match opt(opts, "no_live_quads", "default") {
        "off" => { cmd.env("MERLIN_NO_LIVE_QUADS", "0"); }
        "default" => {}
        other => { cmd.env("MERLIN_NO_LIVE_QUADS", other); }
    }
    if opt(opts, "defer_discards", "off") == "on" {
        cmd.env("MERLIN_DEFER_DISCARDS", "1");
    }
    if opt(opts, "pipeline_hold", "all") == "drawn" {
        cmd.env("MERLIN_PIPELINE_HOLD", "drawn");
    }
    if opt(opts, "fg_proxy", "off") == "on" {
        cmd.env("MERLIN_FSR_FG_PROXY", "1");
    }
    if opt(opts, "game_taa", "auto") == "keep" {
        cmd.env("MERLIN_KEEP_GAME_TAA", "1");
    }
    if opt(opts, "bindings_only", "off") == "on" {
        cmd.env("MERLIN_BINDINGS_ONLY", "1");
    }
    let prompts = opt(opts, "prompts", "auto");
    if prompts != "auto" {
        cmd.env("MERLIN_PROMPTS", prompts);
    }
    match opt(opts, "heap_first_lane", "default") {
        "on" => { cmd.env("MERLIN_HEAP_FIRST_LANE", "1"); }
        "off" => { cmd.env("MERLIN_HEAP_FIRST_LANE", "0"); }
        _ => {}
    }
    if opt(opts, "audio_reverb", "on") == "off" {
        cmd.env("MERLIN_DSP_CONVOLVE", "0");
    }
    if opt(opts, "byte_views", "default") == "off" {
        cmd.env("MERLIN_BYTE_VIEWS", "0");
    }
    let shot_iv = opt(opts, "screenshot_interval", "default");
    if !matches!(shot_iv, "default" | "off" | "0" | "none" | "") {
        cmd.env("MERLIN_SCREENSHOT_INTERVAL_S", shot_iv);
    }
}

fn run_virage_benchmark(
    root: &Path,
    runner_dir: &Path,
    merlin_exe: &Path,
    game_exe: &Path,
    bench_profile: BenchProfile,
    bench_upscaler: BenchUpscaler,
    bench_track: BenchTrack,
    cli_console: Option<bool>,
    open_report: bool,
) -> Result<(i32, String), String> {
    let base_virage_dir = runner_dir.join("virage");
    let virage_dir = if base_virage_dir.join("VIrage-App.exe").is_file() {
        base_virage_dir.clone()
    } else {
        fs::read_dir(&base_virage_dir)
            .ok()
            .and_then(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .find(|p| p.is_dir() && p.join("VIrage-App.exe").is_file())
            })
            .unwrap_or_else(|| base_virage_dir.clone())
    };
    let src_mods = virage_dir.join("mods");
    let dll_src = ["VIrage.asi", "VIrage.dll"]
        .iter()
        .map(|n| src_mods.join(n))
        .find(|p| p.is_file());
    let ini_src = src_mods.join("VIrage.ini");
    let routes_src = src_mods.join("routes");
    let tracks_src = src_mods.join("tracks");
    let app_exe = virage_dir.join("VIrage-App.exe");
    let missing = dll_src.is_none()
        || !ini_src.is_file()
        || !routes_src.is_dir()
        || !tracks_src.is_dir()
        || !app_exe.is_file();
    if missing {
        show_info(
            "MERLIN — VIrage Benchmark Not Installed",
            &format!(
                "Powered by VIrage (GPL-3.0-or-later)\nhttps://github.com/VIrage-bench/VIrage\n\nTo run benchmarks from MERLIN, download a VIrage headless release (virage-v1.1.2-headless-win-x64.zip or newer) and extract it into:\n  {}\n\nExpected files:\n  mods\\VIrage.asi (or VIrage.dll), mods\\VIrage.ini, mods\\routes\\, mods\\tracks\\, and VIrage-App.exe.",
                virage_dir.display()
            ),
        );
        return Ok((0, String::new()));
    }
    let dll_src = dll_src.unwrap();
    let track_rel = match bench_track {
        BenchTrack::Reference7Pass => "tracks/virage-reference.toml",
        BenchTrack::PortWatchShort => "tracks/portwatch-short.toml",
        BenchTrack::Quick60s => "routes/city_60s.flight",
    };
    let run_dir = runner_dir.join("benchmarks").join(utc_stamp());
    let iso_mods = run_dir.join("mods");
    let iso_data_dir = run_dir.join("data");
    let series_dir = run_dir.join("series");
    let metrics_dir = series_dir.join("metrics");
    let shots_dir = run_dir.join("screenshots");
    fs::create_dir_all(&iso_mods).map_err(|e| format!("Failed to create {}: {e}", iso_mods.display()))?;
    fs::create_dir_all(&iso_data_dir).map_err(|e| format!("Failed to create {}: {e}", iso_data_dir.display()))?;
    fs::create_dir_all(&metrics_dir).map_err(|e| format!("Failed to create {}: {e}", metrics_dir.display()))?;
    fs::create_dir_all(&shots_dir).map_err(|e| format!("Failed to create {}: {e}", shots_dir.display()))?;

    // Isolated mod directory: VIrage ASI/DLL + INI + routes + tracks only.
    let dll_leaf = dll_src.file_name().unwrap_or_else(|| std::ffi::OsStr::new("VIrage.asi"));
    fs::copy(&dll_src, iso_mods.join(dll_leaf))
        .map_err(|e| format!("Failed to stage VIrage DLL: {e}"))?;
    fs::copy(&ini_src, iso_mods.join("VIrage.ini"))
        .map_err(|e| format!("Failed to stage VIrage.ini: {e}"))?;
    copy_dir_recursive(&routes_src, &iso_mods.join("routes"))?;
    copy_dir_recursive(&tracks_src, &iso_mods.join("tracks"))?;

    let mut cmd = Command::new(merlin_exe);
    cmd.current_dir(runner_dir);
    cmd.creation_flags(CREATE_NO_WINDOW);
    for (k, _) in env::vars() {
        if k.to_ascii_uppercase().starts_with("MERLIN_") {
            cmd.env_remove(k);
        }
    }
    let hw = hw_detect::detect_hardware();
    stage_isolated_benchmark_settings(
        root,
        runner_dir,
        &iso_data_dir,
        bench_profile,
        bench_upscaler,
    )?;
    let caps = caps_from_hw(&hw);
    let opts = parse_options(&runner_dir.join("options.ini"));
    let is_portwatch = bench_profile != BenchProfile::Custom;
    let safeguards_on = !is_portwatch
        && matches!(opt(&opts, "safeguards", "off"), "1" | "on" | "true" | "enabled");
    let profile = matches!(opt(&opts, "profile", "off"), "on" | "1" | "true");
    let card_budget_mb = (!is_portwatch)
        .then(|| opt(&opts, "card_budget", "default").parse::<u64>().ok().filter(|&mb| mb > 0))
        .flatten();
    let stream_budget_mb = (!is_portwatch)
        .then(|| opt(&opts, "stream_budget", "default").parse::<u64>().ok().filter(|&mb| mb > 0))
        .flatten();
    let series_s = match bench_profile {
        BenchProfile::PortWatchSeriesX => false,
        BenchProfile::PortWatchSeriesS => true,
        BenchProfile::Custom => match cli_console {
            Some(v) => v,
            None => match opt(&opts, "console", "default") {
                "series-s" | "seriess" | "s" => true,
                "series-x" | "seriesx" | "x" => false,
                _ => card_budget_mb.is_some_and(|mb| mb <= 6_500) || hw.prefer_series_s(),
            },
        },
    };
    let clamp = safeguards::clamp_runtime_request(
        &caps,
        safeguards_on,
        safeguards::RuntimeRequest {
            console_series_s: series_s,
            resolution: None,
            card_budget_mb,
            stream_budget_mb,
            kept_mips_mb: None,
        },
    );
    let bin_dir = runner_dir.join("bin");
    apply_options_env(
        &mut cmd,
        &opts,
        &hw,
        &caps,
        runner_dir,
        &bin_dir,
        safeguards_on,
        profile,
    );
    // Point MERLIN_DATA_DIR at the isolated benchmark copy so user gameplay settings & saves stay untouched.
    cmd.env("MERLIN_DATA_DIR", &iso_data_dir);
    cmd.env("MERLIN_MODS_DIR", &iso_mods);
    // Rule-compliant peak benchmark hygiene: disable Frame Gen, disable DRED debug overhead,
    // keep lossless PREFER_FAST_TRACE RT BVHs, and free ~900 MB of post-preload DXIL RAM.
    cmd.env_remove("MERLIN_XESS_FG");
    cmd.env_remove("MERLIN_D3D12_DRED");
    cmd.env("MERLIN_OPT_TLAS_FAST_BUILD", "0");
    cmd.env("MERLIN_PURGE_DXIL", "1");
    if is_portwatch {
        cmd.env("MERLIN_SAFEGUARDS", "off");
        cmd.env_remove("MERLIN_TEXTURE_FILTERING");
        cmd.env_remove("MERLIN_RAM_BUDGET_MB");
        cmd.env_remove("MERLIN_FRAME_RATE");
        cmd.env_remove("MERLIN_KEPT_MIPS_MB");
        if caps.is_uma {
            cmd.env("MERLIN_UMA_MODE", "1");
        } else {
            cmd.env_remove("MERLIN_UMA_MODE");
        }
    }
    // VIrage v1.1.1 launcher contract env vars (+ post-run verified snapshots).
    cmd.env("VIRAGE_AUTO", "1");
    cmd.env("VIRAGE_EXIT", "1");
    cmd.env("VIRAGE_SNAPSHOTS", "1");
    cmd.env("VIRAGE_ROUTE", track_rel);
    cmd.env("VIRAGE_SERIES_DIR", &series_dir);
    match bench_track {
        BenchTrack::Reference7Pass => match bench_profile {
            BenchProfile::PortWatchSeriesX => {
                cmd.env("VIRAGE_PRESET", "portwatch-series-x");
                cmd.env("VIRAGE_RUNS", "1");
                cmd.env("VIRAGE_WARMUP_RUNS", "1");
            }
            BenchProfile::PortWatchSeriesS => {
                cmd.env("VIRAGE_PRESET", "portwatch-series-s");
                cmd.env("VIRAGE_RUNS", "1");
                cmd.env("VIRAGE_WARMUP_RUNS", "1");
            }
            BenchProfile::Custom => {}
        },
        BenchTrack::PortWatchShort => match bench_profile {
            BenchProfile::PortWatchSeriesX => {
                cmd.env("VIRAGE_PRESET", "portwatch-short-series-x");
                cmd.env("VIRAGE_RUNS", "1");
                cmd.env("VIRAGE_WARMUP_RUNS", "1");
            }
            BenchProfile::PortWatchSeriesS => {
                cmd.env("VIRAGE_PRESET", "portwatch-short-series-s");
                cmd.env("VIRAGE_RUNS", "1");
                cmd.env("VIRAGE_WARMUP_RUNS", "1");
            }
            BenchProfile::Custom => {}
        },
        BenchTrack::Quick60s => {
            let up_tag = match bench_upscaler.resolve() {
                BenchUpscaler::Xess => "xess",
                BenchUpscaler::Fsr => "fsr",
                BenchUpscaler::Dlss => "dlss",
                BenchUpscaler::DittoSr => "dittosr",
                BenchUpscaler::Native | BenchUpscaler::Auto => "native",
            };
            cmd.env("VIRAGE_LABEL", format!("merlin-{up_tag}"));
        }
    }
    cmd.env("BENCHMARK_RUN_DIR", &run_dir);
    cmd.env("BENCHMARK_METRICS_DIR", &metrics_dir);
    cmd.env("BENCHMARK_PORT_MANIFEST", series_dir.join("port.json"));
    cmd.env("MERLIN_PERF_OVERLAY", "full");
    cmd.env("MERLIN_SCREENSHOT_DIR", &shots_dir);
    // VIrage already captures post-run full-resolution verification PNGs (`VIRAGE_SNAPSHOTS=1`)
    // outside the measured window; keep mid-run interval readbacks off unless explicitly requested
    // in `options.ini` (`screenshot_interval = <seconds>`) so 4K readbacks never add hitches.
    let bench_shot_iv = match opt(&opts, "screenshot_interval", "default") {
        "off" | "0" | "none" | "default" | "" => "off",
        custom => custom,
    };
    if bench_shot_iv != "off" {
        cmd.env("MERLIN_SCREENSHOT_INTERVAL_S", bench_shot_iv);
    }

    let log_path = run_dir.join("merlin.log");
    let err_path = run_dir.join("merlin.err");
    let stdout_file = File::create(&log_path)
        .map_err(|e| format!("Failed to open {}: {e}", log_path.display()))?;
    let stderr_file = File::create(&err_path)
        .map_err(|e| format!("Failed to open {}: {e}", err_path.display()))?;
    cmd.stdout(Stdio::from(stdout_file));
    cmd.stderr(Stdio::from(stderr_file));

    cmd.arg("run").arg(game_exe).arg("--execute");
    if clamp.console_series_s {
        cmd.arg("--console").arg("series-s");
    }
    if let Some(sb) = clamp.stream_budget_mb {
        cmd.arg("--stream-budget").arg(sb.to_string());
    }
    if let Some(cb) = clamp.card_budget_mb {
        cmd.arg("--card-budget").arg(cb.to_string());
    }

    // SAFETY: grants child merlin.exe permission to bring its window to the foreground.
    unsafe { let _ = AllowSetForegroundWindow(u32::MAX); }
    let status = cmd
        .status()
        .map_err(|e| format!("Failed to start {}: {e}", merlin_exe.display()))?;
    if let Ok(mut ef) = File::open(&err_path)
        && let Ok(mut of) = OpenOptions::new().append(true).open(&log_path)
    {
        let _ = io::copy(&mut ef, &mut of);
        let _ = of.flush();
    }
    let _ = fs::remove_file(&err_path);
    let logs_dir = runner_dir.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    let _ = fs::copy(&log_path, logs_dir.join("play.log"));
    let code = status.code().unwrap_or(1);

    let mut failures = Vec::new();
    if !run_dir.join("virage-loaded.txt").is_file() {
        failures.push("VIrage DLL did not load (virage-loaded.txt missing).".to_owned());
    }
    match code {
        0 => {}
        21 => failures.push("VIrage exit 21 (run_invalid): a measured run was rejected or not written.".to_owned()),
        22 => failures.push("VIrage exit 22 (setup_failed): check mods\\VIrage\\VIrage.log.".to_owned()),
        other => failures.push(format!("Unexpected game exit code {other}.")),
    }

    // Verify run documents and track_sha256 before presenting report.html.
    // Multi-pass tracks write one subfolder per pass (`series\pass_01_*..pass_07_*`).
    let pass_dirs = collect_pass_dirs(&series_dir);
    let verify_targets: Vec<std::path::PathBuf> = if pass_dirs.is_empty() {
        vec![series_dir.clone()]
    } else {
        pass_dirs.clone()
    };
    if failures.is_empty() {
        let expected_sha = track_rel
            .ends_with(".toml")
            .then(|| {
                Command::new(&app_exe)
                    .creation_flags(CREATE_NO_WINDOW)
                    .arg("resolve-track")
                    .arg(iso_mods.join(track_rel.replace('/', "\\")))
                    .arg("--json")
                    .output()
                    .ok()
                    .filter(|out| out.status.success())
                    .and_then(|out| {
                        extract_json_str(&String::from_utf8_lossy(&out.stdout), "track_sha256")
                    })
            })
            .flatten();

        for target_dir in &verify_targets {
            let label = target_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("series");
            let verify_ok = Command::new(&app_exe)
                .creation_flags(CREATE_NO_WINDOW)
                .arg("verify")
                .arg(target_dir)
                .output()
                .is_ok_and(|o| o.status.success());
            if !verify_ok {
                failures.push(format!("VIrage-App verify rejected run documents in {label}."));
                continue;
            }
            if let Some(ref sha) = expected_sha
                && let Ok(rd) = fs::read_dir(target_dir)
            {
                for ent in rd.flatten() {
                    let p = ent.path();
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.starts_with("run_")
                        && name.ends_with(".json")
                        && let Ok(doc) = fs::read_to_string(&p)
                        && !doc.contains(sha)
                    {
                        failures.push(format!(
                            "track_sha256 mismatch in {label}/{name} (expected {sha})."
                        ));
                    }
                }
            }
        }
    }

    let report = if !pass_dirs.is_empty() {
        // Build combined multi-pass report outside series_dir so series_dir stays untouched.
        let combined = run_dir.join("report.html");
        if failures.is_empty() && !combined.is_file() {
            let _ = Command::new(&app_exe)
                .creation_flags(CREATE_NO_WINDOW)
                .arg("report")
                .args(&pass_dirs)
                .arg("--out")
                .arg(&combined)
                .output();
        }
        if combined.is_file() {
            combined
        } else {
            pass_dirs[0].join("report.html")
        }
    } else {
        series_dir.join("report.html")
    };
    let _ = fs::write(
        run_dir.join("launcher-result.txt"),
        format!(
            "exit_code={code}\r\nreport={}\r\nfailures={}\r\n",
            report.display(),
            if failures.is_empty() { "none".to_owned() } else { failures.join(" | ") }
        ),
    );
    if failures.is_empty() && report.is_file() {
        if open_report {
            open_file_shell(&report);
        }
        Ok((0, String::new()))
    } else if failures.is_empty() {
        Err(format!("VIrage finished with exit 0, but report.html was not found in {}", series_dir.display()))
    } else {
        if code == 21 && report.is_file() && open_report {
            open_file_shell(&report);
        }
        Err(format!(
            "VIrage benchmark failed (Powered by VIrage — GPL-3.0-or-later):\n\n{}\n\nRun folder: {}",
            failures.join("\n"),
            run_dir.display()
        ))
    }
}

fn show_error(title: &str, message: &str) {
    let mut t: Vec<u16> = std::ffi::OsStr::new(title).encode_wide().collect();
    t.push(0);
    let mut m: Vec<u16> = std::ffi::OsStr::new(message).encode_wide().collect();
    m.push(0);
    // SAFETY: null-terminated UTF-16 buffers valid for the duration of the call.
    unsafe {
        MessageBoxW(core::ptr::null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR);
    }
}

fn ask_yes_no(title: &str, message: &str) -> bool {
    let mut t: Vec<u16> = std::ffi::OsStr::new(title).encode_wide().collect();
    t.push(0);
    let mut m: Vec<u16> = std::ffi::OsStr::new(message).encode_wide().collect();
    m.push(0);
    // SAFETY: null-terminated UTF-16 buffers valid for the duration of the call.
    unsafe {
        MessageBoxW(
            core::ptr::null_mut(),
            m.as_ptr(),
            t.as_ptr(),
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON1,
        ) == IDYES
    }
}

fn maybe_prompt_tight_hardware_safeguards(options_path: &Path, hw: &hw_detect::HardwareReport) {
    let opts = parse_options(options_path);
    let safeguards_on = matches!(opt(&opts, "safeguards", "off"), "1" | "on" | "true" | "enabled");
    if safeguards_on || opt(&opts, "safeguards_prompted", "0") == "1" {
        return;
    }
    let Some(reason) = safeguards::needs_tight_hardware_safeguards(&caps_from_hw(hw)) else {
        return;
    };
    let enable = ask_yes_no(
        "MERLIN — Enable Memory Safeguards?",
        &format!(
            "Tight hardware detected ({reason}).\n\nEnabling Safeguards helps prevent out-of-memory crashes and stutters by applying WDDM VRAM/RAM limits, mip-streaming frame pacing, and automatic memory recovery.\n\nEnable Safeguards now?\n(You can toggle Safeguards anytime in GameSetup.exe)"
        ),
    );
    upsert_ini_key(options_path, "safeguards_prompted", "1");
    if enable {
        upsert_ini_key(options_path, "safeguards", "on");
    }
}

fn parse_options(path: &Path) -> HashMap<String, String> {
    let mut opts = HashMap::new();
    let Ok(content) = fs::read_to_string(path) else {
        return opts;
    };
    for line in content.lines() {
        let stripped = match line.find([';', '#']) {
            Some(idx) => &line[..idx],
            None => line,
        }
        .trim();
        if stripped.is_empty() {
            continue;
        }
        if let Some((k, v)) = stripped.split_once('=') {
            opts.insert(k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase());
        }
    }
    opts
}

fn opt<'a>(opts: &'a HashMap<String, String>, key: &str, default: &'a str) -> &'a str {
    opts.get(key).map(String::as_str).unwrap_or(default)
}

fn resolve_game_exe(root: &Path, runner_dir: &Path) -> Result<std::path::PathBuf, String> {
    let local = root.join("game").join("game_scarlett_master.exe");
    if local.is_file() {
        return Ok(local);
    }
    if let Ok(env_dir) = env::var("MERLIN_GAME_DIR") {
        let p = std::path::PathBuf::from(env_dir.trim());
        let candidate = if p.is_file() { p } else { p.join("game_scarlett_master.exe") };
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if let Ok(saved) = fs::read_to_string(runner_dir.join("game_dir.txt")) {
        let trimmed = saved.trim().trim_matches('"');
        if !trimmed.is_empty() {
            let p = std::path::PathBuf::from(trimmed);
            let candidate = if p.is_file() { p } else { p.join("game_scarlett_master.exe") };
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "Game executable not found.\n\nExpected either:\n  {}\nor a valid game folder path saved in:\n  {}\n\nRun GameSetup.exe or MERLIN-Setup.exe to configure your game folder.",
        local.display(),
        runner_dir.join("game_dir.txt").display()
    ))
}

fn ensure_series_s_gi_safeguard(data_dir: &Path) {
    let settings = data_dir.join("7952987A").join("settings.ini");
    let text = fs::read_to_string(&settings).unwrap_or_else(|_| "[picture]\r\n".to_owned());
    let has_gi = text.lines().any(|line| {
        let t = line.trim_start();
        !t.starts_with(';')
            && !t.starts_with('#')
            && t.split_once('=')
                .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("global_illumination_quality"))
    });
    if !has_gi {
        if let Some(parent) = settings.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let updated = format!("{}\r\nglobal_illumination_quality = medium\r\n", text.trim_end());
        let _ = fs::write(&settings, updated);
    }
}

fn scan_max_run_id(dir: &Path) -> u32 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut max_id = 0u32;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.len() < 4 || !name[..3].eq_ignore_ascii_case("run") {
            continue;
        }
        let digits: String = name[3..].chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u32>() {
            max_id = max_id.max(n);
        }
    }
    max_id
}

fn allocate_run_id(root: &Path, logs_dir: &Path) -> u32 {
    let counter_path = logs_dir.join("next_run.txt");
    let saved = fs::read_to_string(&counter_path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok());
    let max_logs = scan_max_run_id(logs_dir);
    let max_docs = root
        .parent()
        .map(|p| scan_max_run_id(&p.join("docs").join("runs")))
        .unwrap_or(0);
    let run_id = saved
        .unwrap_or(0)
        .max(max_logs.saturating_add(1))
        .max(max_docs.saturating_add(1))
        .max(1);
    let _ = fs::write(&counter_path, format!("{}\r\n", run_id + 1));
    run_id
}

fn build_run_tag(series_s: bool, opts: &HashMap<String, String>, profile: bool) -> String {
    let mut tag = String::from(if series_s { "ss-" } else { "sx-" });
    let queue = match opt(opts, "recording_threads", "default") {
        "5" => {
            if matches!(opt(opts, "ace_compute", "default"), "off" | "0") {
                "5t-dir2"
            } else {
                "5t-ace"
            }
        }
        "6" => "6t",
        "7" => "7t",
        _ => "8t-sq",
    };
    tag.push_str(queue);
    if profile {
        tag.push_str("-prof");
    }
    if opt(opts, "gpu_debug", "off") == "on" {
        tag.push_str("-dbg");
    }
    if matches!(opt(opts, "fence_wait", "default"), "off" | "0") {
        tag.push_str("-nofw");
    }
    tag
}

fn append_runs_tsv(logs_dir: &Path, run_id: u32, tag: &str, log_name: &str, exit_code: i32) {
    let tsv = logs_dir.join("runs.tsv");
    let needs_header = !tsv.is_file();
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&tsv) {
        if needs_header {
            let _ = write!(f, "run_id\ttag\tlog_file\texit_code\r\n");
        }
        let _ = write!(f, "{run_id}\t{tag}\t{log_name}\t{exit_code}\r\n");
        let _ = f.flush();
    }
}

fn run() -> Result<(i32, String), String> {
    let mut cli_console: Option<bool> = None;
    let mut cli_profile: Option<bool> = None;
    let mut intro = false;
    let mut cli_benchmark = false;
    let mut cli_bench_track = BenchTrack::Quick60s;
    let mut cli_open_report = true;
    let mut cli_bench_profile = BenchProfile::Custom;
    let mut cli_bench_upscaler = BenchUpscaler::Auto;
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < raw_args.len() {
        let lower = raw_args[i].to_ascii_lowercase();
        if let Some(val) = lower.strip_prefix("--bench-upscaler=") {
            if let Some(u) = BenchUpscaler::from_arg(val) {
                cli_bench_upscaler = u;
            }
            i += 1;
            continue;
        }
        match lower.as_str() {
            "--series-s" | "-seriess" | "-s" => cli_console = Some(true),
            "--series-x" | "-seriesx" | "-x" => cli_console = Some(false),
            "--profile" | "-profile" | "-p" => cli_profile = Some(true),
            "--no-profile" | "-no-profile" => cli_profile = Some(false),
            "--intro" | "-intro" | "-i" => intro = true,
            "--benchmark" | "-benchmark" | "-b" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::Quick60s;
                cli_bench_profile = BenchProfile::Custom;
            }
            "--benchmark-reference" | "--benchmark-ref" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::Reference7Pass;
                cli_bench_profile = BenchProfile::Custom;
            }
            "--benchmark-portwatch-x" | "--bench-pw-x" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::Quick60s;
                cli_bench_profile = BenchProfile::PortWatchSeriesX;
            }
            "--benchmark-portwatch-x-short" | "--bench-pw-x-short" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::PortWatchShort;
                cli_bench_profile = BenchProfile::PortWatchSeriesX;
            }
            "--benchmark-portwatch-x-ref" | "--bench-pw-x-ref" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::Reference7Pass;
                cli_bench_profile = BenchProfile::PortWatchSeriesX;
            }
            "--benchmark-portwatch-s" | "--bench-pw-s" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::Quick60s;
                cli_bench_profile = BenchProfile::PortWatchSeriesS;
            }
            "--benchmark-portwatch-s-short" | "--bench-pw-s-short" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::PortWatchShort;
                cli_bench_profile = BenchProfile::PortWatchSeriesS;
            }
            "--benchmark-portwatch-s-ref" | "--bench-pw-s-ref" => {
                cli_benchmark = true;
                cli_bench_track = BenchTrack::Reference7Pass;
                cli_bench_profile = BenchProfile::PortWatchSeriesS;
            }
            "--no-open-report" | "--no-report" => cli_open_report = false,
            "--bench-upscaler" => {
                if let Some(next) = raw_args.get(i + 1)
                    && let Some(u) = BenchUpscaler::from_arg(next)
                {
                    cli_bench_upscaler = u;
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let exe = env::current_exe().map_err(|e| format!("Failed to resolve launcher path: {e}"))?;
    let root = exe
        .parent()
        .ok_or_else(|| "Failed to resolve workspace root directory".to_owned())?;

    let runner_dir = root.join("runner");
    let game_exe = resolve_game_exe(root, &runner_dir)?;
    let bin_dir = runner_dir.join("bin");
    let merlin_exe = bin_dir.join("merlin.exe");
    if !merlin_exe.is_file() {
        return Err(format!("MERLIN runtime binary not found:\n{}", merlin_exe.display()));
    }

    if cli_benchmark {
        return run_virage_benchmark(
            root,
            &runner_dir,
            &merlin_exe,
            &game_exe,
            cli_bench_profile,
            cli_bench_upscaler,
            cli_bench_track,
            cli_console,
            cli_open_report,
        );
    }

    let cache_dir = runner_dir.join("cache");
    let data_dir = runner_dir.join("data");
    let logs_dir = runner_dir.join("logs");
    let options_path = runner_dir.join("options.ini");
    fs::create_dir_all(&cache_dir).map_err(|e| format!("Failed to create cache dir: {e}"))?;
    fs::create_dir_all(&data_dir).map_err(|e| format!("Failed to create data dir: {e}"))?;
    fs::create_dir_all(&logs_dir).map_err(|e| format!("Failed to create logs dir: {e}"))?;

    let hw = hw_detect::detect_hardware();
    ensure_first_run_configured(&runner_dir, &data_dir, &hw);
    maybe_prompt_tight_hardware_safeguards(&options_path, &hw);

    loop {
        let opts = parse_options(&options_path);
        let safeguards_on = matches!(opt(&opts, "safeguards", "off"), "1" | "on" | "true" | "enabled");
        let caps = caps_from_hw(&hw);
        let card_budget_mb = opt(&opts, "card_budget", "default")
            .parse::<u64>()
            .ok()
            .filter(|&mb| mb > 0);
        let stream_budget_mb = opt(&opts, "stream_budget", "default")
            .parse::<u64>()
            .ok()
            .filter(|&mb| mb > 0);
        let mut series_s = match cli_console {
            Some(v) => v,
            None => match opt(&opts, "console", "default") {
                "series-s" | "seriess" | "s" => true,
                "series-x" | "seriesx" | "x" => false,
                _ => card_budget_mb.is_some_and(|mb| mb <= 6_500) || hw.prefer_series_s(),
            },
        };
        let clamp = safeguards::clamp_runtime_request(
            &caps,
            safeguards_on,
            safeguards::RuntimeRequest {
                console_series_s: series_s,
                resolution: None,
                card_budget_mb,
                stream_budget_mb,
                kept_mips_mb: None,
            },
        );
        series_s = clamp.console_series_s;
        if series_s {
            ensure_series_s_gi_safeguard(&data_dir);
        }

        let profile = cli_profile
            .unwrap_or_else(|| matches!(opt(&opts, "profile", "off"), "on" | "1" | "true"));
        let run_id = allocate_run_id(root, &logs_dir);
        let run_tag = build_run_tag(series_s, &opts, profile);
        let log_name = format!("run{run_id:03}-{run_tag}.log");
        let log_path = logs_dir.join(&log_name);
        let err_path = logs_dir.join(format!("{log_name}.err"));
        let _ = fs::write(logs_dir.join("latest.txt"), format!("{log_name}\r\n"));

        let stdout_file = File::create(&log_path)
            .map_err(|e| format!("Failed to open {} for writing: {e}", log_path.display()))?;
        let stderr_file = File::create(&err_path)
            .map_err(|e| format!("Failed to open {} for writing: {e}", err_path.display()))?;

        let mut cmd = Command::new(&merlin_exe);
        cmd.current_dir(&runner_dir);
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.stdout(Stdio::from(stdout_file));
        cmd.stderr(Stdio::from(stderr_file));

        // Clear inherited MERLIN_* variables so options.ini and launcher defaults control the run,
        // preserving harness-provided mod isolation variables.
        for (k, _) in env::vars() {
            let upper = k.to_ascii_uppercase();
            if upper.starts_with("MERLIN_")
                && upper != "MERLIN_MODS_DIR"
                && upper != "MERLIN_NO_MODS"
            {
                cmd.env_remove(k);
            }
        }

        // Run metadata & launcher-managed restart contract.
        cmd.env("MERLIN_RUN_ID", run_id.to_string());
        cmd.env("MERLIN_RUN_TAG", &run_tag);
        cmd.env("MERLIN_RUN_LOG", &log_name);
        cmd.env("MERLIN_LAUNCHER_MANAGED", "1");
        apply_options_env(
            &mut cmd,
            &opts,
            &hw,
            &caps,
            &runner_dir,
            &bin_dir,
            safeguards_on,
            profile,
        );

    // Build merlin.exe command-line arguments.
    cmd.arg("run").arg(&game_exe).arg("--execute");
    if series_s {
        cmd.arg("--console").arg("series-s");
    }
    if let Some(sb) = clamp.stream_budget_mb {
        cmd.arg("--stream-budget").arg(sb.to_string());
    }
    if let Some(cb) = clamp.card_budget_mb {
        cmd.arg("--card-budget").arg(cb.to_string());
    }
    cmd.arg("--");
    if !intro {
        cmd.arg("-skipToIIS");
    }

    let status = cmd
        .status()
        .map_err(|e| format!("Failed to start {}:\n{e}", merlin_exe.display()))?;

    // Merge stderr into the run logfile cleanly on exit, mirror to play.log, and record in runs.tsv.
    if let Ok(mut err_file) = File::open(&err_path)
        && let Ok(mut out_file) = OpenOptions::new().append(true).open(&log_path)
    {
        let _ = io::copy(&mut err_file, &mut out_file);
        let _ = out_file.flush();
    }
    let _ = fs::remove_file(&err_path);
    let _ = fs::copy(&log_path, logs_dir.join("play.log"));

    let code = status.code().unwrap_or(1);
    append_runs_tsv(&logs_dir, run_id, &run_tag, &log_name, code);

    if code == EXIT_RELAUNCH {
        // Reload options.ini on the next iteration so F9 menu toggles take effect.
        cli_profile = None;
        continue;
    }

    if matches!(
        code,
        EXIT_BENCHMARK | EXIT_BENCHMARK_PORTWATCH_X | EXIT_BENCHMARK_PORTWATCH_S
    ) {
        let bp = match code {
            EXIT_BENCHMARK_PORTWATCH_X => BenchProfile::PortWatchSeriesX,
            EXIT_BENCHMARK_PORTWATCH_S => BenchProfile::PortWatchSeriesS,
            _ => BenchProfile::Custom,
        };
        return run_virage_benchmark(
            root,
            &runner_dir,
            &merlin_exe,
            &game_exe,
            bp,
            BenchUpscaler::Auto,
            BenchTrack::Quick60s,
            Some(series_s),
            true,
        );
    }

    return Ok((code, log_name));
    }
}

fn main() {
    match run() {
        Ok((0, _)) => {}
        Ok((code, log_name)) => {
            show_error(
                "MERLIN Launcher",
                &format!(
                    "The game exited unexpectedly (exit code {code}).\n\nCheck runner\\logs\\{log_name} for details."
                ),
            );
            std::process::exit(code);
        }
        Err(msg) => {
            show_error("MERLIN Launcher", &msg);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod bench_isolation_tests {
    use super::*;

    #[test]
    fn isolated_portwatch_presets_stage_clean_settings_without_touching_user_file() {
        let tmp = std::env::temp_dir().join(format!("merlin_bench_iso_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let runner_dir = tmp.join("runner");
        let user_set = runner_dir.join("data").join("7952987A").join("settings.ini");
        fs::create_dir_all(user_set.parent().unwrap()).unwrap();
        let original_user = "[picture]\r\nresolution = 1664x936\r\nupscaler = xess\r\nframe_generation = 2x\r\n";
        fs::write(&user_set, original_user).unwrap();

        let iso_x = tmp.join("run_x").join("data");
        stage_isolated_benchmark_settings(
            &tmp,
            &runner_dir,
            &iso_x,
            BenchProfile::PortWatchSeriesX,
            BenchUpscaler::Auto,
        )
        .unwrap();
        let x_opts = parse_options(&iso_x.join("7952987A").join("settings.ini"));
        assert_eq!(opt(&x_opts, "resolution", ""), "3840x2160");
        assert_eq!(opt(&x_opts, "upscaler", ""), "off");
        assert_eq!(opt(&x_opts, "scaling_mode", ""), "2/3");
        assert_eq!(opt(&x_opts, "frame_generation", ""), "off");
        assert_eq!(opt(&x_opts, "motion_blur", ""), "off");
        assert_eq!(opt(&x_opts, "rt_directional_shadows", ""), "low");
        assert_eq!(opt(&x_opts, "rt_local_shadows", ""), "low");

        let iso_s = tmp.join("run_s").join("data");
        stage_isolated_benchmark_settings(
            &tmp,
            &runner_dir,
            &iso_s,
            BenchProfile::PortWatchSeriesS,
            BenchUpscaler::Auto,
        )
        .unwrap();
        let s_opts = parse_options(&iso_s.join("7952987A").join("settings.ini"));
        assert_eq!(opt(&s_opts, "resolution", ""), "1920x1080");
        assert_eq!(opt(&s_opts, "upscaler", ""), "off");
        assert_eq!(opt(&s_opts, "scaling_mode", ""), "2/3");
        assert_eq!(opt(&s_opts, "rt_directional_shadows", ""), "low");
        assert_eq!(opt(&s_opts, "rt_local_shadows", ""), "low");

        // User's gameplay settings.ini is 100% untouched.
        assert_eq!(fs::read_to_string(&user_set).unwrap(), original_user);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn collect_pass_dirs_sorts_multipass_subfolders_and_ignores_other_entries() {
        let tmp = std::env::temp_dir().join(format!("merlin_pass_dirs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("pass_02_scene")).unwrap();
        fs::create_dir_all(tmp.join("pass_01_scene")).unwrap();
        fs::create_dir_all(tmp.join("metrics")).unwrap();
        fs::write(tmp.join("port.json"), "{}").unwrap();

        let dirs = collect_pass_dirs(&tmp);
        assert_eq!(dirs.len(), 2);
        assert_eq!(dirs[0].file_name().unwrap().to_str().unwrap(), "pass_01_scene");
        assert_eq!(dirs[1].file_name().unwrap().to_str().unwrap(), "pass_02_scene");
        let _ = fs::remove_dir_all(&tmp);
    }
}
