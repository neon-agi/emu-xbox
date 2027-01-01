//! Deferred command-list recording (`MERLIN_DEFER_LISTS=1`, default ON;
//! adapted from DarlingLucia): title render workers append command arguments
//! to compact word streams while background `merlin-list-*` threads translate
//! them into D3D12 host command lists in parallel.
//!
//! What may be translated off the title thread: all GPU-visible resources
//! (descriptor heaps, tables, constants, upload buffers, indirect arguments)
//! remain live until the list executes. Structures/arrays passed by pointer
//! and RTV/DSV descriptor records are copied at the call site; thread-local
//! metadata (`crate::tablefill::noted`, `crate::rootsize`) is captured on the
//! recording thread. Rewrites of persistent global tables acquire sharded
//! per-table write locks ([`drain`] / [`table_writing`]) so translator reads
//! ([`reading`]) never observe half-written tables.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

const CHUNK: usize = 1536;
const MOST_THREADS: usize = 32;

fn env_switch(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no") => false,
        Some(v) if v.eq_ignore_ascii_case("1") || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") => true,
        _ => default,
    }
}

fn chunk() -> usize {
    static SZ: OnceLock<usize> = OnceLock::new();
    *SZ.get_or_init(|| {
        std::env::var("MERLIN_THIN_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(128, 8192))
            .unwrap_or(CHUNK)
    })
}

#[inline]
fn wake_coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch("MERLIN_THIN_WAKE_COALESCE", true))
}

#[inline]
fn dedup_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch("MERLIN_THIN_DEDUP", true))
}

#[inline]
fn batch_lock_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch("MERLIN_THIN_BATCH_LOCK", true))
}

#[inline]
fn early_handover_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch("MERLIN_THIN_EARLY_HANDOVER", true))
}

#[inline]
fn merge_submit_lists_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch("MERLIN_MERGE_SUBMIT_LISTS", true))
}

/// Whether list calls are deferred to background translator threads
/// (`MERLIN_DEFER_LISTS`, default ON whenever a host device exists).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !env_switch("MERLIN_DEFER_LISTS", true) {
            tracing::info!("deferred lists: disabled (MERLIN_DEFER_LISTS=0)");
            return false;
        }
        if crate::host::host().is_none() {
            return false;
        }
        start();
        true
    })
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls COM `IUnknown::AddRef` (vtable slot 1) on a non-null object pointer.
///
/// # Safety
/// `ptr` must be null or point to a live COM `Object` whose vtable slot 1 is `AddRef`.
#[inline]
unsafe fn com_add_ref(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let vtable = unsafe { (*ptr).table() };
    let add_ref: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(1)) };
    add_ref(ptr);
}

/// Calls COM `IUnknown::Release` (vtable slot 2) on a non-null object pointer.
///
/// # Safety
/// `ptr` must match a prior [`com_add_ref`] call on a live COM `Object`.
#[inline]
unsafe fn com_release(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let vtable = unsafe { (*ptr).table() };
    let release: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(2)) };
    release(ptr);
}

fn release_refs(refs: Vec<usize>) {
    for ptr in refs {
        // SAFETY: every entry came from `Front::retain`, which called `com_add_ref`.
        unsafe { com_release(ptr as This) };
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RootShadow {
    Unknown,
    TransientTable(u64),
    View(u64, u64),
}

struct CaptureShadow {
    pipeline: Option<usize>,
    quad_mask: Option<u64>,
    topology: Option<u32>,
    stencil_ref: Option<u32>,
    depth_bounds: Option<(u32, u32)>,
    blend_factor: Option<[u32; 4]>,
    viewports_len: u8,
    viewports: [[u32; 6]; 4],
    scissors_len: u8,
    scissors: [[i32; 4]; 4],
    heaps_len: u8,
    heaps: [usize; 2],
    index_buffer: Option<Option<IndexView>>,
    vertex_valid: u32,
    vertex: [VertexView; 32],
    roots: [[RootShadow; 32]; 2],
}

impl Default for CaptureShadow {
    fn default() -> Self {
        Self {
            pipeline: None,
            quad_mask: None,
            topology: None,
            stencil_ref: None,
            depth_bounds: None,
            blend_factor: None,
            viewports_len: 0,
            viewports: [[0; 6]; 4],
            scissors_len: 0,
            scissors: [[0; 4]; 4],
            heaps_len: 0,
            heaps: [0; 2],
            index_buffer: None,
            vertex_valid: 0,
            vertex: [VertexView::default(); 32],
            roots: [[RootShadow::Unknown; 32]; 2],
        }
    }
}

impl CaptureShadow {
    fn clear(&mut self) {
        *self = Self::default();
    }
}

pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    refs: Vec<usize>,
    retained_set: [usize; 64],
    shadow: CaptureShadow,
    closed: bool,
    submitted: bool,
    unrecorded: Vec<Vec<u8>>,
}

impl Default for Front {
    fn default() -> Self {
        Self {
            recording: None,
            words: Vec::new(),
            refs: Vec::new(),
            retained_set: [0; 64],
            shadow: CaptureShadow::default(),
            closed: false,
            submitted: false,
            unrecorded: Vec::new(),
        }
    }
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    #[inline]
    fn retain(&mut self, ptr: This) {
        if self.closed || self.recording.is_none() || ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        let slot = (addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
        if self.retained_set[slot] == addr {
            return;
        }
        // SAFETY: title is actively passing this COM pointer into a list call.
        unsafe { com_add_ref(ptr) };
        self.refs.push(addr);
        self.retained_set[slot] = addr;
    }

    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        drain_upload_ops(&self.words);
        self.words.clear();
        if !self.unrecorded.is_empty() {
            recycle_uploads(std::mem::take(&mut self.unrecorded));
        }
        self.retained_set = [0; 64];
        self.shadow.clear();
        if !self.refs.is_empty() {
            let refs = std::mem::take(&mut self.refs);
            release_refs(refs);
        }
    }

    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        if self.words.capacity() < chunk() + 256 {
            self.words = take_word_buf();
        }
        let recording = Arc::new(Recording::new(kind));
        self.recording = Some(recording);
        if !self.unrecorded.is_empty() {
            recycle_uploads(std::mem::take(&mut self.unrecorded));
        }
        self.closed = false;
        self.submitted = false;
        self.shadow.pipeline = Some(pipeline as usize);
        self.retain(pipeline);
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let need = 1 + args.len();
        let len = self.words.len();
        if self.words.capacity() - len < need {
            self.words.reserve(need.max(chunk() + 256));
        }
        // SAFETY: capacity >= len + need verified above.
        unsafe {
            let dst = self.words.as_mut_ptr().add(len);
            dst.write(op | (args.len() as u64) << 16);
            std::ptr::copy_nonoverlapping(args.as_ptr(), dst.add(1), args.len());
            self.words.set_len(len + need);
        }
        if len + need >= chunk() {
            self.hand_over();
        }
    }

    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let blob_words: usize = blobs.iter().map(|b| b.len().div_ceil(8)).sum();
        let need = 1 + args.len() + blob_words;
        let at = self.words.len();
        if self.words.capacity() - at < need {
            self.words.reserve(need.max(chunk() + 256));
        }
        self.words.push(op | ((args.len() + blob_words) as u64) << 16);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            let wlen = blob.len().div_ceil(8);
            self.words.resize(from + wlen, 0);
            // SAFETY: resized room for `blob.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len());
            }
        }
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = take_word_buf();
        let words = std::mem::replace(&mut self.words, fresh);
        recording.handed.fetch_add(1, Release);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            if !self.refs.is_empty() {
                inner.refs.append(&mut self.refs);
            }
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if !schedule {
            return;
        }
        let should_wake = {
            let mut ready = held(&READY);
            enqueue(&mut ready, recording);
            !wake_coalesce_on() || IDLE_WORKERS.load(Relaxed) > 0
        };
        if should_wake {
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        if merge_submit_lists_on()
            && self.recording.as_ref().is_some_and(|r| r.handed.load(Acquire) == 0)
            && !self.words.is_empty()
            && (!early_handover_on() || self.words.len() < 256)
        {
            return;
        }
        self.hand_over();
    }
}

static WORDS: Mutex<Pool> = Mutex::new(Pool::new());
const POOL_BYTES: usize = 16 << 20;

struct Pool {
    streams: Vec<Vec<u64>>,
    bytes: usize,
}

impl Pool {
    const fn new() -> Self {
        Pool { streams: Vec::new(), bytes: 0 }
    }

    fn take(&mut self) -> Option<Vec<u64>> {
        let s = self.streams.pop()?;
        self.bytes -= s.capacity() * 8;
        Some(s)
    }

    fn keep(&mut self, mut s: Vec<u64>) {
        let bytes = s.capacity() * 8;
        if self.streams.len() < 1024 && s.capacity() <= 16 * CHUNK && self.bytes + bytes <= POOL_BYTES {
            s.clear();
            self.bytes += bytes;
            self.streams.push(s);
        }
    }
}

const TLS_WORDS_MAX: usize = 8;
const TLS_WORDS_BATCH: usize = 4;

thread_local! {
    static TLS_WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_word_buf() -> Vec<u64> {
    if let Ok(Some(buf)) = TLS_WORDS.try_with(|c| c.borrow_mut().pop()) {
        return buf;
    }
    let mut pulled = [const { None }; TLS_WORDS_BATCH];
    let mut n = 0;
    {
        let mut pool = held(&WORDS);
        while n < TLS_WORDS_BATCH {
            if let Some(s) = pool.take() {
                pulled[n] = Some(s);
                n += 1;
            } else {
                break;
            }
        }
    }
    if n == 0 {
        return Vec::with_capacity(chunk() + 256);
    }
    let first = pulled[0].take().unwrap();
    if n > 1 {
        let _ = TLS_WORDS.try_with(|c| {
            let mut local = c.borrow_mut();
            for slot in &mut pulled[1..n] {
                if let Some(s) = slot.take() {
                    local.push(s);
                }
            }
        });
    }
    first
}

fn give_back(streams: Vec<Vec<u64>>) {
    if streams.is_empty() {
        return;
    }
    let mut spill = Vec::new();
    let kept_local = TLS_WORDS.try_with(|c| {
        let mut local = c.borrow_mut();
        for mut s in streams {
            if s.capacity() <= 16 * CHUNK && local.len() < TLS_WORDS_MAX {
                s.clear();
                local.push(s);
            } else {
                spill.push(s);
            }
        }
    });
    if kept_local.is_err() || !spill.is_empty() {
        let mut words = held(&WORDS);
        for s in spill {
            words.keep(s);
        }
    }
}

static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
static ARRIVALS: AtomicU64 = AtomicU64::new(0);
static IDLE_WORKERS: AtomicU32 = AtomicU32::new(0);

fn enqueue(ready: &mut VecDeque<Arc<Recording>>, rec: &Arc<Recording>) {
    ready.push_back(rec.clone());
    ARRIVALS.fetch_add(1, Release);
}

fn pick(ready: &mut VecDeque<Arc<Recording>>, streak: &mut u8) -> Option<Arc<Recording>> {
    if ready.is_empty() {
        return None;
    }
    if *streak >= 7 {
        *streak = 0;
        return ready.pop_front();
    }
    let pos = ready.iter().position(|rec| rec.critical.load(Acquire) != 0).unwrap_or(0);
    if pos == 0 {
        *streak = 0;
    } else {
        *streak += 1;
    }
    ready.remove(pos)
}

static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
const TLS_BACKS_MAX: usize = 4;
thread_local! {
    static TLS_BACKS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) struct Recording {
    critical: AtomicU64,
    kind: u32,
    inner: Mutex<Inner>,
    done: AtomicBool,
    waiters: AtomicU32,
    back_ptr: AtomicUsize,
    moved: Condvar,
    finished: Condvar,
    abandoned: AtomicBool,
    handed: AtomicU64,
    translated: AtomicU64,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    finish_waiters: usize,
    kept: Vec<Vec<u64>>,
    refs: Vec<usize>,
    scheduled: bool,
    back: usize,
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            critical: AtomicU64::new(0),
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            waiters: AtomicU32::new(0),
            back_ptr: AtomicUsize::new(0),
            moved: Condvar::new(),
            finished: Condvar::new(),
            abandoned: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            translated: AtomicU64::new(0),
        }
    }

    fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    fn back(&self) -> This {
        let p = self.back_ptr.load(Acquire);
        if p != 0 {
            return p as This;
        }
        held(&self.inner).back as This
    }

    fn claim(self: &Arc<Self>) -> bool {
        let mut ready = held(&READY);
        match ready.iter().position(|r| Arc::ptr_eq(r, self)) {
            Some(i) => {
                ready.remove(i);
                true
            }
            None => false,
        }
    }

    fn wait(self: &Arc<Self>, whole: bool) {
        let target = self.handed.load(Acquire);
        loop {
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            if self.claim() {
                self.run_guarded();
                continue;
            }
            let inner = held(&self.inner);
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            self.waiters.fetch_add(1, AcqRel);
            let res = self.moved.wait_timeout(inner, std::time::Duration::from_millis(2));
            self.waiters.fetch_sub(1, Release);
            drop(res);
        }
    }

    fn publish_done(&self, inner: std::sync::MutexGuard<'_, Inner>) {
        let wake = inner.finish_waiters;
        self.done.store(true, Release);
        drop(inner);
        if wake == 1 {
            self.finished.notify_one();
        } else if wake > 1 {
            self.finished.notify_all();
        }
    }

    fn run_guarded(self: &Arc<Self>) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run())).is_err() {
            crate::host::fail(format_args!("a thread that translates lists panicked"));
        }
    }

    fn run(self: &Arc<Self>) {
        let worker = TRANSLATOR.get();
        let mut burst = 0usize;
        let mut prev: Option<(Vec<u64>, bool)> = None;
        let mut back: This = std::ptr::null();
        loop {
            let (chunk, wake_done) = {
                let mut inner = held(&self.inner);
                if let Some((done_chunk, closed)) = prev.take() {
                    inner.kept.push(done_chunk);
                    self.translated.fetch_add(1, Release);
                    let wake = self.waiters.load(Acquire) != 0;
                    if closed {
                        inner.closed = true;
                        let kept = std::mem::take(&mut inner.kept);
                        let next_chunk = inner.chunks.pop_front();
                        let refs = if next_chunk.is_none() {
                            inner.scheduled = false;
                            std::mem::take(&mut inner.refs)
                        } else {
                            Vec::new()
                        };
                        self.publish_done(inner);
                        give_back(kept);
                        if !refs.is_empty() {
                            release_refs(refs);
                        }
                        if wake {
                            self.moved.notify_all();
                        }
                        let Some(next_chunk) = next_chunk else {
                            return;
                        };
                        (next_chunk, false)
                    } else {
                        if worker
                            && burst >= 8
                            && !inner.chunks.is_empty()
                            && self.critical.load(Acquire) == 0
                            && !wake
                            && inner.finish_waiters == 0
                        {
                            burst = 0;
                            if let Ok(mut ready) = READY.try_lock()
                                && !ready.is_empty()
                            {
                                enqueue(&mut ready, self);
                                let should_wake = !wake_coalesce_on() || IDLE_WORKERS.load(Relaxed) > 0;
                                drop(inner);
                                drop(ready);
                                if should_wake {
                                    WORK.notify_one();
                                }
                                return;
                            }
                        }
                        let next_chunk = inner.chunks.pop_front();
                        if next_chunk.is_none() {
                            inner.scheduled = false;
                            drop(inner);
                            if wake {
                                self.moved.notify_all();
                            }
                            return;
                        }
                        (next_chunk.unwrap(), wake)
                    }
                } else {
                    let Some(chunk) = inner.chunks.pop_front() else {
                        inner.scheduled = false;
                        let wake = self.waiters.load(Acquire) != 0;
                        drop(inner);
                        if wake {
                            self.moved.notify_all();
                        }
                        return;
                    };
                    if inner.back == 0 {
                        let b = back_list(self.kind) as usize;
                        inner.back = b;
                        self.back_ptr.store(b, Release);
                    }
                    back = inner.back as This;
                    (chunk, false)
                }
            };
            if wake_done {
                self.moved.notify_all();
            }
            let (_calls, closed) = translate(back, &chunk, &self.abandoned);
            burst += 1;
            prev = Some((chunk, closed));
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        for words in &inner.chunks {
            drain_upload_ops(words);
        }
        for words in &inner.kept {
            drain_upload_ops(words);
        }
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                super::close(inner.back as This);
            }
            const BACKS_MOST: usize = 256;
            let pushed_tls = TLS_BACKS
                .try_with(|c| {
                    let mut local = c.borrow_mut();
                    if local.len() < TLS_BACKS_MAX {
                        local.push(inner.back);
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
            if !pushed_tls {
                let keep = {
                    let mut backs = held(&BACKS);
                    (backs.len() < BACKS_MOST).then(|| backs.push(inner.back)).is_some()
                };
                if !keep {
                    // SAFETY: `back_list` made it with `Box::into_raw`; nobody uses it.
                    unsafe { drop(Box::from_raw(inner.back as *mut List)) };
                }
            }
        }
        let refs = std::mem::take(&mut inner.refs);
        if !refs.is_empty() {
            release_refs(refs);
        }
    }
}

fn back_list(kind: u32) -> This {
    if let Ok(Some(back)) = TLS_BACKS.try_with(|c| c.borrow_mut().pop()) {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::back_list_boxed(kind)).cast_const().cast()
}

thread_local! {
    static TRANSLATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn default_threads_for_cpus(cpus: usize) -> usize {
    match cpus {
        0..=12 => 2,
        _ => 4,
    }
}

fn threads() -> usize {
    if let Ok(raw) = std::env::var("MERLIN_THIN_THREADS")
        && let Ok(n) = raw.trim().parse::<usize>()
        && n >= 1
    {
        return n.min(MOST_THREADS);
    }
    let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
    default_threads_for_cpus(cpus)
}

fn start() {
    let n = threads();
    for i in 0..n {
        let worker = move || {
            TRANSLATOR.set(true);
            SHARD.set(i.min(MOST_THREADS - 1));
            let mut streak = 0u8;
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        if let Some(r) = pick(&mut ready, &mut streak) {
                            break r;
                        }
                        IDLE_WORKERS.fetch_add(1, Relaxed);
                        ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner());
                        IDLE_WORKERS.fetch_sub(1, Relaxed);
                    }
                };
                recording.run_guarded();
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("merlin-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "deferred lists: failed to spawn translator thread");
        }
    }
    tracing::info!(
        threads = n,
        "deferred lists: command list calls are buffered and translated in parallel (MERLIN_DEFER_LISTS=1)"
    );
}

fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

pub(crate) fn is_front(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: an object whose first field is its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast() || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

/// Drains buffered words for `this` so external calls (`with_state`, `host_list`,
/// `with_recording`) run on its `Back` list in strict order.
pub(crate) fn for_external(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let front = front(this);
    front.shadow.clear();
    front.hand_over();
    let Some(recording) = front.recording.clone() else {
        return std::ptr::null();
    };
    recording.wait(false);
    recording.back()
}

pub(crate) struct SubmittedBatch {
    slots: Vec<SubmittedSlot>,
}

enum SubmittedSlot {
    Direct(usize),
    Recording(Arc<Recording>),
}

impl SubmittedBatch {
    fn unfinished(&self) -> impl Iterator<Item = &Arc<Recording>> {
        self.slots.iter().filter_map(|slot| match slot {
            SubmittedSlot::Recording(r) if !r.done() => Some(r),
            _ => None,
        })
    }

    fn finish(&mut self) -> Vec<This> {
        let mut pending: Vec<&Arc<Recording>> = self.unfinished().collect();
        let mut retry: Option<(u64, *const Recording)> = None;
        while let Some(&target) = pending.first() {
            if let Some((epoch, prior)) = retry.take()
                && epoch == ARRIVALS.load(Acquire)
                && std::ptr::eq(prior, target.as_ref())
                && !target.done()
            {
                wait_for_progress(target);
                pending.retain(|r| !r.done());
                continue;
            }
            let epoch = ARRIVALS.load(Acquire);
            let claimed = {
                let mut ready = held(&READY);
                claim_one(&mut ready, pending.iter().copied())
            };
            if let Some(rec) = claimed {
                rec.run_guarded();
            } else if wait_for_progress(target) {
                retry = Some((epoch, Arc::as_ptr(target)));
            }
            pending.retain(|r| !r.done());
        }
        let mut final_out = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            match slot {
                SubmittedSlot::Direct(ptr) => final_out.push(*ptr as This),
                SubmittedSlot::Recording(recording) => {
                    let back = recording.back();
                    if !back.is_null() {
                        final_out.push(back);
                    }
                }
            }
        }
        final_out
    }
}

fn claim_one<'a>(
    ready: &mut VecDeque<Arc<Recording>>,
    pending: impl Iterator<Item = &'a Arc<Recording>>,
) -> Option<Arc<Recording>> {
    if ready.is_empty() {
        return None;
    }
    for rec in pending {
        if rec.done() {
            continue;
        }
        if let Some(pos) = ready.iter().position(|r| Arc::ptr_eq(r, rec)) {
            return ready.remove(pos);
        }
    }
    None
}

fn wait_for_progress(target: &Recording) -> bool {
    if target.done() {
        return false;
    }
    for _ in 0..32 {
        if target.done() {
            return false;
        }
        std::hint::spin_loop();
    }
    let mut inner = held(&target.inner);
    if target.done() {
        return false;
    }
    let before = target.translated.load(Acquire);
    inner.finish_waiters += 1;
    let (mut guard, timeout) = target
        .finished
        .wait_timeout(inner, std::time::Duration::from_millis(1))
        .unwrap_or_else(|e| e.into_inner());
    guard.finish_waiters -= 1;
    let advanced = timeout.timed_out() && !target.done() && target.translated.load(Acquire) != before;
    drop(guard);
    advanced
}

const MERGE_MAX_DRAWS: usize = 64;

fn small_merge_draws(words: &[u64]) -> Option<usize> {
    let mut i = 0;
    let mut draws = 0usize;
    while i < words.len() {
        let head = words[i];
        let op = head & 0xffff;
        let argc = (head >> 16) as usize;
        if op == Plain::WAIT_VALUE as u64
            || op == Plain::WAIT_VALUE64 as u64
            || op == Plain::WRITE32 as u64
            || op == Plain::WRITE64 as u64
            || op == Plain::BEGIN_QUERY as u64
            || op == Plain::END_QUERY as u64
            || op == Plain::RESOLVE_QUERIES as u64
            || op == Plain::SYNC_CACHE as u64
            || op == Plain::SYNC_WAIT as u64
        {
            return None;
        }
        if category(op) == 0 {
            draws += 1;
            if draws > MERGE_MAX_DRAWS {
                return None;
            }
        }
        i += 1 + argc;
    }
    Some(draws)
}

fn coalesce_small_fronts(lists: &[This]) -> Vec<bool> {
    let mut absorbed = vec![false; lists.len()];
    if !merge_submit_lists_on() || lists.len() < 2 {
        return absorbed;
    }
    let max_words = chunk().saturating_mul(4);
    let mut i = 0;
    while i < lists.len() {
        let l0 = lists[i];
        if !is_front(l0) {
            i += 1;
            continue;
        }
        let f0 = front(l0);
        let Some(rec0) = f0.recording.as_ref().cloned() else {
            i += 1;
            continue;
        };
        if !f0.closed || f0.words.is_empty() || rec0.handed.load(Acquire) != 0 {
            i += 1;
            continue;
        }
        let Some(mut total_draws) = small_merge_draws(&f0.words) else {
            i += 1;
            continue;
        };
        let kind0 = rec0.kind;
        let mut j = i + 1;
        while j < lists.len() {
            let lj = lists[j];
            if !is_front(lj) {
                break;
            }
            let fj = front(lj);
            let Some(recj) = fj.recording.as_ref() else {
                break;
            };
            if !fj.closed
                || fj.words.is_empty()
                || recj.kind != kind0
                || recj.handed.load(Acquire) != 0
                || f0.words.len() + fj.words.len() > max_words
            {
                break;
            }
            let Some(d) = small_merge_draws(&fj.words) else {
                break;
            };
            if total_draws + d > MERGE_MAX_DRAWS {
                break;
            }
            if f0.words.last().is_some_and(|&w| (w & 0xffff) == CLOSE) {
                f0.words.pop();
            }
            if fj.words.first().is_some_and(|&w| (w & 0xffff) == RESET) {
                let argc = (fj.words[0] >> 16) as usize;
                fj.words[0] = RESET_STATE | ((argc as u64) << 16);
            }
            f0.words.extend_from_slice(&fj.words);
            f0.refs.append(&mut fj.refs);
            fj.words.clear();
            fj.retained_set = [0; 64];
            fj.submitted = true;
            fj.recording = Some(rec0.clone());
            absorbed[j] = true;
            total_draws += d;
            j += 1;
        }
        i = j;
    }
    absorbed
}

fn close_submitted(lists: &[This]) -> SubmittedBatch {
    let mut slots = Vec::with_capacity(lists.len());
    if lists.len() > 1 {
        for &l in lists {
            if is_front(l)
                && let Some(rec) = &front(l).recording
                && !rec.done()
            {
                rec.critical.store(1, Release);
            }
        }
    }
    for &l in lists {
        if is_front(l) {
            front(l).close();
        }
    }
    let absorbed = coalesce_small_fronts(lists);
    for (idx, &l) in lists.iter().enumerate() {
        if absorbed[idx] {
            continue;
        }
        if !is_front(l) {
            slots.push(SubmittedSlot::Direct(l as usize));
            continue;
        }
        let front = front(l);
        if !front.words.is_empty() {
            front.hand_over();
        }
        if let Some(rec) = &front.recording {
            rec.critical.store(1, Release);
        }
        front.submitted = true;
        if let Some(recording) = front.recording.clone() {
            slots.push(SubmittedSlot::Recording(recording));
        }
    }
    SubmittedBatch { slots }
}

pub(crate) fn submitted(lists: &[This]) -> Vec<This> {
    close_submitted(lists).finish()
}

// ---------------------------------------------------------------------------
// Sharded persistent-table rewrite locks.

pub(crate) fn drain() -> Option<Rewriting> {
    on().then(Rewriting::begin)
}

const TABLES: usize = 128;

#[repr(align(64))]
struct Shard(std::sync::RwLock<()>);
const SHARDS: usize = MOST_THREADS + 1;
static LOCKS: [[Shard; SHARDS]; TABLES] = [const { [const { Shard(std::sync::RwLock::new(())) }; SHARDS] }; TABLES];

fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| threads().min(MOST_THREADS) + 1)
}

thread_local! {
    static SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_THREADS) };
    static REWRITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOCKED: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
    static HELD: std::cell::RefCell<Vec<std::sync::RwLockWriteGuard<'static, ()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) struct Rewriting(std::marker::PhantomData<*const ()>);

impl Rewriting {
    fn begin() -> Self {
        REWRITING.set(true);
        Rewriting(std::marker::PhantomData)
    }
}

impl Drop for Rewriting {
    fn drop(&mut self) {
        REWRITING.set(false);
        LOCKED.set(0);
        HELD.with_borrow_mut(Vec::clear);
    }
}

pub(crate) fn rewriting() -> bool {
    REWRITING.get()
}

pub(crate) fn table_writing(i: u32) {
    let table = i as usize % TABLES;
    if !REWRITING.get() || LOCKED.get() >> table & 1 != 0 {
        return;
    }
    HELD.with_borrow_mut(|held| {
        held.extend(LOCKS[table][..lanes()].iter().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner())));
    });
    LOCKED.set(LOCKED.get() | 1 << table);
}

pub(crate) fn reading(i: u32) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if !on() {
        return None;
    }
    let lane = SHARD.get().min(lanes() - 1);
    Some(LOCKS[i as usize % TABLES][lane].0.read().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------
// Command stream encoding and decoding.

trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
    #[inline]
    fn retain(self, _front: &mut Front) {}
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64);
impl Word for This {
    #[inline]
    fn word(self) -> u64 {
        self as u64
    }
    #[inline]
    fn unword(w: u64) -> Self {
        w as This
    }
    #[inline]
    fn retain(self, front: &mut Front) {
        front.retain(self);
    }
}
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

macro_rules! plain {
    (
        dedup { $($dop:ident $dname:ident = $dwas:path, ($($da:ident: $dt:ty),*);)* }
        $($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*
    ) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($dop),* , $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            let f = front(this);
            $(Word::retain($a, f);)*
            f.put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$dop as u64 => {
                    let mut words = w.iter();
                    $(let $da: $dt = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $dwas(list $(, $da)*);
                })*
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

extern "system" fn topology(this: This, v: u32) {
    let f = front(this);
    if dedup_on() && f.shadow.topology == Some(v) {
        return;
    }
    f.shadow.topology = Some(v);
    f.put(Plain::TOPOLOGY as u64, &[u64::from(v)]);
}

extern "system" fn stencil_ref(this: This, v: u32) {
    let f = front(this);
    if dedup_on() && f.shadow.stencil_ref == Some(v) {
        return;
    }
    f.shadow.stencil_ref = Some(v);
    f.put(Plain::STENCIL_REF as u64, &[u64::from(v)]);
}

extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    let f = front(this);
    let k = (min.to_bits(), max.to_bits());
    if dedup_on() && f.shadow.depth_bounds == Some(k) {
        return;
    }
    f.shadow.depth_bounds = Some(k);
    f.put(Plain::DEPTH_BOUNDS as u64, &[Word::word(min), Word::word(max)]);
}

extern "system" fn quad_mask(this: This, mask: u64) {
    let f = front(this);
    if dedup_on() && f.shadow.quad_mask == Some(mask) {
        return;
    }
    f.shadow.quad_mask = Some(mask);
    f.put(Plain::QUAD_MASK as u64, &[mask]);
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    let f = front(this);
    if (slot as usize) < 32 {
        f.shadow.roots[1][slot as usize] = RootShadow::Unknown;
    }
    f.put(Plain::COMPUTE_CONSTANT as u64, &[u64::from(slot), u64::from(value), u64::from(offset)]);
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    let f = front(this);
    if (slot as usize) < 32 {
        f.shadow.roots[0][slot as usize] = RootShadow::Unknown;
    }
    f.put(Plain::GRAPHICS_CONSTANT as u64, &[u64::from(slot), u64::from(value), u64::from(offset)]);
}

fn cbv_view(this: This, compute: bool, op: u64, slot: u32, address: u64) {
    let f = front(this);
    if dedup_on() && (slot as usize) < 32 {
        let entry = &mut f.shadow.roots[usize::from(compute)][slot as usize];
        if *entry == RootShadow::View(address, 0) {
            return;
        }
        *entry = RootShadow::View(address, 0);
    }
    f.put(op, &[u64::from(slot), address]);
}

extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    cbv_view(this, true, Plain::COMPUTE_VIEW as u64, slot, address);
}

extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    cbv_view(this, false, Plain::GRAPHICS_VIEW as u64, slot, address);
}

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let f = front(this);
    if dedup_on() && f.shadow.pipeline == Some(pipeline as usize) && f.shadow.quad_mask.is_none() {
        return;
    }
    f.shadow.pipeline = Some(pipeline as usize);
    f.shadow.quad_mask = None;
    f.retain(pipeline);
    f.put(Plain::SET_PIPELINE as u64, &[pipeline as u64]);
}

plain! {
    dedup {
        TOPOLOGY topology = state::topology, (v: u32);
        STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
        DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
        QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
        COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
        GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
        COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
        GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
        SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    }
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const TABLE: u64 = after(17);
const ROOT_VIEW: u64 = after(18);
const RESET_STATE: u64 = after(22);

fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

const RECORD: usize = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a view slot the title passes (larger than a record).
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<crate::descriptor::RtvRecord>(),
            )
        };
    }
    words
}

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

const TLS_UPLOADS_MAX: usize = 8;
const GLOBAL_UPLOADS_MAX: usize = 64;
const RECYCLED_UPLOAD_MAX_CAP: usize = 256 << 10;

thread_local! {
    static TLS_UPLOADS: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
}
static GLOBAL_UPLOADS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

fn pop_matching_upload(pool: &mut Vec<Vec<u8>>, len: usize, max_cap: usize) -> Option<Vec<u8>> {
    let idx = pool.iter().position(|b| b.capacity() >= len && b.capacity() <= max_cap)?;
    Some(pool.swap_remove(idx))
}

fn take_upload_buf(len: usize) -> Vec<u8> {
    let max_cap = len.max(4096).saturating_mul(4);
    if let Ok(Some(mut buf)) = TLS_UPLOADS.try_with(|c| pop_matching_upload(&mut c.borrow_mut(), len, max_cap)) {
        buf.resize(len, 0);
        buf.fill(0);
        return buf;
    }
    if let Some(mut buf) = pop_matching_upload(&mut GLOBAL_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()), len, max_cap) {
        buf.resize(len, 0);
        buf.fill(0);
        return buf;
    }
    vec![0u8; len]
}

fn recycle_upload_buf(mut buf: Vec<u8>) {
    if buf.capacity() == 0 || buf.capacity() > RECYCLED_UPLOAD_MAX_CAP {
        return;
    }
    buf.clear();
    let pushed = TLS_UPLOADS
        .try_with(|c| {
            let mut local = c.borrow_mut();
            if local.len() < TLS_UPLOADS_MAX {
                local.push(std::mem::take(&mut buf));
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    if !pushed {
        let mut g = GLOBAL_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < GLOBAL_UPLOADS_MAX {
            g.push(buf);
        }
    }
}

pub(super) fn recycle_uploads(bufs: Vec<Vec<u8>>) {
    for buf in bufs {
        recycle_upload_buf(buf);
    }
}

fn drain_upload_ops(words: &[u64]) {
    let mut i = 0usize;
    while i < words.len() {
        let head = words[i];
        let op = head & 0xffff;
        let argc = (head >> 16) as usize;
        if op == UPLOAD && argc >= 5 && i + 5 < words.len() {
            let w = &words[i + 1..i + 6];
            // SAFETY: raw parts packed by `allocate_upload` and not yet consumed by `translate`.
            let block = unsafe { Vec::from_raw_parts(w[0] as *mut u8, w[1] as usize, w[2] as usize) };
            recycle_upload_buf(block);
        }
        i += 1 + argc;
    }
}

extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let f = front(this);
    let mut block = take_upload_buf(len);
    let start = block.as_mut_ptr();
    // SAFETY: offset < align, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    if f.closed || f.recording.is_none() {
        f.unrecorded.push(block);
        return place;
    }
    let mut raw = std::mem::ManuallyDrop::new(block);
    f.put(
        UPLOAD,
        &[
            raw.as_mut_ptr() as u64,
            raw.len() as u64,
            raw.capacity() as u64,
            place as u64,
            size,
        ],
    );
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        let f = front(this);
        // SAFETY: the title passes `count` barriers.
        let slice = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in slice {
            f.retain(b.first);
            if b.kind == 1 {
                f.retain(b.second as This);
            }
        }
        f.put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<Group>() == 16);
fn group_record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let carried = !groups.is_null() && count > 0 && count <= MOST_GROUPS && {
        // SAFETY: the title passes `count` groups.
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        gs.iter().all(|g| {
            group_record_size(g.kind).is_some() && (g.count == 0 || (!g.records.is_null() && g.count <= MOST_RECORDS))
        })
    };
    if !carried {
        front(this).put(BARRIER_GROUPS, &[u64::from(count), 0]);
        return;
    }
    // SAFETY: validated above.
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    let f = front(this);
    let retain_group = |f: &mut Front, g: &Group, bytes: &[u8], size: usize| {
        let res_off = match g.kind {
            1 => Some(24usize),
            2 => Some(16usize),
            _ => None,
        };
        if let Some(off) = res_off
            && size >= off + size_of::<usize>()
        {
            for rec in bytes.chunks_exact(size) {
                let raw = usize::from_ne_bytes(rec[off..off + size_of::<usize>()].try_into().unwrap());
                f.retain(raw as This);
            }
        }
    };
    if gs.len() <= 8 {
        let mut args = [0u64; 10];
        let mut blobs: [&[u8]; 8] = [&[]; 8];
        args[0] = u64::from(count);
        args[1] = 1;
        for (i, g) in gs.iter().enumerate() {
            args[2 + i] = u64::from(g.kind) | u64::from(g.count) << 32;
            let size = group_record_size(g.kind).unwrap_or(0);
            let bytes = bytes_of(g.records, size * g.count as usize);
            retain_group(f, g, bytes, size);
            blobs[i] = bytes;
        }
        f.put_with(BARRIER_GROUPS, &args[..2 + gs.len()], &blobs[..gs.len()]);
        return;
    }
    let mut args: Vec<u64> = Vec::with_capacity(2 + gs.len());
    let mut blobs: Vec<&[u8]> = Vec::with_capacity(gs.len());
    args.push(u64::from(count));
    args.push(1);
    for g in gs {
        args.push(u64::from(g.kind) | u64::from(g.count) << 32);
        let size = group_record_size(g.kind).unwrap_or(0);
        let bytes = bytes_of(g.records, size * g.count as usize);
        retain_group(f, g, bytes, size);
        blobs.push(bytes);
    }
    f.put_with(BARRIER_GROUPS, &args, &blobs);
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let f = front(this);
    let count = if items.is_null() { 0 } else { count };
    if dedup_on() {
        if count > 0 && count <= 4 {
            // SAFETY: title passes `count` viewports.
            let slice = unsafe { std::slice::from_raw_parts(items, count as usize) };
            let mut next = [[0u32; 6]; 4];
            for (i, v) in slice.iter().enumerate() {
                next[i] = [v.TopLeftX.to_bits(), v.TopLeftY.to_bits(), v.Width.to_bits(), v.Height.to_bits(), v.MinDepth.to_bits(), v.MaxDepth.to_bits()];
            }
            if f.shadow.viewports_len as u32 == count && f.shadow.viewports[..count as usize] == next[..count as usize] {
                return;
            }
            f.shadow.viewports_len = count as u8;
            f.shadow.viewports[..count as usize].copy_from_slice(&next[..count as usize]);
        } else {
            f.shadow.viewports_len = 0;
        }
    }
    f.put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let f = front(this);
    let count = if items.is_null() { 0 } else { count };
    if dedup_on() {
        if count > 0 && count <= 4 {
            // SAFETY: title passes `count` rects.
            let slice = unsafe { std::slice::from_raw_parts(items, count as usize) };
            let mut next = [[0i32; 4]; 4];
            for (i, r) in slice.iter().enumerate() {
                next[i] = [r.left, r.top, r.right, r.bottom];
            }
            if f.shadow.scissors_len as u32 == count && f.shadow.scissors[..count as usize] == next[..count as usize] {
                return;
            }
            f.shadow.scissors_len = count as u8;
            f.shadow.scissors[..count as usize].copy_from_slice(&next[..count as usize]);
        } else {
            f.shadow.scissors_len = 0;
        }
    }
    f.put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let f = front(this);
    let given = !factor.is_null();
    if dedup_on() {
        if given {
            // SAFETY: non-null factor pointer.
            let raw = unsafe { *factor };
            let bits = [raw[0].to_bits(), raw[1].to_bits(), raw[2].to_bits(), raw[3].to_bits()];
            if f.shadow.blend_factor == Some(bits) {
                return;
            }
            f.shadow.blend_factor = Some(bits);
        } else {
            f.shadow.blend_factor = None;
        }
    }
    f.put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}

extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    let f = front(this);
    if dedup_on() {
        if count > 0 && count <= 2 {
            // SAFETY: title passes `count` heap pointers.
            let slice = unsafe { std::slice::from_raw_parts(items, count as usize) };
            let mut next = [0usize; 2];
            for (i, &h) in slice.iter().enumerate() {
                next[i] = h as usize;
            }
            if f.shadow.heaps_len as u32 == count && f.shadow.heaps[..count as usize] == next[..count as usize] {
                return;
            }
            f.shadow.heaps_len = count as u8;
            f.shadow.heaps = next;
        } else {
            f.shadow.heaps_len = 0;
        }
    }
    if count > 0 {
        // SAFETY: title passes `count` descriptor heap pointers.
        for &heap in unsafe { std::slice::from_raw_parts(items, count as usize) } {
            f.retain(heap);
        }
    }
    f.put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let f = front(this);
    let compute = op == COMPUTE_CONSTANTS;
    if (slot as usize) < 32 {
        f.shadow.roots[usize::from(compute)][slot as usize] = RootShadow::Unknown;
    }
    let count = if values.is_null() { 0 } else { count };
    f.put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}

fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let noted = crate::tablefill::noted(handle);
    let f = front(this);
    if dedup_on() && (slot as usize) < 32 {
        let entry = &mut f.shadow.roots[usize::from(compute)][slot as usize];
        if noted.is_none() && *entry == RootShadow::TransientTable(handle) {
            return;
        }
        *entry = if noted.is_some() { RootShadow::TransientTable(handle) } else { RootShadow::Unknown };
    }
    f.put(
        TABLE,
        &[u64::from(compute) | u64::from(noted.is_some()) << 1 | u64::from(slot) << 32, handle, noted.unwrap_or(0)],
    );
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}

fn root_view(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size(compute, uav, slot, address);
    let f = front(this);
    if dedup_on() && (slot as usize) < 32 {
        let entry = &mut f.shadow.roots[usize::from(compute)][slot as usize];
        if *entry == RootShadow::View(address, size) {
            return;
        }
        *entry = RootShadow::View(address, size);
    }
    f.put(ROOT_VIEW, &[u64::from(compute) | u64::from(slot) << 32, address, size]);
}
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    root_view(this, true, false, slot, address);
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    root_view(this, false, false, slot, address);
}
extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    root_view(this, true, true, slot, address);
}
extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    root_view(this, false, true, slot, address);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let f = front(this);
    let given = !view.is_null();
    if dedup_on() {
        // SAFETY: checked non-null.
        let next = if given { Some(unsafe { *view }) } else { None };
        if f.shadow.index_buffer == Some(next) {
            return;
        }
        f.shadow.index_buffer = Some(next);
    }
    f.put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let f = front(this);
    let given = !views.is_null();
    if dedup_on() && count > 0 && (start as usize) + (count as usize) <= 32 {
        let s = start as usize;
        let c = count as usize;
        if given {
            // SAFETY: title passes `count` vertex buffer views.
            let slice = unsafe { std::slice::from_raw_parts(views, c) };
            let mut lo = c;
            let mut hi = 0usize;
            for (i, &v) in slice.iter().enumerate() {
                let bit = 1u32 << (s + i);
                if (f.shadow.vertex_valid & bit) == 0 || f.shadow.vertex[s + i] != v {
                    if lo == c {
                        lo = i;
                    }
                    hi = i + 1;
                    f.shadow.vertex[s + i] = v;
                    f.shadow.vertex_valid |= bit;
                }
            }
            if lo == c {
                return;
            }
            let trim_start = start + lo as u32;
            let trim_count = (hi - lo) as u32;
            f.put_with(
                VERTEX_BUFFERS,
                &[u64::from(trim_start) | u64::from(trim_count) << 32, 1],
                // SAFETY: `lo < c` and `hi - lo <= c - lo`.
                &[bytes_of(unsafe { views.add(lo) }, hi - lo)],
            );
            return;
        } else {
            let zero = VertexView::default();
            let mut any = false;
            for i in 0..c {
                let bit = 1u32 << (s + i);
                if (f.shadow.vertex_valid & bit) == 0 || f.shadow.vertex[s + i] != zero {
                    f.shadow.vertex[s + i] = zero;
                    f.shadow.vertex_valid |= bit;
                    any = true;
                }
            }
            if !any {
                return;
            }
        }
    } else if dedup_on() {
        f.shadow.vertex_valid = 0;
    }
    f.put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}

extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: title passes `count` handles or first of a range 128 B apart.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}

extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let f = front(this);
    // SAFETY: checked non-null.
    unsafe {
        f.retain((*dst).resource);
        f.retain((*src).resource);
    }
    let boxed = !source_box.is_null();
    f.put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}

#[allow(clippy::too_many_arguments)]
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

// ---------------------------------------------------------------------------
// Stream playback into Back list.

fn category(op: u64) -> usize {
    if (Plain::DRAW as u64..=Plain::DISPATCH_MESH_X as u64).contains(&op) || op == Plain::EXECUTE_INDIRECT as u64 {
        0
    } else if op == Plain::SET_PIPELINE as u64 {
        1
    } else if matches!(op, BARRIER | BARRIER_GROUPS) {
        2
    } else if matches!(op, UPLOAD | COPY_TEXTURE) || (Plain::COPY_BUFFER as u64..=Plain::RESOLVE as u64).contains(&op) {
        3
    } else if matches!(op, RESET | CLOSE) {
        4
    } else {
        5
    }
}

fn translate(list: This, stream: &[u64], abandoned: &AtomicBool) -> (u64, bool) {
    let batch_lock = batch_lock_on();
    let list_cut_active = super::list_cut() > 0;
    // SAFETY: `list` is a `Back` `List` exclusively owned by this translator thread for this chunk.
    let back = unsafe { &*list.cast::<List>() };
    let mut held_state: Option<std::sync::MutexGuard<'_, Box<crate::draw::State>>> = None;
    macro_rules! drop_state {
        () => {{
            #[allow(unused_assignments)]
            {
                held_state = None;
            }
        }};
    }
    macro_rules! state_and_host {
        () => {{
            if let Some(host) = back.host.as_ref() {
                let s = held_state.get_or_insert_with(|| back.state.lock().unwrap_or_else(|e| e.into_inner()));
                Some((host, &mut ***s))
            } else {
                None
            }
        }};
    }
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = abandoned.load(Acquire);
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..(i + 1 + len).min(stream.len())];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = abandoned.load(Acquire);
        }
        if op == UPLOAD {
            // SAFETY: raw parts packed by `allocate_upload`, named once.
            let block = unsafe { Vec::from_raw_parts(w[0] as *mut u8, w[1] as usize, w[2] as usize) };
            let (place, size) = (w[3], w[4]);
            back.uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
            if !skip && let Some((_, s)) = state_and_host!() {
                s.upload_block(place, size);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if batch_lock {
            let handled = match op {
                n if n == Plain::TOPOLOGY as u64 => { if let Some((h, s)) = state_and_host!() { s.set_topology(h, w[0] as u32); } true }
                n if n == Plain::STENCIL_REF as u64 => { if let Some((h, s)) = state_and_host!() { s.set_stencil_ref(h, w[0] as u32); } true }
                n if n == Plain::DEPTH_BOUNDS as u64 => { if let Some((h, s)) = state_and_host!() { s.set_depth_bounds(h, Word::unword(w[0]), Word::unword(w[1])); } true }
                n if n == Plain::QUAD_MASK as u64 => { if let Some((_, s)) = state_and_host!() { s.set_quad_mask(w[0]); } true }
                n if n == Plain::COMPUTE_CONSTANT as u64 => { if let Some((_, s)) = state_and_host!() { s.set_constants(true, w[0] as u32, &[w[1] as u32], w[2] as u32); } true }
                n if n == Plain::GRAPHICS_CONSTANT as u64 => { if let Some((_, s)) = state_and_host!() { s.set_constants(false, w[0] as u32, &[w[1] as u32], w[2] as u32); } true }
                n if n == Plain::COMPUTE_VIEW as u64 => { if let Some((_, s)) = state_and_host!() { s.set_view(true, w[0] as u32, w[1], 0); } true }
                n if n == Plain::GRAPHICS_VIEW as u64 => { if let Some((_, s)) = state_and_host!() { s.set_view(false, w[0] as u32, w[1], 0); } true }
                TABLE => {
                    let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                    if let Some((_, s)) = state_and_host!() {
                        s.set_table_noted(compute, slot, w[1], noted.then_some(w[2]));
                    }
                    true
                }
                ROOT_VIEW => {
                    let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                    if let Some((_, s)) = state_and_host!() {
                        s.set_view(compute, slot, w[1], w[2]);
                    }
                    true
                }
                VIEWPORTS => {
                    let n = w.first().map_or(0, |&n| n as usize);
                    let ptr: *const D3D12_VIEWPORT = at(w, 1, n);
                    if let Some((h, s)) = state_and_host!() {
                        let slice = if ptr.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(ptr, n) } };
                        s.set_viewports(h, slice);
                    }
                    true
                }
                SCISSORS => {
                    let n = w.first().map_or(0, |&n| n as usize);
                    let ptr: *const RECT = at(w, 1, n);
                    if let Some((h, s)) = state_and_host!() {
                        let slice = if ptr.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(ptr, n) } };
                        s.set_scissors(h, slice);
                    }
                    true
                }
                BLEND_FACTOR => {
                    let n = w.first().map_or(0, |&n| n as usize);
                    let ptr: *const [f32; 4] = at(w, 1, n);
                    if let Some((h, s)) = state_and_host!() {
                        s.set_blend_factor(h, unsafe { ptr.as_ref() });
                    }
                    true
                }
                HEAPS => {
                    let n = w.first().map_or(0, |&n| n as usize);
                    let ptr: *const This = at(w, 1, n);
                    if let Some((_, s)) = state_and_host!() {
                        let slice = if ptr.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(ptr, n) } };
                        s.set_heaps(slice);
                    }
                    true
                }
                COMPUTE_CONSTANTS | GRAPHICS_CONSTANTS => {
                    let cnt = w[1] as usize;
                    let ptr: *const u32 = at(w, 2, cnt);
                    if let Some((_, s)) = state_and_host!() {
                        let slice = if ptr.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(ptr, cnt) } };
                        s.set_constants(op == COMPUTE_CONSTANTS, w[0] as u32, slice, (w[0] >> 32) as u32);
                    }
                    true
                }
                INDEX_BUFFER => {
                    let n = w.first().map_or(0, |&n| n as usize);
                    let ptr: *const IndexView = at(w, 1, n);
                    if let Some((_, s)) = state_and_host!() {
                        s.set_index_buffer(unsafe { ptr.as_ref() });
                    }
                    true
                }
                VERTEX_BUFFERS => {
                    let (start, cnt) = (w[0] as u32, (w[0] >> 32) as u32);
                    if let Some((_, s)) = state_and_host!() {
                        if w[1] != 0 {
                            let ptr: *const VertexView = at_or(w, 2);
                            s.set_vertex_buffers(start, unsafe { std::slice::from_raw_parts(ptr, cnt as usize) });
                        } else {
                            s.clear_vertex_buffers(start, cnt);
                        }
                    }
                    true
                }
                n if n == Plain::SET_PIPELINE as u64 => {
                    let pipeline = w[0] as This;
                    crate::pipeline::bound(pipeline);
                    if let Some((_, s)) = state_and_host!() {
                        s.set_pipeline(pipeline);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::DRAW as u64 => {
                    super::count_draw();
                    if let Some((h, s)) = state_and_host!() {
                        s.draw(h, w[0] as u32, w[1] as u32, w[2] as u32, w[3] as u32);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::DRAW_INDEXED as u64 => {
                    super::count_draw();
                    if let Some((h, s)) = state_and_host!() {
                        s.draw_indexed(h, w[0] as u32, w[1] as u32, w[2] as u32, w[3] as u32 as i32, w[4] as u32);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::DISPATCH as u64 => {
                    super::count_dispatch();
                    if let Some((h, s)) = state_and_host!() {
                        if h.is_mesh_bound() && let Some(rr) = h.leave_mesh() {
                            crate::mesh_rest::note_guarded();
                            s.sync_after_mesh_rest(rr);
                        }
                        s.dispatch(h, w[0] as u32, w[1] as u32, w[2] as u32, false);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::DISPATCH_X as u64 => {
                    super::count_dispatch();
                    if let Some((h, s)) = state_and_host!() {
                        if h.is_mesh_bound() && let Some(rr) = h.leave_mesh() {
                            crate::mesh_rest::note_guarded();
                            s.sync_after_mesh_rest(rr);
                        }
                        s.dispatch(h, w[0] as u32, w[1] as u32, w[2] as u32, (w[3] as u32) & super::USE_THREAD_DIMENSIONS != 0);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::DISPATCH_MESH as u64 => {
                    super::count_draw();
                    let (x, y, z) = (w[0] as u32, w[1] as u32, w[2] as u32);
                    if y * z != 1 {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)"));
                    }
                    if let Some((h, s)) = state_and_host!() {
                        s.dispatch_mesh(h, x);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::DISPATCH_MESH_X as u64 => {
                    super::count_draw();
                    let (x, indirect) = (w[0] as u32, w[2]);
                    if indirect != 0 {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
                    } else if let Some((h, s)) = state_and_host!() {
                        s.dispatch_mesh(h, x);
                    }
                    true
                }
                n if !list_cut_active && n == Plain::EXECUTE_INDIRECT as u64 => {
                    super::count_draw();
                    if let Some((h, s)) = state_and_host!() {
                        super::execute_indirect_with_state(
                            h,
                            s,
                            w[0] as This,
                            w[1] as u32,
                            w[2] as This,
                            w[3],
                            w[4] as This,
                            w[5],
                        );
                    }
                    true
                }
                _ => false,
            };
            if handled {
                continue;
            }
        }
        drop_state!();
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            RESET_STATE => {
                super::reset_state(list, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let carried = w.get(1) == Some(&1);
                if !carried {
                    super::barrier_groups(list, n as u32, std::ptr::null());
                    continue;
                }
                let mut groups: Vec<Group> = Vec::with_capacity(n);
                let mut from = 2 + n;
                for k in 0..n {
                    let head = w[2 + k];
                    let (kind, count) = (head as u32, (head >> 32) as u32);
                    let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                    groups.push(Group { kind, count, records: at(w, from, bytes) });
                    from += bytes.div_ceil(8);
                }
                super::barrier_groups(list, n as u32, groups.as_ptr().cast());
            }
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            TABLE => {
                let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                let (handle, layout) = (w[1], noted.then_some(w[2]));
                with_state(list, |_, s| s.set_table_noted(compute, slot, handle, layout));
            }
            ROOT_VIEW => {
                let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                let (address, size) = (w[1], w[2]);
                with_state(list, |_, s| s.set_view(compute, slot, address, size));
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    drop_state!();
    (calls, closed)
}

pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 56] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_front_reuse_only_abandons_unsubmitted_work() {
        let mut front = Front::default();
        for submitted in [false, true, true, false] {
            front.begin(0, std::ptr::null());
            let old = front.recording.as_ref().unwrap().clone();
            front.submitted = submitted;
            front.begin(1, std::ptr::null());
            let next = front.recording.as_ref().unwrap();
            assert!(!Arc::ptr_eq(&old, next));
            assert_eq!(old.abandoned.load(Acquire), !submitted);
            assert!(!next.abandoned.load(Acquire));
            assert!(!front.submitted);
            assert_eq!(front.words.len(), 2);
            assert_eq!(front.words[0] & 0xffff, RESET);
        }
    }

    #[test]
    fn priority_pick_is_bounded_and_stable() {
        let background = Arc::new(Recording::new(0));
        let mut ready = VecDeque::from([background]);
        for i in 1..10 {
            let rec = Arc::new(Recording::new(i));
            rec.critical.store(1, Release);
            ready.push_back(rec);
        }
        let mut streak = 0;
        let order: Vec<_> = std::iter::from_fn(|| pick(&mut ready, &mut streak)).map(|r| r.kind).collect();
        assert_eq!(order, [1, 2, 3, 4, 5, 6, 7, 0, 8, 9]);
    }

    #[test]
    fn pool_respects_byte_cap() {
        let mut pool = Pool::new();
        for _ in 0..1024 {
            pool.keep(Vec::with_capacity(16 * CHUNK));
        }
        assert!(pool.bytes <= POOL_BYTES);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        let mut pool2 = Pool::new();
        pool2.keep(Vec::with_capacity(16 * CHUNK + 1));
        assert!(pool2.streams.is_empty() && pool2.bytes == 0);
    }

    #[test]
    fn every_implemented_list_method_is_written_down_or_kept_on_purpose() {
        let missing = object::d3d12_object(object::missing_table::<LIST, 160>());
        let kept = [
            super::super::list_query as *const (),
            super::super::list_release as *const (),
            object::parent_device as *const (),
            super::super::list_type as *const (),
            super::super::ignored_state as *const (),
            super::super::driver_hint as *const (),
        ];
        for newer in [false, true] {
            let plain = super::super::list_table(newer);
            let thin = table(newer);
            for slot in 0..160 {
                if plain[slot] == missing[slot] {
                    assert_eq!(thin[slot], missing[slot], "slot {slot} (newer {newer}) is new in thin table only");
                    continue;
                }
                if kept.contains(&plain[slot]) {
                    continue;
                }
                assert_ne!(
                    thin[slot], plain[slot],
                    "slot {slot} (newer {newer}): implemented by list table but not written down in thin::MINE"
                );
            }
        }
    }

    #[test]
    fn rewrite_locks_only_written_tables() {
        let free = |i: usize| LOCKS[i][..lanes()].iter().all(|s| s.0.try_read().is_ok());
        table_writing(6);
        assert!(free(6));
        let rewrite = Rewriting::begin();
        assert!(free(6) && free(9));
        table_writing(6);
        table_writing(6);
        assert!(!free(6) && free(9));
        table_writing(9);
        assert!(!free(6) && !free(9));
        drop(rewrite);
        assert!(free(6) && free(9) && !rewriting());
    }
}
