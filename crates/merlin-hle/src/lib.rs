//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

/// Asserts a struct's size and field offsets against the Xbox console ABI.
#[cfg(test)]
macro_rules! assert_layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {{
        assert_eq!(::core::mem::size_of::<$t>(), $size, "size of {}", stringify!($t));
        $(
            assert_eq!(
                ::core::mem::offset_of!($t, $field),
                $offset,
                "{}.{}",
                stringify!($t),
                stringify!($field)
            );
        )*
    }};
}

pub mod firstperson;
mod host;
pub mod inputnames;
pub mod mapmouse;
pub mod modules;
pub mod mousehook;
mod registry;
pub mod rainrange;
pub mod run_menu;
pub mod sunreach;
pub mod water_order;
pub mod runtime;
pub mod settings;
pub mod vehicle;

pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};
pub use merlin_gpu::bvh;
pub use merlin_gpu::cardmem;
pub use merlin_gpu::cardzones;
pub use merlin_gpu::screenshots;
pub use merlin_gpu::char_graph;
pub use merlin_gpu::dittosr;
pub use merlin_gpu::dlss;
pub use merlin_gpu::dlssfg;
pub use merlin_gpu::ffx;
pub use merlin_gpu::fsr;
pub use merlin_gpu::xess;
pub use merlin_gpu::sharpen;
pub use merlin_gpu::console;
pub use merlin_gpu::copyback;
pub use merlin_gpu::descriptor::translate_as_host;
pub use merlin_gpu::reflex;
pub use modules::xmem::alias_pool_pages;
pub use merlin_gpu::title_wc_heap;
pub use merlin_gpu::wcdemand;
pub use merlin_gpu::descriptor::view_slot_freed;
pub use merlin_gpu::descriptor::view_slot_freeing;
pub use merlin_gpu::frame;
pub use merlin_gpu::heapfeed;
pub use merlin_gpu::list::thin_drain;
pub use merlin_gpu::mips;
pub use merlin_gpu::overlay;
pub use merlin_gpu::safeguards;
pub use merlin_gpu::slotfree;
#[cfg(feature = "diagnostics")]
pub use merlin_gpu::tableslots;
pub use merlin_gpu::rootsize;
pub use merlin_gpu::run_info;
pub use merlin_gpu::pager;
pub use merlin_gpu::pieces;
pub use merlin_gpu::pipeline as gpu_pipeline;
pub use merlin_gpu::shader_cache;
pub use merlin_gpu::{AdapterStamp, adapter_stamp, build_version};
pub use merlin_gpu::streamed;
pub use merlin_gpu::tablefill;
pub use merlin_gpu::texevents;
pub use merlin_gpu::wcheap;

use merlin_loader::{ImportResolver, Provenance, Resolution};
use merlin_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

/// A hook's after stub (`mapmouse`, `vehicle`, `mousehook`) ran on a thread
/// with no call of the hooked function pending: the return address it would
/// put back is lost, so the title cannot go on.
pub(crate) fn hook_return_lost(hook: &str) -> ! {
    let text = format!(
        "MERLIN: {hook} returned on thread {} with no call of it pending (its return address is lost); ending",
        std::thread::current().name().unwrap_or("?")
    );
    tracing::error!("{text}");
    merlin_loader::log_crash(&text);
    std::process::abort();
}
