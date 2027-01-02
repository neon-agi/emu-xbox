//! Host ray queries in place of the console compiler's inlined structure walks.
//!
//! The title's trace programs are D3D12 inline ray tracing compiled for the console: each
//! query is a walk of the console's own structure format, inlined into the program. The
//! programs listed here by hash have such a walk replaced, at decode time, by synthetic instructions that the lowering turns into a host ray query on a host
//! structure the layer builds (`merlin-gpu` `rt`). Everything else of the program is
//! translated as before; a program not listed, or one whose code does not pass every check
//! below, is translated with its walks.
//!
//! A site, in the program's console code (byte offsets):
//! - **E**, the block the walk's loop is entered at from outside it, and **X**, the block
//!   the walk leaves to; **W**, the blocks reachable from E without passing X, is the walk.
//! - the node test in W the walk starts at (`image_bvh64_intersect_ray`, or in the 32-bit
//!   form `image_bvh_intersect_ray` on the top level, with a second one on the bottom level),
//!   whose operands name the ray's registers: t max, origin, direction (the walk changes
//!   them inside W; at E they hold the ray the query was given);
//! - the scalar load of the structure view (an SRV of a ray-tracing structure in a
//!   descriptor table) the walk starts from, and the loads outside W of the structure's
//!   root pointer (header +48), which become the constant 1: a non-empty root, whose
//!   emptiness the host query decides instead;
//! - the query's flags, instance mask and t min (a constant, or a register the walk's
//!   triangle test reads), read from the walk's code;
//! - the registers the code after X reads of what W wrote, each with its meaning;
//! - the loads after X of fields of the committed hit's instance and triangle,
//!   through the node pointers the walk leaves, each with its field;
//! - where the walk runs title code for each non-opaque candidate (a candidate body):
//!   the body's first instruction C and the instruction J where the walk takes over
//!   again, the register whose value decides a commit and the value (or the value it must
//!   not have) that commits, the candidate registers the body reads with their meanings, and
//!   the body's loads of the candidate's fields;
//! - the other site of a pair: two sites whose committed hits one block after both reads.
//!
//! Checked against the code before anything is replaced ([`plan`]), each by name in the
//! reason a program is left as it was: one entry and one exit; the node tests in W are
//! exactly the listed ones, the first names the listed ray registers and takes its nodes'
//! addresses from the listed view; W stores nothing and exports nothing (LDS writes aside:
//! the walk's stack) and holds no LDS atomic but the exchange that pops that stack; EXEC at
//! X is EXEC at E; every value W defines that is read after it is in a listed register, and
//! a node pointer it leaves is read only by the committed-status test and as the address of
//! listed loads; every memory access outside W whose address comes from a structure view or
//! a node pointer is a listed load, and a field load's bits the query does not give are
//! dropped by each use. A body is entered only at C and left only to J, holds no node test,
//! LDS access, scalar load or cross-lane operation, writes no output, and reads of what the
//! walk defines only the candidate registers; the walk after J takes the candidate's node
//! pointer exactly where the decision register holds the listed commit value.
//!
//! A site without a body becomes one query at E. A site with a body
//! becomes a per-lane `Proceed` loop around the body, which stays as it is: E traces the
//! ray, the loop head steps the query, the edge into C gives the candidate registers and
//! fields, J commits where the decision says so, and the edge out to X gives the committed
//! hit's outputs and fields; each listed field load becomes a copy of its field's register.
//!
//! Diagnostics builds substitute as release builds do; a site with a body there also counts
//! its lanes, candidates, commits and hits into the counters the host reads back
//! ([`SLOT_RT_COUNTS`]), and keeps samples of the hits.
//!
//! The table holds offsets in the program's code and small constants read from it, as
//! [`crate::emit`]'s rules by hash do; the comments say in words what the code does.

use crate::gfx10::{Encoding, Instruction};
use crate::ir::{EXEC, Inst, Program, Reg};

mod plan;
pub(crate) use plan::note;

/// `p`, the program in `c`, with its BVH-walk sites structurally discovered and
/// substituted when every verification check passes; programs without any BVH
/// node-test instruction return `None` before entering [`plan`].
pub fn substituted(c: &crate::Container, native: &crate::NativeProgram, p: &Program) -> Option<Program> {
    if !has_bvh(p) {
        return None;
    }
    plan::substituted(c, native, p)
}

fn has_bvh(p: &Program) -> bool {
    p.blocks.iter().any(|b| b.insts.iter().any(|i| i.name().starts_with("image_bvh")))
}

/// Whether the sites with a candidate body count their lanes, candidates, commits and hits
/// and keep samples of the hits ([`SLOT_RT_COUNTS`]; diagnostics builds).
pub fn counted() -> bool {
    cfg!(feature = "diagnostics")
}

/// D3D12 ray flags.
const FORCE_OPAQUE: u32 = 0x1;
const FORCE_NON_OPAQUE: u32 = 0x2;
const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
const CULL_NON_OPAQUE: u32 = 0x80;

/// What a register holds: after X, of the committed hit; at a candidate body's first
/// instruction, of the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Meaning {
    /// The walk's committed node pointer, 0 when it enters the walk and a triangle's pointer
    /// after a commit (never 0, its type bit 2 clear): the query gives 1 on a hit, 0 on a
    /// miss. Read only by the committed-status test (`status_test`), which gives the same
    /// for both, and, where the site lists field loads, as an operand of address arithmetic
    /// that ends in listed loads (`memory_check`). A candidate's triangle pointer: 1.
    Hit,
    /// The instance's pointer: as [`Meaning::Hit`].
    Instance,
    /// The walk's iteration count, 0 when it enters the walk: 0 (the query has no cap). A
    /// candidate's: the instance's front-counter-clockwise bit, which a body XORs into a
    /// hit kind it is given before that bit ([`Meaning::HitKind`]): 0, since the query's
    /// front face already holds the instance's winding.
    Zero,
    /// A loop-invariant constant value defined in the walk (e.g., an address mask scalar
    /// loaded right before a candidate body).
    Const(u32),
    /// Per-lane candidate front-face predicate (`Val::Bit`) carried in a scalar lane mask
    /// (e.g., `vcc_lo` from `v_cmp_lt_f32 vcc_lo, 0, rcp` into an inline candidate body).
    FrontFaceBit,
    /// The walk's t max, which each commit shortens to the committed t: the committed t on
    /// a hit, else the register's value at E.
    CommittedTOrEntry,
    /// A candidate's t.
    T,
    /// D3D12's hit kind, 0xFE for a front face and 0xFF for a back face (the console computes
    /// it from the denominator's sign and the instance's counter-clockwise flag, which the
    /// host's front face holds). Committed: the register's value at E on a miss. A
    /// candidate's may be the kind from the denominator's sign alone, where the body XORs
    /// the instance's flag in itself from a register that then has [`Meaning::Zero`].
    HitKind,
    /// The barycentrics, the console's I and J over the denominator: bary.x, bary.y.
    /// Committed: the register's value at E on a miss.
    BaryI,
    BaryJ,
}

impl Meaning {
    /// Whether the query reads the register's value at E (the value it keeps on a miss).
    fn reads_entry(self) -> bool {
        matches!(self, Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ)
    }

    /// A node pointer: read only by the status test and address arithmetic.
    fn pointer(self) -> bool {
        matches!(self, Meaning::Hit | Meaning::Instance)
    }
}

/// A field of the console's structure a listed load reads, and what the query
/// gives for it: of the candidate inside a body, of the committed hit after X.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Field {
    /// Instance +48: InstanceID in bits 0-23. The mask in bits 24-31 has no ray-query
    /// getter: those bits are 0, and every use of the load must clear them.
    InstanceId,
    /// Instance +52: the contribution to the hit group index in bits 0-23. The instance
    /// flags in bits 24-31 likewise.
    Contribution,
    /// Instance +56 or +60: only a base for further listed loads; 0.
    Base,
    /// Instance +112: InstanceIndex.
    InstanceIndex,
    /// Triangle +48: GeometryIndex << 8. Bit 0 (the geometry's opaque flag on the console)
    /// is 0, and every use must clear it.
    Geometry,
    /// Triangle +52 or +56, chosen by the node pointer's kind (`& 7`): PrimitiveIndex (the
    /// query's hit is one triangle, whichever of a node's two the console's pointer named).
    Primitive,
    /// BLAS header +60 (`(Base << 8) | 60`): quantization & rotation-table metadata word.
    /// Constant [`HEADER60_UNQUANTIZED`] (`0x007F_7F7F`) skips both unquantization and
    /// rotation-table lookups since [`SLOT_POOL`] stores full uncompressed object-space floats.
    Header60,
    /// Triangle node +60 (`tri_base | 60`): vertex-order packing word; 0 (vertex loads
    /// are lowered directly from [`SLOT_POOL`]).
    TriOrder60,
    /// Triangle vertex 0 (`float3`, `tri_addr + 0`) from [`SLOT_POOL`].
    Vertex0,
    /// Triangle vertex 1 (`float3`, `tri_addr + 12`) from [`SLOT_POOL`].
    Vertex1,
    /// Triangle vertex 2 (`float3`, `tri_addr + 24`) from [`SLOT_POOL`].
    Vertex2,
    /// Instance +0: row 0 of `CommittedObjectToWorld3x4()` (`float4`).
    O2wRow0,
    /// Instance +16: row 1 of `CommittedObjectToWorld3x4()` (`float4`).
    O2wRow1,
    /// Instance +32: row 2 of `CommittedObjectToWorld3x4()` (`float4`).
    O2wRow2,
}

/// Base scalar field registers per query ([`Field::slot`]).
pub(crate) const FIELD_REGS: u8 = 5;

/// Constant for [`Field::Header60`]: uncompressed float vertices, zero rotation index.
pub(crate) const HEADER60_UNQUANTIZED: u32 = 0x007F_7F7F;

impl Field {
    /// Its register among a query's base field registers; `None`: a constant or extended field.
    pub(crate) fn slot(self) -> Option<u8> {
        match self {
            Field::InstanceId => Some(0),
            Field::Contribution => Some(1),
            Field::InstanceIndex => Some(2),
            Field::Geometry => Some(3),
            Field::Primitive => Some(4),
            Field::Base
            | Field::Header60
            | Field::TriOrder60
            | Field::Vertex0
            | Field::Vertex1
            | Field::Vertex2
            | Field::O2wRow0
            | Field::O2wRow1
            | Field::O2wRow2 => None,
        }
    }

    /// Number of destination VGPRs written by the console load for this field.
    pub(crate) fn dwords(self) -> usize {
        match self {
            Field::Vertex0 | Field::Vertex1 | Field::Vertex2 => 3,
            Field::O2wRow0 | Field::O2wRow1 | Field::O2wRow2 => 4,
            _ => 1,
        }
    }

    /// Expected console load mnemonic for this field.
    pub(crate) fn load_name(self) -> &'static str {
        match self {
            Field::Vertex0 | Field::Vertex1 | Field::Vertex2 => "global_load_dwordx3",
            Field::O2wRow0 | Field::O2wRow1 | Field::O2wRow2 => "global_load_dwordx4",
            _ => "global_load_dword",
        }
    }

    /// Vertex index (`0..=2`) if this field is a triangle vertex load.
    pub(crate) fn vertex_index(self) -> Option<u32> {
        match self {
            Field::Vertex0 => Some(0),
            Field::Vertex1 => Some(1),
            Field::Vertex2 => Some(2),
            _ => None,
        }
    }

    /// Matrix row (`0..=2`) if this field is a committed `ObjectToWorld3x4` row load.
    pub(crate) fn o2w_row(self) -> Option<u8> {
        match self {
            Field::O2wRow0 => Some(0),
            Field::O2wRow1 => Some(1),
            Field::O2wRow2 => Some(2),
            _ => None,
        }
    }

    /// The bits the query does not give, which no use of the load may keep.
    fn unknown(self) -> u32 {
        match self {
            Field::InstanceId | Field::Contribution => 0xFF00_0000,
            Field::Geometry => 1,
            _ => 0,
        }
    }
}

/// A candidate body: the title code the walk runs for a non-opaque candidate,
/// kept as it is inside a per-lane `Proceed` loop. Offsets are of instructions; a block is
/// split where one falls inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Body {
    /// The body's first instruction.
    pub c: usize,
    /// The instruction where the walk takes over again: the select that copies the
    /// candidate into the committed registers where the decision register holds the commit
    /// value. It and the walk after it go; a `CommitNonOpaqueTriangleHit` takes its place.
    pub j: usize,
    /// The decision register (a VGPR) and the values of it that commit.
    pub decision: u8,
    pub commit: Commit,
    /// The candidate registers (VGPRs, or uniform SGPRs in 32-bit walks) the body reads,
    /// with their meanings.
    pub candidates: Vec<(Reg, Meaning)>,
    /// The loads through the candidate pointers inside the body.
    pub loads: Vec<(usize, Field)>,
}

/// Which values of a body's decision register commit the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Commit {
    /// This value.
    Eq(u32),
    /// Any value but this one.
    Ne(u32),
}

/// The query's t min.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Tmin {
    Const(f32),
    /// A VGPR the walk does not write, which the walk's triangle test (the instruction at
    /// `test`, in W) compares t against: its value at E.
    Reg { reg: u8, test: usize },
}

impl PartialEq for Tmin {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Tmin::Const(a), Tmin::Const(b)) => a.to_bits() == b.to_bits(),
            (Tmin::Reg { reg: r1, test: t1 }, Tmin::Reg { reg: r2, test: t2 }) => r1 == r2 && t1 == t2,
            _ => false,
        }
    }
}

impl Eq for Tmin {}

/// The query's ray flags (`D3D12_RAY_FLAG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flags {
    /// Compile-time constant ray flags.
    Const(u32),
    /// Runtime per-lane/uniform ray flags in `reg`, ORed with compile-time `static_or`.
    /// `AllocateRayQuery` receives only `static_or | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`
    /// so no dynamic bits conflict; `TraceRayInline` receives `reg | static_or | SKIP_PROCEDURAL`.
    Dynamic { reg: Reg, static_or: u32 },
}

/// The query's 8-bit instance inclusion mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mask {
    /// Compile-time constant 8-bit mask.
    Const(u32),
    /// Runtime mask in `reg` (low 8 bits taken via `& 0xFF`).
    Reg(Reg),
}

/// One query site of a program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Site {
    pub entry: usize,
    pub exit: usize,
    /// The node test inside W the walk starts at (the top level's in the 32-bit form).
    pub test: usize,
    /// The 32-bit form: the bottom level's node test inside W. `None`: the 64-bit form, one
    /// node test for both levels.
    pub bottom: Option<usize>,
    /// The ray as the node test names it: t max, origin x y z, direction x y z (VGPRs).
    pub ray: [u8; 7],
    /// The `s_load_dwordx4` of the structure view.
    pub view: usize,
    /// The loads of the structure's root pointer outside W.
    pub roots: Vec<usize>,
    pub flags: Flags,
    pub mask: Mask,
    pub tmin: Tmin,
    pub outputs: Vec<(u8, Meaning)>,
    /// The loads of committed fields after X. For a multi-site group, those shared after
    /// the group's sites, attached to the group leader.
    pub loads: Vec<(usize, Field)>,
    /// Post-walk `v_and_b32 v_dst, 7, v_hit` instructions gating triangle-position reads
    /// (`4 > (Hit & 7)`): replaced by `select(tri_addr != RT_NONE, 0, 4)` so missing BLAS
    /// position copies cleanly skip vertex loads and normal math. Attached to the group leader.
    pub tri_present: Vec<usize>,
    pub body: Option<Body>,
    /// Leader index of the site group sharing committed field registers (`Some(leader)` on
    /// every member of a multi-site group, including the leader itself; `None` for a singleton).
    pub group: Option<usize>,
    /// The place of `self.view` among the distinct fixed-table view loads of the program's
    /// sites (`t<SLOT_RTAS + view_slot>`). Unused when `heap_view` is true.
    pub view_slot: u32,
    /// True when `self.view` loads the structure descriptor from `RootType::ResourceHeap`
    /// (`ResourceDescriptorHeap[slot]`) rather than a fixed table entry (`t<SLOT_RTAS+k>`).
    pub heap_view: bool,
    /// Optional telemetry slot in `SLOT_RT_COUNTS` (diagnostics builds only, for programs
    /// recorded in the legacy telemetry table).
    pub counter_ordinal: Option<u32>,
}

/// All site indices belonging to the same committed-field group as site `k`.
pub(crate) fn group_members(sites: &[Site], k: usize) -> Vec<usize> {
    let lead = sites[k].group.unwrap_or(k);
    (0..sites.len()).filter(|&i| sites[i].group.unwrap_or(i) == lead).collect()
}

impl Site {
    /// Whether `r` is one of the listed outputs.
    fn output(&self, r: Reg) -> bool {
        self.meaning(r).is_some()
    }

    fn meaning(&self, r: Reg) -> Option<Meaning> {
        match r {
            Reg::V(v) => self.outputs.iter().find(|o| o.0 == v).map(|o| o.1),
            _ => None,
        }
    }

    /// Whether `r` is one of the body's candidate registers.
    fn candidate(&self, r: Reg) -> bool {
        self.body.as_ref().is_some_and(|body| body.candidates.iter().any(|c| c.0 == r))
    }

    /// Whether this site (or any site in its group) loads committed hit fields after X.
    pub(crate) fn needs_fields(&self, sites: &[Site]) -> bool {
        !self.loads.is_empty()
            || !self.tri_present.is_empty()
            || self.group.is_some_and(|lead| {
                sites.iter().enumerate().any(|(i, s)| {
                    s.group.unwrap_or(i) == lead && (!s.loads.is_empty() || !s.tri_present.is_empty())
                })
            })
    }

    /// Whether this site (or its group) loads committed triangle vertex positions from [`SLOT_POOL`].
    pub(crate) fn needs_tri(&self, sites: &[Site]) -> bool {
        let has = |s: &Site| !s.tri_present.is_empty() || s.loads.iter().any(|&(_, f)| f.vertex_index().is_some());
        has(self)
            || self.group.is_some_and(|lead| {
                sites.iter().enumerate().any(|(i, s)| s.group.unwrap_or(i) == lead && has(s))
            })
    }

    /// Whether this site (or its group) loads committed `ObjectToWorld3x4` rows.
    pub(crate) fn needs_o2w(&self, sites: &[Site]) -> bool {
        let has = |s: &Site| s.loads.iter().any(|&(_, f)| f.o2w_row().is_some());
        has(self)
            || self.group.is_some_and(|lead| {
                sites.iter().enumerate().any(|(i, s)| s.group.unwrap_or(i) == lead && has(s))
            })
    }

    /// Register offset within this group's committed-field VGPR block holding `tri_addr`.
    pub(crate) fn tri_addr_slot(&self, sites: &[Site]) -> Option<u8> {
        self.needs_tri(sites).then_some(FIELD_REGS)
    }

    /// Base register offset within this group's committed-field VGPR block holding the 12
    /// dwords (3×4 row-major) of `CommittedObjectToWorld3x4()`.
    pub(crate) fn o2w_slot(&self, sites: &[Site]) -> Option<u8> {
        self.needs_o2w(sites).then(|| FIELD_REGS + u8::from(self.needs_tri(sites)))
    }

    /// Total VGPRs allocated to this site's committed-field block (`0`, `5`, `6`, `17`, or `18`).
    pub(crate) fn committed_field_regs(&self, sites: &[Site]) -> u8 {
        if !self.needs_fields(sites) {
            return 0;
        }
        FIELD_REGS + u8::from(self.needs_tri(sites)) + 12 * u8::from(self.needs_o2w(sites))
    }

    /// The registers the query's trace reads besides EXEC: the ray, t min's register,
    /// and any dynamic ray flags or instance mask register.
    fn ray_inputs(&self) -> Vec<Reg> {
        let mut regs: Vec<Reg> = self.ray.iter().map(|&r| Reg::V(r)).collect();
        if let Tmin::Reg { reg, .. } = self.tmin {
            regs.push(Reg::V(reg));
        }
        if let Flags::Dynamic { reg, .. } = self.flags {
            regs.push(reg);
        }
        if let Mask::Reg(reg) = self.mask {
            regs.push(reg);
        }
        dedup(regs)
    }

    /// The outputs whose value at E the query keeps on a miss.
    fn entry_outputs(&self) -> Vec<Reg> {
        self.outputs.iter().filter(|o| o.1.reads_entry()).map(|o| Reg::V(o.0)).collect()
    }

    /// Whether the query's committed t is an output.
    pub(crate) fn needs_t(&self) -> bool {
        self.outputs.iter().any(|o| o.1 == Meaning::CommittedTOrEntry)
    }

    /// Whether the query's committed hit kind is an output.
    pub(crate) fn needs_front(&self) -> bool {
        self.outputs.iter().any(|o| o.1 == Meaning::HitKind)
    }

    /// Whether the query's committed barycentrics are an output.
    pub(crate) fn needs_bary(&self) -> bool {
        self.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
    }

    /// The registers the query reads besides EXEC: the ray, t min's register, and the
    /// outputs whose value at E it gives on a miss.
    fn inputs(&self) -> Vec<Reg> {
        dedup(self.ray_inputs().into_iter().chain(self.entry_outputs()).collect())
    }
}

/// `regs` without repeats, in order.
fn dedup(regs: Vec<Reg>) -> Vec<Reg> {
    let mut out: Vec<Reg> = Vec::with_capacity(regs.len());
    for r in regs {
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

/// Legacy static table retained for host telemetry (`merlin-gpu::rt` counters and reports)
/// and unit tests verifying structural discovery against known programs.
mod table_data {
    use super::{
        ACCEPT_FIRST_HIT_AND_END_SEARCH, CULL_BACK_FACING_TRIANGLES, CULL_FRONT_FACING_TRIANGLES,
        Commit, FORCE_NON_OPAQUE, FORCE_OPAQUE, Field, Meaning, Tmin,
    };

    pub(super) struct Body {
        pub c: usize,
        pub j: usize,
        pub decision: u8,
        pub commit: Commit,
        pub candidates: &'static [(u8, Meaning)],
        pub loads: &'static [(usize, Field)],
    }

    pub(super) struct Site {
        pub entry: usize,
        pub exit: usize,
        pub test: usize,
        pub bottom: Option<usize>,
        pub ray: [u8; 7],
        pub view: usize,
        pub roots: &'static [usize],
        pub flags: u32,
        pub mask: u32,
        pub tmin: Tmin,
        pub outputs: &'static [(u8, Meaning)],
        pub loads: &'static [(usize, Field)],
        pub body: Option<Body>,
        pub pair: Option<usize>,
    }

    pub(super) struct Entry {
        pub hash: u64,
        pub sites: &'static [Site],
    }

    pub(super) const TABLE: &[Entry] = include!("sites/table.rs");
}

use table_data::TABLE;

/// Telemetry ordinal for a discovered site whose `(hash, entry)` matches a legacy table entry
/// (diagnostics builds only).
fn telemetry_ordinal(hash: u64, entry_offset: usize) -> Option<u32> {
    let mut ord = 0u32;
    for e in TABLE {
        if e.hash == hash {
            for s in e.sites {
                if s.entry == entry_offset {
                    return Some(ord);
                }
                ord += 1;
            }
            return None;
        }
        ord += e.sites.len() as u32;
    }
    None
}

/// Programs in the table.
pub const PROGRAMS: usize = TABLE.len();

/// Host structure views a program may query: the root SRVs [`SLOT_RTAS`]`..+RTAS_VIEWS`.
pub const RTAS_VIEWS: u8 = 4;
/// The root SRV `t<SLOT_RTAS + k>` in `ROOT_CBV_SPACE`: the host top-level structure for the
/// structure view `k` of the program (`k` the place of a site's view load among the
/// distinct view loads of the program's sites, [`view_slot`]: sites that trace one view
/// share its slot), the one whose table slot and dword the user-data dword of kind
/// [`USER_RTAS`]` + k` names (the shader does not read the dword).
pub const SLOT_RTAS: u8 = 248;
/// Root UAV `u<SLOT_INSTANCES + k>` in `ROOT_CBV_SPACE`: per-TLAS instance offset array
/// mapping `InstanceIndex` to its BLAS byte offset in [`SLOT_POOL`] (or [`RT_NONE`]).
pub const SLOT_INSTANCES: u8 = SLOT_RTAS;
/// Root UAV `u<SLOT_POOL>` in `ROOT_CBV_SPACE`: host BLAS triangle-positions pool
/// (`merlin_gpu::rt::SLOT_POOL`).
pub const SLOT_POOL: u8 = 254;
/// Sentinel byte offset in [`SLOT_INSTANCES`] / `tri_addr` when a BLAS has no position copy.
pub const RT_NONE: u32 = u32::MAX;
/// The root UAV `u<SLOT_RT_COUNTS>`: four dwords per site at the site's ordinal in the table
/// times 4 ([`counter_site`]), where a site with a candidate body (diagnostics builds)
/// counts the lanes that traced, the candidates, the commits and the lanes that left with a
/// hit ([`has_body`]). A site without one counts nothing.
pub const SLOT_RT_COUNTS: u8 = 252;
/// Dwords of the [`SLOT_RT_COUNTS`] buffer.
pub const RT_COUNTS: u32 = 4 * 64;
/// Shared per-body scratch VGPRs: `PROCEED` (1) + `CANDIDATE_FIELDS` (`FIELD_REGS`), shared
/// across all sites with candidate bodies since no two bodies execute concurrently.
pub(crate) const SCRATCH_REGS: u8 = 1 + FIELD_REGS;
/// The samples of the committed hits, in the [`SLOT_RT_COUNTS`] buffer from this dword
/// (after the counters and the instance pass's misses): for each of the first
/// [`SAMPLE_SITES`] sites by ordinal, [`SITE_SAMPLES`] dwords: the count of lanes that left
/// a site with a candidate body with a hit, then up to [`SAMPLES_KEPT`] records of
/// [`SAMPLE_DWORDS`], the first such lanes since the host last read and cleared the count. A
/// record: origin x y z, direction x y z, t min, t max, then of the committed hit t,
/// instance index, instance ID, geometry index, primitive index, front face (1 or 0), then
/// two dwords 0 (a record is stored in fours).
pub const SAMPLES_AT: u32 = RT_COUNTS + 4;
pub const SAMPLE_SITES: u32 = 16;
pub const SAMPLE_DWORDS: u32 = 16;
pub const SAMPLES_KEPT: u32 = 16;
pub const SITE_SAMPLES: u32 = 1 + SAMPLES_KEPT * SAMPLE_DWORDS;
/// Dwords of the samples.
pub const SAMPLES: u32 = SAMPLE_SITES * SITE_SAMPLES;
/// `RootType::Other` code: see [`SLOT_RTAS`].
pub const USER_RTAS: u32 = 0x105;

/// Of the site with ordinal `n` (its counters' place), for the host's report: the program's
/// hash, the site's place among the program's sites, the program's number of sites, and the
/// site's entry offset.
pub fn counter_site(n: usize) -> Option<(u64, usize, usize, usize)> {
    TABLE
        .iter()
        .flat_map(|e| e.sites.iter().enumerate().map(move |(k, s)| (e.hash, k, e.sites.len(), s.entry)))
        .nth(n)
}

/// The site with ordinal `n` in the legacy telemetry table.
fn table_site(n: u32) -> Option<&'static table_data::Site> {
    TABLE.iter().flat_map(|e| e.sites.iter()).nth(n as usize)
}

/// Whether the site with ordinal `n` has a candidate body: only such a site has counters and
/// samples in [`SLOT_RT_COUNTS`].
pub fn has_body(n: usize) -> bool {
    table_site(n as u32).is_some_and(|s| s.body.is_some())
}

/// Sites in the table, all programs.
pub fn sites_listed() -> usize {
    TABLE.iter().map(|e| e.sites.len()).sum()
}

/// Whether the program with this hash (as logs name it) has sites in the table.
pub fn listed(hash: u64) -> bool {
    TABLE.iter().any(|e| e.hash == hash)
}

/// Whether the program with this hash has a site with a candidate body: its translation
/// counts in diagnostics builds ([`counted`]).
pub fn has_bodies(hash: u64) -> bool {
    TABLE.iter().any(|e| e.hash == hash && e.sites.iter().any(|s| s.body.is_some()))
}

/// The place in the table (below [`PROGRAMS`]) of the program with this hash.
pub fn program(hash: u64) -> Option<usize> {
    TABLE.iter().position(|e| e.hash == hash)
}

/// The hash of the program at place `k` in the table.
pub fn program_hash(k: usize) -> Option<u64> {
    TABLE.get(k).map(|e| e.hash)
}

/// The structure view of the site with ordinal `n`: the place of its view load among the
/// distinct view loads of its program's sites, in table order ([`SLOT_RTAS`]).
pub fn view_slot(n: u32) -> Option<u32> {
    let mut first = 0;
    for e in TABLE {
        let len = e.sites.len() as u32;
        if n < first + len {
            let views = table_program_views(e.sites);
            return views.iter().position(|&v| v == e.sites[(n - first) as usize].view).map(|k| k as u32);
        }
        first += len;
    }
    None
}

/// The distinct view loads of a legacy table program's sites, in table order.
fn table_program_views(sites: &[table_data::Site]) -> Vec<usize> {
    let mut views: Vec<usize> = Vec::new();
    for s in sites {
        if !views.contains(&s.view) {
            views.push(s.view);
        }
    }
    views
}

/// Whether root SRV `slot` is one of the host structures ([`SLOT_RTAS`]).
pub fn is_rtas_slot(slot: u8) -> bool {
    (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&slot)
}

/// The ordinal of the first site of the program with this hash.
fn first_ordinal(hash: u64) -> u32 {
    TABLE.iter().take_while(|e| e.hash != hash).map(|e| e.sites.len() as u32).sum()
}

/// Of [`crate::emit::rules_for`]: the sites of the program with this hash as [`plan`] finds
/// them, every field, and in diagnostics builds the ordinal of its first site, which places
/// its counters and samples in the translation ([`SLOT_RT_COUNTS`]) and follows from the
/// entries before it (a release build reads an ordinal only to find the site again). Whether the
/// program is listed.
pub(super) fn feed(hash: u64, f: &mut super::by_hash::Feed) -> bool {
    let Some(table_data::Entry { hash: _, sites }) = TABLE.iter().find(|e| e.hash == hash) else {
        return false;
    };
    f.u64(7);
    f.list(sites, feed_site);
    if counted() {
        f.u32(first_ordinal(hash));
    }
    true
}

#[cfg(test)]
pub(super) fn first_table_hash() -> u64 {
    TABLE[0].hash
}

#[cfg(test)]
pub(super) fn table_hashes() -> Vec<u64> {
    TABLE.iter().map(|e| e.hash).collect()
}

fn feed_site(f: &mut super::by_hash::Feed, s: &table_data::Site) {
    let table_data::Site { entry, exit, test, bottom, ray, view, roots, flags, mask, tmin, outputs, loads, body, pair } = s;
    let at = |f: &mut super::by_hash::Feed, at: &Option<usize>| match at {
        None => f.u64(0),
        Some(at) => {
            f.u64(1);
            f.usize(*at);
        }
    };
    let meaning = |m: Meaning| match m {
        Meaning::Hit => 0,
        Meaning::Instance => 1,
        Meaning::Zero => 2,
        Meaning::CommittedTOrEntry => 3,
        Meaning::T => 4,
        Meaning::HitKind => 5,
        Meaning::BaryI => 6,
        Meaning::BaryJ => 7,
        Meaning::Const(_) => 8,
        Meaning::FrontFaceBit => 9,
    };
    let field = |x: Field| match x {
        Field::InstanceId => 0,
        Field::Contribution => 1,
        Field::Base => 2,
        Field::InstanceIndex => 3,
        Field::Geometry => 4,
        Field::Primitive => 5,
        Field::Header60 => 6,
        Field::TriOrder60 => 7,
        Field::Vertex0 => 8,
        Field::Vertex1 => 9,
        Field::Vertex2 => 10,
        Field::O2wRow0 => 11,
        Field::O2wRow1 => 12,
        Field::O2wRow2 => 13,
    };
    f.usize(*entry);
    f.usize(*exit);
    f.usize(*test);
    at(f, bottom);
    f.list(ray, |f, &r| f.u8(r));
    f.usize(*view);
    f.list(roots, |f, &r| f.usize(r));
    f.u32(*flags);
    f.u32(*mask);
    match *tmin {
        Tmin::Const(t) => {
            f.u64(0);
            f.u32(t.to_bits());
        }
        Tmin::Reg { reg, test } => {
            f.u64(1);
            f.u8(reg);
            f.usize(test);
        }
    }
    f.list(outputs, |f, &(r, m)| {
        f.u8(r);
        f.u64(meaning(m));
    });
    f.list(loads, |f, &(at, x)| {
        f.usize(at);
        f.u64(field(x));
    });
    match body {
        None => f.u64(0),
        Some(table_data::Body { c, j, decision, commit, candidates, loads }) => {
            f.u64(1);
            f.usize(*c);
            f.usize(*j);
            f.u8(*decision);
            match *commit {
                Commit::Eq(v) => {
                    f.u64(0);
                    f.u32(v);
                }
                Commit::Ne(v) => {
                    f.u64(1);
                    f.u32(v);
                }
            }
            f.list(candidates, |f, &(r, m)| {
                f.u8(r);
                f.u64(meaning(m));
            });
            f.list(loads, |f, &(at, x)| {
                f.usize(at);
                f.u64(field(x));
            });
        }
    }
    at(f, pair);
}

/// What a synthetic instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The query, at E: writes the outputs (lanes in EXEC).
    Query,
    /// At the program's start (a site with a candidate body): the spare registers 0 in
    /// every lane.
    Init,
    /// A site with a candidate body, at E: allocates the query and traces the ray in the
    /// lanes in EXEC whose ray is valid; writes nothing.
    Trace,
    /// At the loop head P: the proceed flag ([`PROCEED`]) 1 where the query has a
    /// candidate (only in lanes that traced), else 0, in every lane.
    Proceed,
    /// At P', the edge into the body: the candidate registers and the candidate's field
    /// registers ([`CANDIDATE_FIELDS`]).
    Candidate,
    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard.
    Commit,
    /// At X', the edge out of the loop to X: the committed outputs and the committed
    /// field registers (from [`Synthetic::fields`]).
    Committed,
    /// Post-walk `v_and_b32 v<spare>, 7, v_hit` replacement: writes `0` when
    /// `v<fields> != RT_NONE` and `4` otherwise, gating triangle-position reads.
    TriPresent,
    /// Post-walk `global_load_dwordx3 v<spare..spare+3>` replacement: loads 3 floats for
    /// vertex `site` (`0..=2`) from [`SLOT_POOL`] at `v<fields> + 12 * site`.
    LoadVertex,
}

/// The `v_nop` word and the mark after it: an instruction of ours, never decoded from code.
const VNOP: u32 = 0x7E00_0000;
const MARK: u32 = 0x5254_4851;

/// Among a program's shared body scratch registers (`spare`..`spare + SCRATCH_REGS`):
/// the proceed flag, then the candidate's field registers ([`Field::slot`] order).
pub(crate) const PROCEED: u8 = 0;
pub(crate) const CANDIDATE_FIELDS: u8 = 1;

/// A synthetic instruction ([`Kind`]) of site `site` (index into `Program::sites`):
/// - For [`Kind::Init`]: `spare` is the first allocated spare VGPR and `fields` is the
///   total count of spare VGPRs to zero at program entry (`0..fields`).
/// - For [`Kind::TriPresent`]: `spare` is the destination VGPR and `fields` is the
///   `tri_addr` VGPR.
/// - For [`Kind::LoadVertex`]: `site` is the vertex index (`0..=2`), `spare` is the
///   first destination VGPR (`spare..spare+3`), and `fields` is the `tri_addr` VGPR.
/// - For all other kinds: `spare` is the shared body scratch base (when the site has a
///   body) and `fields` is the site group's colored committed-field base VGPR (when the
///   site group needs committed field registers).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Synthetic {
    pub kind: Kind,
    pub site: u32,
    pub spare: u8,
    pub fields: u8,
}

const KINDS: [Kind; 9] = [
    Kind::Query,
    Kind::Init,
    Kind::Trace,
    Kind::Proceed,
    Kind::Candidate,
    Kind::Commit,
    Kind::Committed,
    Kind::TriPresent,
    Kind::LoadVertex,
];

impl Synthetic {
    /// The synthetic instruction `inst` is, if it is one.
    pub(crate) fn of(inst: &Instruction) -> Option<Synthetic> {
        let w = &inst.words;
        if w.len() != 6 || w[0] != VNOP || w[1] != MARK {
            return None;
        }
        let kind = *KINDS.get(w[2] as usize)?;
        Some(Synthetic { kind, site: w[3], spare: w[4] as u8, fields: w[5] as u8 })
    }

    fn machine(self, offset: usize) -> Instruction {
        let kind = KINDS.iter().position(|&k| k == self.kind).expect("listed") as u32;
        Instruction {
            offset,
            encoding: Encoding::Vop1,
            opcode: 0,
            words: vec![VNOP, MARK, kind, self.site, u32::from(self.spare), u32::from(self.fields)],
        }
    }

    /// The proceed flag of a site with a candidate body.
    pub(crate) fn proceed(self) -> Reg {
        Reg::V(self.spare + PROCEED)
    }

    /// The candidate's field registers.
    pub(crate) fn candidate_fields(self) -> Vec<Reg> {
        (0..FIELD_REGS).map(|k| Reg::V(self.spare + CANDIDATE_FIELDS + k)).collect()
    }

    /// The committed hit's field registers for `site` (base 5 + optional `tri_addr` + optional 12 `o2w`).
    pub(crate) fn committed_fields(self, site: &Site, sites: &[Site]) -> Vec<Reg> {
        (0..site.committed_field_regs(sites)).map(|k| Reg::V(self.fields + k)).collect()
    }

    /// Registers read and written (the IR's effects; a VGPR written is read too, for the
    /// lanes that keep it).
    pub(crate) fn effects(self, sites: &[Site], lanes: u8) -> (Vec<Reg>, Vec<Reg>) {
        if self.kind == Kind::Init {
            // (at the program's start, in every lane: zero all allocated spare VGPRs)
            let spares = (0..self.fields).map(|k| Reg::V(self.spare + k)).collect();
            return (Vec::new(), spares);
        }
        if matches!(self.kind, Kind::TriPresent | Kind::LoadVertex) {
            let w: Vec<Reg> = if self.kind == Kind::TriPresent {
                vec![Reg::V(self.spare)]
            } else {
                vec![Reg::V(self.spare), Reg::V(self.spare + 1), Reg::V(self.spare + 2)]
            };
            let reads = dedup(self.operand_reads(sites, lanes).into_iter().chain(w.iter().copied()).collect());
            return (reads, w);
        }
        let Some(site) = sites.get(self.site as usize) else { return (Vec::new(), Vec::new()) };
        let outputs: Vec<Reg> = site.outputs.iter().map(|o| Reg::V(o.0)).collect();
        let needs_fields = site.needs_fields(sites);
        let candidates: Vec<Reg> = site
            .body
            .iter()
            .flat_map(|b| b.candidates.iter().map(|c| c.0))
            .chain(self.candidate_fields())
            .collect();
        let mut committed = outputs.clone();
        if needs_fields {
            committed.extend(self.committed_fields(site, sites));
        }
        let reads_and = |w: &[Reg]| -> Vec<Reg> {
            self.operand_reads(sites, lanes)
                .into_iter()
                .chain(w.iter().copied().filter(|r| matches!(r, Reg::V(_))))
                .collect()
        };
        let (reads, writes) = match self.kind {
            Kind::Query => {
                let mut w = outputs;
                if needs_fields {
                    w.extend(self.committed_fields(site, sites));
                }
                (reads_and(&w), w)
            }
            Kind::Init | Kind::TriPresent | Kind::LoadVertex => unreachable!(),
            Kind::Trace | Kind::Commit => (self.operand_reads(sites, lanes), Vec::new()),
            Kind::Proceed => (reads_and(&[self.proceed()]), vec![self.proceed()]),
            Kind::Candidate => (reads_and(&candidates), candidates),
            Kind::Committed => (reads_and(&committed), committed),
        };
        (dedup(reads), writes)
    }

    /// [`crate::ir::operand_reads`]: its reads without the old value of a register it
    /// only writes.
    pub(crate) fn operand_reads(self, sites: &[Site], lanes: u8) -> Vec<Reg> {
        let exec = (0..lanes).map(|i| Reg::S(EXEC + i));
        match self.kind {
            Kind::Init => return Vec::new(),
            Kind::TriPresent | Kind::LoadVertex => {
                return dedup(std::iter::once(Reg::V(self.fields)).chain(exec).collect());
            }
            _ => {}
        }
        let Some(site) = sites.get(self.site as usize) else { return Vec::new() };
        match self.kind {
            Kind::Query => dedup(site.inputs().into_iter().chain(exec).collect()),
            Kind::Init | Kind::TriPresent | Kind::LoadVertex => unreachable!(),
            Kind::Trace => dedup(site.ray_inputs().into_iter().chain(exec).collect()),
            Kind::Proceed | Kind::Candidate => exec.collect(),
            Kind::Commit => {
                let decision = site.body.as_ref().map(|b| Reg::V(b.decision));
                dedup(decision.into_iter().chain(exec).collect())
            }
            Kind::Committed => dedup(site.entry_outputs().into_iter().chain(exec).collect()),
        }
    }

    fn inst(self, sites: &[Site], offset: usize, wave64: bool) -> Inst {
        let machine = self.machine(offset);
        let fields = machine.fields(wave64);
        let (reads, writes) = self.effects(sites, 1 + u8::from(wave64));
        Inst {
            machine,
            fields,
            reads: reads.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
            writes: writes.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
        }
    }
}
