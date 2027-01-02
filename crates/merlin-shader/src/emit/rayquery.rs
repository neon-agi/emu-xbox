//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; max(t min, 0) <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use super::super::sites::{
    self, Flags, Kind, Mask, Meaning, RT_NONE, RTAS_VIEWS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT,
    SAMPLES_KEPT, SITE_SAMPLES, SLOT_INSTANCES, SLOT_POOL, SLOT_RT_COUNTS, SLOT_RTAS, Synthetic,
    Tmin, USER_RTAS,
};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Term, V, Why, pred};
use crate::native::RootType;

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `merlin-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
    /// Whether the committed hit is a front face, when the site gives hit kind.
    front: Option<V>,
    /// The committed barycentrics, when the site gives them.
    bary: Option<[V; 2]>,
    /// The committed field registers (`Field::slot` order), when the site loads fields.
    fields: Option<Vec<V>>,
}

/// How a ray-query site obtains its host `RTAccelerationStructure` handle.
enum RayHandle {
    /// A fixed root SRV (`t<SLOT_RTAS + k>`).
    Fixed(V),
    /// A view-heap slot validated against `SHIFT_STRUCTURE` (`ResourceDescriptorHeap[slot]`).
    Heap { slot: V, nonuniform: bool },
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    handle: RayHandle,
    /// Optional structure-slot validity predicate (`shows_structure`) for heap-indexed views.
    struct_valid: Option<V>,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    clamp_tmin: bool,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

thread_local! {
    #[cfg(test)]
    pub(in crate::emit) static SYNTHETIC_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        #[cfg(test)]
        SYNTHETIC_HITS.set(SYNTHETIC_HITS.get() + 1);
        if s.kind == Kind::Init {
            let zero = self.s.m.i32(0);
            for k in 0..s.fields {
                self.write_placed(inst, Reg::V(s.spare + k), zero, None);
            }
            return Ok(());
        }
        if s.kind == Kind::TriPresent {
            return self.ray_tri_present(inst, b, i, s);
        }
        if s.kind == Kind::LoadVertex {
            return self.ray_load_vertex(inst, b, i, s);
        }
        let site = self
            .x
            .p
            .sites
            .get(s.site as usize)
            .ok_or("a ray-query site missing from the program")?
            .clone();
        let needs_fields = site.needs_fields(&self.x.p.sites);
        match s.kind {
            Kind::Init | Kind::TriPresent | Kind::LoadVertex => unreachable!(),
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, &site, needs_fields, guard)?;
                let j = self.cur;
                let kind = q.front.map(|f| self.hit_kind(j, f));
                for &(reg, meaning) in &site.outputs {
                    let v = self.output(inst, reg, meaning, q.hit, q.t, kind, q.bary)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                if let Some(fields) = q.fields {
                    let regs = s.committed_fields(&site, &self.x.p.sites);
                    let tri_slot = site.tri_addr_slot(&self.x.p.sites);
                    let (zero, none) = (self.s.m.i32(0), self.s.m.i32(RT_NONE));
                    for (idx, (reg, v)) in regs.into_iter().zip(fields).enumerate() {
                        let miss = if tri_slot == Some(idx as u8) { none } else { zero };
                        let v = self.s.m.select(j, q.hit, v, miss);
                        self.write_placed(inst, reg, v, guard);
                    }
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, &site),
            Kind::Proceed => self.ray_proceed(inst, s, &site),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, &site),
            Kind::Commit => self.ray_commit(inst, b, i, s, &site),
            Kind::Committed => self.ray_committed(inst, b, i, s, &site, needs_fields),
        }
    }

    /// Lowers [`Kind::TriPresent`]: writes `0` when `tri_addr != RT_NONE`, else `4`,
    /// replacing `v_and_b32 v_dst, 7, v_hit` so the console's `4 > v_dst` guard skips
    /// vertex loads and normal math when a BLAS has no position copy in [`SLOT_POOL`].
    fn ray_tri_present(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let tri_val = inst.read(Reg::V(s.fields)).ok_or("an unread tri_addr register")?;
        let tri_addr = self.i32_of(tri_val)?;
        let c = self.cur;
        let none = self.s.m.i32(RT_NONE);
        let ok = self.s.m.cmp(c, pred::NE, tri_addr, none);
        let (zero, four) = (self.s.m.i32(0), self.s.m.i32(4));
        let v = self.s.m.select(c, ok, zero, four);
        self.write_placed(inst, Reg::V(s.spare), v, guard);
        Ok(())
    }

    /// Lowers [`Kind::LoadVertex`]: loads 3 dwords (vertex `s.site` in `0..=2`) from
    /// [`SLOT_POOL`] at `tri_addr + 12 * s.site` when `tri_addr != RT_NONE` under `guard`.
    fn ray_load_vertex(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let tri_val = inst.read(Reg::V(s.fields)).ok_or("an unread tri_addr register")?;
        let tri_addr = self.i32_of(tri_val)?;
        let c = self.cur;
        let none = self.s.m.i32(RT_NONE);
        let ok = self.s.m.cmp(c, pred::NE, tri_addr, none);
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, ok),
            None => ok,
        };
        let gate = self.begin_guarded(Some(run));
        let r = self.cur;
        let pool = self.s.root_uav_handle(SLOT_POOL);
        let off = if s.site == 0 {
            tri_addr
        } else {
            let k = self.s.m.i32(s.site * 12);
            self.s.m.bin(r, Bin::Add, tri_addr, k)
        };
        let res = self.s.raw_buffer_load_i32(r, pool, off, 0x7, 4, false);
        let x = self.s.m.extract(r, res, 0);
        let y = self.s.m.extract(r, res, 1);
        let z = self.s.m.extract(r, res, 2);
        let zero = self.s.m.i32(0);
        let out = self.end_guarded(gate, &[(x, zero), (y, zero), (z, zero)]);
        for (k, &v) in out.iter().enumerate() {
            self.write_placed(inst, Reg::V(s.spare + k as u8), v, guard);
        }
        Ok(())
    }

    /// The value of output `reg` with this meaning after the query: `hit`, committed t,
    /// hit kind, and barycentrics (when the site gives them), with the register's value at E
    /// read from `inst`.
    #[allow(clippy::too_many_arguments)]
    fn output(
        &mut self,
        inst: &Inst,
        reg: u8,
        meaning: Meaning,
        hit: V,
        t: Option<V>,
        kind: Option<V>,
        bary: Option<[V; 2]>,
    ) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let at_e = |l: &mut Self| -> Result<V, Why> {
            let entry = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
            l.i32_of(entry)
        };
        Ok(match meaning {
            Meaning::Hit | Meaning::Instance => self.s.m.select(self.cur, hit, one, zero),
            Meaning::Zero => zero,
            Meaning::Const(k) => self.s.m.i32(k),
            Meaning::CommittedTOrEntry => {
                let entry = at_e(self)?;
                let t = t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            Meaning::HitKind => {
                let entry = at_e(self)?;
                let kind = kind.ok_or("a hit-kind output without the query's front face")?;
                self.s.m.select(self.cur, hit, kind, entry)
            }
            Meaning::BaryI | Meaning::BaryJ => {
                let entry = at_e(self)?;
                let [bi, bj] = bary.ok_or("a barycentric output without the query's barycentrics")?;
                let v = self.as_int(if meaning == Meaning::BaryI { bi } else { bj });
                self.s.m.select(self.cur, hit, v, entry)
            }
            Meaning::T | Meaning::FrontFaceBit => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// Returns `(alloc_flags, trace_flags)` in `self.cur`: `AllocateRayQuery` gets only
    /// compile-time static flags (so no dynamic flags conflict), while `TraceRayInline`
    /// gets the full runtime ORed flags.
    fn site_flags(&mut self, inst: &Inst, site: &sites::Site) -> Result<(V, V), Why> {
        match site.flags {
            Flags::Const(f) => {
                let v = self.s.m.i32(f | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
                Ok((v, v))
            }
            Flags::Dynamic { reg, static_or } => {
                let c = self.cur;
                let stat = static_or | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
                let alloc = self.s.m.i32(stat);
                let rv = inst.read(reg).ok_or("an unread ray flags register")?;
                let dyn_v = self.i32_of(rv)?;
                let trace = if stat != 0 { self.s.m.bin(c, Bin::Or, dyn_v, alloc) } else { dyn_v };
                Ok((alloc, trace))
            }
        }
    }

    /// Returns the 8-bit instance inclusion mask in `self.cur`.
    fn site_mask(&mut self, inst: &Inst, site: &sites::Site) -> Result<V, Why> {
        match site.mask {
            Mask::Const(m) => Ok(self.s.m.i32(m & 0xFF)),
            Mask::Reg(reg) => {
                let c = self.cur;
                let rv = inst.read(reg).ok_or("an unread instance mask register")?;
                let v = self.i32_of(rv)?;
                let ff = self.s.m.i32(0xFF);
                Ok(self.s.m.bin(c, Bin::And, v, ff))
            }
        }
    }

    /// The query of site `site` in the lanes `guard` lets through ([`Traced`]). Ends in a
    /// block of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, site: &sites::Site, needs_fields: bool, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { handle, struct_valid, tmax, origin, direction, tmin, clamp_tmin, ray: _ } = self.site_ray(inst, site)?;
        let (alloc_flags, trace_flags) = self.site_flags(inst, site)?;
        let mask = self.site_mask(inst, site)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let (fls, zero, no_t) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0));
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let (valid, tmin) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        let valid = match struct_valid {
            Some(vs) => self.s.m.bin(c, Bin::And, valid, vs),
            None => valid,
        };
        let (trace, walk, done, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(valid, trace, join));
        let handle = self.resolve_ray_handle(trace, handle);
        let rq = self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_flags]);
        emit_trace_ray_inline(&mut self.s, trace, rq, handle, trace_flags, mask, origin, tmin, direction, tmax);
        self.s.m.terminate(trace, Term::Br(walk));
        let more = self.s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        if matches!(site.flags, Flags::Dynamic { .. }) {
            // Dynamic flags on a body-less site may clear `CULL_NON_OPAQUE` on some lanes,
            // where every non-culled non-opaque triangle hit commits unconditionally.
            let commit = self.s.m.new_block();
            self.s.m.terminate(walk, Term::CondBr(more, commit, done));
            self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, self.s.t.void, 182, &[rq]);
            self.s.m.terminate(commit, Term::Br(walk));
        } else {
            // Every candidate is opaque or culled: nothing to decide between the steps.
            self.s.m.terminate(walk, Term::CondBr(more, walk, done));
        }
        self.cur = done;
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        let (needs_t, needs_front, needs_bary) = (site.needs_t(), site.needs_front(), site.needs_bary());
        let (mut extras_done, mut extras_types, mut extras_miss): (Vec<V>, Vec<crate::emit::bitcode::Ty>, Vec<V>) =
            (Vec::new(), Vec::new(), Vec::new());
        if needs_t || needs_front || needs_bary || needs_fields {
            // Triangle and instance getters are only defined on a committed hit;
            // guarding avoids faulting on miss lanes across AMD/NVIDIA/Intel drivers.
            let read = self.begin_guarded(Some(hit));
            let r = self.cur;
            let mut of_hit: Vec<(V, V)> = Vec::new();
            if needs_t {
                let t = self.s.op(r, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
                of_hit.push((t, no_t));
                extras_types.push(f32t);
                extras_miss.push(no_t);
            }
            if needs_front {
                let front = self.s.op(r, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
                of_hit.push((front, fls));
                extras_types.push(i1);
                extras_miss.push(fls);
            }
            if needs_bary {
                let [bi, bj] = self.query_barycentrics(r, rq, true);
                of_hit.push((bi, no_t));
                of_hit.push((bj, no_t));
                extras_types.extend([f32t, f32t]);
                extras_miss.extend([no_t, no_t]);
            }
            if needs_fields {
                let (fields, raw_geom) = self.query_fields(r, rq, true);
                let (inst_idx, prim_idx) = (fields[2], fields[4]);
                for f in fields {
                    of_hit.push((f, zero));
                    extras_types.push(i32t);
                    extras_miss.push(zero);
                }
                let needs_tri = site.needs_tri(&self.x.p.sites);
                let needs_o2w = site.needs_o2w(&self.x.p.sites);
                let o2w = needs_o2w.then(|| self.query_o2w(r, rq));
                if needs_tri {
                    let none = self.s.m.i32(RT_NONE);
                    let tri_addr = self.compute_tri_addr(site.view_slot, inst_idx, raw_geom, prim_idx);
                    of_hit.push((tri_addr, none));
                    extras_types.push(i32t);
                    extras_miss.push(none);
                }
                if let Some(o2w) = o2w {
                    for w in o2w {
                        of_hit.push((w, zero));
                        extras_types.push(i32t);
                        extras_miss.push(zero);
                    }
                }
            }
            extras_done = self.end_guarded(read, &of_hit);
        }
        let done_end = self.cur;
        self.s.m.terminate(done_end, Term::Br(join));
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, vec![(hit, done_end), (fls, c)]);
        let mut values = vec![(phi, fls)];
        for ((v_done, ty), miss) in extras_done.into_iter().zip(extras_types).zip(extras_miss) {
            let p = self.s.m.phi(join, ty);
            self.s.m.set_phi(p, vec![(v_done, done_end), (miss, c)]);
            values.push((p, miss));
        }
        let out = self.end_guarded(gate, &values);
        let mut idx = 1;
        let t = needs_t.then(|| {
            let v = out[idx];
            idx += 1;
            v
        });
        let front = needs_front.then(|| {
            let v = out[idx];
            idx += 1;
            v
        });
        let bary = needs_bary.then(|| {
            let v = [out[idx], out[idx + 1]];
            idx += 2;
            v
        });
        let fields = needs_fields.then(|| out[idx..].to_vec());
        Ok(Traced { hit: out[0], t, front, bary, fields })
    }

    /// Materializes a ray-query structure handle inside `block` (guarded by `struct_valid`
    /// for heap-indexed views so non-RTAS slots are never annotated as acceleration structures).
    fn resolve_ray_handle(&mut self, block: usize, handle: RayHandle) -> V {
        match handle {
            RayHandle::Fixed(h) => h,
            RayHandle::Heap { slot, nonuniform } => {
                let tl = crate::emit::shader::view_title_limit();
                let vl = crate::emit::shader::view_heap_limit();
                let bounded = tl != 0 && (vl == 0 || tl <= vl);
                self.heap_handle(block, slot, false, nonuniform, (16, 0), bounded)
            }
        }
    }

    /// The structure site `site` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, site: &sites::Site) -> Result<Ray, Why> {
        let (handle, struct_valid) = if site.heap_view {
            let (slot, nonuniform) = self
                .rtas_heap_slots
                .get(&site.view)
                .copied()
                .ok_or("a heap structure view was not lowered before its ray query")?;
            let shift = self.shift_at(slot);
            let c = self.cur;
            let mark = self.s.m.i32(crate::emit::shader::SHIFT_STRUCTURE);
            let is_rtas = self.s.m.cmp(c, pred::EQ, shift, mark);
            let tl = crate::emit::shader::view_title_limit();
            let valid = if tl != 0 {
                let limit = self.s.m.i32(tl);
                let in_title = self.s.m.cmp(c, pred::IULT, slot, limit);
                self.s.m.bin(c, Bin::And, in_title, is_rtas)
            } else {
                is_rtas
            };
            self.s.heap_structures = true;
            self.s.flags |= crate::emit::shader::flags::RAW_BUFFERS | crate::emit::shader::flags::RAYTRACING_TIER_1_1;
            (RayHandle::Heap { slot, nonuniform }, Some(valid))
        } else {
            let k = site.view_slot;
            if k >= u32::from(RTAS_VIEWS) {
                return Err("more structure views in a program than structure slots");
            }
            // The structure the site's view names: the host's, bound at `t<SLOT_RTAS + k>`; the
            // user-data dword tells the host which view that is.
            let (slot, dword) = self.rtas_view(site.view)?;
            self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
            (RayHandle::Fixed(self.s.rtas_handle(SLOT_RTAS + k as u8)), None)
        };
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        let clamp_tmin = !matches!(site.tmin, Tmin::Const(f) if !f.is_nan() && f >= 0.0 && !f.is_sign_negative());
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            struct_valid,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            clamp_tmin,
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
        })
    }

    /// Whether the ray is valid (every input ordered, `max(tmin, 0.0) <= tmax`), along with
    /// non-negative `tmin` so `0.0 <= TMin <= TMax` holds unconditionally (in `self.cur`).
    fn ray_valid(&mut self, tmin: V, clamp_tmin: bool, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V) {
        emit_ray_valid(&mut self.s, self.cur, tmin, clamp_tmin, tmax, origin, direction)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { handle, struct_valid, tmax, origin, direction, tmin, clamp_tmin, mut ray } = self.site_ray(inst, site)?;
        let (alloc_flags, trace_flags) = self.site_flags(inst, site)?;
        let mask = self.site_mask(inst, site)?;
        let i32t = self.s.t.i32;
        let c = self.cur;
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_flags]);
        let (valid, tmin) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        let valid = match struct_valid {
            Some(vs) => self.s.m.bin(c, Bin::And, valid, vs),
            None => valid,
        };
        ray[6] = self.as_int(tmin);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let handle = self.resolve_ray_handle(trace, handle);
        emit_trace_ray_inline(&mut self.s, trace, rq, handle, trace_flags, mask, origin, tmin, direction, tmax);
        if sites::counted() && let Some(ord) = site.counter_ordinal {
            self.body_count(trace, ord, 0);
        }
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray });
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane; diagnostics builds count the candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let fls = self.s.m.bool(false);
        let mut into = vec![(fls, c), (more, step)];
        if sites::counted() && let Some(ord) = site.counter_ordinal {
            let count = self.s.m.new_block();
            self.s.m.terminate(step, Term::CondBr(more, count, join));
            self.body_count(count, ord, 1);
            self.s.m.terminate(count, Term::Br(join));
            into.push((more, count));
        } else {
            self.s.m.terminate(step, Term::Br(join));
        }
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, into);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`, along
    /// with the unshifted `GeometryIndex`.
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> (Vec<V>, V) {
        let i32t = self.s.t.i32;
        // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
        // InstanceIndex, GeometryIndex, PrimitiveIndex)
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        let mut raw_geom = self.s.m.i32(0);
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
            if slot == 3 {
                raw_geom = v;
                // (the geometry's word holds its index from bit 8)
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        (out, raw_geom)
    }

    /// The committed hit's `ObjectToWorld3x4` matrix (12 dwords, row-major `row 0..3, col 0..4`),
    /// bitcast to `i32` in block `c` (`dx.op.rayQuery_StateMatrix.f32`, opcode `188`).
    fn query_o2w(&mut self, c: usize, rq: V) -> Vec<V> {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let mut out = Vec::with_capacity(12);
        for row in 0..3u32 {
            let r = self.s.m.i32(row);
            for col in 0..4u8 {
                let k = self.s.m.i8(col);
                let f = self.s.op(c, "rayQuery_StateMatrix.f32", Attr::ReadOnly, f32t, 188, &[rq, r, k]);
                out.push(self.s.m.cast(c, Cast::Bitcast, f, i32t));
            }
        }
        out
    }

    /// Computes the committed triangle's byte offset in [`SLOT_POOL`] (`u254`) from
    /// [`SLOT_INSTANCES`]` + view_slot`, `inst_idx`, `geom_idx`, and `prim_idx`, returning
    /// [`RT_NONE`] if the BLAS has no position copy or any index is out of range.
    /// Emits control flow starting at `self.cur` and leaves `self.cur` at the join block.
    fn compute_tri_addr(&mut self, view_slot: u32, inst_idx: V, geom_idx: V, prim_idx: V) -> V {
        let i32t = self.s.t.i32;
        let none = self.s.m.i32(RT_NONE);
        let four = self.s.m.i32(4);
        let two = self.s.m.i32(2);
        let stride = self.s.m.i32(36);

        let c0 = self.cur;
        let inst_h = self.s.root_uav_handle(SLOT_INSTANCES + view_slot as u8);
        let inst_off = self.s.m.bin(c0, Bin::Mul, inst_idx, four);
        let copy_res = self.s.raw_buffer_load_i32(c0, inst_h, inst_off, 0x1, 4, false);
        let copy = self.s.m.extract(c0, copy_res, 0);
        let has_copy = self.s.m.cmp(c0, pred::NE, copy, none);

        let b_geom = self.s.m.new_block();
        let b_prim = self.s.m.new_block();
        let b_join = self.s.m.new_block();
        self.s.m.terminate(c0, Term::CondBr(has_copy, b_geom, b_join));

        let pool_h = self.s.root_uav_handle(SLOT_POOL);
        let g_res = self.s.raw_buffer_load_i32(b_geom, pool_h, copy, 0x1, 4, false);
        let geometries = self.s.m.extract(b_geom, g_res, 0);
        let geom_ok = self.s.m.cmp(b_geom, pred::IULT, geom_idx, geometries);
        self.s.m.terminate(b_geom, Term::CondBr(geom_ok, b_prim, b_join));

        let g_off = self.s.m.bin(b_prim, Bin::Mul, geom_idx, four);
        let g_off = self.s.m.bin(b_prim, Bin::Add, g_off, four);
        let g_addr = self.s.m.bin(b_prim, Bin::Add, copy, g_off);
        let first_res = self.s.raw_buffer_load_i32(b_prim, pool_h, g_addr, 0x3, 4, false);
        let first_x = self.s.m.extract(b_prim, first_res, 0);
        let first_y = self.s.m.extract(b_prim, first_res, 1);
        let count = self.s.m.bin(b_prim, Bin::Sub, first_y, first_x);
        let prim_ok = self.s.m.cmp(b_prim, pred::IULT, prim_idx, count);
        let g_plus_2 = self.s.m.bin(b_prim, Bin::Add, geometries, two);
        let hdr_bytes = self.s.m.bin(b_prim, Bin::Mul, g_plus_2, four);
        let tri_idx = self.s.m.bin(b_prim, Bin::Add, first_x, prim_idx);
        let tri_bytes = self.s.m.bin(b_prim, Bin::Mul, tri_idx, stride);
        let base = self.s.m.bin(b_prim, Bin::Add, copy, hdr_bytes);
        let addr = self.s.m.bin(b_prim, Bin::Add, base, tri_bytes);
        let res_prim = self.s.m.select(b_prim, prim_ok, addr, none);
        self.s.m.terminate(b_prim, Term::Br(b_join));

        self.cur = b_join;
        let phi = self.s.m.phi(b_join, i32t);
        self.s.m.set_phi(phi, vec![(none, c0), (none, b_geom), (res_prim, b_prim)]);
        phi
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
        [bi, bj]
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        // Uniform scalar candidates (32-bit walks: scalar instance pointer / address constants)
        // stay wave-uniform constants rather than lane-guarded selects.
        let mut front_bit_regs: Vec<Reg> = Vec::new();
        for &(reg, meaning) in &body.candidates {
            if let Reg::S(_) = reg {
                if meaning == Meaning::FrontFaceBit {
                    front_bit_regs.push(reg);
                    continue;
                }
                let v = match meaning {
                    Meaning::Instance => self.s.m.i32(1),
                    Meaning::Zero => self.s.m.i32(0),
                    Meaning::Const(k) => self.s.m.i32(k),
                    _ => return Err("a scalar candidate register with a non-uniform meaning"),
                };
                self.write_placed(inst, reg, v, None);
            }
        }
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let fls = self.s.m.bool(false);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in &body.candidates {
            if !matches!(reg, Reg::V(_)) {
                continue;
            }
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::Const(k) => self.s.m.i32(k),
                Meaning::CommittedTOrEntry | Meaning::FrontFaceBit => {
                    return Err("a candidate register the query cannot give");
                }
            };
            regs.push(reg);
            values.push((v, zero));
        }
        let (cand_fields, _) = self.query_fields(c, rq, false);
        for (reg, v) in s.candidate_fields().into_iter().zip(cand_fields) {
            regs.push(reg);
            values.push((v, zero));
        }
        let front_idx = if !front_bit_regs.is_empty() {
            let idx = values.len();
            values.push((front, fls));
            Some(idx)
        } else {
            None
        };
        let out = self.end_guarded(gate, &values);
        for (reg, &v) in regs.into_iter().zip(&out) {
            self.write_placed(inst, reg, v, guard);
        }
        if let Some(idx) = front_idx {
            let front_out = out[idx];
            for reg in front_bit_regs {
                if let Some(new) = inst.write(reg) {
                    self.vals.insert(new, super::Val::Bit(front_out));
                }
            }
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard; diagnostics builds count the commits.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        if sites::counted() && let Some(ord) = site.counter_ordinal {
            self.body_count(commit, ord, 2);
        }
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    /// At X', under the guard: the outputs and (when `needs_fields`) the committed field
    /// registers from the committed hit, in lanes that traced; a miss elsewhere. Diagnostics
    /// builds count the hits and keep samples of them.
    fn ray_committed(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
        needs_fields: bool,
    ) -> Result<(), Why> {
        let (rq, traced, ray) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let t = self.s.op(d, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let needs_sample = sites::counted() && site.counter_ordinal.is_some_and(|ord| ord < SAMPLE_SITES);
        let query_fields = needs_fields || needs_sample;
        let needs_tri = needs_fields && site.needs_tri(&self.x.p.sites);
        let needs_o2w = needs_fields && site.needs_o2w(&self.x.p.sites);
        let (fls, zero, no_t, none) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0), self.s.m.i32(RT_NONE));
        // Triangle and instance getters are only defined on a committed hit;
        // selecting after the read can still fault on miss lanes.
        let read = self.begin_guarded(Some(hit));
        let r = self.cur;
        let front = self.s.op(r, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
        let bary = needs_bary.then(|| self.query_barycentrics(r, rq, true));
        let fields_and_geom = query_fields.then(|| self.query_fields(r, rq, true));
        let o2w = needs_o2w.then(|| self.query_o2w(r, rq));
        // (for the samples: the geometry index itself)
        let geometry = match &fields_and_geom {
            Some((_, raw_geom)) if needs_sample => *raw_geom,
            _ => zero,
        };
        let tri_addr = if needs_tri {
            let (ref fs, raw_geom) = *fields_and_geom.as_ref().expect("needs_tri implies query_fields");
            Some(self.compute_tri_addr(site.view_slot, fs[2], raw_geom, fs[4]))
        } else {
            None
        };
        let mut of_hit = vec![(front, fls), (geometry, zero)];
        of_hit.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        if let Some((ref fs, _)) = fields_and_geom {
            of_hit.extend(fs.iter().map(|&v| (v, zero)));
        }
        if let Some(ta) = tri_addr {
            of_hit.push((ta, none));
        }
        if let Some(ref o2w) = o2w {
            of_hit.extend(o2w.iter().map(|&v| (v, zero)));
        }
        let on_hit = self.end_guarded(read, &of_hit);
        let mut values = vec![(hit, fls), (t, no_t)];
        values.extend(on_hit.into_iter().zip(&of_hit).map(|(v, &(_, miss))| (v, miss)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front, geometry) = (out[0], self.as_int(out[1]), out[2], out[3]);
        let bary: Vec<V> = out[4..4 + 2 * usize::from(needs_bary)].iter().map(|&v| self.as_int(v)).collect();
        let tri_slot = site.tri_addr_slot(&self.x.p.sites);
        let fields: Vec<V> = out[4 + 2 * usize::from(needs_bary)..]
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                let miss = if tri_slot == Some(idx as u8) { none } else { zero };
                self.s.m.select(j, hit, v, miss)
            })
            .collect();
        let kind = self.hit_kind(j, front);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in &site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::Const(k) => self.s.m.i32(k),
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T | Meaning::FrontFaceBit => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        if needs_fields {
            regs.extend(s.committed_fields(site, &self.x.p.sites));
            vals.extend(fields.iter().copied());
        }
        if sites::counted() && let Some(ord) = site.counter_ordinal {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, ord, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if ord < SAMPLE_SITES {
                let front = self.s.m.cast(after, Cast::ZExt, front, i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t, index, id, geometry, primitive, front, none, none]).collect();
                self.body_sample(ord, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of telemetry ordinal `ord`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, ord: u32, cell: u32) {
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((ord * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, ord: u32, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + ord * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}

#[cfg(test)]
thread_local! {
    static RECORDED_TRACE_TMIN: std::cell::RefCell<Option<(V, V, Vec<V>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Emits `dx.op.rayQuery_TraceRayInline` (op 179) in `block` with `(rq, handle, flags, mask,
/// origin, clamped_tmin, direction, tmax)`.
#[allow(clippy::too_many_arguments)]
fn emit_trace_ray_inline(
    s: &mut crate::emit::shader::Shader,
    block: usize,
    rq: V,
    handle: V,
    flags: V,
    mask: V,
    origin: [V; 3],
    clamped_tmin: V,
    direction: [V; 3],
    tmax: V,
) {
    let mut args = vec![rq, handle, flags, mask];
    args.extend(origin);
    args.push(clamped_tmin);
    args.extend(direction);
    args.push(tmax);
    #[cfg(test)]
    RECORDED_TRACE_TMIN.with(|slot| {
        *slot.borrow_mut() = Some((origin[0], clamped_tmin, args.clone()));
    });
    s.op(block, "rayQuery_TraceRayInline", Attr::NoUnwind, s.t.void, 179, &args);
}

/// Emits DXIL ray-validity checks (`origin`, `direction` ordered, and when `clamp_tmin`
/// is set `tmin` ordered and `select(tmin > 0.0, tmin, 0.0) <= tmax`; otherwise
/// `tmin <= tmax` directly) in block `c`, returning `(valid, non_negative_tmin)`.
fn emit_ray_valid(
    s: &mut crate::emit::shader::Shader,
    c: usize,
    tmin: V,
    clamp_tmin: bool,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
) -> (V, V) {
    let (mut valid, clamped_tmin) = if clamp_tmin {
        let tmin_ord = s.m.cmp(c, pred::ORD, tmin, tmin);
        let zero_f = s.m.f32(0);
        // `fcmp ogt(tmin, +0.0)` with `select` guarantees `-0.0`, negative subnormals,
        // and NaN produce canonical `+0.0` (`0x0000_0000`) across all drivers (some
        // drivers implement DXIL `FMax(0.0, -0.0)` using `maxss` and return `-0.0`).
        let tmin_pos = s.m.cmp(c, pred::OGT, tmin, zero_f);
        let clamped_tmin = s.m.select(c, tmin_pos, tmin, zero_f);
        let in_order = s.m.cmp(c, pred::OLE, clamped_tmin, tmax);
        (s.m.bin(c, Bin::And, tmin_ord, in_order), clamped_tmin)
    } else {
        (s.m.cmp(c, pred::OLE, tmin, tmax), tmin)
    };
    for &v in origin.iter().chain(&direction) {
        let ordered = s.m.cmp(c, pred::ORD, v, v);
        valid = s.m.bin(c, Bin::And, valid, ordered);
    }
    (valid, clamped_tmin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{Shader, recording};
    use crate::emit::{HostShader, UserData, validator};
    use crate::native::HwStage;

    fn build_ray_valid_shader(clamp_tmin: bool) -> (HostShader, Vec<String>) {
        let (dxil, ops) = recording(|| {
            let mut s = Shader::new(false);
            s.threads = Some([1, 1, 1]);
            s.user_data = 8;
            let b = s.entry;
            let (zero, one) = (s.m.i32(0), s.m.i32(1));
            let (i32t, f32t) = (s.t.i32, s.t.f32);
            let h_ud = s.user_data_handle();
            let h_uav = s.root_uav_handle(0);
            let row0 = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[h_ud, zero],
            );
            let row1 = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[h_ud, one],
            );
            let mut f = Vec::with_capacity(8);
            for c in 0..4 {
                let v = s.m.extract(b, row0, c);
                f.push(s.m.cast(b, Cast::Bitcast, v, f32t));
            }
            for c in 0..4 {
                let v = s.m.extract(b, row1, c);
                f.push(s.m.cast(b, Cast::Bitcast, v, f32t));
            }
            let (valid, clamped_tmin) =
                emit_ray_valid(&mut s, b, f[0], clamp_tmin, f[1], [f[2], f[3], f[4]], [f[5], f[6], f[7]]);
            let valid_i32 = s.m.select(b, valid, one, zero);
            let clamped_i32 = s.m.cast(b, Cast::Bitcast, clamped_tmin, i32t);
            let (undef, four, mask) = (s.m.undef(i32t), s.m.i32(4), s.m.i8(0xF));
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, zero, undef, valid_i32, clamped_i32, zero, zero, mask, four],
            );
            s.m.terminate(b, Term::Ret);
            s.finish()
        });
        let user_data = (0..8)
            .map(|i| UserData { index: i, slot: 0, root: RootType::Constants, dword: i })
            .collect();
        let host = HostShader {
            stage: HwStage::Cs,
            dxil,
            user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: vec![0],
            root_indexed_views: Vec::new(),
            heap_structures: false,
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            rooted: Vec::new(),
        };
        (host, ops)
    }

    #[test]
    fn ray_valid_emits_select_clamp_and_validates() {
        let (mut shader, ops) = build_ray_valid_shader(true);
        assert!(!ops.iter().any(|op| op == "binary.f32"), "must use ogt+select instead of FMax");
        #[cfg(windows)]
        {
            let explicit = validator::Validator::default_path();
            if explicit.is_some() || std::env::var_os("MERLIN_DXIL").is_some() {
                let mut val = validator::Validator::load(explicit.as_deref())
                    .expect("Windows SDK / MERLIN_DXIL dxil.dll validator should load");
                val.validate(&mut shader.dxil)
                    .expect("dxil.dll should accept ray_valid shader");
            }
        }
        #[cfg(not(windows))]
        if let Ok(mut val) = validator::Validator::load(None) {
            val.validate(&mut shader.dxil)
                .expect("dxil.dll should accept ray_valid shader");
        }
    }

    #[test]
    fn trace_ray_inline_receives_clamped_tmin_only_when_clamped() {
        for clamp_tmin in [true, false] {
            RECORDED_TRACE_TMIN.with(|slot| *slot.borrow_mut() = None);
            let ((tmin, clamped_tmin, mut container), ops) = recording(|| {
                let mut s = Shader::new(false);
                s.threads = Some([1, 1, 1]);
                s.user_data = 8;
                let b = s.entry;
                let f32t = s.t.f32;
                let (i32t, zero, one) = (s.t.i32, s.m.i32(0), s.m.i32(1));
                let h_ud = s.user_data_handle();
                let row0 =
                    s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h_ud, zero]);
                let raw0 = s.m.extract(b, row0, 0);
                let raw1 = s.m.extract(b, row0, 1);
                let tmin_raw = s.m.cast(b, Cast::Bitcast, raw0, f32t);
                let tmin = if clamp_tmin { tmin_raw } else { s.m.f32(0) };
                let tmax = s.m.cast(b, Cast::Bitcast, raw1, f32t);
                let origin = [s.m.f32(0); 3];
                let direction = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0f32.to_bits())];
                let (valid, clamped_tmin) =
                    emit_ray_valid(&mut s, b, tmin, clamp_tmin, tmax, origin, direction);
                let (trace, exit) = (s.m.new_block(), s.m.new_block());
                s.m.terminate(b, Term::CondBr(valid, trace, exit));
                let handle = s.rtas_handle(0);
                let flags = s.m.i32(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
                let rq = s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
                emit_trace_ray_inline(
                    &mut s,
                    trace,
                    rq,
                    handle,
                    flags,
                    one,
                    origin,
                    clamped_tmin,
                    direction,
                    tmax,
                );
                s.m.terminate(trace, Term::Br(exit));
                s.m.terminate(exit, Term::Ret);
                (tmin, clamped_tmin, s.finish())
            });

            let (_, recorded_tmin, trace_args) = RECORDED_TRACE_TMIN
                .with(|slot| slot.borrow_mut().take())
                .expect("TraceRayInline args recorded");
            // Args after opcode: [0]=rq, [1]=handle, [2]=flags, [3]=mask, [4..7]=origin, [7]=TMin, [8..11]=dir, [11]=TMax
            assert_eq!(trace_args.len(), 12);
            assert_eq!(trace_args[7], clamped_tmin, "TraceRayInline TMin arg (index 7) must be clamped_tmin");
            assert_eq!(recorded_tmin, clamped_tmin);
            if clamp_tmin {
                assert_ne!(clamped_tmin, tmin, "clamped tmin must differ from raw register tmin");
            } else {
                assert_eq!(clamped_tmin, tmin, "non-negative constant tmin stays un-clamped");
            }
            assert!(!ops.iter().any(|op| op == "binary.f32"), "must not emit FMax");
            assert!(!container.is_empty());
            #[cfg(windows)]
            {
                let explicit = validator::Validator::default_path();
                if explicit.is_some() || std::env::var_os("MERLIN_DXIL").is_some() {
                    let mut val = validator::Validator::load(explicit.as_deref())
                        .expect("Windows SDK / MERLIN_DXIL dxil.dll validator should load");
                    val.validate(&mut container)
                        .expect("dxil.dll should validate TraceRayInline shader");
                }
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn ray_valid_clamps_negative_tmin_and_rejects_nan_or_negative_tmax_on_gpu() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;

        use crate::emit::host::{GPU_TEST_LOCK, Host};

        fn open_device(warp: bool) -> Result<Host, String> {
            let err = |e: windows::core::Error| e.message().to_string();
            // SAFETY: standard DXGI/D3D12 device initialization with valid out pointers.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let mut device: Option<ID3D12Device> = None;
                if warp {
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                } else {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                    if let Some(made) = &device
                        && let Ok(adapter) =
                            factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                        && let Ok(desc) = adapter.GetDesc1()
                        && (desc.Flags & 2 != 0
                            || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                    {
                        return Err("the default device is the software adapter".to_owned());
                    }
                }
                let device = device.ok_or("no device")?;
                let mut sm =
                    D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_SHADER_MODEL,
                        (&raw mut sm).cast(),
                        size_of_val(&sm) as u32,
                    )
                    .map_err(err)?;
                if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                    return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
                }
                Ok(Host { device })
            }
        }

        fn make_buffer(
            device: &ID3D12Device,
            bytes: u64,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: valid D3D12 resource description and output pointer.
            unsafe {
                device.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut r,
                )
            }
            .expect("CreateCommittedResource");
            r.expect("buffer")
        }

        fn transition(
            r: &ID3D12Resource,
            from: D3D12_RESOURCE_STATES,
            to: D3D12_RESOURCE_STATES,
        ) -> D3D12_RESOURCE_BARRIER {
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: borrowed pointer outlived by the command list execution.
                        pResource: unsafe { std::mem::transmute_copy(r) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from,
                        StateAfter: to,
                    }),
                },
            }
        }

        let (shader, _) = build_ray_valid_shader(true);
        let ray_case = |tmin: f32, tmax: f32, origin: [f32; 3], dir: [f32; 3]| -> [u32; 8] {
            [
                tmin.to_bits(),
                tmax.to_bits(),
                origin[0].to_bits(),
                origin[1].to_bits(),
                origin[2].to_bits(),
                dir[0].to_bits(),
                dir[1].to_bits(),
                dir[2].to_bits(),
            ]
        };
        #[derive(Clone, Copy)]
        enum ExpectTmin {
            Any,
            Exact(u32),
            IfValidZero { raw_tmax: u32 },
        }
        let cases: &[(&str, [u32; 8], Option<u32>, ExpectTmin)] = &[
            (
                "negative_tmin_valid_clamps_to_zero",
                ray_case(-1.0, 10.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "negative_tmin_negative_tmax_invalid",
                ray_case(-1.0, -0.5, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0),
            ),
            (
                "nan_tmin_rejected_despite_fmax",
                ray_case(f32::NAN, 10.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "negative_nan_tmin_rejected",
                ray_case(f32::from_bits(0xFFC0_0000), 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "snan_tmin_rejected",
                ray_case(f32::from_bits(0x7F80_0001), 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_tmax_rejected",
                ray_case(0.5, f32::NAN, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0.5f32.to_bits()),
            ),
            (
                "nan_tmax_negative_tmin_rejected",
                ray_case(-1.0, f32::NAN, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0),
            ),
            (
                "snan_tmax_rejected",
                ray_case(0.5, f32::from_bits(0x7F80_0001), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "positive_tmin_gt_tmax_rejected",
                ray_case(2.0, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(2.0f32.to_bits()),
            ),
            (
                "tmin_eq_tmax_valid",
                ray_case(1.0, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(1.0f32.to_bits()),
            ),
            (
                "negative_tmin_zero_tmax_valid",
                ray_case(-1.0, 0.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "negative_tmin_neg_zero_tmax_valid",
                ray_case(-1.0, f32::from_bits(0x8000_0000), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "neg_zero_tmin_clamps_non_negative",
                ray_case(f32::from_bits(0x8000_0000), 0.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "negative_denorm_tmin_clamps_non_negative",
                ray_case(f32::from_bits(0x8000_0001), 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "positive_denorm_tmin_zero_tmax",
                ray_case(f32::from_bits(0x0000_0001), 0.0, [0.0; 3], [0.0, 0.0, 1.0]),
                None,
                ExpectTmin::IfValidZero { raw_tmax: 0 },
            ),
            (
                "neg_inf_tmin_clamps",
                ray_case(f32::NEG_INFINITY, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                // `FMax(0.0, +inf) = +inf` and `ole(+inf, +inf)` is true, so `(+inf, +inf)`
                // stays valid with `TMin = TMax = +inf`.
                "pos_inf_tmin_pos_inf_tmax",
                ray_case(f32::INFINITY, f32::INFINITY, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(f32::INFINITY.to_bits()),
            ),
            (
                "positive_tmin_preserved",
                ray_case(0.5, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0.5f32.to_bits()),
            ),
            (
                "positive_inf_tmax_remains_valid",
                ray_case(0.5, f32::INFINITY, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0.5f32.to_bits()),
            ),
            (
                "nan_origin_x_rejected",
                ray_case(0.5, 1.0, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_origin_z_rejected",
                ray_case(0.5, 1.0, [0.0, 0.0, f32::NAN], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_direction_x_rejected",
                ray_case(0.5, 1.0, [0.0; 3], [f32::NAN, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_direction_y_rejected",
                ray_case(0.5, 1.0, [0.0; 3], [0.0, f32::NAN, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_direction_z_rejected",
                ray_case(0.5, 1.0, [0.0; 3], [0.0, 0.0, f32::NAN]),
                Some(0),
                ExpectTmin::Any,
            ),
        ];

        let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match open_device(warp) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
            let device = &host.device;
            let got: Vec<[u32; 2]> = unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .expect("queue");
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("alloc");
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .expect("list");
                let target = make_buffer(
                    device,
                    64,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = make_buffer(
                    device,
                    8 * cases.len() as u64,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetComputeRootUnorderedAccessView(1, target.GetGPUVirtualAddress());
                for (idx, (_, ud, _, _)) in cases.iter().enumerate() {
                    list.SetComputeRoot32BitConstants(0, 8, ud.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyBufferRegion(&back, 8 * idx as u64, &target, 0, 8);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("cast"))]);
                let fence: ID3D12Fence =
                    device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                queue.Signal(&fence, 1).expect("signal");
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        panic!("{label}: device removed: {e}");
                    }
                    assert!(start.elapsed().as_secs() <= 30, "{label}: timeout");
                    std::thread::yield_now();
                }
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).expect("map");
                let slice = std::slice::from_raw_parts(p.cast::<[u32; 2]>(), cases.len()).to_vec();
                back.Unmap(0, None);
                slice
            };
            for ((name, _, want_valid, want_tmin), [got_valid, got_tmin]) in cases.iter().zip(got) {
                if let Some(want_valid) = want_valid {
                    assert_eq!(got_valid, *want_valid, "{label}/{name}: valid mismatch");
                }
                match *want_tmin {
                    ExpectTmin::Any => {}
                    ExpectTmin::Exact(want) => {
                        assert_eq!(got_tmin, want, "{label}/{name}: clamped tmin bits mismatch");
                    }
                    ExpectTmin::IfValidZero { raw_tmax } => {
                        if got_valid != 0 {
                            assert!(
                                f32::from_bits(got_tmin) <= f32::from_bits(raw_tmax)
                                    && (got_tmin & 0x8000_0000) == 0,
                                "{label}/{name}: valid ray got out-of-range clamped tmin {got_tmin:#x}"
                            );
                        }
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }
}
