//! Site verification and AST/IR rewriting for host ray queries (`super::substituted`).
//!
//! Kept in a child module so `emit::by_hash::rules_for` only hashes it into shader-cache
//! keys of programs listed in `super::TABLE` (tag 11).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, Exit, Value};
use crate::structure::{Atom, Bool, Bools, Structured};

use super::*;

mod discover;

/// One site as [`plan`] verified it.
#[derive(Debug)]
struct Planned {
    /// Index into `Program::sites` (`0..plan.sites.len()`).
    index: u32,
    site: Site,
    /// Shared body scratch VGPR base (when the site has a candidate body).
    spare: u8,
    /// Colored committed-field VGPR base (when this site's group loads committed fields).
    fields: u8,
    /// Its E and X blocks and its body, in the program as decoded.
    e: usize,
    x: usize,
    body: Option<Range>,
    /// The scalar register that keeps VCC from E to X' ([`vcc_keeper`]).
    vcc: Option<u8>,
}

impl Planned {
    fn synthetic(&self, kind: Kind) -> Synthetic {
        Synthetic { kind, site: self.index, spare: self.spare, fields: self.fields }
    }
}

/// What [`plan`] verified: the sites to substitute.
#[derive(Debug)]
struct Plan {
    sites: Vec<Planned>,
    /// First spare VGPR and total count of spare VGPRs zeroed at entry by a single `Kind::Init`.
    init_spare: u8,
    init_count: u8,
}

impl Plan {
    /// Sites substituted.
    fn len(&self) -> usize {
        self.sites.len()
    }

    /// How the sites are substituted, for the log line.
    fn mode(&self) -> &'static str {
        if counted() && self.sites.iter().any(|s| s.site.body.is_some() && s.site.counter_ordinal.is_some()) {
            "in place of the walks (with candidate bodies; counted)"
        } else {
            "in place of the walks"
        }
    }
}

/// Distinct structure view key: deduplicates multiple `s_load_dwordx4` instructions that
/// read the exact same `(param, offset)` table descriptor into one host RTAS slot.
fn view_key(p: &Program, view_offset: usize, res: Option<&crate::resource::Resources>) -> (bool, usize, u32) {
    if let Some(res) = res
        && let Some(site) = unique_inst(p, view_offset)
        && let Ok(idx) = res.scalar.binary_search_by_key(&site, |&(s, _)| s)
        && res.scalar[idx].1.dynamic.is_none()
    {
        let a = res.scalar[idx].1;
        return (true, a.param, a.offset);
    }
    (false, view_offset, 0)
}

/// Discovers BVH-walk sites structurally on `p` (the program as decoded, without
/// substitution, whose resources `native` describes) and verifies every invariant.
fn plan(hash: u64, native: &crate::NativeProgram, p: &Program) -> Result<Plan, String> {
    let st = crate::structure::structure(p).map_err(|e| format!("structurisation: {e}"))?;
    let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).ok();
    let mut discovered = discover::discover(p, &st, res.as_ref())?;
    if discovered.is_empty() {
        return Err("no ray-query walk sites discovered".into());
    }
    let mut view_keys: Vec<(bool, usize, u32)> = Vec::new();
    for site in &mut discovered {
        let is_heap = res
            .as_ref()
            .and_then(|r| {
                let at = unique_inst(p, site.view)?;
                let idx = r.scalar.binary_search_by_key(&at, |&(s, _)| s).ok()?;
                native.layout.get(r.scalar[idx].1.param)
            })
            .is_some_and(|rp| rp.root == crate::RootType::ResourceHeap);
        if is_heap {
            site.heap_view = true;
            site.view_slot = 0;
        } else {
            let key = view_key(p, site.view, res.as_ref());
            let slot = match view_keys.iter().position(|&k| k == key) {
                Some(pos) => pos,
                None => {
                    view_keys.push(key);
                    view_keys.len() - 1
                }
            };
            site.view_slot = slot as u32;
        }
        site.counter_ordinal = counted().then(|| telemetry_ordinal(hash, site.entry)).flatten();
    }
    check_all_with(discovered, p, &st, res.as_ref())
}

/// A body's instructions in the program as built: from C (block, index) up to J, which is
/// not one of them.
#[derive(Debug, Clone)]
struct Range {
    c: (usize, usize),
    j: (usize, usize),
    /// The blocks holding body instructions (C's and J's among them).
    blocks: Vec<bool>,
}

impl Range {
    fn contains(&self, b: usize, i: usize) -> bool {
        self.blocks[b] && (b != self.c.0 || i >= self.c.1) && (b != self.j.0 || i < self.j.1)
    }

    /// Whether the phis of block `b` are the body's: C's block is entered from the walk.
    fn phis(&self, b: usize) -> bool {
        self.blocks[b] && b != self.c.0
    }
}

/// A site in the program as built: its E and X blocks, and its body's instructions.
struct End<'a> {
    e: usize,
    x: usize,
    site: &'a Site,
    body: Option<Range>,
    /// The substitution keeps VCC around the loop ([`vcc_keeper`]).
    vcc_kept: bool,
}

fn is_exec(r: Reg, wave64: bool) -> bool {
    r == Reg::S(EXEC) || wave64 && r == Reg::S(EXEC + 1)
}

fn check_all_with(
    sites_in: Vec<Site>,
    p: &Program,
    st: &Structured,
    res: Option<&crate::resource::Resources>,
) -> Result<Plan, String> {
    let mut sites: Vec<Planned> = Vec::new();
    let mut walks: Vec<Vec<bool>> = Vec::new();
    let mut ranges: Vec<Option<Range>> = Vec::new();
    for (k, site) in sites_in.iter().enumerate() {
        let at = |why: String| format!("site {k} (E {:#x}): {why}", site.entry);
        let w = check_site(site, p).map_err(at)?;
        meanings_check(site).map_err(at)?;
        if let Some(lead) = site.group
            && sites_in.get(lead).is_none_or(|o| o.group != Some(lead))
        {
            return Err(at("group: invalid committed-field group leader".into()));
        }
        let range = match &site.body {
            Some(body) => Some(check_body(site, body, p, &w).map_err(at)?),
            None => None,
        };
        let vcc = match &range {
            Some(r) => vcc_keeper(p, &w, r).map_err(at)?,
            None => None,
        };
        walks.push(w);
        ranges.push(range.clone());
        let (e, x) = (block_at(p, site.entry).unwrap_or(0), block_at(p, site.exit).unwrap_or(0));
        sites.push(Planned {
            index: k as u32,
            site: site.clone(),
            spare: 0,
            fields: 0,
            e,
            x,
            body: range,
            vcc,
        });
    }
    // Two sites must not share blocks.
    for a in 0..walks.len() {
        for b in a + 1..walks.len() {
            if walks[a].iter().zip(&walks[b]).any(|(x, y)| *x && *y) {
                return Err(format!("sites {a} and {b}: the walks overlap"));
            }
        }
    }
    let ends: Vec<End> = sites_in
        .iter()
        .zip(&ranges)
        .zip(&sites)
        .map(|((site, body), planned)| End {
            e: block_at(p, site.entry).unwrap_or(0),
            x: block_at(p, site.exit).unwrap_or(0),
            site,
            body: body.clone(),
            vcc_kept: planned.vcc.is_some(),
        })
        .collect();
    // EXEC at X as the query leaves it.
    for (k, (w, end)) in walks.iter().zip(&ends).enumerate() {
        if !exec_kept(p, w, end.e, end.x) {
            return Err(format!(
                "site {k} (E {:#x}): EXEC at X: X does not set it and the walk may leave it other than at E",
                end.site.entry
            ));
        }
    }
    let max_views = sites_in.iter().map(|s| s.view_slot as usize + 1).max().unwrap_or(0);
    if max_views > usize::from(RTAS_VIEWS) {
        return Err(format!("more structure views than the {RTAS_VIEWS} structure slots"));
    }
    let mut lanes = Lanes::new(p, st, res)?;
    lanes.set_walks(&walks);
    if lanes.b.overflowed() {
        return Err(format!("{TOO_LARGE} (set_walks)"));
    }
    let base_b = lanes.b.clone();
    let checked = lane_checks(&sites_in, p, &mut lanes, &base_b, &walks, &ends, &ranges);
    // (a condition built after the table of nodes filled up is wrong, and may have let a
    // check pass or fail)
    if lanes.b.overflowed() {
        return Err(format!("{TOO_LARGE} (post)"));
    }
    checked?;
    let (init_spare, init_count) = allocate_spares(p, &sites_in, &ends, &lanes.guards, &mut sites)?;
    Ok(Plan { sites, init_spare, init_count })
}

/// Allocates spare VGPRs above every VGPR named by `p`:
/// - One shared `SCRATCH_REGS` (`PROCEED` + `CANDIDATE_FIELDS`) block if any site has a
///   candidate body (no two candidate loops execute concurrently).
/// - Interference-graph-colored `FIELD_REGS` blocks for site groups that load committed
///   hit fields after X, so multi-site shaders stay well within the 256-VGPR budget.
fn allocate_spares(
    p: &Program,
    sites_in: &[Site],
    ends: &[End],
    guards: &[Vec<Option<Bool>>],
    planned: &mut [Planned],
) -> Result<(u8, u8), String> {
    let spare_base = p.vgprs.max(highest_vgpr(p).map_or(0, |v| u16::from(v) + 1));
    let has_body = sites_in.iter().any(|s| s.body.is_some());
    let mut next = spare_base;
    let scratch_base = if has_body {
        let base = next;
        next += u16::from(SCRATCH_REGS);
        base
    } else {
        0
    };

    let mut field_groups: Vec<usize> = Vec::new();
    for k in 0..sites_in.len() {
        let lead = sites_in[k].group.unwrap_or(k);
        if sites_in[k].needs_fields(sites_in) && !field_groups.contains(&lead) {
            field_groups.push(lead);
        }
    }

    let n_blocks = p.blocks.len();
    let ng = field_groups.len();
    let mut members: Vec<Vec<usize>> = Vec::with_capacity(ng);
    let mut live_blocks: Vec<Vec<bool>> = Vec::with_capacity(ng);
    for &lead in &field_groups {
        let mems = group_members(sites_in, lead);
        let mut unguarded_e = vec![false; n_blocks];
        let mut fwd = vec![false; n_blocks];
        let mut fwork = Vec::new();
        let mut load_blks = Vec::new();
        for &m in &mems {
            if !entry_guarded(p, guards, ends[m].e) {
                unguarded_e[ends[m].e] = true;
            }
            if !fwd[ends[m].x] {
                fwd[ends[m].x] = true;
                fwork.push(ends[m].x);
            }
            for &(o, _) in &sites_in[m].loads {
                if let Some((lb, _)) = unique_inst(p, o) {
                    load_blks.push(lb);
                }
            }
            for &o in &sites_in[m].tri_present {
                if let Some((lb, _)) = unique_inst(p, o) {
                    load_blks.push(lb);
                }
            }
        }
        while let Some(b) = fwork.pop() {
            if unguarded_e[b] {
                continue;
            }
            for s in p.blocks[b].exit.successors() {
                if !fwd[s] {
                    fwd[s] = true;
                    fwork.push(s);
                }
            }
        }
        let mut bwd = vec![false; n_blocks];
        let mut bwork = Vec::new();
        for lb in load_blks {
            if !bwd[lb] {
                bwd[lb] = true;
                bwork.push(lb);
            }
        }
        while let Some(b) = bwork.pop() {
            if unguarded_e[b] {
                continue;
            }
            for &pred in &p.blocks[b].preds {
                if !bwd[pred] {
                    bwd[pred] = true;
                    bwork.push(pred);
                }
            }
        }
        let live: Vec<bool> = fwd.iter().zip(&bwd).map(|(&f, &bw)| f && bw).collect();
        members.push(mems);
        live_blocks.push(live);
    }

    let interferes = |a: usize, b: usize| -> bool {
        members[b].iter().any(|&m| live_blocks[a][ends[m].e])
            || members[a].iter().any(|&m| live_blocks[b][ends[m].e])
    };
    let mut colors: Vec<u16> = vec![0; ng];
    let mut color_widths: Vec<u16> = Vec::new();
    for i in 0..ng {
        let mut used = BTreeSet::new();
        for j in 0..i {
            if interferes(i, j) {
                used.insert(colors[j]);
            }
        }
        let c = (0u16..).find(|c| !used.contains(c)).unwrap();
        colors[i] = c;
        let width = u16::from(sites_in[field_groups[i]].committed_field_regs(sites_in));
        let ci = usize::from(c);
        if ci == color_widths.len() {
            color_widths.push(width);
        } else {
            color_widths[ci] = color_widths[ci].max(width);
        }
    }

    let mut color_bases: Vec<u16> = Vec::with_capacity(color_widths.len());
    let mut cursor = next;
    for &w in &color_widths {
        color_bases.push(cursor);
        cursor += w;
    }
    let total_end = cursor;
    if total_end > 256 {
        return Err("no spare VGPR for the queries".into());
    }

    for (k, pl) in planned.iter_mut().enumerate() {
        pl.spare = if pl.site.body.is_some() { scratch_base as u8 } else { 0 };
        let lead = sites_in[k].group.unwrap_or(k);
        pl.fields = match field_groups.iter().position(|&l| l == lead) {
            Some(gi) => color_bases[usize::from(colors[gi])] as u8,
            None => 0,
        };
    }

    Ok((spare_base as u8, (total_end - spare_base) as u8))
}

/// The checks made on the lane conditions of `lanes`: check 4, the reads of the node pointers
/// a walk leaves, and [`memory_check`].
fn lane_checks(
    sites: &[Site],
    p: &Program,
    lanes: &mut Lanes,
    base_b: &Bools,
    walks: &[Vec<bool>],
    ends: &[End],
    ranges: &[Option<Range>],
) -> Result<(), String> {
    // 4. What a walk defines (in a site with a body: its part outside the body) and a lane
    // may read after its X, with every walk a query: only its listed outputs; and what such
    // a walk defines and its body reads: only the candidate registers.
    // EXEC at X is the query's (checked above).
    // The code kept outside the walks runs on the substituted program, where the walks'
    // conditions no longer exist: its guards must not name them ([`Lanes::set_walks`] takes
    // them out of its reach).
    for b in 0..p.blocks.len() {
        if lanes.walk_of[b].is_some() || lanes.index[b] == usize::MAX {
            continue;
        }
        for i in 0..p.blocks[b].insts.len() {
            if let Some(g) = lanes.guards[b][i]
                && lanes.has_walk_atom(g)
            {
                return Err(format!(
                    "the code at {:#x} outside the walks runs under a condition a walk makes",
                    p.blocks[b].insts[i].machine.offset
                ));
            }
        }
    }
    lanes.reset_if_grown(base_b);
    let defs_per_site: Vec<HashSet<Reg>> = walks
        .iter()
        .zip(ends)
        .map(|(w, end)| walk_defs(p, w, end.body.as_ref(), end.vcc_kept))
        .collect();
    let track_defs: HashSet<Reg> = defs_per_site
        .iter()
        .flatten()
        .copied()
        .filter(|r| !is_exec(*r, p.wave64))
        .collect();
    let (live, at_c) = lane_live_in(p, lanes, ends, &track_defs, &|_, _| false)
        .map_err(|e| if e == TOO_LARGE { format!("{TOO_LARGE} (live)") } else { e })?;
    for (k, (defined, end)) in defs_per_site.iter().zip(ends).enumerate() {
        let x = x_reach(lanes, k, end.x);
        let read = live[end.x].iter().find(|(r, reads)| {
            !is_exec(**r, p.wave64) && defined.contains(r) && !end.site.output(**r) && may_read(lanes, x, reads)
        });
        if let Some((r, _)) = read {
            return Err(format!(
                "site {k} (E {:#x}): live out: {r:?}, which the walk defines, may be read after X and is not listed",
                end.site.entry
            ));
        }
        if let Some(range) = &end.body {
            // In a commit-and-terminate walk (`RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`), a
            // lane that commits at J exits immediately and never re-enters the body, so a
            // committed output written solely at J (and its immediate writeback mov) retains
            // its pre-walk value at E inside the body.
            let accept_first = match end.site.flags {
                Flags::Const(f) => f & 0x04 != 0,
                Flags::Dynamic { static_or, .. } => static_or & 0x04 != 0,
            };
            let j_succs = p.blocks[range.j.0].exit.successors();
            let mut j_writebacks: HashSet<(Reg, Reg)> = HashSet::new();
            for inst in &p.blocks[range.j.0].insts[range.j.1..] {
                if inst.name() == "v_cndmask_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(&(dst @ Reg::V(_), _)) = inst.writes.first()
                {
                    for op in v.src.iter().take(2) {
                        if let Operand::Vector { reg, dwords: 1 } = *op {
                            j_writebacks.insert((Reg::V(reg), dst));
                        }
                    }
                }
            }
            let only_written_at_j = |r: Reg| -> bool {
                for (b, block) in p.blocks.iter().enumerate() {
                    if !walks[k][b] {
                        continue;
                    }
                    for (i, inst) in block.insts.iter().enumerate() {
                        if range.contains(b, i) || (b == range.j.0 && i >= range.j.1) {
                            continue;
                        }
                        if !inst.writes.iter().any(|&(w, _)| w == r) {
                            continue;
                        }
                        let is_wb = j_succs.contains(&b)
                            && inst.name() == "v_mov_b32"
                            && matches!(&inst.fields, Fields::Valu(v) if matches!(
                                v.src.first(),
                                Some(&Operand::Vector { reg, dwords: 1 })
                                if j_writebacks.contains(&(r, Reg::V(reg)))
                            ));
                        if !is_wb {
                            return false;
                        }
                    }
                }
                true
            };
            // `check_body` forbids all `ANYWHERE`-producing cross-lane ops inside a body, so
            // any `ANYWHERE` read in `at_c[k]` originates after X (already checked above).
            let into = |r: &Reg, reads: &Reads| {
                !is_exec(*r, p.wave64)
                    && defined.contains(r)
                    && !end.site.candidate(*r)
                    && !(accept_first && end.site.output(*r) && only_written_at_j(*r))
                    && reads.keys().any(|&b| b != ANYWHERE && range.blocks[b])
            };
            if let Some(r) = at_c[k].iter().find(|(r, reads)| into(r, reads)).map(|(r, _)| r) {
                return Err(format!(
                    "site {k} (E {:#x}): live into the body: {r:?}, which the walk defines, is read in the body and is not a candidate register",
                    end.site.entry
                ));
            }
        }
    }
    drop((live, at_c));
    lanes.reset_if_grown(base_b);
    // A node pointer a walk leaves is read after X only by the committed-status test,
    // listed triangle-present tests, and, in a program that lists field loads, by address
    // arithmetic ([`memory_check`] follows where that goes).
    let fields = sites.iter().any(|s| !s.loads.is_empty() || !s.tri_present.is_empty() || s.body.is_some());
    let tri_present_offs: HashSet<usize> = sites.iter().flat_map(|s| s.tri_present.iter().copied()).collect();
    let pointers: HashSet<Reg> = sites
        .iter()
        .flat_map(|s| s.outputs.iter().filter(|o| o.1.pointer()).map(|o| Reg::V(o.0)))
        .collect();
    let skip = |inst: &Inst, r: Reg| {
        pointers.contains(&r)
            && (status_test(inst, r)
                || tri_present_offs.contains(&inst.machine.offset)
                || fields && data_sources(inst).is_some_and(|d| d.contains(&r)))
    };
    let other = lane_live_in(p, lanes, ends, &pointers, &skip)
        .map_err(|e| if e == TOO_LARGE { format!("{TOO_LARGE} (pointers)") } else { e })?
        .0;
    for (k, end) in ends.iter().enumerate() {
        let site = end.site;
        let hit: Vec<Reg> = site.outputs.iter().filter(|o| o.1 == Meaning::Hit).map(|o| Reg::V(o.0)).collect();
        if hit.len() != 1 {
            return Err(format!("site {k} (E {:#x}): not exactly one hit output", site.entry));
        }
        if site.outputs.iter().filter(|o| o.1 == Meaning::CommittedTOrEntry).count() > 1 {
            return Err(format!("site {k} (E {:#x}): more than one committed-t output", site.entry));
        }
        let x = x_reach(lanes, k, end.x);
        for &(reg, meaning) in site.outputs.iter().filter(|o| o.1.pointer()) {
            if other[end.x].get(&Reg::V(reg)).is_some_and(|reads| may_read(lanes, x, reads)) {
                let what = if meaning == Meaning::Hit { "hit" } else { "instance" };
                return Err(format!(
                    "site {k} (E {:#x}): {what} output {:?} may be read after X other than by the committed-status test",
                    site.entry,
                    Reg::V(reg)
                ));
            }
        }
    }
    drop(other);
    lanes.reset_if_grown(base_b);
    memory_check(sites, p, lanes, base_b, walks, ranges).map_err(|why| format!("structure memory: {why}"))
}

/// The meanings a site may give: outputs never carry candidate-only `T`; a body's candidate
/// registers never carry `CommittedTOrEntry`, any scalar candidate is wave-uniform
/// (`Instance`, `Zero`, or `Const`), and there is exactly one vector candidate triangle
/// pointer. Each register has one meaning: no output twice, no candidate register twice, none
/// both (an output takes its value at E where the query misses, and the edge into the body
/// writes the candidate registers), and the decision register is no output (the body writes
/// it).
fn meanings_check(site: &Site) -> Result<(), String> {
    use Meaning::*;
    let bad = site
        .outputs
        .iter()
        .find(|o| o.1 == T)
        .or_else(|| {
            site.body
                .as_ref()
                .and_then(|body| body.candidates.iter().find(|o| o.1 == CommittedTOrEntry))
                .map(|_| &(0u8, CommittedTOrEntry))
        })
        .map(|o| o.1);
    if let Some(m) = bad {
        return Err(format!("meanings: {m:?} where this site cannot give it"));
    }
    let twice_u8 = |list: &[(u8, Meaning)]| list.iter().enumerate().any(|(i, a)| list[..i].iter().any(|b| b.0 == a.0));
    if twice_u8(&site.outputs) {
        return Err("meanings: an output listed twice".into());
    }
    if let Some(body) = &site.body {
        if body
            .candidates
            .iter()
            .enumerate()
            .any(|(i, a)| body.candidates[..i].iter().any(|b| b.0 == a.0))
        {
            return Err("meanings: a candidate register listed twice".into());
        }
        for &(r, m) in &body.candidates {
            if matches!(r, Reg::S(_)) && !matches!(m, Instance | Zero | Const(_) | FrontFaceBit) {
                return Err(format!("meanings: scalar candidate {r:?} has non-uniform meaning {m:?}"));
            }
            if matches!(r, Reg::V(_)) && m == FrontFaceBit {
                return Err(format!("meanings: vector candidate {r:?} cannot have FrontFaceBit"));
            }
            if site.output(r) {
                return Err(format!("meanings: {r:?} is both an output and a candidate register"));
            }
        }
        if site.output(Reg::V(body.decision)) {
            return Err("meanings: the decision register is an output".into());
        }
        let hits: Vec<Reg> = body.candidates.iter().filter(|c| c.1 == Hit).map(|c| c.0).collect();
        if hits.len() != 1 || !matches!(hits[0], Reg::V(_)) {
            return Err("meanings: not exactly one vector candidate triangle pointer".into());
        }
    }
    Ok(())
}

/// The instruction at `offset`, if exactly one has it: (block, index).
fn unique_inst(p: &Program, offset: usize) -> Option<(usize, usize)> {
    let mut at = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .filter(|(_, _, inst)| inst.machine.offset == offset)
        .map(|(b, i, _)| (b, i));
    let first = at.next()?;
    at.next().is_none().then_some(first)
}

/// The checks of a body: from C to J it is entered only at C and left only to J,
/// inside the walk; it holds no node test and no LDS access; it writes its decision
/// register and no output register. Its instructions.
fn check_body(site: &Site, body: &Body, p: &Program, w: &[bool]) -> Result<Range, String> {
    // (a block's first instruction may be one the IR drops, `s_nop`: then the block's start)
    let at = |o: usize| unique_inst(p, o).or_else(|| block_at(p, o).map(|b| (b, 0)));
    let c = at(body.c).ok_or("body: no single instruction or block at C")?;
    let j = at(body.j).ok_or("body: no single instruction or block at J")?;
    if !w[c.0] || !w[j.0] {
        return Err("body: C or J outside the walk".into());
    }
    if block_at(p, site.entry).is_some_and(|e| e == c.0 || e == j.0) {
        return Err("body: C or J in E's block".into());
    }
    let mut blocks = vec![false; p.blocks.len()];
    blocks[c.0] = true;
    if c.0 == j.0 {
        if j.1 <= c.1 {
            return Err("body: J before C in one block".into());
        }
    } else {
        let mut work: Vec<usize> = p.blocks[c.0].exit.successors().to_vec();
        while let Some(b) = work.pop() {
            if b == c.0 {
                return Err("body: a way back to C inside the body".into());
            }
            if !blocks[b] {
                blocks[b] = true;
                if b != j.0 {
                    work.extend(p.blocks[b].exit.successors());
                }
            }
        }
        if !blocks[j.0] {
            return Err("body: J is not reached from C".into());
        }
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| blocks[*b]) {
            if !w[b] {
                return Err("body: it leaves the walk".into());
            }
            if b != c.0 && block.preds.iter().any(|&q| !blocks[q]) {
                return Err("body: entered other than at C".into());
            }
        }
    }
    let range = Range { c, j, blocks };
    let r = &range;
    let insts = || {
        p.blocks.iter().enumerate().flat_map(move |(b, block)| {
            block.insts.iter().enumerate().filter(move |(i, _)| r.contains(b, *i)).map(|(_, inst)| inst)
        })
    };
    for inst in insts() {
        if inst.name().starts_with("image_bvh") {
            return Err(format!("body: a node test at {:#x}", inst.machine.offset));
        }
        if matches!(inst.fields, Fields::Ds { .. }) {
            return Err(format!("body: an LDS access at {:#x}", inst.machine.offset));
        }
        // Scalar loads (`s_load_*`, `s_buffer_load_*`) and `v_readfirstlane_b32` inside a
        // candidate body are lowered per-lane with `NonUniformResourceIndex` (`resource.rs`);
        // scalar stores/atomics and all other cross-lane operations remain forbidden.
        if matches!(inst.fields, Fields::Smem { .. })
            && (inst.name().contains("store") || inst.name().contains("atomic"))
        {
            return Err(format!("body: a scalar store/atomic at {:#x}", inst.machine.offset));
        }
        if across_lanes(inst) && !inst.name().starts_with("v_readfirstlane") {
            return Err(format!("body: a cross-lane operation at {:#x} ({})", inst.machine.offset, inst.name()));
        }
        if let Some(&(r, _)) = inst.writes.iter().find(|w| site.output(w.0)) {
            return Err(format!("body: it writes the output {r:?} at {:#x}", inst.machine.offset));
        }
    }
    if !insts().any(|i| i.write(Reg::V(body.decision)).is_some()) {
        return Err("body: it does not write its decision register".into());
    }
    commit_check(body, p, &range)?;
    Ok(range)
}

/// Whether `inst` makes a lane's value from other lanes': a cross-lane read (DPP, lane reads
/// and writes, permutes, a lane count), a lane mask turned into a number, a sample whose
/// level of detail comes from neighbouring lanes.
fn across_lanes(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || ["v_readlane", "v_readfirstlane", "v_writelane", "v_permlane", "v_mbcnt"].iter().any(|p| name.starts_with(p))
        }
        Fields::Sop { .. } => {
            ["s_bcnt", "s_ff0", "s_ff1", "s_flbit", "s_quadmask", "s_wqm", "s_bitreplicate"].iter().any(|p| name.starts_with(p))
        }
        Fields::Image { .. } => {
            let tokens: Vec<&str> = name.split('_').collect();
            (name.starts_with("image_sample") || name.starts_with("image_gather4"))
                && !tokens.iter().any(|t| matches!(*t, "l" | "lz" | "d" | "cd"))
        }
        _ => false,
    }
}

/// J: the walk after J takes the candidate's triangle pointer (its candidate
/// register of meaning [`Meaning::Hit`]) by a select whose lane mask is a compare of the
/// decision register's value at J with a constant, under J's EXEC; which side of the select
/// the candidate is on and the compare's kind give the values that commit, which must be the
/// table's. The candidate's pointer is the one the edge into the body gives: neither the body
/// nor the walk from J to the select writes it.
fn commit_check(body: &Body, p: &Program, range: &Range) -> Result<(), String> {
    let Some(cand) = body.candidates.iter().find_map(|&(r, m)| match (r, m) {
        (Reg::V(v), Meaning::Hit) => Some(v),
        _ => None,
    }) else {
        return Err("commit: no candidate triangle pointer".into());
    };
    let (jb, ji) = range.j;
    let insts = &p.blocks[jb].insts;
    let mut select = None;
    for (k, inst) in insts.iter().enumerate().skip(ji) {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src[..2].contains(&Operand::Vector { reg: cand, dwords: 1 })
        {
            select = Some((k, inst, v));
            break;
        }
        if inst.write(Reg::V(cand)).is_some()
            || inst.write(Reg::S(EXEC)).is_some()
            || p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some()
        {
            return Err(format!("commit: J's block writes the candidate pointer or EXEC at {:#x} before its select", inst.machine.offset));
        }
    }
    let Some((k, select, v)) = select else {
        return Err("commit: no select of the candidate's triangle pointer in J's block from J on".into());
    };
    let plain = |v: &crate::gfx10::Valu| v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none();
    let this = Operand::Vector { reg: cand, dwords: 1 };
    if !plain(v) || v.src[0] == v.src[1] {
        return Err(format!("commit: the select at {:#x} is not a plain choice of the candidate's pointer", select.machine.offset));
    }
    // (true: the candidate where the mask is set)
    let on_set = v.src[1] == this;
    let mask = match v.src.get(2) {
        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
        _ => Reg::S(crate::ir::VCC),
    };
    let m = select.read(mask).ok_or("commit: the select's mask is not read")?;
    let Some((cb, ci, cmp)) = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .find(|(_, _, inst)| inst.writes.iter().any(|w| w.1 == m))
    else {
        return Err(format!("commit: the mask of the select at {:#x} is not an instruction's", select.machine.offset));
    };
    let Fields::Valu(cv) = &cmp.fields else {
        return Err("commit: the select's mask is not a compare".into());
    };
    let eq = match cmp.name() {
        "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
        "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
        _ => return Err(format!("commit: the select's mask comes from {} at {:#x}, not an equality compare", cmp.name(), cmp.machine.offset)),
    };
    let d = Operand::Vector { reg: body.decision, dwords: 1 };
    let value = match &cv.src[..] {
        [a, c] | [c, a] if *a == d && plain(cv) => constant(c),
        _ => None,
    };
    let Some(value) = value else {
        return Err(format!("commit: the compare at {:#x} is not of the decision register with a constant", cmp.machine.offset));
    };
    // The decision register's value the compare reads is the one at J.
    let read = cmp.read(Reg::V(body.decision)).ok_or("commit: the compare does not read the decision register")?;
    let at_j = if (cb, ci) == range.j {
        true
    } else if cb == jb && ci > ji && ci < k {
        !insts[ji..ci].iter().any(|i| i.write(Reg::V(body.decision)).is_some())
    } else {
        range.contains(cb, ci) && body_value_at_j(p, range, Reg::V(body.decision)) == Some(read)
    };
    if !at_j {
        return Err(format!("commit: the compare at {:#x} does not read the decision register's value at J", cmp.machine.offset));
    }
    // (the candidate's pointer as the edge into the body gives it)
    if range_insts(p, range).any(|i| i.write(Reg::V(cand)).is_some()) {
        return Err("commit: the body writes the candidate's triangle pointer".into());
    }
    let commit = if eq == on_set { Commit::Eq(value) } else { Commit::Ne(value) };
    if commit != body.commit {
        return Err(format!("commit: the walk commits where the decision register is {commit:?}, the table says {:?}", body.commit));
    }
    Ok(())
}

/// The body's instructions.
fn range_insts<'a>(p: &'a Program, range: &'a Range) -> impl Iterator<Item = &'a Inst> + 'a {
    p.blocks.iter().enumerate().flat_map(move |(b, block)| {
        block.insts.iter().enumerate().filter(move |(i, _)| range.contains(b, *i)).map(|(_, inst)| inst)
    })
}

/// The registers a walk's blocks `w` define (phis and instruction writes). Where the site has
/// a body: those its part outside the body writes, and VCC, which the substituted loop's test
/// writes, unless the substitution keeps VCC around the loop (`vcc_kept`, [`vcc_keeper`]); not
/// the phis, which join what the body left with what came into E (a
/// register only the body writes holds what the body left).
fn walk_defs(p: &Program, w: &[bool], body: Option<&Range>, vcc_kept: bool) -> HashSet<Reg> {
    let mut defined = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if body.is_none() {
            defined.extend(block.phis.iter().map(|ph| ph.reg));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if body.is_none_or(|r| !r.contains(b, i)) {
                defined.extend(inst.writes.iter().map(|w| w.0));
            }
        }
    }
    if body.is_some() && !vcc_kept {
        defined.insert(Reg::S(crate::ir::VCC));
        if p.wave64 {
            defined.insert(Reg::S(crate::ir::VCC + 1));
        }
    }
    defined
}

/// For a site with a body whose walk, body included, never writes VCC: the scalar register K
/// that keeps VCC from E to X' around the substituted loop, whose test writes VCC
/// ([`body_loop`]); `None` where the walk writes VCC itself, and the loop's write is one more
/// write of a register the walk defines. K is the lowest SGPR (for wave64 the lowest even
/// pair) that the walk outside the body writes and the body neither reads nor writes.
/// This is sound: on the console VCC at X is VCC at E, and with the moves it is again; K is
/// a register the walk defines, so the live-out check already refuses any read of it after
/// X, and the body, which neither reads nor writes it, does not see or change it.
fn vcc_keeper(p: &Program, w: &[bool], range: &Range) -> Result<Option<u8>, String> {
    let n = 1 + u8::from(p.wave64);
    let vcc: Vec<Reg> = (0..n).map(|i| Reg::S(crate::ir::VCC + i)).collect();
    let walk = || {
        p.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| w[*b])
            .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
    };
    if walk().any(|(_, _, inst)| vcc.iter().any(|&r| inst.write(r).is_some())) {
        return Ok(None);
    }
    if range_insts(p, range).any(|inst| vcc.iter().any(|&r| inst.read(r).is_some())) {
        return Err("VCC: the body reads VCC, which the substituted loop's test writes".into());
    }
    let written = |r: Reg| walk().any(|(b, i, inst)| !range.contains(b, i) && inst.write(r).is_some());
    let in_body = |r: Reg| range_insts(p, range).any(|inst| inst.read(r).is_some() || inst.write(r).is_some());
    (0..crate::ir::VCC)
        .step_by(usize::from(n))
        .find(|&k| (k..k + n).all(|r| written(Reg::S(r)) && !in_body(Reg::S(r))))
        .map(Some)
        .ok_or_else(|| "VCC: no scalar register the walk defines and the body leaves alone to keep VCC around the loop".into())
}

/// The highest VGPR any instruction names.
fn highest_vgpr(p: &Program) -> Option<u8> {
    p.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|i| i.reads.iter().chain(&i.writes))
        .filter_map(|(r, _)| match r {
            Reg::V(v) => Some(*v),
            _ => None,
        })
        .max()
}

/// The one block at `offset` (copies of blocks share an offset: then none).
fn block_at(p: &Program, offset: usize) -> Option<usize> {
    let mut at = p.blocks.iter().enumerate().filter(|(_, b)| b.offset == offset).map(|(i, _)| i);
    let first = at.next()?;
    at.next().is_none().then_some(first)
}

/// The instruction at `offset`, with its block.
fn inst_at(p: &Program, offset: usize) -> Option<(usize, &Inst)> {
    p.blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| block.insts.iter().find(|i| i.machine.offset == offset).map(|i| (b, i)))
}

/// The registers of an operand (scalars and VGPRs only).
fn regs_of(op: &Operand) -> Vec<Reg> {
    match *op {
        Operand::Scalar { code, dwords } => (0..dwords).map(|k| Reg::S(code + k)).collect(),
        Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg + k)).collect(),
        _ => Vec::new(),
    }
}

/// The VGPRs whose old value `inst` reads in the lanes it writes, as the lowering reads it:
/// an accumulator (`v_fmac_f32`, `v_mac_*`, `v_dot*c`), `v_writelane_b32` (the other lanes
/// keep theirs), and a write of part of a register (a 16-bit result, an SDWA destination
/// that keeps the other bits, a `_d16` load). [`crate::ir::operand_reads`] leaves them out.
fn old_reads(inst: &Inst) -> Vec<Reg> {
    let name = inst.name();
    let keeps = match &inst.fields {
        Fields::Valu(v) => {
            name.contains("mac_")
                || name.starts_with("v_dot") && name.contains("c_")
                || name == "v_writelane_b32"
                || match v.sdwa {
                    Some(s) => s.dst_sel < 6 && s.dst_unused == 2,
                    None => super::super::made::partial(name),
                }
        }
        _ => (name.contains("load") || name.contains("read")) && (name.ends_with("_d16") || name.ends_with("_d16_hi")),
    };
    if !keeps {
        return Vec::new();
    }
    inst.writes.iter().map(|w| w.0).filter(|r| matches!(r, Reg::V(_))).collect()
}

/// The registers `inst` reads as operands, with the old values of [`old_reads`].
fn reads_of(p: &Program, inst: &Inst) -> Vec<Reg> {
    let mut regs = crate::ir::operand_reads(p, inst);
    for r in old_reads(inst) {
        if !regs.contains(&r) {
            regs.push(r);
        }
    }
    regs
}

/// Checks 1 to 3, the ray and t min registers; the walk's blocks.
fn check_site(site: &Site, p: &Program) -> Result<Vec<bool>, String> {
    let e = block_at(p, site.entry).ok_or_else(|| "entry: no single block at E".to_string())?;
    let x = block_at(p, site.exit).ok_or_else(|| "exit: no single block at X".to_string())?;
    // W: reachable from E without passing X.
    let mut w = vec![false; p.blocks.len()];
    let mut work = vec![e];
    w[e] = true;
    let mut reaches_x = false;
    while let Some(b) = work.pop() {
        for s in p.blocks[b].exit.successors() {
            if s == x {
                reaches_x = true;
                continue;
            }
            if !w[s] {
                w[s] = true;
                work.push(s);
            }
        }
    }
    if !reaches_x {
        return Err("exit: X is not reached from E".into());
    }
    // 1. One entry, one exit. A block no path from the program's entry reaches has no edges
    // (an `s_nop` after a branch, falling into a loop head).
    let mut reached = vec![false; p.blocks.len()];
    for b in crate::ir::reverse_postorder(&p.blocks) {
        reached[b] = true;
    }
    if !reached[e] {
        return Err("entry: E is not reached from the program's entry".into());
    }
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if b != e && block.preds.iter().any(|&q| !w[q] && reached[q]) {
            return Err("one entry: an edge from outside enters the walk past E".into());
        }
        if block.exit.successors().iter().any(|&s| !w[s] && s != x) {
            return Err("one exit: an edge leaves the walk elsewhere than to X".into());
        }
    }
    let outside: Vec<usize> = p.blocks[e].preds.iter().copied().filter(|&q| !w[q] && reached[q]).collect();
    if outside.is_empty() {
        return Err("entry: E is not entered from outside the walk".into());
    }
    let walk = || p.blocks.iter().enumerate().filter(|(b, _)| w[*b]).flat_map(|(_, b)| b.insts.iter());
    // 2. The node tests: the listed ones, in the listed form.
    let tests: Vec<&Inst> = walk().filter(|i| i.name().starts_with("image_bvh")).collect();
    let (name, node_dwords) = match site.bottom {
        None => ("image_bvh64_intersect_ray", 2),
        Some(_) => ("image_bvh_intersect_ray", 1),
    };
    let listed: Vec<usize> = std::iter::once(site.test).chain(site.bottom).collect();
    if tests.len() != listed.len()
        || listed.iter().any(|&o| !tests.iter().any(|t| t.machine.offset == o && t.name() == name))
    {
        return Err(format!("node tests: not exactly the listed ones in the walk, as {name}"));
    }
    let test = tests.iter().find(|t| t.machine.offset == site.test).expect("found above");
    let Fields::Image { addr, .. } = &test.fields else {
        return Err("node tests: not an image instruction".into());
    };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(regs_of)
        .filter_map(|r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        })
        .collect();
    if regs.len() != node_dwords + 10 || regs[node_dwords..node_dwords + 7] != site.ray {
        return Err("ray: the node test names other registers than the listed ones".into());
    }
    // T min from a register: one the walk does not write, read by the listed test in W.
    if let Tmin::Reg { reg, test } = site.tmin {
        if walk().any(|i| i.write(Reg::V(reg)).is_some()) {
            return Err("t min: the walk writes its register".into());
        }
        if !walk().any(|i| i.machine.offset == test && i.read(Reg::V(reg)).is_some()) {
            return Err("t min: the listed triangle test is not in the walk or does not read it".into());
        }
    }
    if let Flags::Dynamic { reg, .. } = site.flags
        && walk().any(|i| i.write(reg).is_some())
    {
        return Err("flags: the walk writes its dynamic ray flags register".into());
    }
    if let Mask::Reg(reg) = site.mask
        && walk().any(|i| i.write(reg).is_some())
    {
        return Err("mask: the walk writes its dynamic instance mask register".into());
    }
    // 3. No store, atomic or export in the walk; LDS writes are its stack, and the exchange
    // that pops it (the top taken, the empty mark put) is the only LDS atomic allowed.
    for inst in walk() {
        let name = inst.name();
        let memory = matches!(
            inst.fields,
            Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. }
        );
        if matches!(inst.fields, Fields::Exp { .. })
            || memory && (name.contains("store") || name.contains("atomic"))
            || name == "s_sendmsg"
        {
            return Err("side effects: the walk stores, exports or sends".into());
        }
        if let Fields::Ds { gds, .. } = inst.fields {
            let plain = ["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute"]
                .iter()
                .any(|p| name.starts_with(p));
            if gds || !(plain || name == "ds_wrxchg_rtn_b32") {
                return Err(format!("side effects: the walk holds an LDS atomic ({name})"));
            }
        }
    }
    Ok(w)
}

/// Whether EXEC at X is EXEC at E, as the query leaves it: X's first instruction sets EXEC
/// from a register without reading it (check 4 then covers that register), or every edge
/// from the walk into X carries EXEC as it was at E. The latter by a must-analysis over W of
/// the registers that hold E's EXEC: a copy carries it, a save of EXEC carries its old value,
/// an AND or OR of two such registers is it again; any other write ends it.
fn exec_kept(p: &Program, w: &[bool], e: usize, x: usize) -> bool {
    let exec = Reg::S(EXEC);
    let wave64 = p.wave64;
    let mov_name = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
    let and_name = if wave64 { "s_and_b64" } else { "s_and_b32" };
    let or_name = if wave64 { "s_or_b64" } else { "s_or_b32" };
    if let Some(first) = p.blocks[x].insts.first()
        && first.name() == mov_name
        && first.write(exec).is_some()
        && (!wave64 || first.write(Reg::S(EXEC + 1)).is_some())
        && first.read(exec).is_none()
        && (!wave64 || first.read(Reg::S(EXEC + 1)).is_none())
    {
        return true;
    }
    let reg_unit = |regs: &[Reg]| -> Option<Reg> {
        if wave64 {
            match *regs {
                [Reg::S(a), Reg::S(b)] if b == a + 1 => Some(Reg::S(a)),
                _ => None,
            }
        } else {
            match *regs {
                [r] => Some(r),
                _ => None,
            }
        }
    };
    let transfer = |held: &mut BTreeSet<Reg>, inst: &Inst| {
        let name = inst.name();
        let before = held.clone();
        let src: Vec<Vec<Reg>> = match &inst.fields {
            Fields::Sop { src, .. } => src.iter().map(regs_of).collect(),
            _ => Vec::new(),
        };
        let unit = |k: usize| src.get(k).and_then(|s| reg_unit(s));
        let dst = match &inst.fields {
            Fields::Sop { dst: Some(d), .. } => reg_unit(&regs_of(d)),
            _ => None,
        };
        let carried = if name == mov_name {
            unit(0).is_some_and(|s| before.contains(&s))
        } else if name == and_name || name == or_name {
            unit(0).is_some_and(|s| before.contains(&s)) && unit(1).is_some_and(|s| before.contains(&s))
        } else if name.contains("saveexec") && (!wave64 || name.ends_with("_b64")) {
            before.contains(&exec)
        } else {
            false
        };
        for &(r, _) in &inst.writes {
            held.remove(&r);
            if wave64 && let Reg::S(c) = r && c > 0 {
                held.remove(&Reg::S(c - 1));
            }
        }
        if carried && let Some(d) = dst {
            held.insert(d);
        }
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    // `None`: not reached yet (every register).
    let mut out: Vec<Option<BTreeSet<Reg>>> = vec![None; p.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| w[b]) {
            let mut held: Option<BTreeSet<Reg>> = (b == e).then(|| BTreeSet::from([exec]));
            for &q in p.blocks[b].preds.iter().filter(|&&q| w[q]) {
                if let Some(o) = &out[q] {
                    held = Some(match held {
                        None => o.clone(),
                        Some(h) => h.intersection(o).copied().collect(),
                    });
                }
            }
            let Some(mut held) = held else { continue };
            for inst in &p.blocks[b].insts {
                transfer(&mut held, inst);
            }
            if out[b].as_ref() != Some(&held) {
                out[b] = Some(held);
                changed = true;
            }
        }
    }
    p.blocks[x]
        .preds
        .iter()
        .filter(|&&q| w[q])
        .all(|&q| out[q].as_ref().is_some_and(|o| o.contains(&exec)))
}

/// Whether `inst` reads `r` only as the committed-status test reads a node pointer: a
/// compare of it with 0 for equality, or its bit 2 (`r & 4`), which is 0 for a committed
/// pointer (a triangle's) and for the query's 1 alike. Either gives the same for the walk's
/// pointer and the query's value.
fn status_test(inst: &Inst, r: Reg) -> bool {
    match r {
        Reg::V(reg) => {
            let Fields::Valu(v) = &inst.fields else { return false };
            if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
                return false;
            }
            // (inline constants: code 128 + n is n)
            let constant = match inst.name() {
                "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32" | "v_cmp_eq_i32" | "v_cmp_ne_i32"
                | "v_cmpx_eq_i32" | "v_cmpx_ne_i32" => 128,
                "v_and_b32" => 132,
                _ => return false,
            };
            let this = Operand::Vector { reg, dwords: 1 };
            let c = Operand::Const(constant);
            v.src[..] == [c, this] || v.src[..] == [this, c]
        }
        Reg::S(code) => {
            let Fields::Sop { src, .. } = &inst.fields else { return false };
            if !matches!(inst.name(), "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32") {
                return false;
            }
            let this = Operand::Scalar { code, dwords: 1 };
            let c = Operand::Const(128);
            src[..] == [c, this] || src[..] == [this, c]
        }
        Reg::Scc => false,
    }
}

/// Why a check gave up: a condition outgrew the table of [`Bools`], after which every
/// condition built is wrong.
const TOO_LARGE: &str = "lane conditions too large";

/// The block of a read by an instruction that reads other lanes' registers ([`lane_live_in`]
/// follows one lane, and such a read sees another lane's value wherever that lane
/// is): no write on the reading lane's way ends it, and it always counts.
const ANYWHERE: usize = usize::MAX;

/// The reads that may see a register's value: per block holding such reads, the lanes in
/// which one of them still sees it ([`ANYWHERE`] for reads of other lanes' registers).
type Reads = BTreeMap<usize, Bool>;

/// Live registers with the reads that may see them.
type Live = BTreeMap<Reg, Reads>;

/// The program's lane conditions as the lowering emits it, on a copy of
/// the structuriser's booleans in which the checks build their own.
///
/// A condition names lanes by the structuriser's atoms, each a lane's bit of a mask that is a
/// function of one SSA value. Outside loops an atom has one value per lane, so conditions
/// about one lane at different places can be met together. A value defined in a loop has one
/// value per pass: a condition carried from one pass to another (over a back edge), or
/// between a pass and code outside the loop that does not see that pass (backwards to the
/// code before the loop, forwards to the code after it), forgets its atoms born in the loop.
/// It then holds for any value of them, so it takes in every lane it took in before: that
/// errs toward "live" and "derived", never away from them.
struct Lanes<'a> {
    p: &'a Program,
    b: Bools,
    /// Reverse-postorder index of each block (`usize::MAX`: not reached).
    index: Vec<usize>,
    /// Per block, in predecessor order (the order of its phis' arguments): the predecessor,
    /// and whether over its taken edge (the first successor).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Per loop header: its loop's blocks, by reverse-postorder index.
    loops: HashMap<usize, Vec<bool>>,
    /// Per block: the headers of the loops holding it.
    within: Vec<Vec<usize>>,
    /// Per block: its mask joins, each its variable and what each predecessor brings.
    joins: Vec<Vec<(Bool, Vec<Bool>)>>,
    guards: Vec<Vec<Option<Bool>>>,
    reach: Vec<Bool>,
    /// Per block closed by a branch on a lane condition: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// The block defining each value.
    defs: HashMap<Value, usize>,
    /// The first-lane reads of the proven per-lane resource loops: each lane's own value
    /// (`lower.rs`).
    own: HashSet<Value>,
    /// Per block: the site whose walk holds it.
    walk_of: Vec<Option<usize>>,
    /// Per site: its walk's blocks, by reverse-postorder index.
    walk_sets: Vec<Vec<bool>>,
}

impl<'a> Lanes<'a> {
    /// The conditions of `st`, the structurised `p`, with the compares of the per-lane
    /// resource loops that resource tracking proved (`res`) true in every lane: so
    /// `lower.rs` `valu` emits them, and each lane that enters such a loop runs its body once
    /// and leaves (its retry mask is empty).
    fn new(p: &'a Program, st: &Structured, res: Option<&crate::resource::Resources>) -> Result<Self, String> {
        let mut b = st.bools.clone();
        let mut proven_ids: Vec<u32> = Vec::new();
        let mut own = HashSet::new();
        if let Some(res) = res {
            own.extend(res.waterfall.reads.iter().copied());
            for &(blk, i) in &res.waterfall.compares {
                let inst = &p.blocks[blk].insts[i];
                // (the lane atom of a compare names the low dword of the mask it writes)
                let mask = if inst.name().starts_with("v_cmpx") {
                    inst.write(Reg::S(EXEC))
                } else {
                    inst.writes.iter().find(|w| matches!(w.0, Reg::S(_))).map(|w| w.1)
                };
                if let Some(id) = mask.and_then(|v| b.atom_var_id(Atom::Lane(v))) {
                    proven_ids.push(id);
                }
            }
        }
        let mut proven_bits: Vec<bool> = Vec::new();
        if let Some(&max_id) = proven_ids.iter().max() {
            proven_bits.resize(max_id as usize + 1, false);
            for id in proven_ids {
                proven_bits[id as usize] = true;
            }
        }
        let mut lower_memo: HashMap<Bool, Bool> = HashMap::new();
        let lowered = |b: &mut Bools, memo: &mut HashMap<Bool, Bool>, x: Bool| {
            if proven_bits.is_empty() { x } else { b.set_true_all(x, &proven_bits, memo) }
        };
        let guards = st
            .guards
            .iter()
            .map(|block| block.iter().map(|g| g.map(|g| lowered(&mut b, &mut lower_memo, g))).collect())
            .collect();
        let reach = st.reach.iter().map(|&r| lowered(&mut b, &mut lower_memo, r)).collect();
        let when = st
            .exits
            .iter()
            .map(|e| match *e {
                crate::structure::LaneExit::Branch { when, .. } => Some(lowered(&mut b, &mut lower_memo, when)),
                _ => None,
            })
            .collect();
        let n = p.blocks.len();
        let mut defs = HashMap::new();
        for (blk, block) in p.blocks.iter().enumerate() {
            defs.extend(block.phis.iter().map(|ph| (ph.value, blk)));
            defs.extend(block.insts.iter().flat_map(|i| i.writes.iter()).map(|w| (w.1, blk)));
        }
        // (in the order of the joins' values: the same conditions from run to run)
        let mut masks: Vec<(&Value, &Vec<Bool>)> = st.phi_masks.iter().collect();
        masks.sort_unstable_by_key(|m| *m.0);
        let mut joins = vec![Vec::new(); n];
        for (id, brought) in masks {
            if let (Some(&blk), Some(var)) = (defs.get(id), b.var(Atom::Phi(*id))) {
                let brought = brought.iter().map(|&m| lowered(&mut b, &mut lower_memo, m)).collect();
                joins[blk].push((var, brought));
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; n];
        for (i, &blk) in order.iter().enumerate() {
            index[blk] = i;
        }
        let mut incoming = vec![Vec::new(); n];
        for (q, block) in p.blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((q, k == 0));
            }
        }
        // Natural loops: each back edge's header with the blocks that reach the edge's
        // source without passing the header (the graph is reducible: `structure`).
        let mut loops: HashMap<usize, Vec<bool>> = HashMap::new();
        for &q in &order {
            for s in p.blocks[q].exit.successors() {
                if index[s] > index[q] {
                    continue;
                }
                let set = loops.entry(s).or_insert_with(|| vec![false; order.len()]);
                set[index[s]] = true;
                let mut work = vec![q];
                while let Some(x) = work.pop() {
                    if index[x] == usize::MAX || std::mem::replace(&mut set[index[x]], true) {
                        continue;
                    }
                    work.extend(p.blocks[x].preds.iter().copied());
                }
            }
        }
        let within = (0..n)
            .map(|blk| {
                let mut hs: Vec<usize> =
                    loops.iter().filter(|(_, set)| index[blk] != usize::MAX && set[index[blk]]).map(|(&h, _)| h).collect();
                hs.sort_unstable();
                hs
            })
            .collect();
        if b.overflowed() {
            return Err(format!("{TOO_LARGE} (init)"));
        }
        Ok(Lanes {
            p,
            b,
            index,
            incoming,
            loops,
            within,
            joins,
            guards,
            reach,
            when,
            defs,
            own,
            walk_of: vec![None; n],
            walk_sets: Vec::new(),
        })
    }

    /// The sites' walks (each the blocks of one).
    fn set_walks(&mut self, walks: &[Vec<bool>]) {
        let reached = self.index.iter().filter(|&&i| i != usize::MAX).count();
        self.walk_sets = walks
            .iter()
            .map(|w| {
                let mut set = vec![false; reached];
                for (blk, _) in w.iter().enumerate().filter(|(_, x)| **x) {
                    if self.index[blk] != usize::MAX {
                        set[self.index[blk]] = true;
                    }
                }
                set
            })
            .collect();
        for (k, w) in walks.iter().enumerate() {
            for (blk, _) in w.iter().enumerate().filter(|(_, x)| **x) {
                self.walk_of[blk] = Some(k);
            }
        }
        // Which lanes reach code kept outside the walks is said of the program as it is, in
        // part by the walks' conditions, which the substitution takes away: what is left
        // holds for any value of them (a block's reach only ever says which lanes may run it).
        let mut memo: HashMap<Bool, Bool> = HashMap::new();
        for blk in 0..self.reach.len() {
            if self.walk_of[blk].is_none() {
                let r = self.reach[blk];
                if let Some(&f) = memo.get(&r) {
                    self.reach[blk] = f;
                } else {
                    let f = self.forget_walks(r);
                    memo.insert(r, f);
                    self.reach[blk] = f;
                }
            }
        }
        self.refine_flag_implications();
    }

    /// Refines lane atoms from `v_cmp*_eq_{u32,i32}` comparing a constant-flag VGPR `r`
    /// against constant `K`: when SSA dataflow proves `(r == K) => M` for a walk-free lane
    /// condition `M` (for example, `v = 0; if (G) { ...; v = -1; } if (v == -1) { ... }`),
    /// substituting `atom -> atom & M` eliminates impossible `(atom=1, M=0)` lane states
    /// while preserving every reachable lane state in both polarities.
    fn refine_flag_implications(&mut self) {
        let mut phi_defs: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut inst_defs: HashMap<Value, (usize, usize)> = HashMap::new();
        for (blk, block) in self.p.blocks.iter().enumerate() {
            if self.index[blk] == usize::MAX {
                continue;
            }
            for (pi, ph) in block.phis.iter().enumerate() {
                phi_defs.insert(ph.value, (blk, pi));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    inst_defs.insert(v, (blk, i));
                }
            }
        }

        let mut updates: Vec<(Bool, Bool)> = Vec::new();
        for blk in 0..self.p.blocks.len() {
            if self.walk_of[blk].is_some() || self.index[blk] == usize::MAX {
                continue;
            }
            for inst in &self.p.blocks[blk].insts {
                if !matches!(inst.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_i32") {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else { continue };
                let plain = v.abs == 0
                    && v.neg == 0
                    && v.opsel == 0
                    && !v.clamp
                    && v.omod == 0
                    && v.sdwa.is_none()
                    && v.dpp.is_none();
                if !plain || v.src.len() != 2 {
                    continue;
                }
                let (vreg, k_const) = match (&v.src[0], &v.src[1]) {
                    (Operand::Vector { reg, dwords: 1 }, c) | (c, Operand::Vector { reg, dwords: 1 }) => {
                        let Some(k) = constant(c) else { continue };
                        (*reg, k)
                    }
                    _ => continue,
                };
                let mask_val = if inst.name().starts_with("v_cmpx") {
                    inst.write(Reg::S(EXEC))
                } else {
                    inst.writes.iter().find(|w| matches!(w.0, Reg::S(_))).map(|w| w.1)
                };
                let Some(atom_var) = mask_val.and_then(|mv| self.b.var(Atom::Lane(mv))) else {
                    continue;
                };
                let r = Reg::V(vreg);
                let Some(src_val) = inst.read(r) else { continue };
                // Only inspect joined flag values (phi outside walks and non-loop-header).
                if !phi_defs
                    .get(&src_val)
                    .is_some_and(|&(pb, _)| self.walk_of[pb].is_none() && !self.loops.contains_key(&pb))
                {
                    continue;
                }
                let mut memo: HashMap<Value, Bool> = HashMap::new();
                let m = self.may_eq_const(src_val, r, k_const, &phi_defs, &inst_defs, &mut memo, 0);
                if self.b.overflowed() {
                    return;
                }
                let m = self.at_use(m, src_val, blk);
                if m != Bool::TRUE && !self.has_walk_atom(m) {
                    let narrowed = self.b.and(atom_var, m);
                    if narrowed != atom_var {
                        updates.push((atom_var, narrowed));
                    }
                }
            }
        }
        if updates.is_empty() {
            return;
        }
        for (var, narrowed) in updates {
            if self.b.overflowed() {
                return;
            }
            let mut cache: HashMap<Bool, Bool> = HashMap::new();
            let mut sub = |b: &mut Bools, x: Bool| -> Bool {
                if let Some(&y) = cache.get(&x) {
                    return y;
                }
                let y = b.compose(x, var, narrowed);
                cache.insert(x, y);
                y
            };
            for blk_g in &mut self.guards {
                for g in blk_g.iter_mut().flatten() {
                    *g = sub(&mut self.b, *g);
                }
            }
            for r in &mut self.reach {
                *r = sub(&mut self.b, *r);
            }
            for w in self.when.iter_mut().flatten() {
                *w = sub(&mut self.b, *w);
            }
            for blk_j in &mut self.joins {
                for (_, brought) in blk_j.iter_mut() {
                    for m in brought.iter_mut() {
                        *m = sub(&mut self.b, *m);
                    }
                }
            }
        }
    }

    /// Sound over-approximation of the lanes in which SSA value `val` of VGPR `r` may equal
    /// `k_const`, bounded in recursion depth and visited-value count.
    #[allow(clippy::too_many_arguments)]
    fn may_eq_const(
        &mut self,
        val: Value,
        r: Reg,
        k_const: u32,
        phi_defs: &HashMap<Value, (usize, usize)>,
        inst_defs: &HashMap<Value, (usize, usize)>,
        memo: &mut HashMap<Value, Bool>,
        depth: usize,
    ) -> Bool {
        if let Some(&res) = memo.get(&val) {
            return res;
        }
        if depth >= 16 || memo.len() >= 32 || self.b.overflowed() {
            return Bool::TRUE;
        }
        // Guard against any unexpected cycle.
        memo.insert(val, Bool::TRUE);
        let res = if let Some(&(pb, pi)) = phi_defs.get(&val) {
            if self.walk_of[pb].is_some() || self.loops.contains_key(&pb) {
                Bool::TRUE
            } else {
                let args: Vec<Value> = self.p.blocks[pb].phis[pi].args.clone();
                let mut acc = Bool::FALSE;
                for (n, arg) in args.into_iter().enumerate() {
                    let am = self.may_eq_const(arg, r, k_const, phi_defs, inst_defs, memo, depth + 1);
                    let d = self.defs.get(&arg).copied();
                    let carried = self.carry_fwd(am, pb, n, d);
                    acc = self.b.or(acc, carried);
                    if acc == Bool::TRUE {
                        break;
                    }
                }
                acc
            }
        } else if let Some(&(ib, ii)) = inst_defs.get(&val) {
            if self.walk_of[ib].is_some() {
                Bool::TRUE
            } else {
                let inst = &self.p.blocks[ib].insts[ii];
                let g = self.guards[ib][ii];
                let is_const_clear = inst.name() == "v_mov_b32"
                    && matches!(&inst.fields, Fields::Valu(v)
                        if v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0
                            && v.sdwa.is_none() && v.dpp.is_none()
                            && v.src.first().and_then(constant).is_some_and(|c| c != k_const));
                if is_const_clear {
                    match g {
                        None => Bool::FALSE,
                        Some(g) => self.b.not(g),
                    }
                } else if let Some(g) = g
                    && let Some(old_val) = inst.read(r)
                {
                    let old_m = self.may_eq_const(old_val, r, k_const, phi_defs, inst_defs, memo, depth + 1);
                    let old_m = self.at_use(old_m, old_val, ib);
                    self.b.or(g, old_m)
                } else {
                    Bool::TRUE
                }
            }
        } else {
            Bool::TRUE
        };
        memo.insert(val, res);
        res
    }

    /// Reclaims transient BDD nodes between independent check phases by resetting `self.b`
    /// to `base` (which already holds every node referenced by `reach`, `guards`, `when`, and
    /// `joins`) once the table grows substantially.
    fn reset_if_grown(&mut self, base: &Bools) {
        if self.b.node_count() > base.node_count() + 262_144 {
            self.b = base.clone();
        }
    }

    /// Whether `c` depends on any atom born in a walk (allocates zero BDD nodes).
    fn has_walk_atom(&self, c: Bool) -> bool {
        let walks = &self.walk_sets;
        self.b.has_var_where(c, &|i| walks.iter().any(|w| w.get(i).copied().unwrap_or(false)))
    }

    /// `c` with the atoms born in any walk forgotten.
    fn forget_walks(&mut self, c: Bool) -> Bool {
        if c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let walks = &self.walk_sets;
        self.b.forget_where(c, &|i| walks.iter().any(|w| w.get(i).copied().unwrap_or(false)))
    }

    fn or(&mut self, a: Bool, c: Bool) -> Bool {
        self.b.or(a, c)
    }

    fn and(&mut self, a: Bool, c: Bool) -> Bool {
        self.b.and(a, c)
    }

    fn not(&mut self, a: Bool) -> Bool {
        self.b.not(a)
    }

    /// What holds in a lane that leaves block `q` over its taken edge (`taken`) or the other.
    fn edge(&mut self, q: usize, taken: bool) -> Bool {
        match (self.when[q], self.p.blocks[q].exit) {
            (Some(w), Exit::Branch { taken: t, not_taken: nt }) if t != nt => {
                if taken {
                    w
                } else {
                    self.b.not(w)
                }
            }
            _ => Bool::TRUE,
        }
    }

    /// `c` with the atoms born in the loops of `headers` forgotten.
    fn forget_loops(&mut self, c: Bool, headers: &[usize]) -> Bool {
        if headers.is_empty() || c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let loops = &self.loops;
        let inside = |h: &usize, i: usize| loops.get(h).is_some_and(|set| set.get(i).copied().unwrap_or(false));
        self.b.forget_where(c, &|i| headers.iter().any(|h| inside(h, i)))
    }

    /// `c` with the atoms born in site `k`'s walk, and in the loops of `headers`, forgotten.
    fn forget_walk(&mut self, c: Bool, k: usize, headers: &[usize]) -> Bool {
        if c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let (loops, walk) = (&self.loops, &self.walk_sets[k]);
        let inside = |h: &usize, i: usize| loops.get(h).is_some_and(|set| set.get(i).copied().unwrap_or(false));
        self.b.forget_where(c, &|i| walk.get(i).copied().unwrap_or(false) || headers.iter().any(|h| inside(h, i)))
    }

    /// The headers of the loops holding `from` or `also` and not `to`.
    fn left(&self, from: usize, also: Option<usize>, to: usize) -> Vec<usize> {
        let mut hs: Vec<usize> = self.within[from].iter().chain(also.map_or(&[][..], |d| &self.within[d][..])).copied().collect();
        hs.retain(|h| !self.within[to].contains(h));
        hs.sort_unstable();
        hs.dedup();
        hs
    }

    /// Backwards over the edge into block `s` from its `n`-th predecessor, without
    /// intersecting with the edge's per-lane condition (for cross-lane reads that may
    /// inspect lanes inactive on the edge): composes joined masks and forgets loop-born
    /// atoms when crossing a loop boundary.
    fn carry_back_no_edge(&mut self, c: Bool, s: usize, n: usize) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, _) = self.incoming[s][n];
        if self.index[s] <= self.index[q] {
            // back to the previous pass
            self.forget_loops(c, &[s])
        } else {
            // A mask joined at `s` is, in a lane that comes from `q`, the one `q` brings.
            let mut c = c;
            for k in 0..self.joins[s].len() {
                let (var, f) = (self.joins[s][k].0, self.joins[s][k].1[n]);
                c = self.b.compose(c, var, f);
            }
            // into a loop's first pass from before it
            if self.loops.contains_key(&s) { self.forget_loops(c, &[s]) } else { c }
        }
    }

    /// Backwards over the edge into block `s` from its `n`-th predecessor for a cross-lane
    /// read (`ANYWHERE`): composes joined masks, forgets loop-born atoms across loop
    /// boundaries, and intersects with the edge condition ONLY when the branch edge proves
    /// that condition holds in every lane of the wave (a zero-mask branch: `execz`/`vccz`
    /// taken, or `execnz`/`vccnz` not taken).
    fn carry_back_anywhere(&mut self, c: Bool, s: usize, n: usize) -> Bool {
        let c = self.carry_back_no_edge(c, s, n);
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        let universal_zero = self.p.blocks[q].insts.last().is_some_and(|i| match i.name() {
            "s_cbranch_execz" | "s_cbranch_vccz" => taken,
            "s_cbranch_execnz" | "s_cbranch_vccnz" => !taken,
            _ => false,
        });
        if universal_zero {
            let e = self.edge(q, taken);
            self.b.and(c, e)
        } else {
            c
        }
    }

    /// Backwards over the edge into block `s` from its `n`-th predecessor: of the lanes at
    /// that predecessor's end, those that go to `s` and for which `c` then holds at `s`.
    fn carry_back(&mut self, c: Bool, s: usize, n: usize) -> Bool {
        let c = self.carry_back_no_edge(c, s, n);
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        let e = self.edge(q, taken);
        self.b.and(c, e)
    }

    /// Forwards over the same edge: of the lanes at the predecessor's end in which `c` holds
    /// (about a value defined in block `d`), those that arrive at `s` over it.
    fn carry_fwd(&mut self, c: Bool, s: usize, n: usize, d: Option<usize>) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        // Out of a walk, which the query replaces: what the walk's code says is gone.
        if let Some(k) = self.walk_of[q].filter(|&k| self.walk_of[s] != Some(k)) {
            let out = self.left(q, d, s);
            return self.forget_walk(c, k, &out);
        }
        let e = self.edge(q, taken);
        let c = self.b.and(c, e);
        let reach = self.reach[q];
        let c = self.b.and(c, reach);
        if self.index[s] <= self.index[q] {
            // into the next pass
            return self.forget_loops(c, &[s]);
        }
        let out = self.left(q, d, s);
        let mut c = self.forget_loops(c, &out);
        for k in 0..self.joins[s].len() {
            let (var, f) = (self.joins[s][k].0, self.joins[s][k].1[n]);
            let differ = self.b.xor(var, f);
            let same = self.b.not(differ);
            c = self.b.and(c, same);
        }
        c
    }

    /// `c`, which says in which lanes value `v` is so, where block `u` reads `v`: out of the
    /// loops holding its definition and not `u`.
    fn at_use(&mut self, c: Bool, v: Value, u: usize) -> Bool {
        match self.defs.get(&v) {
            Some(&d) if c != Bool::FALSE => {
                let out = self.left(d, None, u);
                self.forget_loops(c, &out)
            }
            _ => c,
        }
    }

    /// Whether some lane can run instruction `i` of block `blk` with `c` holding.
    fn runs(&mut self, blk: usize, i: usize, c: Bool) -> bool {
        if c == Bool::FALSE {
            return false;
        }
        let mut all = vec![(self.reach[blk], true), (c, true)];
        all.extend(self.guards[blk][i].map(|g| (g, true)));
        self.b.meet(&all)
    }

    /// The lanes in which what `inst` writes to `r` (block `blk`, index `i`) carries what
    /// `of` follows, where its new value carries it in `new`: a vector write under a guard is
    /// a choice per lane, the new value in the guard's lanes and the old one in the others;
    /// a write that keeps part of the old value or adds into it ([`old_reads`]) carries the
    /// old value in every lane. Only lanes that reach the block hold what it writes.
    fn written(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, i: usize, r: Reg, new: Bool) -> Bool {
        let old = |s: &mut Self| match inst.read(r).and_then(|v| of.get(&v).map(|&c| (v, c))) {
            Some((v, c)) => s.at_use(c, v, blk),
            None => Bool::FALSE,
        };
        let c = match self.guards[blk][i] {
            _ if old_reads(inst).contains(&r) => {
                let old = old(self);
                self.b.or(new, old)
            }
            Some(g) if matches!(r, Reg::V(_)) => {
                let old = old(self);
                let ran = self.b.and(g, new);
                let ng = self.b.not(g);
                let kept = self.b.and(ng, old);
                self.b.or(ran, kept)
            }
            _ => new,
        };
        let reach = self.reach[blk];
        self.b.and(c, reach)
    }

    /// The lanes in which the registers `data` that `inst` (in block `blk`) reads carry what
    /// `of` follows. An instruction that reads other lanes' registers carries it in every
    /// lane if any lane's does.
    fn sources(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, data: &[Reg]) -> Bool {
        let mut c = Bool::FALSE;
        for &(r, v) in &inst.reads {
            if let Some(&x) = of.get(&v).filter(|_| data.contains(&r)) {
                let x = self.at_use(x, v, blk);
                c = self.b.or(c, x);
            }
        }
        if c != Bool::FALSE && other_lanes(inst, &self.own) { Bool::TRUE } else { c }
    }

    /// The registers among `operands` through which `inst` (in block `blk`) reads a value
    /// `of` gives, each with the lanes in which it does: the lanes `of` gives where `inst`
    /// reads its own lane's register, every lane where it reads other lanes' (a read
    /// across lanes is a read in any lane).
    fn used(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, operands: &[Reg]) -> Vec<(Reg, Bool)> {
        let anywhere = other_lanes(inst, &self.own);
        let mut out = Vec::new();
        for &(r, v) in inst.reads.iter().filter(|(r, _)| operands.contains(r)) {
            if let Some(&c) = of.get(&v).filter(|&&c| c != Bool::FALSE) {
                out.push((r, if anywhere { Bool::TRUE } else { self.at_use(c, v, blk) }));
            }
        }
        out
    }

    /// The lanes in which phi `ph` of block `blk` carries what `of` follows.
    fn phi(&mut self, of: &HashMap<Value, Bool>, blk: usize, ph: &crate::ir::Phi) -> Bool {
        self.phi_with(of, blk, ph, |_| true)
    }

    fn phi_with(
        &mut self,
        of: &HashMap<Value, Bool>,
        blk: usize,
        ph: &crate::ir::Phi,
        keep_pred: impl Fn(usize) -> bool,
    ) -> Bool {
        let mut c = Bool::FALSE;
        for (n, a) in ph.args.iter().enumerate() {
            if !keep_pred(self.incoming[blk][n].0) {
                continue;
            }
            if let Some(&x) = of.get(a) {
                let d = self.defs.get(a).copied();
                let x = self.carry_fwd(x, blk, n, d);
                c = self.b.or(c, x);
            }
        }
        c
    }
}

/// Whether `inst` reads other lanes' registers: a cross-lane read (`v_readlane`, a first-lane
/// read other than a proven per-lane resource loop's, which the lowering makes the lane's
/// own), DPP, a lane permute.
fn other_lanes(inst: &Inst, own: &HashSet<Value>) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.starts_with("v_readlane")
                || name.starts_with("v_permlane")
                || name.starts_with("v_readfirstlane") && !inst.writes.iter().any(|w| own.contains(&w.1))
        }
        Fields::Ds { .. } => matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"),
        _ => false,
    }
}

/// `of` with the lanes `c` added to value `v`'s; whether that changed it.
fn raise(lanes: &mut Lanes, of: &mut HashMap<Value, Bool>, v: Value, c: Bool) -> bool {
    if c == Bool::FALSE {
        return false;
    }
    let old = of.get(&v).copied().unwrap_or(Bool::FALSE);
    let new = lanes.or(old, c);
    if new == old {
        return false;
    }
    of.insert(v, new);
    true
}

/// `r` read in block `at` in the lanes `c`, added to `live`.
fn add_read(lanes: &mut Lanes, live: &mut Live, r: Reg, at: usize, c: Bool) {
    if c == Bool::FALSE {
        return;
    }
    let e = live.entry(r).or_default().entry(at).or_insert(Bool::FALSE);
    *e = lanes.or(*e, c);
}

/// Detects small constant-counted scalar loops whose body unconditionally overwrites a
/// tracked VGPR `v_r` via a self-preserving `v_cndmask_b32 v_r, v_r, _, s_mask` on at least
/// one iteration (`s_mask = s_cselect exec, 0` on `s_cmp_eq_u32 counter, target` for a
/// visited counter value) without ever reading `v_r` elsewhere in the loop. Along entry
/// edges into the loop header, such VGPRs are dead (their pre-loop value can never be
/// observed). Returns `header -> (loop_blocks, killed_regs)`.
fn counted_loop_kills(
    p: &Program,
    lanes: &mut Lanes,
    track: Option<&HashSet<Reg>>,
) -> HashMap<usize, (Vec<bool>, HashSet<Reg>)> {
    let mut out: HashMap<usize, (Vec<bool>, HashSet<Reg>)> = HashMap::new();
    if track.is_some_and(HashSet::is_empty) {
        return out;
    }
    let n = p.blocks.len();
    let rpo = crate::ir::reverse_postorder(&p.blocks);
    let mut reached = vec![false; n];
    for &b in &rpo {
        reached[b] = true;
    }
    let mut dom = vec![vec![true; n]; n];
    if n == 0 {
        return out;
    }
    dom[0] = vec![false; n];
    dom[0][0] = true;
    for b in 0..n {
        if !reached[b] {
            dom[b] = vec![false; n];
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo {
            if b == 0 {
                continue;
            }
            let mut next: Option<Vec<bool>> = None;
            for &pred in &p.blocks[b].preds {
                if !reached[pred] {
                    continue;
                }
                next = Some(match next {
                    None => dom[pred].clone(),
                    Some(mut cur) => {
                        for (c, &d) in cur.iter_mut().zip(&dom[pred]) {
                            *c &= d;
                        }
                        cur
                    }
                });
            }
            let mut next = next.unwrap_or_else(|| vec![false; n]);
            next[b] = true;
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
    }
    let mut inst_def: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut phi_def: HashMap<Value, (usize, usize)> = HashMap::new();
    for &b in &rpo {
        for (pi, ph) in p.blocks[b].phis.iter().enumerate() {
            phi_def.insert(ph.value, (b, pi));
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                inst_def.insert(v, (b, i));
            }
        }
    }
    let scalar_val_const = |v: Value| -> Option<u32> {
        let &(b, i) = inst_def.get(&v)?;
        let inst = &p.blocks[b].insts[i];
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match inst.name() {
            "s_mov_b32" => src.first().and_then(constant),
            "s_movk_i32" => imm.map(|k| (k as i16) as i32 as u32),
            _ => None,
        }
    };
    let scalar_eq_const = |inst: &Inst| -> Option<(Value, u32)> {
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), &src[..]) {
            ("s_cmp_eq_u32" | "s_cmp_eq_i32", [Operand::Scalar { code, .. }, b]) => {
                Some((inst.read(Reg::S(*code))?, constant(b)?))
            }
            ("s_cmp_eq_u32" | "s_cmp_eq_i32", [a, Operand::Scalar { code, .. }]) => {
                Some((inst.read(Reg::S(*code))?, constant(a)?))
            }
            ("s_cmpk_eq_u32" | "s_cmpk_eq_i32", [Operand::Scalar { code, .. }]) => {
                Some((inst.read(Reg::S(*code))?, ((*imm)?) as i16 as i32 as u32))
            }
            _ => None,
        }
    };
    let scalar_add_const = |inst: &Inst| -> Option<(Value, u32)> {
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), &src[..]) {
            ("s_add_i32" | "s_add_u32", [Operand::Scalar { code, .. }, b]) => {
                Some((inst.read(Reg::S(*code))?, constant(b)?))
            }
            ("s_add_i32" | "s_add_u32", [a, Operand::Scalar { code, .. }]) => {
                Some((inst.read(Reg::S(*code))?, constant(a)?))
            }
            ("s_addk_i32", [Operand::Scalar { code, .. }]) => {
                Some((inst.read(Reg::S(*code))?, ((*imm)?) as i16 as i32 as u32))
            }
            _ => None,
        }
    };

    for &h in &rpo {
        let latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&pred| reached[pred] && dom[pred][h])
            .collect();
        if latches.len() != 1 {
            continue;
        }
        let latch = latches[0];
        let Exit::Branch { taken, not_taken } = p.blocks[latch].exit else {
            continue;
        };
        let Some(br) = p.blocks[latch].insts.last() else { continue };
        let exit_on_scc1 = match (br.name(), taken == h, not_taken == h) {
            ("s_cbranch_scc0", true, false) => true,
            ("s_cbranch_scc1", false, true) => true,
            _ => continue,
        };
        if !exit_on_scc1 {
            continue;
        }
        let Some(scc_val) = br.read(Reg::Scc) else { continue };
        let Some(&(cb, ci)) = inst_def.get(&scc_val) else { continue };
        if cb != latch {
            continue;
        }
        let Some((mut cur_v, c_end)) = scalar_eq_const(&p.blocks[cb].insts[ci]) else {
            continue;
        };
        // Collect natural loop blocks.
        let mut in_loop = vec![false; n];
        in_loop[h] = true;
        let mut stack = Vec::new();
        if !in_loop[latch] {
            in_loop[latch] = true;
            stack.push(latch);
        }
        while let Some(u) = stack.pop() {
            for &pred in &p.blocks[u].preds {
                if reached[pred] && !in_loop[pred] {
                    in_loop[pred] = true;
                    stack.push(pred);
                }
            }
        }
        // Single-exit check: no block inside the loop other than `latch` may exit the loop.
        let single_exit = (0..n)
            .filter(|&b| in_loop[b] && b != latch)
            .all(|b| p.blocks[b].exit.successors().iter().all(|&s| in_loop[s]));
        if !single_exit {
            continue;
        }
        // Trace `cur_v` back through 1..=4 constant scalar additions to a phi at `h`.
        let mut step = 0u32;
        let mut phi_val = None;
        for _ in 0..4 {
            if let Some(&(pb, _)) = phi_def.get(&cur_v)
                && pb == h
            {
                phi_val = Some(cur_v);
                break;
            }
            let Some(&(ab, ai)) = inst_def.get(&cur_v) else { break };
            if !in_loop[ab] {
                break;
            }
            let Some((prev, d)) = scalar_add_const(&p.blocks[ab].insts[ai]) else {
                break;
            };
            step = match step.checked_add(d) {
                Some(s) => s,
                None => break,
            };
            cur_v = prev;
        }
        let Some(phi_val) = phi_val else { continue };
        let Some(&(_, phi_idx)) = phi_def.get(&phi_val) else { continue };
        let ph = &p.blocks[h].phis[phi_idx];
        let mut c0: Option<u32> = None;
        let mut ok_phi = true;
        for (&pred, &arg) in p.blocks[h].preds.iter().zip(&ph.args) {
            if pred == latch {
                if arg != scalar_eq_const(&p.blocks[cb].insts[ci]).expect("checked").0 {
                    ok_phi = false;
                    break;
                }
            } else if !in_loop[pred] {
                match scalar_val_const(arg) {
                    Some(k) if c0.is_none_or(|prev| prev == k) => c0 = Some(k),
                    _ => {
                        ok_phi = false;
                        break;
                    }
                }
            } else {
                ok_phi = false;
                break;
            }
        }
        let Some(c0) = c0.filter(|_| ok_phi) else { continue };
        if step == 0 || c_end <= c0 || !(c_end - c0).is_multiple_of(step) {
            continue;
        }
        let iters = (c_end - c0) / step;
        if iters == 0 || iters > 32 {
            continue;
        }
        // Build `affine`: SSA value -> `delta` where `val = phi + delta` in every iteration.
        let mut affine: HashMap<Value, u32> = HashMap::new();
        affine.insert(phi_val, 0);
        for &b in &rpo {
            if !in_loop[b] {
                continue;
            }
            for inst in &p.blocks[b].insts {
                if let Some((src_v, d)) = scalar_add_const(inst)
                    && let Some(&base_d) = affine.get(&src_v)
                    && let Some(sum_d) = base_d.checked_add(d)
                    && let Some(&(_, wv)) = inst.writes.first()
                {
                    affine.insert(wv, sum_d);
                }
            }
        }
        let is_visited = |delta: u32, target: u32| -> bool {
            let Some(start) = c0.checked_add(delta) else { return false };
            target >= start && (target - start).is_multiple_of(step) && (target - start) / step < iters
        };
        let reach_h = lanes.reach[h];
        let mut scc_hit: HashSet<Value> = HashSet::new();
        let mut mask_hit: HashSet<Value> = HashSet::new();
        for &b in &rpo {
            if !in_loop[b] || !dom[latch][b] {
                continue;
            }
            let full_exec_block = lanes.b.implies(reach_h, lanes.reach[b]);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if let Some((src_v, target)) = scalar_eq_const(inst)
                    && let Some(&delta) = affine.get(&src_v)
                    && is_visited(delta, target)
                    && let Some(scc_w) = inst.write(Reg::Scc)
                {
                    scc_hit.insert(scc_w);
                }
                if full_exec_block
                    && matches!(inst.name(), "s_cselect_b32" | "s_cselect_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && matches!(src.first(), Some(&Operand::Scalar { code, .. }) if code == EXEC)
                    && src.get(1).and_then(constant) == Some(0)
                    && inst.read(Reg::Scc).is_some_and(|sv| scc_hit.contains(&sv))
                    && lanes.guards[b][i].is_none()
                    && let Some(&(_, mv)) = inst.writes.first()
                {
                    mask_hit.insert(mv);
                }
            }
        }
        if mask_hit.is_empty() {
            continue;
        }
        // Build exact use lists (instruction reads and phi args) across the program for values
        // defined inside this loop, so we can trace each header VGPR phi along a single-use
        // `v_cndmask_b32` chain back to its latch value without any pre-loop value escaping.
        let mut inst_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for &b in &rpo {
            for (pi, ph) in p.blocks[b].phis.iter().enumerate() {
                for &a in &ph.args {
                    phi_uses.entry(a).or_default().push((b, pi));
                }
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let mut seen_v: HashSet<Value> = HashSet::new();
                for &(_, v) in &inst.reads {
                    if seen_v.insert(v) {
                        inst_uses.entry(v).or_default().push((b, i));
                    }
                }
            }
        }
        let latch_pred_idx = p.blocks[h].preds.iter().position(|&pred| pred == latch);
        let Some(latch_pred_idx) = latch_pred_idx else { continue };
        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        let mut killed_regs: HashSet<Reg> = HashSet::new();
        for (pi, ph) in p.blocks[h].phis.iter().enumerate() {
            if !matches!(ph.reg, Reg::V(_)) || track.is_some_and(|t| !t.contains(&ph.reg)) {
                continue;
            }
            let back_v = ph.args[latch_pred_idx];
            if back_v == ph.value {
                continue;
            }
            // Forward RPO dataflow over `in_loop`: `state[v] = (killed, live_lanes)` where
            // `live_lanes` are the lanes in which `v` may still carry the loop-carried value
            // from `ph.value`, and `killed == true` means that value is guaranteed overwritten
            // on the hit iteration.
            let mut state: HashMap<Value, (bool, Bool)> = HashMap::new();
            state.insert(ph.value, (false, Bool::TRUE));
            let mut escaped = false;
            'blocks: for &b in &rpo {
                if !in_loop[b] {
                    continue;
                }
                if b != h {
                    let has_back = p.blocks[b].preds.iter().any(|&pred| in_loop[pred] && rpo_pos[pred] >= rpo_pos[b]);
                    for p2 in &p.blocks[b].phis {
                        if !p2.args.iter().any(|a| state.contains_key(a)) {
                            continue;
                        }
                        if has_back {
                            escaped = true;
                            break 'blocks;
                        }
                        let mut k = true;
                        let mut merged = Bool::FALSE;
                        for &a in &p2.args {
                            if let Some(&(ak, al)) = state.get(&a) {
                                k &= ak;
                                merged = lanes.or(merged, al);
                            }
                        }
                        if merged != Bool::FALSE {
                            state.insert(p2.value, (k, merged));
                        }
                    }
                }
                for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                    if !inst.reads.iter().any(|&(_, v)| state.contains_key(&v)) {
                        continue;
                    }
                    let op_reads = crate::ir::operand_reads(p, inst);
                    let run_lanes = match lanes.guards[b][i] {
                        Some(g) => lanes.and(lanes.reach[b], g),
                        None => lanes.reach[b],
                    };
                    let live_op_read = |lanes: &mut Lanes, v: Value| -> Option<(bool, Bool)> {
                        let &(vk, vl) = state.get(&v)?;
                        (lanes.and(run_lanes, vl) != Bool::FALSE).then_some((vk, vl))
                    };
                    let has_explicit_state_read = inst
                        .reads
                        .iter()
                        .any(|&(r, v)| op_reads.contains(&r) && live_op_read(lanes, v).is_some());
                    if !has_explicit_state_read {
                        // Only implicit old-value read(s) of overwritten VGPR destination(s)
                        // (e.g. a temporary register reused under `v_cmpx` and later killed).
                        for &(w_reg, w_val) in &inst.writes {
                            if !matches!(w_reg, Reg::V(_)) {
                                continue;
                            }
                            if let Some(old_v) = inst.read(w_reg)
                                && let Some(&(ok, old_lanes)) = state.get(&old_v)
                            {
                                let rem = match lanes.guards[b][i] {
                                    None => Bool::FALSE,
                                    Some(g) => {
                                        let ng = lanes.not(g);
                                        lanes.and(old_lanes, ng)
                                    }
                                };
                                if rem != Bool::FALSE {
                                    state.insert(w_val, (ok, rem));
                                }
                            }
                        }
                        continue;
                    }
                    let ok_cnd = inst.name() == "v_cndmask_b32"
                        && matches!(&inst.fields, Fields::Valu(v)
                            if v.abs == 0 && v.neg == 0 && v.opsel == 0 && v.sdwa.is_none() && v.dpp.is_none());
                    if !ok_cnd {
                        escaped = true;
                        break 'blocks;
                    }
                    let Fields::Valu(v) = &inst.fields else { unreachable!() };
                    let Some(&(Reg::V(dst_reg), dst_v)) = inst.writes.first() else {
                        escaped = true;
                        break 'blocks;
                    };
                    let Some(&Operand::Vector { reg: src0_reg, dwords: 1 }) = v.src.first() else {
                        escaped = true;
                        break 'blocks;
                    };
                    let Some(v0) = inst.read(Reg::V(src0_reg)) else {
                        escaped = true;
                        break 'blocks;
                    };
                    let Some((k0, l0)) = live_op_read(lanes, v0) else {
                        // A `v_cndmask_b32` reading a live `state` value in `src[1]` or mask leaks it.
                        escaped = true;
                        break 'blocks;
                    };
                    let other_reads_state = v
                        .src
                        .iter()
                        .skip(1)
                        .flat_map(regs_of)
                        .any(|r| inst.read(r).is_some_and(|rv| live_op_read(lanes, rv).is_some()));
                    if other_reads_state {
                        escaped = true;
                        break 'blocks;
                    }
                    let full_exec = dom[latch][b]
                        && lanes.b.implies(reach_h, lanes.reach[b])
                        && lanes.guards[b][i].is_none();
                    let k_out = if full_exec {
                        let hits = matches!(v.src.get(2), Some(&Operand::Scalar { code, .. })
                            if inst.read(Reg::S(code)).is_some_and(|mv| mask_hit.contains(&mv)));
                        k0 || hits
                    } else if dst_reg == src0_reg {
                        k0
                    } else {
                        escaped = true;
                        break 'blocks;
                    };
                    state.insert(dst_v, (k_out, l0));
                }
            }
            if escaped || !matches!(state.get(&back_v), Some(&(true, _))) {
                continue;
            }
            // Ensure no tracked intermediate value escapes outside the loop or to another header phi.
            let leaked = state.keys().any(|&v| {
                let bad_inst = v != back_v
                    && inst_uses
                        .get(&v)
                        .is_some_and(|us| us.iter().any(|&(b, _)| !in_loop[b]));
                let bad_phi = phi_uses.get(&v).is_some_and(|us| {
                    us.iter().any(|&(b, p2)| {
                        if b == h {
                            !(v == back_v && p2 == pi)
                        } else {
                            v != back_v && !in_loop[b]
                        }
                    })
                });
                bad_inst || bad_phi
            });
            if !leaked {
                killed_regs.insert(ph.reg);
            }
        }
        if !killed_regs.is_empty() {
            out.insert(h, (in_loop, killed_regs));
        }
    }
    out
}

/// Registers live into each block as one lane runs the program with each walk (`walks`, with
/// its E, X, site and body in `ends`) a query: E reads the query's inputs and EXEC and goes to
/// the loop head P; P goes to X', which writes the outputs and goes to X, and where the site
/// has a body, to P', which writes the candidate registers and goes to the body's first
/// instruction C; the body's instruction before J goes back to P, and J reads the decision
/// register. Each read that keeps a register live carries the lanes in
/// which it still sees the value (at first the read's guard); a vector write under a guard
/// takes the guard's lanes out of them, and the read goes when none is left; any other write
/// ends it. Carried backwards over an edge, a read keeps the lanes that take the edge
/// ([`Lanes::carry_back`]). A read for which `skip` holds does not count. Each live register
/// comes with its reads ([`may_read`] judges them). Also, per site, what is live at its
/// body's C.
fn lane_live_in(
    p: &Program,
    lanes: &mut Lanes,
    ends: &[End],
    track: &HashSet<Reg>,
    skip: &dyn Fn(&Inst, Reg) -> bool,
) -> Result<(Vec<Live>, Vec<Live>), String> {
    let loop_kills = counted_loop_kills(p, lanes, Some(track));
    let successors = |lanes: &mut Lanes, live: &[Live], b: usize| -> Result<Live, String> {
        let edges = match p.blocks[b].exit {
            Exit::Jump(t) => vec![(t, true)],
            Exit::Branch { taken, not_taken } => vec![(taken, true), (not_taken, false)],
            Exit::End => Vec::new(),
            Exit::Indirect => return Err("live out: an indirect branch".into()),
        };
        let mut now = Live::new();
        for (s, taken) in edges {
            let n = lanes.incoming[s].iter().position(|&e| e == (b, taken)).expect("an edge is an incoming edge");
            let killed = loop_kills.get(&s).filter(|(in_loop, _)| !in_loop[b]).map(|(_, ks)| ks);
            for (r, reads) in &live[s] {
                if killed.is_some_and(|ks| ks.contains(r)) {
                    continue;
                }
                for (&at, &c) in reads {
                    let c = if at == ANYWHERE {
                        lanes.carry_back_anywhere(c, s, n)
                    } else {
                        lanes.carry_back(c, s, n)
                    };
                    add_read(lanes, &mut now, *r, at, c);
                }
            }
        }
        Ok(now)
    };
    let guarded: Vec<bool> = ends.iter().map(|end| entry_guarded(p, &lanes.guards, end.e)).collect();
    // Live at the loop head P of site `k`, as E (from before the loop) and J (over its back
    // edge) see it: what X' and P' leave live, with what the walk's atoms said forgotten.
    let head = |lanes: &mut Lanes, live: &[Live], at_c: &[Live], k: usize| -> Live {
        let end = &ends[k];
        let mut now = live[end.x].clone();
        if !guarded[k] {
            now.retain(|r, _| !end.site.output(*r));
        }
        if end.body.is_some() {
            for (r, reads) in &at_c[k] {
                if guarded[k] || !end.site.candidate(*r) {
                    for (&at, &c) in reads {
                        add_read(lanes, &mut now, *r, at, c);
                    }
                }
            }
        }
        for reads in now.values_mut() {
            for (_, c) in reads.iter_mut() {
                *c = lanes.forget_walk(*c, k, &[]);
            }
        }
        now
    };
    let mut live: Vec<Live> = vec![Default::default(); p.blocks.len()];
    let mut at_c: Vec<Live> = vec![Default::default(); ends.len()];
    let mut changed = true;
    while changed {
        // (past an overflow the conditions are wrong and the loop need not end)
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
        changed = false;
        for b in (0..p.blocks.len()).rev() {
            if let Some(k) = ends.iter().position(|end| end.e == b) {
                let mut now = head(lanes, &live, &at_c, k);
                for r in ends[k].site.inputs() {
                    if track.contains(&r) {
                        add_read(lanes, &mut now, r, b, Bool::TRUE);
                    }
                }
                if track.contains(&Reg::S(EXEC)) {
                    add_read(lanes, &mut now, Reg::S(EXEC), b, Bool::TRUE);
                }
                if p.wave64 && track.contains(&Reg::S(EXEC + 1)) {
                    add_read(lanes, &mut now, Reg::S(EXEC + 1), b, Bool::TRUE);
                }
                if now != live[b] {
                    live[b] = now;
                    changed = true;
                }
                continue;
            }
            if let Some((k, range)) =
                ends.iter().enumerate().find_map(|(k, end)| end.body.as_ref().filter(|r| r.blocks[b]).map(|r| (k, r)))
            {
                let from = if b == range.c.0 { range.c.1 } else { 0 };
                let (to, mut now) = if b == range.j.0 {
                    let mut after = head(lanes, &live, &at_c, k);
                    let decision = ends[k].site.body.as_ref().map_or(0, |body| body.decision);
                    if track.contains(&Reg::V(decision)) {
                        add_read(lanes, &mut after, Reg::V(decision), b, Bool::TRUE);
                    }
                    (range.j.1, after)
                } else {
                    (p.blocks[b].insts.len(), successors(lanes, &live, b)?)
                };
                backward(p, lanes, b, from..to, &mut now, track, skip);
                let into = if b == range.c.0 { &mut at_c[k] } else { &mut live[b] };
                if now != *into {
                    *into = now;
                    changed = true;
                }
                continue;
            }
            if lanes.walk_of[b].is_some() {
                continue;
            }
            let mut now = successors(lanes, &live, b)?;
            backward(p, lanes, b, 0..p.blocks[b].insts.len(), &mut now, track, skip);
            if now != live[b] {
                live[b] = now;
                changed = true;
            }
        }
    }
    Ok((live, at_c))
}

/// [`lane_live_in`] over the instructions `range` of block `b`, from `now` (live after them)
/// to live before them.
fn backward(
    p: &Program,
    lanes: &mut Lanes,
    b: usize,
    range: std::ops::Range<usize>,
    now: &mut Live,
    track: &HashSet<Reg>,
    skip: &dyn Fn(&Inst, Reg) -> bool,
) {
    let block = &p.blocks[b];
    for k in range.rev() {
        let inst = &block.insts[k];
        let guard = lanes.guards[b][k];
        let partial = old_reads(inst);
        for (r, _) in &inst.writes {
            if partial.contains(r) {
                continue;
            }
            let Some(reads) = now.get_mut(r) else { continue };
            match (guard, r) {
                // Vector write: for same-lane reads, only `guard` lanes have their value
                // ended (or all lanes when unguarded); for cross-lane reads (`ANYWHERE`),
                // exactly the lanes executing this instruction (`reach[b] & guard`) have
                // their own register overwritten.
                (Some(g), Reg::V(_)) => {
                    let ng = lanes.not(g);
                    let eff = lanes.and(lanes.reach[b], g);
                    let neff = lanes.not(eff);
                    for (&at, c) in reads.iter_mut() {
                        *c = lanes.and(*c, if at == ANYWHERE { neff } else { ng });
                    }
                    reads.retain(|_, c| *c != Bool::FALSE);
                }
                (None, Reg::V(_)) => {
                    let neff = lanes.not(lanes.reach[b]);
                    reads.retain(|&at, c| {
                        if at == ANYWHERE {
                            *c = lanes.and(*c, neff);
                            *c != Bool::FALSE
                        } else {
                            false
                        }
                    });
                }
                _ => reads.clear(),
            }
            if reads.is_empty() {
                now.remove(r);
            }
        }
        let anywhere = other_lanes(inst, &lanes.own);
        let firstlane = inst.name().starts_with("v_readfirstlane");
        let active_lane = !firstlane && anywhere && active_lane_read(p, b, k, inst);
        for r in reads_of(p, inst) {
            if !track.contains(&r) || skip(inst, r) {
                continue;
            }
            if anywhere && matches!(r, Reg::V(_)) {
                if active_lane {
                    // `v_readlane_b32` indexed by `s_ff1(mask & EXEC)` reads an active lane
                    // under `guard` in block `b`, never an inactive lane.
                    add_read(lanes, now, r, b, guard.unwrap_or(Bool::TRUE));
                } else if firstlane {
                    // `v_readfirstlane` reads a lane executing block `b` (never a lane on
                    // another branch); use `Bool::TRUE` rather than `guard` so a narrowed
                    // or empty EXEC inside `b` still covers every lane reaching `b`.
                    add_read(lanes, now, r, b, Bool::TRUE);
                } else {
                    add_read(lanes, now, r, ANYWHERE, Bool::TRUE);
                }
            } else {
                add_read(lanes, now, r, b, guard.unwrap_or(Bool::TRUE));
            }
        }
    }
}

/// Whether `inst` (at `b, k`) is a `v_readlane_b32` whose lane index comes from
/// `s_ff1_i32_b32`/`s_ff1_i32_b64` of `EXEC` or `mask & EXEC` earlier in the same block `b`
/// with `EXEC` unchanged between that read and `inst` (so the lane read is guaranteed active).
fn active_lane_read(p: &Program, b: usize, k: usize, inst: &Inst) -> bool {
    if inst.name() != "v_readlane_b32" {
        return false;
    }
    let Fields::Valu(v) = &inst.fields else { return false };
    let Some(&Operand::Scalar { code: lane_s, dwords: 1 }) = v.src.get(1) else {
        return false;
    };
    let Some(lane_val) = inst.read(Reg::S(lane_s)) else { return false };
    let block = &p.blocks[b];
    // Find `s_ff1_i32_b32` / `s_ff1_i32_b64` defining `lane_val` in the same block `b`.
    let Some(ff_idx) = block.insts[..k]
        .iter()
        .rposition(|i| i.writes.iter().any(|w| w.1 == lane_val))
    else {
        return false;
    };
    let ff = &block.insts[ff_idx];
    if !matches!(ff.name(), "s_ff1_i32_b32" | "s_ff1_i32_b64") {
        return false;
    }
    // Check EXEC is unmodified from the mask instruction to `k`.
    let exec_untouched = |from: usize| {
        !block.insts[from..k]
            .iter()
            .any(|i| i.write(Reg::S(EXEC)).is_some() || p.wave64 && i.write(Reg::S(EXEC + 1)).is_some())
    };
    if !exec_untouched(ff_idx) {
        return false;
    }
    let Fields::Sop { src, .. } = &ff.fields else { return false };
    let Some(&Operand::Scalar { code: mask_s, .. }) = src.first() else { return false };
    if mask_s == EXEC {
        return true;
    }
    let Some(mask_val) = ff.read(Reg::S(mask_s)) else { return false };
    let Some(and_idx) = block.insts[..ff_idx]
        .iter()
        .rposition(|i| i.writes.iter().any(|w| w.1 == mask_val))
    else {
        return false;
    };
    let and_inst = &block.insts[and_idx];
    if !matches!(and_inst.name(), "s_and_b32" | "s_and_b64") || !exec_untouched(and_idx) {
        return false;
    }
    and_inst.read(Reg::S(EXEC)).is_some()
}

/// Whether one of `reads` may see a value a lane holds when it enters X: some lane can enter
/// X (`x_reach`: what holds there, with what the walk and the loops around X say forgotten)
/// and still hold its X-value at the read (and, for a same-lane read, reach the read's block).
fn may_read(lanes: &mut Lanes, x_reach: Bool, reads: &Reads) -> bool {
    reads.iter().any(|(&at, &c)| {
        if at == ANYWHERE {
            lanes.b.meet(&[(x_reach, true), (c, true)])
        } else {
            let r = lanes.reach[at];
            lanes.b.meet(&[(x_reach, true), (r, true), (c, true)])
        }
    })
}

/// What holds in every lane entering site `k`'s X (block `x`), for [`may_read`].
fn x_reach(lanes: &mut Lanes, k: usize, x: usize) -> Bool {
    let r = lanes.reach[x];
    let around = lanes.within[x].clone();
    lanes.forget_walk(r, k, &around)
}

/// Whether a lane may reach block `e` outside EXEC (the query would then keep its outputs'
/// old values in that lane): the guard of E's first vector instruction, if no instruction
/// before it writes EXEC; otherwise taken as guarded.
fn entry_guarded(p: &Program, guards: &[Vec<Option<Bool>>], e: usize) -> bool {
    for (k, inst) in p.blocks[e].insts.iter().enumerate() {
        if inst.write(Reg::S(EXEC)).is_some()
            || p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some()
            || guards[e][k].is_some()
        {
            return true;
        }
        if !matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) {
            return false;
        }
    }
    true
}

/// The registers whose values an ALU instruction's results carry as data, which the
/// derivation of [`Kept::derive`] follows: its sources, except a compare's (its result is a lane
/// mask) and a select's condition. `None`: not an ALU instruction.
fn data_sources(inst: &Inst) -> Option<Vec<Reg>> {
    let name = inst.name();
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(_) if name.starts_with("v_cmp") => return Some(Vec::new()),
        Fields::Valu(v) if name == "v_cndmask_b32" => &v.src[..v.src.len().min(2)],
        Fields::Valu(v) => &v.src,
        Fields::Sop { .. } if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") => return Some(Vec::new()),
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let mut regs: Vec<Reg> = src.iter().flat_map(regs_of).collect();
    if matches!(name, "s_addc_u32" | "s_subb_u32") {
        regs.push(Reg::Scc);
    }
    Some(regs)
}

/// One step of following `tainted` forward through `block` (phis, then ALU results per
/// [`data_sources`]); whether anything was added.
fn follow(block: &Block, tainted: &mut HashSet<Value>) -> bool {
    let mut changed = false;
    for ph in &block.phis {
        if !tainted.contains(&ph.value) && ph.args.iter().any(|a| tainted.contains(a)) {
            tainted.insert(ph.value);
            changed = true;
        }
    }
    for inst in &block.insts {
        let Some(data) = data_sources(inst) else { continue };
        if inst.reads.iter().any(|(r, v)| data.contains(r) && tainted.contains(v)) {
            for w in &inst.writes {
                changed |= tainted.insert(w.1);
            }
        }
    }
    changed
}

/// The values the view load at `offset` writes (its descriptor's four dwords).
fn view_words(p: &Program, offset: usize) -> Result<HashSet<Value>, String> {
    let (_, view) = inst_at(p, offset).ok_or_else(|| format!("no instruction at the view load {offset:#x}"))?;
    if view.name() != "s_load_dwordx4" {
        return Err(format!("the view load at {offset:#x} is not s_load_dwordx4"));
    }
    Ok(view.writes.iter().map(|w| w.1).collect())
}

/// A listed load: of a structure's root, or of a field of the committed hit
/// (after X) or of the candidate (inside a body).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Listed {
    Root,
    Committed(Field),
    Candidate(Field),
}

impl Listed {
    fn field(self) -> Option<Field> {
        match self {
            Listed::Root => None,
            Listed::Committed(f) | Listed::Candidate(f) => Some(f),
        }
    }
}

/// The listed loads of a program's sites: (offset, site, what).
fn listed_loads(sites: &[Site]) -> Vec<(usize, usize, Listed)> {
    let mut out = Vec::new();
    for (k, site) in sites.iter().enumerate() {
        out.extend(site.roots.iter().map(|&o| (o, k, Listed::Root)));
        out.extend(site.loads.iter().map(|&(o, f)| (o, k, Listed::Committed(f))));
        if let Some(body) = &site.body {
            out.extend(body.loads.iter().map(|&(o, f)| (o, k, Listed::Candidate(f))));
        }
    }
    out
}

/// The value of an integer constant operand.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

/// The code a substitution keeps, for following values through it: everything outside the
/// walks, and the bodies; each walk taken as its query.
struct Kept<'a> {
    p: &'a Program,
    sites: &'a [Site],
    walks: &'a [Vec<bool>],
    ranges: &'a [Option<Range>],
    order: Vec<usize>,
    loop_kills: HashMap<usize, (Vec<bool>, HashSet<Reg>)>,
}

impl Kept<'_> {
    fn inst(&self, b: usize, i: usize) -> bool {
        !self.walks.iter().any(|w| w[b]) || self.ranges.iter().flatten().any(|r| r.contains(b, i))
    }

    fn phis(&self, b: usize) -> bool {
        !self.walks.iter().any(|w| w[b]) || self.ranges.iter().flatten().any(|r| r.phis(b))
    }

    /// The kept instructions, with block and index.
    fn insts(&self) -> impl Iterator<Item = (usize, usize, &Inst)> + '_ {
        self.order.iter().flat_map(move |&b| {
            self.p.blocks[b].insts.iter().enumerate().filter(move |(i, _)| self.inst(b, *i)).map(move |(i, inst)| (b, i, inst))
        })
    }

    /// The values a walk, taken as its query, passes on: each value entering E (from outside
    /// the walk) in a register the query does not write reaches every write of that register
    /// in the walk, and so does, where the site has a body, the value the body leaves in it at
    /// J (the query's loop takes it round to the next pass and to X). A candidate register is
    /// not passed on: the query writes it before each pass of the body, which reads the
    /// candidate there, and check 4 finds that nothing reads it after X. With each value, the
    /// lanes in which a value it passes on carries what `of` follows.
    fn through(&self, lanes: &mut Lanes, of: &HashMap<Value, Bool>) -> Vec<(Value, Bool)> {
        let mut out = Vec::new();
        for (k, (site, w)) in self.sites.iter().zip(self.walks).enumerate() {
            let Some(e) = block_at(self.p, site.entry) else { continue };
            let block = &self.p.blocks[e];
            for ph in &block.phis {
                if !site.meaning(ph.reg).is_none_or(Meaning::reads_entry) || site.candidate(ph.reg) {
                    continue;
                }
                let mut c = Bool::FALSE;
                for (n, (q, a)) in block.preds.iter().zip(&ph.args).enumerate() {
                    if let Some(&x) = of.get(a).filter(|_| !w[*q]) {
                        let d = lanes.defs.get(a).copied();
                        let x = lanes.carry_fwd(x, e, n, d);
                        c = lanes.or(c, x);
                    }
                }
                // (round the query's loop from J: what the body's pass said is gone)
                if let Some(range) = &self.ranges[k]
                    && let Some(v) = body_value_at_j(self.p, range, ph.reg)
                    && let Some(&x) = of.get(&v)
                {
                    let x = lanes.forget_walk(x, k, &[]);
                    c = lanes.or(c, x);
                }
                if c == Bool::FALSE {
                    continue;
                }
                // (the walk's own values: a body's are its code's, which is kept)
                for (b, wb) in self.p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
                    if !self.phis(b) {
                        out.extend(wb.phis.iter().filter(|q| q.reg == ph.reg).map(|q| (q.value, c)));
                    }
                    let walk = wb.insts.iter().enumerate().filter(|(i, _)| !self.inst(b, *i));
                    out.extend(walk.filter_map(|(_, i)| i.write(ph.reg)).map(|v| (v, c)));
                }
            }
        }
        out
    }

    /// The lanes in which phi `ph` of block `b` carries what `of` follows, omitting pre-loop
    /// entry edges for registers proven overwritten on every lane by [`counted_loop_kills`].
    fn phi(&self, lanes: &mut Lanes, of: &HashMap<Value, Bool>, b: usize, ph: &crate::ir::Phi) -> Bool {
        match self.loop_kills.get(&b).filter(|(_, ks)| ks.contains(&ph.reg)) {
            Some((in_loop, _)) => lanes.phi_with(of, b, ph, |pred| in_loop[pred]),
            None => lanes.phi(of, b, ph),
        }
    }

    /// The lanes in which each value of the kept code derives from `seeds`,
    /// followed forward until nothing changes: through phis (over each edge, the lanes
    /// that take it), the data operands of ALU instructions ([`data_sources`]), the old value
    /// of a vector register written under a guard (in the lanes outside the guard,
    /// [`Lanes::written`]) and the walks ([`Self::through`]). Each condition errs toward
    /// "derived": it is the union of what every way to the value gives.
    fn derive(&self, lanes: &mut Lanes, seeds: &HashSet<Value>) -> HashMap<Value, Bool> {
        let mut of: HashMap<Value, Bool> = seeds.iter().map(|&v| (v, Bool::TRUE)).collect();
        let mut changed = true;
        // (past an overflow the conditions are wrong and the loop need not end: the caller
        // fails on it)
        while changed && !lanes.b.overflowed() {
            changed = false;
            for &b in &self.order {
                let block = &self.p.blocks[b];
                if self.phis(b) {
                    for ph in &block.phis {
                        let c = self.phi(lanes, &of, b, ph);
                        changed |= raise(lanes, &mut of, ph.value, c);
                    }
                }
                for (i, inst) in block.insts.iter().enumerate().filter(|(i, _)| self.inst(b, *i)) {
                    let new = match data_sources(inst) {
                        Some(data) => lanes.sources(&of, inst, b, &data),
                        None => Bool::FALSE,
                    };
                    for &(r, w) in &inst.writes {
                        let c = lanes.written(&of, inst, b, i, r, new);
                        changed |= raise(lanes, &mut of, w, c);
                    }
                }
            }
            for (v, c) in self.through(lanes, &of) {
                changed |= raise(lanes, &mut of, v, c);
            }
        }
        of
    }

    /// Whether `inst` (block `b`, index `i`) reads as an operand a value `of` gives (a
    /// load's old destination value is not its address; its address register may be its
    /// destination), where some lane can run it so: in the lanes `of` gives, or in any lane
    /// for an instruction that reads other lanes' registers.
    fn reads(&self, lanes: &mut Lanes, of: &HashMap<Value, Bool>, b: usize, i: usize) -> bool {
        let inst = &self.p.blocks[b].insts[i];
        let operands = crate::ir::operand_reads(self.p, inst);
        let c = lanes.used(of, inst, b, &operands).iter().fold(Bool::FALSE, |u, &(_, c)| lanes.or(u, c));
        lanes.runs(b, i, c)
    }
}

/// The value register `r` holds at a body's J where the body wrote it on the way from C
/// (the value of a write or of a phi of the body's); `None` where it holds what entered C.
/// (A block without a phi of `r` has the same value of it from each predecessor.)
fn body_value_at_j(p: &Program, range: &Range, r: Reg) -> Option<Value> {
    let (mut b, mut end) = range.j;
    for _ in 0..p.blocks.len() {
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        if let Some(v) = p.blocks[b].insts[from..end.max(from)].iter().rev().find_map(|i| i.write(r)) {
            return Some(v);
        }
        if !range.phis(b) {
            return None;
        }
        if let Some(ph) = p.blocks[b].phis.iter().find(|ph| ph.reg == r) {
            return Some(ph.value);
        }
        b = *p.blocks[b].preds.first()?;
        end = p.blocks[b].insts.len();
    }
    None
}

/// The values the part of a walk outside its body writes to the registers `regs`.
fn walk_values(p: &Program, w: &[bool], body: Option<&Range>, regs: &[Reg]) -> HashSet<Value> {
    let mut out = HashSet::new();
    let ours = |r: Reg| regs.contains(&r);
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if body.is_none_or(|r| !r.phis(b)) {
            out.extend(block.phis.iter().filter(|ph| ours(ph.reg)).map(|ph| ph.value));
        }
        for (_, inst) in block.insts.iter().enumerate().filter(|(i, _)| body.is_none_or(|r| !r.contains(b, *i))) {
            out.extend(inst.writes.iter().filter(|w| ours(w.0)).map(|w| w.1));
        }
    }
    out
}

/// Whether `inst` reads one of `values` as an operand (a load's old destination value is
/// not its address; its address register may be its destination).
fn reads_any(p: &Program, inst: &Inst, values: &HashSet<Value>) -> bool {
    let operands = crate::ir::operand_reads(p, inst);
    inst.reads.iter().any(|&(r, v)| values.contains(&v) && operands.contains(&r))
}

/// The checks of the structure's memory:
/// - each site's walk starts from its listed view: in the 64-bit form the node test's node
///   address, in the 32-bit form its descriptor's base, derives from the view load's words;
/// - every memory access in the code kept (outside the walks, and the bodies) whose
///   address derives from a structure view, a node pointer a walk leaves, a candidate's node
///   pointer or a loaded base is a listed load: a root load, a `global_load_dword` or
///   `s_load_dword` outside the walks whose address comes from its own site's view; a
///   committed field load, a `global_load_dword` outside the walks whose address comes from
///   the committed pointers of its site or pair; a candidate field load, a
///   `global_load_dword` in its site's body whose address comes from the candidate's
///   pointers;
/// - a node pointer's value is read only by the committed-status test (the pointer itself,
///   not a value made from it), by address arithmetic, and by compares whose results only
///   choose between values (the condition of a select): what derives from it ends in
///   listed loads' addresses;
/// - a field load whose value has bits the query does not give ([`Field::unknown`]) is used
///   only by an AND with a constant, a right shift by a constant or a bit-field extract of
///   constants that drops them.
///
/// Derives: through phis and the data operands of ALU instructions (a compare's result and
/// a select's condition carry nothing), and a walk, taken as its query, passes on what
/// enters E in a register it does not give as an output.
fn memory_check(
    sites: &[Site],
    p: &Program,
    lanes: &mut Lanes,
    base_b: &Bools,
    walks: &[Vec<bool>],
    ranges: &[Option<Range>],
) -> Result<(), String> {
    let inside = |b: usize| walks.iter().any(|w| w[b]);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let loop_kills = counted_loop_kills(p, lanes, None);
    let kept = Kept { p, sites, walks, ranges, order: order.clone(), loop_kills };
    // The view each walk starts from.
    let mut views: Vec<HashSet<Value>> = Vec::new();
    for site in sites {
        let words = view_words(p, site.view)?;
        let mut from = words.clone();
        while order.iter().fold(false, |c, &b| follow(&p.blocks[b], &mut from) | c) {}
        let (_, test) = inst_at(p, site.test).expect("checked in check_site");
        let feeds = match (&test.fields, site.bottom) {
            (Fields::Image { addr, .. }, None) => {
                addr.iter().flat_map(regs_of).take(2).any(|r| test.read(r).is_some_and(|v| from.contains(&v)))
            }
            (Fields::Image { rsrc, .. }, Some(_)) => {
                regs_of(rsrc).first().is_some_and(|&r| test.read(r).is_some_and(|v| from.contains(&v)))
            }
            _ => false,
        };
        if !feeds {
            return Err(format!(
                "the node test at {:#x} does not take its nodes from the view loaded at {:#x}",
                site.test, site.view
            ));
        }
        views.push(words);
    }
    // The listed loads, each where and what it must be.
    let mut at: HashMap<usize, (usize, Listed, usize, usize)> = HashMap::new();
    for (o, k, what) in listed_loads(sites) {
        let (b, i) = unique_inst(p, o).ok_or_else(|| format!("no single instruction at the listed load {o:#x}"))?;
        let load = &p.blocks[b].insts[i];
        let (ok, expected_dwords) = match what {
            Listed::Root => (!inside(b) && matches!(load.name(), "global_load_dword" | "s_load_dword"), 1),
            Listed::Committed(f) => (!inside(b) && load.name() == f.load_name(), f.dwords()),
            Listed::Candidate(f) => (
                ranges[k].as_ref().is_some_and(|r| r.contains(b, i))
                    && f.dwords() == 1
                    && load.name() == "global_load_dword",
                1,
            ),
        };
        if !ok {
            return Err(match what {
                Listed::Root => format!("the root load at {o:#x} is not a global_load_dword or s_load_dword outside the walk"),
                Listed::Committed(f) => format!("the field load at {o:#x} is not a {} outside the walks", f.load_name()),
                Listed::Candidate(_) => format!("the candidate's field load at {o:#x} is not a global_load_dword in its body"),
            });
        }
        if what != Listed::Root
            && (load.writes.len() != expected_dwords || !load.writes.iter().all(|w| matches!(w.0, Reg::V(_))))
        {
            return Err(format!("the field load at {o:#x} writes other than {expected_dwords} VGPR(s)"));
        }
        if at.insert(o, (k, what, b, i)).is_some() {
            return Err(format!("the load at {o:#x} is listed twice"));
        }
    }
    let mut tri_present: HashMap<usize, (usize, usize, usize)> = HashMap::new();
    for (k, site) in sites.iter().enumerate() {
        for &o in &site.tri_present {
            let (b, i) = unique_inst(p, o).ok_or_else(|| format!("no single instruction at tri_present {o:#x}"))?;
            let inst = &p.blocks[b].insts[i];
            let ok_and = !inside(b)
                && inst.name() == "v_and_b32"
                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 2 && (constant(&v.src[0]) == Some(7) || constant(&v.src[1]) == Some(7)))
                && matches!(inst.writes[..], [(Reg::V(_), _)]);
            if !ok_and {
                return Err(format!("the tri_present test at {o:#x} is not a v_and_b32 _, 7, v_hit outside the walks"));
            }
            if tri_present.insert(o, (k, b, i)).is_some() {
                return Err(format!("the tri_present test at {o:#x} is listed twice"));
            }
        }
    }
    let loaded = |pick: &dyn Fn(usize, Listed) -> bool| -> HashSet<Value> {
        at.values().filter(|&&(k, what, _, _)| pick(k, what)).map(|&(_, _, b, i)| p.blocks[b].insts[i].writes[0].1).collect()
    };
    // The node pointers: those the walk's part outside the body leaves in the committed
    // outputs, and in the candidate registers.
    let committed: Vec<HashSet<Value>> = sites
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let regs: Vec<Reg> = s.outputs.iter().filter(|o| o.1.pointer()).map(|o| Reg::V(o.0)).collect();
            walk_values(p, &walks[k], ranges[k].as_ref(), &regs)
        })
        .collect();
    let candidate: Vec<HashSet<Value>> = sites
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let regs: Vec<Reg> = s
                .body
                .as_ref()
                .map_or_else(Vec::new, |b| b.candidates.iter().filter(|c| c.1.pointer()).map(|c| c.0).collect());
            walk_values(p, &walks[k], ranges[k].as_ref(), &regs)
        })
        .collect();
    let bases = loaded(&|_, what| what.field() == Some(Field::Base));
    // Every access through an address from the structures is listed: every one some lane
    // can run with its address so derived.
    let mut seeds: HashSet<Value> = views.iter().flatten().copied().collect();
    seeds.extend(committed.iter().flatten());
    seeds.extend(candidate.iter().flatten());
    seeds.extend(bases.iter());
    let tainted = kept.derive(lanes, &seeds);
    if lanes.b.overflowed() {
        return Err(format!("{TOO_LARGE} (tainted)"));
    }
    let insts: Vec<(usize, usize)> = kept.insts().map(|(b, i, _)| (b, i)).collect();
    for (b, i) in insts {
        let inst = &p.blocks[b].insts[i];
        if !kept.reads(lanes, &tainted, b, i) {
            continue;
        }
        let memory = matches!(
            inst.fields,
            Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. } | Fields::Ds { .. }
        );
        if memory && !at.contains_key(&inst.machine.offset) {
            return Err(format!(
                "an unlisted access at {:#x} ({}) through an address from a structure view or a node pointer",
                inst.machine.offset,
                inst.name()
            ));
        }
        if matches!(inst.fields, Fields::Exp { .. }) {
            return Err(format!("an export at {:#x} of a structure address", inst.machine.offset));
        }
    }
    drop(tainted);
    lanes.reset_if_grown(base_b);
    // Each listed load's address from its own site: a root from its view (followed outside
    // the walks), a field from its site's (or group's) pointers and the bases loaded through
    // them. Group committed/candidate loads by owner so `kept.derive` runs once per owner
    // instead of once per load.
    let group = |k: usize| -> Vec<usize> { group_members(sites, k) };
    let mut root_loads: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut field_by_owner: BTreeMap<(bool, usize), Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (&o, &(k, what, b, i)) in &at {
        match what {
            Listed::Root => root_loads.push((o, k, b, i)),
            Listed::Committed(_) => {
                let lead = sites[k].group.unwrap_or(k);
                field_by_owner.entry((false, lead)).or_default().push((o, b, i));
            }
            Listed::Candidate(_) => {
                field_by_owner.entry((true, k)).or_default().push((o, b, i));
            }
        }
    }
    for (&o, &(k, b, i)) in &tri_present {
        let lead = sites[k].group.unwrap_or(k);
        field_by_owner.entry((false, lead)).or_default().push((o, b, i));
    }
    for (o, k, b, i) in root_loads {
        let mut from = views[k].clone();
        while order.iter().filter(|&&b| !inside(b)).fold(false, |c, &b| follow(&p.blocks[b], &mut from) | c) {}
        if !reads_any(p, &p.blocks[b].insts[i], &from) {
            return Err(format!("the root load at {o:#x} does not take its address from its site's view"));
        }
    }
    for ((is_cand, owner), owner_loads) in field_by_owner {
        lanes.reset_if_grown(base_b);
        let (from_seeds, whose) = if is_cand {
            let mut from = candidate[owner].clone();
            from.extend(loaded(&|s, w| s == owner && w == Listed::Candidate(Field::Base)));
            (from, "candidate's pointers")
        } else {
            let g = group(owner);
            let mut from: HashSet<Value> = g.iter().flat_map(|&s| committed[s].iter().copied()).collect();
            from.extend(loaded(&|s, w| g.contains(&s) && w == Listed::Committed(Field::Base)));
            (from, "committed pointers")
        };
        let from = kept.derive(lanes, &from_seeds);
        if lanes.b.overflowed() {
            return Err(format!("{TOO_LARGE} (owner_from)"));
        }
        for (o, b, i) in owner_loads {
            if !kept.reads(lanes, &from, b, i) {
                return Err(format!("the load at {o:#x} does not take its address from its site's {whose}"));
            }
        }
    }
    lanes.reset_if_grown(base_b);
    let tri_present_offs: HashSet<usize> = tri_present.keys().copied().collect();
    pointer_uses(p, &kept, lanes, &at, &tri_present_offs, &committed, &candidate, &bases)?;
    lanes.reset_if_grown(base_b);
    unknown_bits(p, &kept, lanes, base_b, &at)
}

/// The uses of the node pointers' values (committed and candidate) and of the bases loaded
/// through them ([`memory_check`]). What derives from them is followed by [`Kept::derive`],
/// each value with the lanes in which it does; a use counts only if
/// some lane can run it with that condition holding.
#[allow(clippy::too_many_arguments)]
fn pointer_uses(
    p: &Program,
    kept: &Kept,
    lanes: &mut Lanes,
    at: &HashMap<usize, (usize, Listed, usize, usize)>,
    tri_present: &HashSet<usize>,
    committed: &[HashSet<Value>],
    candidate: &[HashSet<Value>],
    bases: &HashSet<Value>,
) -> Result<(), String> {
    // Values made from a pointer; those that are not the pointer itself (a copy, or a join
    // with values not made from one); compare results that only choose. Each with its lanes.
    let mut made: HashMap<Value, Bool> =
        committed.iter().chain(candidate).flatten().chain(bases).map(|&v| (v, Bool::TRUE)).collect();
    let mut inexact: HashMap<Value, Bool> = bases.iter().map(|&v| (v, Bool::TRUE)).collect();
    let mut chooser: HashMap<Value, Bool> = HashMap::new();
    let compare = |inst: &Inst| inst.name().starts_with("v_cmp") || inst.name().starts_with("s_cmp") || inst.name().starts_with("s_bitcmp");
    let select_condition = |inst: &Inst, r: Reg| {
        inst.name() == "v_cndmask_b32" && data_sources(inst).is_some_and(|d| !d.contains(&r))
    };
    let union = |lanes: &mut Lanes, all: &[(Reg, Bool)]| all.iter().fold(Bool::FALSE, |u, &(_, c)| lanes.or(u, c));
    let mut changed = true;
    while changed && !lanes.b.overflowed() {
        changed = false;
        for &b in &kept.order {
            let block = &p.blocks[b];
            if kept.phis(b) {
                for ph in &block.phis {
                    let c = kept.phi(lanes, &made, b, ph);
                    changed |= raise(lanes, &mut made, ph.value, c);
                    let c = kept.phi(lanes, &inexact, b, ph);
                    changed |= raise(lanes, &mut inexact, ph.value, c);
                    // (a mask joined from a chooser's lanes chooses in them)
                    let c = kept.phi(lanes, &chooser, b, ph);
                    changed |= raise(lanes, &mut chooser, ph.value, c);
                }
            }
            for (i, inst) in block.insts.iter().enumerate().filter(|(i, _)| kept.inst(b, *i)) {
                let operands = reads_of(p, inst);
                let read = lanes.used(&made, inst, b, &operands);
                let conditions: Vec<(Reg, Bool)> =
                    lanes.used(&chooser, inst, b, &operands).into_iter().filter(|&(r, _)| select_condition(inst, r)).collect();
                let chosen = union(lanes, &conditions);
                let is_status = |inst: &Inst, r: Reg| status_test(inst, r) || tri_present.contains(&inst.machine.offset);
                let (mut new_made, mut new_inexact) = (Bool::FALSE, Bool::FALSE);
                if !read.is_empty() && compare(inst) && !read.iter().all(|&(r, _)| is_status(inst, r)) {
                    // (a compare's lane bit, where it runs)
                    let c = union(lanes, &read);
                    let c = match lanes.guards[b][i] {
                        Some(g) => lanes.and(g, c),
                        None => c,
                    };
                    for w in &inst.writes {
                        changed |= raise(lanes, &mut chooser, w.1, c);
                    }
                } else if read.iter().any(|&(r, _)| !is_status(inst, r))
                    && data_sources(inst).is_some_and(|d| read.iter().any(|(r, _)| d.contains(r)))
                    || chosen != Bool::FALSE
                {
                    // (a copy of the pointer itself is the pointer)
                    let copy = inst.name() == "v_mov_b32"
                        && matches!(inst.fields, Fields::Valu(ref v) if v.sdwa.is_none() && v.dpp.is_none());
                    let all = union(lanes, &read);
                    new_made = lanes.or(all, chosen);
                    let not_itself = if copy {
                        let from = lanes.used(&inexact, inst, b, &operands);
                        union(lanes, &from)
                    } else {
                        all
                    };
                    new_inexact = lanes.or(not_itself, chosen);
                }
                // (a guarded write keeps the old value in the other lanes, made or not)
                for &(r, w) in &inst.writes {
                    let c = lanes.written(&made, inst, b, i, r, new_made);
                    changed |= raise(lanes, &mut made, w, c);
                    let c = lanes.written(&inexact, inst, b, i, r, new_inexact);
                    changed |= raise(lanes, &mut inexact, w, c);
                }
            }
        }
        for (v, c) in kept.through(lanes, &made) {
            changed |= raise(lanes, &mut made, v, c);
        }
        for (v, c) in kept.through(lanes, &inexact) {
            changed |= raise(lanes, &mut inexact, v, c);
        }
        for (v, c) in kept.through(lanes, &chooser) {
            changed |= raise(lanes, &mut chooser, v, c);
        }
    }
    if lanes.b.overflowed() {
        return Err(format!("{TOO_LARGE} (pointer_uses)"));
    }
    let insts: Vec<(usize, usize)> = kept.insts().map(|(b, i, _)| (b, i)).collect();
    for (b, i) in insts {
        let inst = &p.blocks[b].insts[i];
        let operands = reads_of(p, inst);
        let o = inst.machine.offset;
        for (r, c) in lanes.used(&chooser, inst, b, &operands) {
            if !select_condition(inst, r) && lanes.runs(b, i, c) {
                return Err(format!(
                    "a compare of a node pointer's value chooses other than between values: {r:?} at {o:#x} ({})",
                    inst.name()
                ));
            }
        }
        for (r, c) in lanes.used(&made, inst, b, &operands) {
            if !lanes.runs(b, i, c) {
                continue;
            }
            let ok = if status_test(inst, r) || tri_present.contains(&o) {
                let c = lanes.used(&inexact, inst, b, &[r]).first().map_or(Bool::FALSE, |u| u.1);
                !lanes.runs(b, i, c)
            } else {
                compare(inst)
                    || data_sources(inst).is_some_and(|d| d.contains(&r))
                    || at.get(&o).is_some_and(|&(_, what, _, _)| what != Listed::Root)
            };
            if !ok {
                return Err(format!(
                    "a node pointer's value is used other than by the status test or as a listed load's address: {r:?} at {o:#x} ({})",
                    inst.name()
                ));
            }
        }
    }
    Ok(())
}

/// Whether `inst` is a plain 32-bit ALU op whose output bits `0..=k` depend only on
/// input bits `0..=k` (carries only propagate upward, never downward from upper unknown
/// bits such as `0xFF00_0000`).
fn preserves_low_bits(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else { return false };
    let plain = v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none();
    plain
        && matches!(
            inst.name(),
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" | "v_add3_u32" | "v_or_b32" | "v_xor_b32" | "v_mov_b32"
        )
        && inst.writes.iter().any(|w| matches!(w.0, Reg::V(_)))
}

/// [`memory_check`]'s last item: no use of a field load keeps bits the query does not give.
///
/// The loaded value is followed as it is, with the lanes in which each value holds it (the
/// load's own value where the load runs): into phis and, in the lanes outside its guard,
/// through a vector write under a guard (the old value kept), through the walks
/// ([`Kept::through`]), and (when `unknown` is a contiguous upper-bit mask like `0xFF00_0000`)
/// through plain low-bit-preserving ALU ops (`v_add_nc_u32`, etc., so every downstream use
/// must still drop all `unknown` bits). A use counts where some lane can run it with the
/// value there.
fn unknown_bits(
    p: &Program,
    kept: &Kept,
    lanes: &mut Lanes,
    base_b: &Bools,
    at: &HashMap<usize, (usize, Listed, usize, usize)>,
) -> Result<(), String> {
    let mut loads: Vec<(usize, Listed, usize, usize)> = at.iter().map(|(&o, &(_, what, b, i))| (o, what, b, i)).collect();
    loads.sort_unstable_by_key(|l| l.0);
    let insts: Vec<(usize, usize)> = kept.insts().map(|(b, i, _)| (b, i)).collect();
    for (o, what, b, i) in loads {
        let Some(field) = what.field() else { continue };
        let unknown = field.unknown();
        if unknown == 0 {
            continue;
        }
        check_unknown_from(p, kept, lanes, base_b, &insts, o, field, (b, i), unknown, 0)?;
    }
    Ok(())
}

/// Checks that no kept use of the value produced at `seed` preserves any bit in `unknown`.
/// When a plain `v_lshrrev_b32` shifts by a constant `s < 32` leaving `unknown >> s != 0`,
/// recurses on that shift's result with mask `unknown >> s` (e.g. `(InstanceId >> 23) & 1`).
#[allow(clippy::too_many_arguments)]
fn check_unknown_from(
    p: &Program,
    kept: &Kept,
    lanes: &mut Lanes,
    base_b: &Bools,
    insts: &[(usize, usize)],
    load_offset: usize,
    field: Field,
    seed: (usize, usize),
    unknown: u32,
    depth: u8,
) -> Result<(), String> {
    lanes.reset_if_grown(base_b);
    let high_only = (unknown | (unknown - 1)) == u32::MAX;
    // (the seed's own value holds the bits where it runs; elsewhere its old value)
    let mut holds: HashMap<Value, Bool> = HashMap::new();
    let mut changed = true;
    while changed && !lanes.b.overflowed() {
        changed = false;
        for &blk in &kept.order {
            let block = &p.blocks[blk];
            if kept.phis(blk) {
                for ph in &block.phis {
                    let c = kept.phi(lanes, &holds, blk, ph);
                    changed |= raise(lanes, &mut holds, ph.value, c);
                }
            }
            for (k, inst) in block.insts.iter().enumerate().filter(|(k, _)| kept.inst(blk, *k)) {
                let new = if (blk, k) == seed {
                    Bool::TRUE
                } else if high_only
                    && preserves_low_bits(inst)
                    && let Some(data) = data_sources(inst)
                {
                    lanes.sources(&holds, inst, blk, &data)
                } else {
                    Bool::FALSE
                };
                for &(r, w) in &inst.writes {
                    let c = lanes.written(&holds, inst, blk, k, r, new);
                    changed |= raise(lanes, &mut holds, w, c);
                }
            }
        }
        for (v, c) in kept.through(lanes, &holds) {
            changed |= raise(lanes, &mut holds, v, c);
        }
    }
    if lanes.b.overflowed() {
        return Err(format!("{TOO_LARGE} (unknown_bits)"));
    }
    let mut deferred_shifts: Vec<((usize, usize), u32)> = Vec::new();
    for &(blk, k) in insts {
        let inst = &p.blocks[blk].insts[k];
        let operands = reads_of(p, inst);
        let mut read = Vec::new();
        for (r, c) in lanes.used(&holds, inst, blk, &operands) {
            if lanes.runs(blk, k, c) {
                read.push(r);
            }
        }
        if !read.is_empty() && high_only && preserves_low_bits(inst) {
            continue;
        }
        for r in read {
            let Fields::Valu(valu) = &inst.fields else {
                return Err(format!("the field load at {load_offset:#x} ({field:?}) is read at {:#x} other than by an ALU instruction", inst.machine.offset));
            };
            let this = |op: &Operand| regs_of(op).first() == Some(&r);
            let plain = valu.abs == 0 && valu.neg == 0 && valu.opsel == 0 && valu.sdwa.is_none() && valu.dpp.is_none();
            let kc = |n: usize| valu.src.get(n).and_then(constant);
            let drops = plain
                && match (inst.name(), &valu.src[..]) {
                    ("v_and_b32", [a, c]) if this(a) => constant(c).is_some_and(|c| c & unknown == 0),
                    ("v_and_b32", [c, a]) if this(a) => constant(c).is_some_and(|c| c & unknown == 0),
                    ("v_lshrrev_b32", [_, a]) if this(a) => kc(0).is_some_and(|s| s < 32 && unknown >> s == 0),
                    ("v_bfe_u32", [a, _, _]) if this(a) => match (kc(1), kc(2)) {
                        (Some(off), Some(width)) if off < 32 && width < 32 => (unknown >> off) & ((1u32 << width) - 1) == 0,
                        _ => false,
                    },
                    _ => false,
                };
            if !drops {
                if plain
                    && depth < 2
                    && inst.name() == "v_lshrrev_b32"
                    && matches!(&valu.src[..], [_, a] if this(a))
                    && let Some(s) = kc(0).filter(|&s| s < 32)
                {
                    deferred_shifts.push(((blk, k), unknown >> s));
                    continue;
                }
                return Err(format!(
                    "the field load at {load_offset:#x} ({field:?}): its use at {:#x} ({}) may keep bits the query does not give",
                    inst.machine.offset,
                    inst.name()
                ));
            }
        }
    }
    drop(holds);
    for (shift_pos, shifted_unknown) in deferred_shifts {
        check_unknown_from(p, kept, lanes, base_b, insts, load_offset, field, shift_pos, shifted_unknown, depth + 1)?;
    }
    Ok(())
}

/// `p` with the substitution [`plan`] verified on it, in SSA form anew.
fn apply(plan: &Plan, p: &Program) -> Result<Program, ShaderError> {
    let sites: Vec<Site> = plan.sites.iter().map(|s| s.site.clone()).collect();
    crate::ir::rebuilt(p, sites, |blocks, sites| edit(plan, blocks, sites, p.wave64, p.vgprs))
}

/// [`apply`] on the blocks without phis (registers named, values renamed afterwards).
fn edit(plan: &Plan, blocks: &mut Vec<Block>, sites: &[Site], wave64: bool, vgprs: u16) -> Result<(), &'static str> {
    let find = |blocks: &[Block], offset: usize| blocks.iter().position(|b| b.offset == offset);
    for planned in &plan.sites {
        let site = &planned.site;
        let e = find(blocks, site.entry).ok_or("E")?;
        let x = find(blocks, site.exit).ok_or("X")?;
        if let Some(range) = &planned.body {
            for &r in &site.roots {
                replace_load(blocks, r, Source::Const(1), wave64, vgprs)?;
            }
            body_loop(planned, range, blocks, sites, wave64, vgprs)?;
        } else {
            let q = planned.synthetic(Kind::Query);
            blocks[e].insts = vec![q.inst(sites, site.entry, wave64)];
            blocks[e].exit = Exit::Jump(x);
            for &r in &site.roots {
                replace_load(blocks, r, Source::Const(1), wave64, vgprs)?;
            }
        }
    }
    for planned in &plan.sites {
        replace_committed(planned, blocks, sites, wave64, vgprs)?;
    }
    if plan.init_count > 0 {
        let init_s = Synthetic { kind: Kind::Init, site: 0, spare: plan.init_spare, fields: plan.init_count };
        let start = blocks[0].offset;
        blocks[0].insts.insert(0, init_s.inst(sites, start, wave64));
    }
    drop_unreachable(blocks);
    Ok(())
}

/// Replaces all committed field loads and `tri_present` tests owned by `planned`.
fn replace_committed(
    planned: &Planned,
    blocks: &mut [Block],
    sites: &[Site],
    wave64: bool,
    vgprs: u16,
) -> Result<(), &'static str> {
    let site = &planned.site;
    let tri_reg = site.tri_addr_slot(sites).map(|slot| planned.fields + slot);
    let o2w_base = site.o2w_slot(sites).map(|slot| planned.fields + slot);
    for &(o, field) in &site.loads {
        match field {
            Field::Header60 => replace_load(blocks, o, Source::Const(HEADER60_UNQUANTIZED), wave64, vgprs)?,
            Field::Base | Field::TriOrder60 => replace_load(blocks, o, Source::Const(0), wave64, vgprs)?,
            Field::Vertex0 | Field::Vertex1 | Field::Vertex2 => {
                let v_idx = field.vertex_index().ok_or("vertex index")?;
                let ta = tri_reg.ok_or("tri_addr slot")?;
                replace_with_synthetic(blocks, o, |dst| Synthetic {
                    kind: Kind::LoadVertex,
                    site: v_idx,
                    spare: dst,
                    fields: ta,
                }, sites, wave64)?;
            }
            Field::O2wRow0 | Field::O2wRow1 | Field::O2wRow2 => {
                let row = field.o2w_row().ok_or("o2w row")?;
                let base = o2w_base.ok_or("o2w slot")? + row * 4;
                replace_quad_load(blocks, o, base, wave64, vgprs)?;
            }
            _ => {
                let from = field.slot().map_or(Source::Const(0), |k| Source::Reg(planned.fields + k));
                replace_load(blocks, o, from, wave64, vgprs)?;
            }
        }
    }
    for &o in &site.tri_present {
        let ta = tri_reg.ok_or("tri_addr slot")?;
        replace_with_synthetic(
            blocks,
            o,
            |dst| Synthetic { kind: Kind::TriPresent, site: 0, spare: dst, fields: ta },
            sites,
            wave64,
        )?;
    }
    Ok(())
}

/// Replaces the instruction at `offset` (writing VGPR(s) starting at `dst`) with a single
/// [`Synthetic`] instruction built by `make(dst)`.
fn replace_with_synthetic(
    blocks: &mut [Block],
    offset: usize,
    make: impl Fn(u8) -> Synthetic,
    sites: &[Site],
    wave64: bool,
) -> Result<(), &'static str> {
    let mut found = false;
    for block in blocks.iter_mut() {
        for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
            found = true;
            let Some(Reg::V(dst)) = inst.writes.first().map(|w| w.0) else {
                return Err("synthetic load destination");
            };
            *inst = make(dst).inst(sites, offset, wave64);
        }
    }
    if found { Ok(()) } else { Err("listed load") }
}

/// Replaces a 4-dword `global_load_dwordx4 v[dst..dst+4]` at `offset` with 4 consecutive
/// `v_mov_b32 v<dst+c>, v<src_base+c>` instructions.
fn replace_quad_load(
    blocks: &mut [Block],
    offset: usize,
    src_base: u8,
    wave64: bool,
    vgprs: u16,
) -> Result<(), &'static str> {
    let mut found = false;
    for block in blocks.iter_mut() {
        let mut idx = 0;
        while idx < block.insts.len() {
            if block.insts[idx].machine.offset != offset {
                idx += 1;
                continue;
            }
            found = true;
            let dsts: Vec<u8> = block.insts[idx]
                .writes
                .iter()
                .filter_map(|&(r, _)| match r {
                    Reg::V(v) => Some(v),
                    _ => None,
                })
                .collect();
            if dsts.len() != 4 {
                return Err("quad load destination");
            }
            let mut movs = Vec::with_capacity(4);
            for (c, dst) in dsts.into_iter().enumerate() {
                let src = 256 + u32::from(src_base + c as u8);
                let machine = Instruction {
                    offset,
                    encoding: Encoding::Vop1,
                    opcode: 1,
                    words: vec![0x7E00_0000 | u32::from(dst) << 17 | 1 << 9 | src],
                };
                let inst = crate::ir::inst_of(machine, wave64, vgprs)
                    .map_err(|_| "quad load replacement")?
                    .ok_or("quad load replacement")?;
                movs.push(inst);
            }
            block.insts.splice(idx..=idx, movs);
            idx += 4;
        }
    }
    if found { Ok(()) } else { Err("listed quad load") }
}

/// What a listed load becomes.
#[derive(Clone, Copy)]
enum Source {
    Const(u32),
    Reg(u8),
}

/// The listed load at `offset` (in every block holding it) replaced by a copy of `from`
/// into its destination: `v_mov_b32` or `s_mov_b32`.
fn replace_load(blocks: &mut [Block], offset: usize, from: Source, wave64: bool, vgprs: u16) -> Result<(), &'static str> {
    let mut found = false;
    for block in blocks.iter_mut() {
        for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
            found = true;
            let (src, lit) = match from {
                // (inline constants 0 to 64 are codes 128 to 192; larger constants use 255 + literal word)
                Source::Const(k) if k <= 64 => (128 + k, None),
                Source::Const(k) => (255, Some(k)),
                Source::Reg(v) => (256 + u32::from(v), None),
            };
            let machine = match (inst.writes.first().map(|w| w.0), from) {
                // v_mov_b32 v<dst>, src
                (Some(Reg::V(dst)), _) => {
                    let mut words = vec![0x7E00_0000 | u32::from(dst) << 17 | 1 << 9 | src];
                    if let Some(k) = lit {
                        words.push(k);
                    }
                    Instruction { offset, encoding: Encoding::Vop1, opcode: 1, words }
                }
                // s_mov_b32 s<dst>, constant
                (Some(Reg::S(dst)), Source::Const(_)) if dst < 106 => {
                    let mut words = vec![0xBE80_0000 | u32::from(dst) << 16 | 3 << 8 | src];
                    if let Some(k) = lit {
                        words.push(k);
                    }
                    Instruction { offset, encoding: Encoding::Sop1, opcode: 3, words }
                }
                _ => return Err("listed load destination"),
            };
            *inst = crate::ir::inst_of(machine, wave64, vgprs)
                .map_err(|_| "listed load replacement")?
                .ok_or("listed load replacement")?;
        }
    }
    if found { Ok(()) } else { Err("listed load") }
}

/// An instruction we encode, checked to decode as `name`.
fn encoded(words: Vec<u32>, encoding: Encoding, opcode: u16, name: &str, offset: usize, wave64: bool, vgprs: u16) -> Result<Inst, &'static str> {
    let machine = Instruction { offset, encoding, opcode, words };
    let inst = crate::ir::inst_of(machine, wave64, vgprs).map_err(|_| "an instruction the substitution encodes")?.ok_or("an instruction the substitution encodes")?;
    if inst.name() != name {
        return Err("an instruction the substitution encodes decodes otherwise");
    }
    Ok(inst)
}

/// The substitution of a site with a candidate body: E traces the ray and goes to
/// the loop head P; P steps the query and, where it has a candidate, goes to P' (the
/// candidate's registers) and the body from C; the body goes from J to the commit and back
/// to P; where the query is done, P goes to X' (the committed hit's registers) and X. The
/// listed field loads become copies of the field registers.
fn body_loop(planned: &Planned, range: &Range, blocks: &mut Vec<Block>, sites: &[Site], wave64: bool, vgprs: u16) -> Result<(), &'static str> {
    let site = &planned.site;
    let body = site.body.as_ref().ok_or("body")?;
    let (e, x) = (planned.e, planned.x);
    let s = planned.synthetic(Kind::Candidate);
    for &(o, field) in &body.loads {
        let from = field.slot().map_or(Source::Const(0), |k| Source::Reg(s.spare + CANDIDATE_FIELDS + k));
        replace_load(blocks, o, from, wave64, vgprs)?;
    }
    let n = blocks.len();
    let (head, cand, commit, out) = (n, n + 1, n + 2, n + 3);
    let block = |offset: usize, insts: Vec<Inst>, exit: Exit| Block { offset, preds: Vec::new(), phis: Vec::new(), insts, exit };
    // The body from C to J.
    let (c, j) = (range.c, range.j);
    let into = if c.1 == 0 {
        c.0
    } else {
        let end = if c.0 == j.0 { j.1 } else { blocks[c.0].insts.len() };
        let tail = blocks[c.0].insts[c.1..end].to_vec();
        let exit = if c.0 == j.0 { Exit::Jump(commit) } else { blocks[c.0].exit };
        blocks.push(block(body.c, tail, exit));
        n + 4
    };
    if c.1 == 0 || c.0 != j.0 {
        blocks[j.0].insts.truncate(j.1);
        blocks[j.0].exit = Exit::Jump(commit);
    }
    // E, P, P', the commit and X'; where the walk never writes VCC, K keeps it from E to X'
    // (s_mov_b32 / s_mov_b64 s<K>, vcc at E, and back at X').
    let (op, name) = if wave64 { (4, "s_mov_b64") } else { (3, "s_mov_b32") };
    let vcc = u32::from(crate::ir::VCC);
    let mov = |dst: u32, src: u32, offset: usize| {
        encoded(vec![0xBE80_0000 | dst << 16 | op << 8 | src], Encoding::Sop1, op as u16, name, offset, wave64, vgprs)
    };
    let (save, restore) = match planned.vcc {
        Some(k) => (vec![mov(u32::from(k), vcc, site.entry)?], vec![mov(vcc, u32::from(k), site.exit)?]),
        None => (Vec::new(), Vec::new()),
    };
    blocks[e].insts = vec![planned.synthetic(Kind::Trace).inst(sites, site.entry, wave64)];
    blocks[e].insts.extend(save);
    blocks[e].exit = Exit::Jump(head);
    let flag = u32::from(planned.synthetic(Kind::Proceed).spare + PROCEED);
    // v_cmp_ne_u32_e32 vcc, 0, v<flag>; s_cbranch_vccz (to X')
    let test = encoded(vec![0x7C00_0000 | 0xC5 << 17 | flag << 9 | 128], Encoding::Vopc, 0xC5, "v_cmp_ne_u32", site.entry, wave64, vgprs)?;
    let branch = encoded(vec![0xBF80_0000 | 6 << 16], Encoding::Sopp, 6, "s_cbranch_vccz", site.entry, wave64, vgprs)?;
    let proceed = planned.synthetic(Kind::Proceed).inst(sites, site.entry, wave64);
    let mut added = vec![
        block(site.entry, vec![proceed, test, branch], Exit::Branch { taken: out, not_taken: cand }),
        block(body.c, vec![s.inst(sites, body.c, wave64)], Exit::Jump(into)),
        block(body.j, vec![planned.synthetic(Kind::Commit).inst(sites, body.j, wave64)], Exit::Jump(head)),
        block(site.exit, [vec![planned.synthetic(Kind::Committed).inst(sites, site.exit, wave64)], restore].concat(), Exit::Jump(x)),
    ];
    // (C's tail, if C was inside its block, after them)
    let tail: Vec<Block> = blocks.drain(n..).collect();
    blocks.append(&mut added);
    blocks.extend(tail);
    Ok(())
}

/// Removes the blocks no longer reached from the entry, keeping the others in order.
fn drop_unreachable(blocks: &mut Vec<Block>) {
    let mut seen = vec![false; blocks.len()];
    let mut work = vec![0];
    seen[0] = true;
    while let Some(b) = work.pop() {
        for s in blocks[b].exit.successors() {
            if !seen[s] {
                seen[s] = true;
                work.push(s);
            }
        }
    }
    let mut new = vec![usize::MAX; blocks.len()];
    let mut n = 0;
    for (b, &s) in seen.iter().enumerate() {
        if s {
            new[b] = n;
            n += 1;
        }
    }
    let old = std::mem::take(blocks);
    for (b, mut block) in old.into_iter().enumerate() {
        if !seen[b] {
            continue;
        }
        block.exit = match block.exit {
            Exit::Jump(t) => Exit::Jump(new[t]),
            Exit::Branch { taken, not_taken } => Exit::Branch { taken: new[taken], not_taken: new[not_taken] },
            other => other,
        };
        blocks.push(block);
    }
}

/// `p`, the program in `c`, with its BVH-walk sites structurally discovered and
/// substituted when every verification check passes; the outcome is logged by program.
pub(super) fn substituted(c: &crate::Container, native: &crate::NativeProgram, p: &Program) -> Option<Program> {
    let _zone = merlin_tracy::zone!("shader: ray-query sites");
    let hash = super::super::by_hash::hash(c);
    match plan(hash, native, p) {
        Err(why) => {
            note(hash, &format!("translated with its walks: {why}"));
            None
        }
        Ok(plan) => match apply(&plan, p) {
            Ok(q) if !loops_kept(native, p, &q) => {
                note(hash, "translated with its walks: a per-lane resource loop proven on the program is not proven with the queries");
                None
            }
            Ok(q) => {
                note(hash, &format!("{} sites as host ray queries, {}", plan.len(), plan.mode()));
                Some(q)
            }
            Err(e) => {
                note(hash, &format!("translated with its walks: the substitution: {e}"));
                None
            }
        },
    }
}

/// Whether every per-lane resource loop whose compare resource tracking proves on `p`, as
/// [`plan`] took it, is proven on `q`, `p` with its sites substituted,
/// which is the program the lowering emits. Copies of a block share their instructions'
/// offsets and need not be proven alike, so every instruction of `q` at the offset of a
/// compare proven on `p` must be proven on `q`.
fn loops_kept(native: &crate::NativeProgram, p: &Program, q: &Program) -> bool {
    let proven = |p: &Program| -> Option<BTreeSet<(usize, usize)>> {
        let st = crate::structure::structure(p).ok()?;
        let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).ok()?;
        Some(res.waterfall.compares.iter().copied().collect())
    };
    let Some(before) = proven(p) else { return true };
    let offsets: BTreeSet<usize> = before.iter().map(|&(b, i)| p.blocks[b].insts[i].machine.offset).collect();
    let Some(after) = proven(q) else { return offsets.is_empty() };
    q.blocks.iter().enumerate().all(|(b, block)| {
        block
            .insts
            .iter()
            .enumerate()
            .all(|(i, inst)| !offsets.contains(&inst.machine.offset) || after.contains(&(b, i)))
    })
}

/// One line about program `hash` in the log.
pub(crate) fn note(hash: u64, what: &str) {
    eprintln!("RT-HOST {hash:016x}: {what}");
}

