//! Generic structural discovery of console inlined BVH-traversal walks for host
//! ray-query substitution (`super::plan`).
//!
//! Discovers every 64-bit (`image_bvh64_intersect_ray`) and 32-bit
//! (`image_bvh_intersect_ray` top + bottom pair) traversal loop directly from the
//! program's CFG and SSA dataflow, with zero hardcoded shader hashes. Every
//! discovered [`Site`] is subsequently checked by [`super::check_all`] before any
//! instruction is rewritten.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};

use super::{
    ACCEPT_FIRST_HIT_AND_END_SEARCH, Body, CULL_BACK_FACING_TRIANGLES, CULL_FRONT_FACING_TRIANGLES,
    CULL_NON_OPAQUE, Commit, FORCE_NON_OPAQUE, FORCE_OPAQUE, Field, Flags, Kept, Lanes, Mask,
    Meaning, Range, Site, TOO_LARGE, Tmin, block_at, constant, data_sources, regs_of, view_words,
    walk_values,
};

/// Discovers all candidate ray-query sites in `p` structurally.
pub(super) fn discover(
    p: &Program,
    st: &crate::structure::Structured,
    res: Option<&crate::resource::Resources>,
) -> Result<Vec<Site>, String> {
    let ctx = Ctx::new(p);
    let raw_walks = find_walks(&ctx)?;
    if raw_walks.is_empty() {
        return Err("no BVH traversal walks found".into());
    }
    let mut in_any_walk = vec![false; p.blocks.len()];
    for (k, w) in raw_walks.iter().enumerate() {
        for (b, &in_w) in w.blocks.iter().enumerate() {
            if in_w {
                if in_any_walk[b] {
                    return Err(format!("walk {k} overlaps another walk at block {b}"));
                }
                in_any_walk[b] = true;
            }
        }
    }

    let mut partials: Vec<PartialSite> = Vec::with_capacity(raw_walks.len());
    for (k, rw) in raw_walks.iter().enumerate() {
        let partial = analyze_walk(&ctx, rw)
            .map_err(|why| format!("site {k} (E {:#x}): {why}", p.blocks[rw.e].offset))?;
        partials.push(partial);
    }

    // Determine live-out outputs for each site using whole-program liveness where
    // every walk is modeled as its query (so dead walk-to-walk registers are dropped).
    filter_live_outputs(&ctx, &raw_walks, &in_any_walk, &mut partials);

    // Discover candidate field loads (inside bodies), committed field loads (outside
    // all walks), and site pairs whose committed pointers feed shared post-walk loads
    // using the exact lane-condition engine from `super::plan`.
    let field_load_offsets = discover_field_loads_and_pairs(&ctx, &raw_walks, st, res, &mut partials)?;

    // Assign structure root loads (+48 outside all walks, excluding committed field loads)
    // to a site sharing each view.
    assign_roots(&ctx, &in_any_walk, &field_load_offsets, &mut partials)?;

    let sites = partials.into_iter().map(PartialSite::into_site).collect();
    Ok(sites)
}

/// Precomputed CFG, dominator, and SSA indices for `p`.
struct Ctx<'a> {
    p: &'a Program,
    rpo: Vec<usize>,
    reached: Vec<bool>,
    dom: Vec<Vec<bool>>,
    inst_def: HashMap<Value, (usize, usize)>,
    phi_def: HashMap<Value, (usize, usize)>,
    uses: HashMap<Value, Vec<(usize, usize)>>,
}

impl<'a> Ctx<'a> {
    fn new(p: &'a Program) -> Self {
        let n = p.blocks.len();
        let rpo = crate::ir::reverse_postorder(&p.blocks);
        let mut reached = vec![false; n];
        for &b in &rpo {
            reached[b] = true;
        }
        let dom = compute_doms(p, &rpo, &reached);
        let mut inst_def = HashMap::new();
        let mut phi_def = HashMap::new();
        let mut uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for &b in &rpo {
            let block = &p.blocks[b];
            for (pi, ph) in block.phis.iter().enumerate() {
                phi_def.insert(ph.value, (b, pi));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    inst_def.insert(v, (b, i));
                }
                let op_reads = crate::ir::operand_reads(p, inst);
                for &(r, v) in &inst.reads {
                    if op_reads.contains(&r) {
                        uses.entry(v).or_default().push((b, i));
                    }
                }
            }
        }
        Self { p, rpo, reached, dom, inst_def, phi_def, uses }
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        self.reached[b] && self.dom[b][a]
    }
}

fn compute_doms(p: &Program, rpo: &[usize], reached: &[bool]) -> Vec<Vec<bool>> {
    let n = p.blocks.len();
    let mut dom = vec![vec![true; n]; n];
    if n == 0 {
        return dom;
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
        for &b in rpo {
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
    dom
}

/// A raw BVH walk loop before semantic analysis.
struct RawWalk {
    e: usize,
    x: usize,
    blocks: Vec<bool>,
    test: (usize, usize),
    bottom: Option<(usize, usize)>,
}

/// Computes natural loops keyed by loop header block index.
fn natural_loops(ctx: &Ctx) -> BTreeMap<usize, Vec<bool>> {
    let n = ctx.p.blocks.len();
    let mut loops: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
    for &u in &ctx.rpo {
        for h in ctx.p.blocks[u].exit.successors() {
            if ctx.dominates(h, u) {
                let entry = loops.entry(h).or_insert_with(|| vec![false; n]);
                entry[h] = true;
                if !entry[u] {
                    let mut work = vec![u];
                    entry[u] = true;
                    while let Some(cur) = work.pop() {
                        for &pred in &ctx.p.blocks[cur].preds {
                            if ctx.reached[pred] && !entry[pred] {
                                entry[pred] = true;
                                work.push(pred);
                            }
                        }
                    }
                }
            }
        }
    }
    loops
}

fn loop_size(l: &[bool]) -> usize {
    l.iter().filter(|&&b| b).count()
}

fn is_strict_subset(inner: &[bool], outer: &[bool]) -> bool {
    let mut strict = false;
    for (&a, &b) in inner.iter().zip(outer) {
        if a && !b {
            return false;
        }
        if !a && b {
            strict = true;
        }
    }
    strict
}

fn smallest_loop_containing(loops: &BTreeMap<usize, Vec<bool>>, b: usize) -> Option<(usize, Vec<bool>)> {
    loops
        .iter()
        .filter(|(_, l)| l[b])
        .min_by_key(|(_, l)| loop_size(l))
        .map(|(&h, l)| (h, l.clone()))
}

/// Expands loop blocks `w` across walk-internal single-entry cleanup blocks until
/// a unique outside exit block `x` is reached.
fn close_single_exit(ctx: &Ctx, h: usize, mut w: Vec<bool>) -> Result<(usize, Vec<bool>), String> {
    for _ in 0..16 {
        let mut exits: BTreeSet<usize> = BTreeSet::new();
        for (b, &in_w) in w.iter().enumerate() {
            if !in_w {
                continue;
            }
            for s in ctx.p.blocks[b].exit.successors() {
                if !w[s] {
                    exits.insert(s);
                }
            }
        }
        if exits.len() == 1 {
            let x = *exits.iter().next().unwrap();
            return Ok((x, w));
        }
        if exits.is_empty() {
            return Err("walk loop has no exit".into());
        }
        // Absorb a dominated cleanup block whose only reachable preds are in `w` and
        // which has no side effects or BVH tests.
        let candidate = exits.iter().copied().find(|&u| {
            u != h
                && ctx.p.blocks[u].preds.iter().all(|&pred| !ctx.reached[pred] || w[pred])
                && !matches!(ctx.p.blocks[u].exit, crate::ir::Exit::End | crate::ir::Exit::Indirect)
                && !ctx.p.blocks[u].insts.iter().any(|i| {
                    let name = i.name();
                    name.starts_with("image_bvh")
                        || matches!(i.fields, Fields::Exp { .. })
                        || name.contains("store")
                        || name.contains("atomic")
                })
        });
        let Some(u) = candidate else {
            return Err(format!("walk loop at {:#x} has {} exits", ctx.p.blocks[h].offset, exits.len()));
        };
        w[u] = true;
    }
    Err(format!("walk loop at {:#x} did not converge to a single exit", ctx.p.blocks[h].offset))
}

fn find_walks(ctx: &Ctx) -> Result<Vec<RawWalk>, String> {
    let mut bvh64: Vec<(usize, usize)> = Vec::new();
    let mut bvh32: Vec<(usize, usize)> = Vec::new();
    for &b in &ctx.rpo {
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => bvh64.push((b, i)),
                "image_bvh_intersect_ray" => bvh32.push((b, i)),
                _ => {}
            }
        }
    }
    if !bvh64.is_empty() && !bvh32.is_empty() {
        return Err("mixed 32-bit and 64-bit BVH instructions".into());
    }
    let loops = natural_loops(ctx);
    let mut walks = Vec::new();

    if !bvh64.is_empty() {
        for &(tb, ti) in &bvh64 {
            let (h, lblocks) = smallest_loop_containing(&loops, tb)
                .ok_or_else(|| format!("bvh64 at {:#x} is not inside a natural loop", ctx.p.blocks[tb].insts[ti].machine.offset))?;
            let (x, w) = close_single_exit(ctx, h, lblocks)?;
            walks.push(RawWalk { e: h, x, blocks: w, test: (tb, ti), bottom: None });
        }
    } else if !bvh32.is_empty() {
        let mut info: Vec<((usize, usize), usize, Vec<bool>)> = Vec::with_capacity(bvh32.len());
        for &(tb, ti) in &bvh32 {
            let (h, lblocks) = smallest_loop_containing(&loops, tb)
                .ok_or_else(|| format!("bvh32 at {:#x} is not inside a natural loop", ctx.p.blocks[tb].insts[ti].machine.offset))?;
            info.push(((tb, ti), h, lblocks));
        }
        let mut used = vec![false; info.len()];
        // First pass: pair each bottom-level test with the smallest strictly-enclosing
        // top-level test's natural loop.
        for bot_idx in 0..info.len() {
            let ((bb, _), _, ref bot_l) = info[bot_idx];
            let top_cand = (0..info.len())
                .filter(|&ti| {
                    ti != bot_idx
                        && !used[ti]
                        && info[ti].2[bb]
                        && !bot_l[info[ti].0.0]
                        && is_strict_subset(bot_l, &info[ti].2)
                })
                .min_by_key(|&ti| loop_size(&info[ti].2));
            if let Some(top_idx) = top_cand {
                used[top_idx] = true;
                used[bot_idx] = true;
                let (h, lblocks) = (info[top_idx].1, info[top_idx].2.clone());
                let (x, w) = close_single_exit(ctx, h, lblocks)?;
                walks.push(RawWalk {
                    e: h,
                    x,
                    blocks: w,
                    test: info[top_idx].0,
                    bottom: Some(info[bot_idx].0),
                });
            }
        }
        // Second pass: handle any pair that shares the exact same smallest loop.
        for i in 0..info.len() {
            if used[i] {
                continue;
            }
            let mate = (i + 1..info.len()).find(|&j| !used[j] && info[j].1 == info[i].1);
            let Some(j) = mate else {
                let (tb, ti) = info[i].0;
                return Err(format!("unpaired bvh32 instruction at {:#x}", ctx.p.blocks[tb].insts[ti].machine.offset));
            };
            let (h, lblocks) = (info[i].1, info[i].2.clone());
            let (x, w) = close_single_exit(ctx, h, lblocks)?;
            let i_is_top = find_view_load(ctx, info[i].0, true, &w).is_ok();
            let j_is_top = find_view_load(ctx, info[j].0, true, &w).is_ok();
            let (top, bot) = match (i_is_top, j_is_top) {
                (true, false) => (info[i].0, info[j].0),
                (false, true) => (info[j].0, info[i].0),
                _ => {
                    return Err(format!(
                        "ambiguous top/bottom bvh32 pair in loop at {:#x}",
                        ctx.p.blocks[h].offset
                    ));
                }
            };
            used[i] = true;
            used[j] = true;
            walks.push(RawWalk { e: h, x, blocks: w, test: top, bottom: Some(bot) });
        }
    }

    walks.sort_by_key(|w| ctx.p.blocks[w.e].offset);
    // Verify unique block offsets for E and X (matching `plan::check_site`).
    for w in &walks {
        let eo = ctx.p.blocks[w.e].offset;
        let xo = ctx.p.blocks[w.x].offset;
        if block_at(ctx.p, eo) != Some(w.e) {
            return Err(format!("walk entry {eo:#x} is duplicated across blocks"));
        }
        if block_at(ctx.p, xo) != Some(w.x) {
            return Err(format!("walk exit {xo:#x} is duplicated across blocks"));
        }
    }
    Ok(walks)
}

/// Intermediate per-walk analysis result before cross-walk liveness and field-load passes.
struct PartialSite {
    e: usize,
    x: usize,
    entry: usize,
    exit: usize,
    test: usize,
    bottom: Option<usize>,
    ray: [u8; 7],
    view: usize,
    roots: Vec<usize>,
    flags: Flags,
    mask: Mask,
    tmin: Tmin,
    /// Candidate committed outputs before post-X liveness filtering.
    candidate_outputs: Vec<(u8, Meaning)>,
    outputs: Vec<(u8, Meaning)>,
    loads: Vec<(usize, Field)>,
    tri_present: Vec<usize>,
    body: Option<Body>,
    body_blocks: Option<Vec<bool>>,
    body_c: Option<(usize, usize)>,
    body_j: Option<(usize, usize)>,
    group: Option<usize>,
}

impl PartialSite {
    fn into_site(self) -> Site {
        Site {
            entry: self.entry,
            exit: self.exit,
            test: self.test,
            bottom: self.bottom,
            ray: self.ray,
            view: self.view,
            roots: self.roots,
            flags: self.flags,
            mask: self.mask,
            tmin: self.tmin,
            outputs: self.outputs,
            loads: self.loads,
            tri_present: self.tri_present,
            body: self.body,
            group: self.group,
            view_slot: 0,
            heap_view: false,
            counter_ordinal: None,
        }
    }
}

/// Extracts ray registers from the top-level node test instruction.
fn extract_ray(inst: &Inst, is_bvh32: bool) -> Result<[u8; 7], String> {
    let Fields::Image { addr, .. } = &inst.fields else {
        return Err("node test is not an image instruction".into());
    };
    let node_dwords = if is_bvh32 { 1 } else { 2 };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(regs_of)
        .filter_map(|r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        })
        .collect();
    if regs.len() != node_dwords + 10 {
        return Err(format!("unexpected node test address operand count {}", regs.len()));
    }
    let mut ray = [0u8; 7];
    ray.copy_from_slice(&regs[node_dwords..node_dwords + 7]);
    Ok(ray)
}

/// Backward SSA search from the node test's address (`bvh64`) or descriptor (`bvh32`)
/// to locate the `s_load_dwordx4` of the structure view outside `w`.
fn find_view_load(ctx: &Ctx, test_pos: (usize, usize), is_bvh32: bool, w: &[bool]) -> Result<usize, String> {
    let test = &ctx.p.blocks[test_pos.0].insts[test_pos.1];
    let mut seeds: Vec<Value> = Vec::new();
    match (&test.fields, is_bvh32) {
        (Fields::Image { addr, .. }, false) => {
            for r in addr.iter().flat_map(regs_of).take(2) {
                if let Some(v) = test.read(r) {
                    seeds.push(v);
                }
            }
        }
        (Fields::Image { rsrc, .. }, true) => {
            if let Some(&r) = regs_of(rsrc).first()
                && let Some(v) = test.read(r)
            {
                seeds.push(v);
            }
        }
        _ => return Err("node test is not an image instruction".into()),
    }
    let mut visited: HashSet<Value> = HashSet::new();
    let mut queue: VecDeque<Value> = seeds.into_iter().collect();
    let mut candidates: BTreeSet<usize> = BTreeSet::new();
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) {
            continue;
        }
        if let Some(&(b, pi)) = ctx.phi_def.get(&v) {
            for &arg in &ctx.p.blocks[b].phis[pi].args {
                queue.push_back(arg);
            }
        } else if let Some(&(b, i)) = ctx.inst_def.get(&v) {
            let inst = &ctx.p.blocks[b].insts[i];
            if inst.name() == "s_load_dwordx4" && !w[b] {
                candidates.insert(inst.machine.offset);
                continue;
            }
            if let Some(data) = data_sources(inst) {
                for &(r, rv) in &inst.reads {
                    if data.contains(&r) {
                        queue.push_back(rv);
                    }
                }
            }
        }
    }
    // Verify each candidate via forward `follow` (matching `plan::memory_check`).
    let mut verified: Vec<usize> = Vec::new();
    for offset in candidates {
        let Ok(words) = view_words(ctx.p, offset) else { continue };
        let mut from = words;
        while ctx.rpo.iter().fold(false, |c, &b| super::follow(&ctx.p.blocks[b], &mut from) | c) {}
        let feeds = match (&test.fields, is_bvh32) {
            (Fields::Image { addr, .. }, false) => {
                addr.iter().flat_map(regs_of).take(2).any(|r| test.read(r).is_some_and(|v| from.contains(&v)))
            }
            (Fields::Image { rsrc, .. }, true) => {
                regs_of(rsrc).first().is_some_and(|&r| test.read(r).is_some_and(|v| from.contains(&v)))
            }
            _ => false,
        };
        if feeds {
            verified.push(offset);
        }
    }
    match verified.as_slice() {
        [only] => Ok(*only),
        [] => Err("no structure view s_load_dwordx4 found".into()),
        many => {
            // Prefer a view load whose words feed a +48 root load outside `w`.
            for &offset in many {
                if let Ok(words) = view_words(ctx.p, offset) {
                    let mut from = words;
                    while ctx
                        .rpo
                        .iter()
                        .filter(|&&b| !w[b])
                        .fold(false, |c, &b| super::follow(&ctx.p.blocks[b], &mut from) | c)
                    {}
                    let has_root = ctx.rpo.iter().filter(|&&b| !w[b]).any(|&b| {
                        ctx.p.blocks[b].insts.iter().any(|inst| {
                            matches!(inst.name(), "global_load_dword" | "s_load_dword")
                                && super::reads_any(ctx.p, inst, &from)
                        })
                    });
                    if has_root {
                        return Ok(offset);
                    }
                }
            }
            Ok(many[0])
        }
    }
}

/// Forward-follows copies (`v_mov_b32`, `s_mov_b32`) and phis inside `w` (outside
/// `skip_body` if given) from `seeds`.
fn follow_copies_in_walk(
    ctx: &Ctx,
    w: &[bool],
    skip_body: Option<&BodyRange>,
    seeds: impl IntoIterator<Item = Value>,
) -> HashSet<Value> {
    let mut set: HashSet<Value> = seeds.into_iter().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            if skip_body.is_none_or(|r| !r.phis(b)) {
                for ph in &ctx.p.blocks[b].phis {
                    if ph.args.iter().any(|a| set.contains(a)) {
                        changed |= set.insert(ph.value);
                    }
                }
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                let is_copy = match &inst.fields {
                    Fields::Valu(v) => {
                        inst.name() == "v_mov_b32"
                            && v.abs == 0
                            && v.neg == 0
                            && v.opsel == 0
                            && !v.clamp
                            && v.omod == 0
                            && v.sdwa.is_none()
                            && v.dpp.is_none()
                    }
                    Fields::Sop { .. } => inst.name() == "s_mov_b32",
                    _ => false,
                };
                if is_copy
                    && let Some(src_v) = first_operand_value(ctx.p, inst)
                    && set.contains(&src_v)
                {
                    for &(_, wv) in &inst.writes {
                        changed |= set.insert(wv);
                    }
                }
            }
        }
    }
    set
}

fn first_operand_value(p: &Program, inst: &Inst) -> Option<Value> {
    let op_reads = crate::ir::operand_reads(p, inst);
    let r = op_reads.iter().find(|r| !matches!(r, Reg::S(c) if *c >= EXEC))?;
    inst.read(*r)
}

/// Lightweight body range used during discovery.
#[derive(Clone)]
struct BodyRange {
    c: (usize, usize),
    j: (usize, usize),
    blocks: Vec<bool>,
}

impl BodyRange {
    fn contains(&self, b: usize, i: usize) -> bool {
        self.blocks[b] && (b != self.c.0 || i >= self.c.1) && (b != self.j.0 || i < self.j.1)
    }

    fn phis(&self, b: usize) -> bool {
        self.blocks[b] && b != self.c.0
    }
}

/// Values identified on the triangle intersection path inside a walk.
struct TriValues {
    rcp: HashSet<Value>,
    t: HashSet<Value>,
    bary_i: HashSet<Value>,
    bary_j: HashSet<Value>,
    hitkind: HashSet<Value>,
    winding: HashSet<Value>,
    front_bit: HashSet<Value>,
}

fn analyze_triangle_values(
    ctx: &Ctx,
    w: &[bool],
    tri_test: (usize, usize),
    skip_body: Option<&BodyRange>,
) -> Result<TriValues, String> {
    let test = &ctx.p.blocks[tri_test.0].insts[tri_test.1];
    if test.writes.len() < 4 {
        return Err("triangle node test writes fewer than 4 dwords".into());
    }
    let res0 = follow_copies_in_walk(ctx, w, skip_body, [test.writes[0].1]);
    let res1 = follow_copies_in_walk(ctx, w, skip_body, [test.writes[1].1]);
    let res2 = follow_copies_in_walk(ctx, w, skip_body, [test.writes[2].1]);
    let res3 = follow_copies_in_walk(ctx, w, skip_body, [test.writes[3].1]);

    // Find `v_rcp_f32` of `res1` (denominator).
    let mut rcp_seeds = Vec::new();
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if inst.name() == "v_rcp_f32"
                && inst.reads.iter().any(|(_, v)| res1.contains(v))
                && let Some(&(_, wv)) = inst.writes.first()
            {
                rcp_seeds.push(wv);
            }
        }
    }
    if rcp_seeds.is_empty() {
        return Err("no v_rcp_f32 of triangle denominator found".into());
    }
    let rcp = follow_copies_in_walk(ctx, w, skip_body, rcp_seeds);

    let mut t_seeds = Vec::new();
    let mut bi_seeds = Vec::new();
    let mut bj_seeds = Vec::new();
    let mut hk_seeds = Vec::new();
    let mut winding_seeds = Vec::new();
    let mut front_bit_seeds = Vec::new();

    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            let name = inst.name();
            if name == "v_cmp_lt_f32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && constant(&v.src[0]) == Some(0)
                && regs_of(&v.src[1]).first().and_then(|&r| inst.read(r)).is_some_and(|val| rcp.contains(&val))
                && let Some(&(_, dst)) = inst.writes.first()
            {
                front_bit_seeds.push(dst);
            }
            if name == "v_cmp_gt_f32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && constant(&v.src[1]) == Some(0)
                && regs_of(&v.src[0]).first().and_then(|&r| inst.read(r)).is_some_and(|val| rcp.contains(&val))
                && let Some(&(_, dst)) = inst.writes.first()
            {
                front_bit_seeds.push(dst);
            }
            if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 2
            {
                let r0 = regs_of(&v.src[0]).first().and_then(|&r| inst.read(r));
                let r1 = regs_of(&v.src[1]).first().and_then(|&r| inst.read(r));
                let (Some(v0), Some(v1)) = (r0, r1) else { continue };
                let other = if rcp.contains(&v0) {
                    Some(v1)
                } else if rcp.contains(&v1) {
                    Some(v0)
                } else {
                    None
                };
                if let (Some(o), Some(&(_, dst))) = (other, inst.writes.first()) {
                    if res0.contains(&o) {
                        t_seeds.push(dst);
                    } else if res2.contains(&o) {
                        bi_seeds.push(dst);
                    } else if res3.contains(&o) {
                        bj_seeds.push(dst);
                    }
                }
            }
            // Winding bit: `v_bfe_u32 dst, state, 1, 1` on the triangle path.
            if name == "v_bfe_u32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 3
                && constant(&v.src[1]) == Some(1)
                && constant(&v.src[2]) == Some(1)
                && let Some(&(_, dst)) = inst.writes.first()
            {
                winding_seeds.push(dst);
            }
            // HitKind: `v_cndmask_b32` selecting between 0xFE and 0xFF.
            if name == "v_cndmask_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 2
            {
                let is_fe_or_ff = |op: &Operand| -> Option<u32> {
                    if let Some(c) = constant(op) {
                        return (c == 0xFE || c == 0xFF).then_some(c);
                    }
                    let r = *regs_of(op).first()?;
                    let val = inst.read(r)?;
                    const_value_of(ctx, val).filter(|&c| c == 0xFE || c == 0xFF)
                };
                if let (Some(a), Some(b_c)) = (is_fe_or_ff(&v.src[0]), is_fe_or_ff(&v.src[1]))
                    && a != b_c
                    && let Some(&(_, dst)) = inst.writes.first()
                {
                    hk_seeds.push(dst);
                }
            }
        }
    }
    if t_seeds.is_empty() {
        return Err("no triangle t = rcp * num found".into());
    }
    let winding = follow_copies_in_walk(ctx, w, skip_body, winding_seeds);
    // HitKind may be XORed with `winding` (`v_xor_b32 hk, winding, hk`).
    let mut hitkind = follow_copies_in_walk(ctx, w, skip_body, hk_seeds);
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if inst.name() == "v_xor_b32"
                && inst.reads.iter().any(|(_, v)| hitkind.contains(v))
                && inst.reads.iter().any(|(_, v)| winding.contains(v))
                && let Some(&(_, dst)) = inst.writes.first()
            {
                hitkind.insert(dst);
            }
        }
    }
    hitkind = follow_copies_in_walk(ctx, w, skip_body, hitkind);

    Ok(TriValues {
        rcp,
        t: follow_copies_in_walk(ctx, w, skip_body, t_seeds),
        bary_i: follow_copies_in_walk(ctx, w, skip_body, bi_seeds),
        bary_j: follow_copies_in_walk(ctx, w, skip_body, bj_seeds),
        hitkind,
        winding,
        front_bit: follow_copies_in_walk(ctx, w, skip_body, front_bit_seeds),
    })
}

/// If SSA value `v` is directly defined by a constant-producing instruction, returns its constant.
fn const_value_of(ctx: &Ctx, v: Value) -> Option<u32> {
    let &(b, i) = ctx.inst_def.get(&v)?;
    let inst = &ctx.p.blocks[b].insts[i];
    match &inst.fields {
        Fields::Valu(valu)
            if inst.name() == "v_mov_b32"
                && valu.abs == 0
                && valu.neg == 0
                && valu.opsel == 0
                && !valu.clamp
                && valu.omod == 0
                && valu.sdwa.is_none()
                && valu.dpp.is_none() =>
        {
            valu.src.first().and_then(constant)
        }
        Fields::Sop { src, .. } if inst.name() == "s_mov_b32" => src.first().and_then(constant),
        Fields::Sop { src, .. } if inst.name() == "s_brev_b32" => {
            src.first().and_then(constant).map(u32::reverse_bits)
        }
        Fields::Sop { imm: Some(imm), .. } if inst.name() == "s_movk_i32" => {
            Some(i32::from(*imm as i16) as u32)
        }
        _ => None,
    }
}

/// Evaluates an operand as a constant directly or via a single constant-defining SSA instruction.
fn const_operand(ctx: &Ctx, inst: &Inst, op: &Operand) -> Option<u32> {
    constant(op).or_else(|| regs_of(op).first().and_then(|&r| inst.read(r)).and_then(|v| const_value_of(ctx, v)))
}

/// Decodes a GFX10 inline float constant or literal operand.
fn float_constant(op: &Operand) -> Option<f32> {
    match *op {
        Operand::Const(128) => Some(0.0),
        Operand::Const(240) => Some(0.5),
        Operand::Const(241) => Some(-0.5),
        Operand::Const(242) => Some(1.0),
        Operand::Const(243) => Some(-1.0),
        Operand::Const(244) => Some(2.0),
        Operand::Const(245) => Some(-2.0),
        Operand::Const(246) => Some(4.0),
        Operand::Const(247) => Some(-4.0),
        Operand::Const(248) => Some(f32::from_bits(0x3E22_F983)),
        Operand::Literal(bits) => Some(f32::from_bits(bits)),
        _ => None,
    }
}

/// Recovers `Tmin` from the triangle `t` comparisons inside `w` (outside any body).
fn find_tmin(
    ctx: &Ctx,
    w: &[bool],
    ray_tmax: u8,
    tri: &TriValues,
    skip_body: Option<&BodyRange>,
) -> Result<Tmin, String> {
    let walk_writes_v = |reg: u8| -> bool {
        ctx.rpo.iter().filter(|&&b| w[b]).any(|&b| {
            ctx.p.blocks[b]
                .insts
                .iter()
                .any(|inst| inst.write(Reg::V(reg)).is_some())
        })
    };
    let tmax_vals: HashSet<Value> = {
        let mut s = HashSet::new();
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            for ph in &ctx.p.blocks[b].phis {
                if ph.reg == Reg::V(ray_tmax) {
                    s.insert(ph.value);
                    s.extend(ph.args.iter().copied());
                }
            }
            for inst in &ctx.p.blocks[b].insts {
                if let Some(v) = inst.read(Reg::V(ray_tmax)) {
                    s.insert(v);
                }
                if let Some(v) = inst.write(Reg::V(ray_tmax)) {
                    s.insert(v);
                }
            }
        }
        s
    };

    let mut found: Option<Tmin> = None;
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            let name = inst.name();
            if !(name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")) || !name.ends_with("_f32") {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.src.len() != 2 {
                continue;
            }
            let op_is_t = |op: &Operand| -> bool {
                regs_of(op)
                    .first()
                    .and_then(|&r| inst.read(r))
                    .is_some_and(|val| tri.t.contains(&val))
            };
            let other = if op_is_t(&v.src[0]) {
                &v.src[1]
            } else if op_is_t(&v.src[1]) {
                &v.src[0]
            } else {
                continue;
            };
            // Skip comparison against `tmax` (`ray[0]`).
            if let Some(&r) = regs_of(other).first() {
                if r == Reg::V(ray_tmax) || inst.read(r).is_some_and(|val| tmax_vals.contains(&val)) {
                    continue;
                }
            }
            if let Some(f) = float_constant(other) {
                found = Some(Tmin::Const(f));
                break;
            }
            if let Operand::Vector { reg, dwords: 1 } = *other
                && !walk_writes_v(reg)
            {
                found = Some(Tmin::Reg { reg, test: inst.machine.offset });
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }
    found.ok_or_else(|| "could not determine t min from triangle test".into())
}

/// Checks if SSA value `v` is a 0/1 boolean produced by `v_cndmask_b32 _, 0, 1, _`.
fn is_bool01_vgpr(ctx: &Ctx, v: Value) -> bool {
    let Some(&(b, i)) = ctx.inst_def.get(&v) else { return false };
    let inst = &ctx.p.blocks[b].insts[i];
    if inst.name() != "v_cndmask_b32" {
        return false;
    }
    let Fields::Valu(valu) = &inst.fields else { return false };
    if valu.src.len() < 2 {
        return false;
    }
    matches!(
        (constant(&valu.src[0]), constant(&valu.src[1])),
        (Some(0), Some(1)) | (Some(1), Some(0))
    )
}

/// Checks whether any instruction inside walk `w` writes register `r`.
fn walk_writes_reg(ctx: &Ctx, w: &[bool], r: Reg) -> bool {
    ctx.rpo
        .iter()
        .filter(|&&b| w[b])
        .any(|&b| ctx.p.blocks[b].insts.iter().any(|inst| inst.write(r).is_some()))
}

/// Decodes a dynamic shifted instance mask (`s_lshl_b32 _, r, 24` or `v_lshlrev_b32 _, 24, r`)
/// whose source register `r` is invariant across walk `w`.
fn decode_dynamic_shifted_mask(ctx: &Ctx, w: &[bool], inst: &Inst, op: &Operand) -> Option<Reg> {
    let r = *regs_of(op).first()?;
    let val = inst.read(r)?;
    let &(db, di) = ctx.inst_def.get(&val)?;
    let def = &ctx.p.blocks[db].insts[di];
    let src_op = match &def.fields {
        Fields::Sop { src, .. } if def.name() == "s_lshl_b32" && src.len() == 2 && constant(&src[1]) == Some(24) => {
            &src[0]
        }
        Fields::Valu(v) if def.name() == "v_lshlrev_b32" && v.src.len() == 2 && constant(&v.src[0]) == Some(24) => {
            &v.src[1]
        }
        _ => return None,
    };
    let src_r = *regs_of(src_op).first()?;
    if !walk_writes_reg(ctx, w, src_r) {
        return Some(src_r);
    }
    None
}

/// Decodes the 8-bit instance mask (constant or dynamic register) from uses of `inst48`
/// (`instance +48`) inside `w`.
fn decode_mask_from_inst48(ctx: &Ctx, w: &[bool], skip_body: Option<&BodyRange>, inst48_seeds: &[Value]) -> Option<Mask> {
    let vals = follow_copies_in_walk(ctx, w, skip_body, inst48_seeds.iter().copied());
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            let name = inst.name();
            let op_is_48 = |op: &Operand| -> bool {
                regs_of(op)
                    .first()
                    .and_then(|&r| inst.read(r))
                    .is_some_and(|v| vals.contains(&v))
            };
            match &inst.fields {
                Fields::Valu(v) => {
                    // v_and_b32 dst, lit(0xMM000000) / (mask << 24), inst48
                    if name == "v_and_b32" && v.src.len() == 2 {
                        let other = if op_is_48(&v.src[0]) {
                            Some(&v.src[1])
                        } else if op_is_48(&v.src[1]) {
                            Some(&v.src[0])
                        } else {
                            None
                        };
                        if let Some(other) = other {
                            if let Some(m) = const_operand(ctx, inst, other)
                                && m != 0
                                && (m & 0x00FF_FFFF) == 0
                            {
                                return Some(Mask::Const(m >> 24));
                            }
                            if let Some(reg) = decode_dynamic_shifted_mask(ctx, w, inst, other) {
                                return Some(Mask::Reg(reg));
                            }
                        }
                    }
                    // v_cmp_lt_u32 _, lit(0x3fffffff / 0x00ffffff), inst48  or  v_cmp_gt_u32 _, inst48, lit(K)
                    if matches!(name, "v_cmp_lt_u32" | "v_cmpx_lt_u32")
                        && v.src.len() == 2
                        && op_is_48(&v.src[1])
                        && let Some(k) = const_operand(ctx, inst, &v.src[0])
                        && let Some(mask) = upper_threshold_mask(k)
                    {
                        return Some(Mask::Const(mask));
                    }
                    if matches!(name, "v_cmp_gt_u32" | "v_cmpx_gt_u32")
                        && v.src.len() == 2
                        && op_is_48(&v.src[0])
                        && let Some(k) = const_operand(ctx, inst, &v.src[1])
                        && let Some(mask) = upper_threshold_mask(k)
                    {
                        return Some(Mask::Const(mask));
                    }
                    // Signed sign-bit test (< 0) -> bit 31 = 0x80
                    if (matches!(name, "v_cmp_lt_i32" | "v_cmpx_lt_i32")
                        && v.src.len() == 2
                        && op_is_48(&v.src[0])
                        && constant(&v.src[1]) == Some(0))
                        || (matches!(name, "v_cmp_gt_i32" | "v_cmpx_gt_i32")
                            && v.src.len() == 2
                            && constant(&v.src[0]) == Some(0)
                            && op_is_48(&v.src[1]))
                    {
                        return Some(Mask::Const(0x80));
                    }
                    // v_lshrrev_b32 tmp, S, inst48 where S in 24..=31
                    if name == "v_lshrrev_b32"
                        && v.src.len() == 2
                        && op_is_48(&v.src[1])
                        && let Some(s) = constant(&v.src[0])
                        && (24..=31).contains(&s)
                        && let Some(&(_, dst)) = inst.writes.first()
                    {
                        if let Some(mask) = decode_shifted_mask(ctx, w, skip_body, dst, s) {
                            return Some(mask);
                        }
                    }
                    // v_bfe_u32 tmp, inst48, S, W
                    if name == "v_bfe_u32"
                        && v.src.len() == 3
                        && op_is_48(&v.src[0])
                        && let (Some(s), Some(width)) = (constant(&v.src[1]), constant(&v.src[2]))
                        && (24..=31).contains(&s)
                        && (1..=8).contains(&width)
                        && s + width <= 32
                    {
                        let bits = (1u32 << width) - 1;
                        return Some(Mask::Const((bits << (s - 24)) & 0xFF));
                    }
                }
                Fields::Sop { src, .. } => {
                    // s_and_b32 dst, inst48, lit(0xMM000000) / (mask << 24)
                    if name == "s_and_b32" && src.len() == 2 {
                        let other = if op_is_48(&src[0]) {
                            Some(&src[1])
                        } else if op_is_48(&src[1]) {
                            Some(&src[0])
                        } else {
                            None
                        };
                        if let Some(other) = other {
                            if let Some(m) = const_operand(ctx, inst, other)
                                && m != 0
                                && (m & 0x00FF_FFFF) == 0
                            {
                                return Some(Mask::Const(m >> 24));
                            }
                            if let Some(reg) = decode_dynamic_shifted_mask(ctx, w, inst, other) {
                                return Some(Mask::Reg(reg));
                            }
                        }
                    }
                    // s_cmp_gt_u32 inst48, lit(K) or s_cmp_lt_u32 lit(K), inst48
                    if name == "s_cmp_gt_u32"
                        && src.len() == 2
                        && op_is_48(&src[0])
                        && let Some(k) = const_operand(ctx, inst, &src[1])
                        && let Some(mask) = upper_threshold_mask(k)
                    {
                        return Some(Mask::Const(mask));
                    }
                    if name == "s_cmp_lt_u32"
                        && src.len() == 2
                        && op_is_48(&src[1])
                        && let Some(k) = const_operand(ctx, inst, &src[0])
                        && let Some(mask) = upper_threshold_mask(k)
                    {
                        return Some(Mask::Const(mask));
                    }
                    // s_cmp_lt_i32 inst48, 0 or s_cmp_gt_i32 0, inst48
                    if (name == "s_cmp_lt_i32" && src.len() == 2 && op_is_48(&src[0]) && constant(&src[1]) == Some(0))
                        || (name == "s_cmp_gt_i32" && src.len() == 2 && constant(&src[0]) == Some(0) && op_is_48(&src[1]))
                    {
                        return Some(Mask::Const(0x80));
                    }
                    // s_bitcmp1_b32 inst48, S
                    if name == "s_bitcmp1_b32"
                        && src.len() == 2
                        && op_is_48(&src[0])
                        && let Some(s) = constant(&src[1])
                        && (24..=31).contains(&s)
                    {
                        return Some(Mask::Const(1u32 << (s - 24)));
                    }
                    // s_lshr_b32 tmp, inst48, S
                    if name == "s_lshr_b32"
                        && src.len() == 2
                        && op_is_48(&src[0])
                        && let Some(s) = constant(&src[1])
                        && (24..=31).contains(&s)
                        && let Some(&(_, dst)) = inst.writes.first()
                    {
                        if let Some(mask) = decode_shifted_mask(ctx, w, skip_body, dst, s) {
                            return Some(mask);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Maps `K == (1 << S) - 1` (for `S in 24..=31`) to the tested upper-byte bitmask.
fn upper_threshold_mask(k: u32) -> Option<u32> {
    for s in 24u32..=31 {
        if k == (1u32 << s) - 1 {
            return Some((0xFFu32 << (s - 24)) & 0xFF);
        }
    }
    None
}

/// Decodes the mask tested on `shifted = inst48 >> shift` (`shift in 24..=31`).
fn decode_shifted_mask(ctx: &Ctx, w: &[bool], skip_body: Option<&BodyRange>, shifted: Value, shift: u32) -> Option<Mask> {
    if shift == 31 {
        return Some(Mask::Const(0x80));
    }
    let uses = ctx.uses.get(&shifted)?;
    for &(ub, ui) in uses {
        if !w[ub] || skip_body.is_some_and(|r| r.contains(ub, ui)) {
            continue;
        }
        let uinst = &ctx.p.blocks[ub].insts[ui];
        match &uinst.fields {
            Fields::Valu(v) if uinst.name() == "v_and_b32" && v.src.len() == 2 => {
                let other = if regs_of(&v.src[0]).first().and_then(|&r| uinst.read(r)) == Some(shifted) {
                    &v.src[1]
                } else {
                    &v.src[0]
                };
                if let Some(m) = constant(other) {
                    return Some(Mask::Const((m << (shift - 24)) & 0xFF));
                }
                if let Some(ov) = regs_of(other).first().and_then(|&r| uinst.read(r))
                    && is_bool01_vgpr(ctx, ov)
                {
                    return Some(Mask::Const(1u32 << (shift - 24)));
                }
                if shift == 24
                    && let Some(&reg) = regs_of(other).first()
                    && !walk_writes_reg(ctx, w, reg)
                {
                    return Some(Mask::Reg(reg));
                }
            }
            Fields::Sop { src, .. } if uinst.name() == "s_and_b32" && src.len() == 2 => {
                let other = if regs_of(&src[0]).first().and_then(|&r| uinst.read(r)) == Some(shifted) {
                    &src[1]
                } else {
                    &src[0]
                };
                if let Some(m) = constant(other) {
                    return Some(Mask::Const((m << (shift - 24)) & 0xFF));
                }
                if shift == 24
                    && let Some(&reg) = regs_of(other).first()
                    && !walk_writes_reg(ctx, w, reg)
                {
                    return Some(Mask::Reg(reg));
                }
            }
            _ => {}
        }
    }
    // Direct non-zero test on `inst48 >> shift` tests bits `shift..=31`.
    Some(Mask::Const((0xFFu32 << (shift - 24)) & 0xFF))
}

/// Checks if `addr_lo` derives from adding/ORing byte offset `target` (or `inst_off == target`).
fn has_addr_offset(ctx: &Ctx, inst: &Inst, addr_lo_val: Value, inst_off: i32, target: u32) -> bool {
    if inst_off == target as i32 {
        return true;
    }
    let mut visited = HashSet::new();
    let mut queue = VecDeque::from([addr_lo_val]);
    let mut steps = 0;
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) || steps > 24 {
            continue;
        }
        steps += 1;
        if let Some(&(b, pi)) = ctx.phi_def.get(&v) {
            for &arg in &ctx.p.blocks[b].phis[pi].args {
                queue.push_back(arg);
            }
            continue;
        }
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        let def = &ctx.p.blocks[b].insts[i];
        let name = def.name();
        match &def.fields {
            Fields::Valu(valu) if matches!(name, "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32") => {
                if valu.src.iter().any(|s| constant(s) == Some(target)) {
                    return true;
                }
            }
            Fields::Sop { src, .. } if matches!(name, "s_or_b32" | "s_add_u32" | "s_add_i32") => {
                if src.iter().any(|s| constant(s) == Some(target)) {
                    return true;
                }
            }
            Fields::Valu(_) if matches!(name, "v_mov_b32" | "v_readfirstlane_b32") => {
                if let Some(sv) = first_operand_value(ctx.p, def) {
                    queue.push_back(sv);
                }
            }
            Fields::Valu(valu) if name == "v_cndmask_b32" => {
                for s in valu.src.iter().take(2) {
                    for r in regs_of(s) {
                        if let Some(rv) = def.read(r) {
                            queue.push_back(rv);
                        }
                    }
                }
            }
            Fields::Sop { .. } if name == "s_mov_b32" => {
                if let Some(sv) = first_operand_value(ctx.p, def) {
                    queue.push_back(sv);
                }
            }
            _ => {}
        }
    }
    let _ = inst;
    false
}

/// Finds the instance mask by locating the instance +48 load inside `w`.
fn find_mask(ctx: &Ctx, w: &[bool], is_bvh32: bool, skip_body: Option<&BodyRange>) -> Result<Mask, String> {
    let mut inst48_vals: Vec<Value> = Vec::new();
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if !is_bvh32 {
                if matches!(inst.name(), "global_load_dwordx4" | "global_load_dword")
                    && let Fields::Flat { addr: Some(addr), offset, .. } = &inst.fields
                    && let Some(&r0) = regs_of(addr).first()
                    && let Some(av) = inst.read(r0)
                    && has_addr_offset(ctx, inst, av, i32::from(*offset), 48)
                    && let Some(&(_, dst0)) = inst.writes.first()
                {
                    inst48_vals.push(dst0);
                }
            } else if matches!(inst.name(), "s_load_dwordx4" | "s_load_dword")
                && let Fields::Smem { base, offset, .. } = &inst.fields
            {
                let off_match = *offset == 48
                    || regs_of(base)
                        .first()
                        .and_then(|&r| inst.read(r))
                        .is_some_and(|av| has_addr_offset(ctx, inst, av, 0, 48));
                if off_match && let Some(&(_, dst0)) = inst.writes.first() {
                    inst48_vals.push(dst0);
                }
            }
        }
    }
    // Try decoding each candidate individually so a triangle +48 load doesn't shadow instance +48.
    for v in &inst48_vals {
        if let Some(mask) = decode_mask_from_inst48(ctx, w, skip_body, &[*v]) {
            return Ok(mask);
        }
    }
    Err("could not determine instance mask".into())
}

/// Extracts the dynamic ray flags register from a cull factor defined by
/// `v_max_i32(_, -1, v_bfe_i32(_, flags_reg, 4, 2))` or `v_bfe_i32(_, flags_reg, 4, 2)`.
fn decode_dynamic_flags_reg(ctx: &Ctx, w: &[bool], cinst: &Inst, cv: &crate::gfx10::Valu) -> Option<Reg> {
    for op in &cv.src {
        let Some(&r) = regs_of(op).first() else { continue };
        let Some(mut val) = cinst.read(r) else { continue };
        if let Some(&(mb, mi)) = ctx.inst_def.get(&val) {
            let minst = &ctx.p.blocks[mb].insts[mi];
            if minst.name() == "v_max_i32"
                && let Fields::Valu(mv) = &minst.fields
                && mv.src.len() == 2
            {
                let inner = if constant(&mv.src[0]) == Some(0xFFFF_FFFF) {
                    Some(&mv.src[1])
                } else if constant(&mv.src[1]) == Some(0xFFFF_FFFF) {
                    Some(&mv.src[0])
                } else {
                    None
                };
                if let Some(inner_op) = inner
                    && let Some(&ir) = regs_of(inner_op).first()
                    && let Some(iv) = minst.read(ir)
                {
                    val = iv;
                }
            }
        }
        let Some(&(bb, bi)) = ctx.inst_def.get(&val) else { continue };
        let binst = &ctx.p.blocks[bb].insts[bi];
        if binst.name() == "v_bfe_i32"
            && let Fields::Valu(bv) = &binst.fields
            && bv.src.len() == 3
            && constant(&bv.src[1]) == Some(4)
            && constant(&bv.src[2]) == Some(2)
            && let Some(&flags_reg) = regs_of(&bv.src[0]).first()
            && !walk_writes_reg(ctx, w, flags_reg)
        {
            return Some(flags_reg);
        }
    }
    None
}

/// Decodes cull and opacity ray flags (constant or dynamic register) from
/// `v_bfi_b32 _, 60, v_flags, _` and the triangle path inside `w`.
fn find_cull_and_opacity_flags(
    ctx: &Ctx,
    w: &[bool],
    has_body: bool,
    skip_body: Option<&BodyRange>,
) -> Result<Flags, String> {
    // Locate `v_bfi_b32 v_state, 60, v_flags, v_state` inside `w`.
    let mut bfi_flags: Option<Value> = None;
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if inst.name() == "v_bfi_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 3
                && constant(&v.src[0]) == Some(60)
                && let Some(&r) = regs_of(&v.src[1]).first()
                && let Some(val) = inst.read(r)
            {
                bfi_flags = Some(val);
                break;
            }
        }
        if bfi_flags.is_some() {
            break;
        }
    }
    let Some(mut flags_val) = bfi_flags else {
        return Err("could not locate instance flag packing (v_bfi_b32 60)".into());
    };
    // Unwrap optional `v_lshlrev_b32 v_flags, 2, v_flags` shifting bits 0..3 into bits 2..5
    // before `v_bfi_b32 ..., 60, v_flags, ...` (`60 = 0b11_1100`).
    if let Some(&(sb, si)) = ctx.inst_def.get(&flags_val) {
        let sinst = &ctx.p.blocks[sb].insts[si];
        if sinst.name() == "v_lshlrev_b32"
            && let Fields::Valu(sv) = &sinst.fields
            && sv.src.len() == 2
            && constant(&sv.src[0]) == Some(2)
            && let Some(&r) = regs_of(&sv.src[1]).first()
            && let Some(prev) = sinst.read(r)
        {
            flags_val = prev;
        }
    }
    let &(fb, fi) = ctx.inst_def.get(&flags_val).ok_or("instance flags value has no defining instruction")?;
    let finst = &ctx.p.blocks[fb].insts[fi];
    let Fields::Valu(fv) = &finst.fields else {
        return Err("instance flags packing is not a VALU instruction".into());
    };

    // Extract `(cull_val, opac_op)` from `v_and_or_b32 dst, cull, 3, opac` or
    // `v_or_b32 dst, opac, (v_and_b32 3, cull)`.
    let (cull_val, opac_const) = match finst.name() {
        "v_and_or_b32" if fv.src.len() == 3 && constant(&fv.src[1]) == Some(3) => {
            let cv = regs_of(&fv.src[0])
                .first()
                .and_then(|&r| finst.read(r))
                .ok_or("cull input missing in v_and_or_b32")?;
            (cv, constant(&fv.src[2]))
        }
        "v_or_b32" if fv.src.len() == 2 => {
            // Find which operand comes from `v_and_b32 ..., 3, cull`.
            let unwrap_and3 = |op: &Operand| -> Option<Value> {
                let r = *regs_of(op).first()?;
                let val = finst.read(r)?;
                let &(ab, ai) = ctx.inst_def.get(&val)?;
                let ainst = &ctx.p.blocks[ab].insts[ai];
                if ainst.name() == "v_and_b32"
                    && let Fields::Valu(av) = &ainst.fields
                    && av.src.len() == 2
                {
                    if constant(&av.src[0]) == Some(3) {
                        return regs_of(&av.src[1]).first().and_then(|&rr| ainst.read(rr));
                    }
                    if constant(&av.src[1]) == Some(3) {
                        return regs_of(&av.src[0]).first().and_then(|&rr| ainst.read(rr));
                    }
                }
                None
            };
            if let Some(cv) = unwrap_and3(&fv.src[0]) {
                (cv, constant(&fv.src[1]))
            } else if let Some(cv) = unwrap_and3(&fv.src[1]) {
                (cv, constant(&fv.src[0]))
            } else {
                return Err("could not unpack cull/opacity from v_or_b32".into());
            }
        }
        other => return Err(format!("unexpected instance flag combiner {other}")),
    };

    // Decode cull flag from `v_mul_i32_i24 v_cull, K, v_prev`, or dynamic ray flags register
    // from `v_mul_i32_i24 v_cull, v_prev, v_max_i32(-1, v_bfe_i32(v_flags, 4, 2))`.
    let &(cb, ci) = ctx.inst_def.get(&cull_val).ok_or("cull multiplier has no defining instruction")?;
    let cinst = &ctx.p.blocks[cb].insts[ci];
    if cinst.name() != "v_mul_i32_i24" {
        return Err(format!("cull value defined by {}, expected v_mul_i32_i24", cinst.name()));
    }
    let Fields::Valu(cv) = &cinst.fields else {
        return Err("cull multiplier is not VALU".into());
    };
    let cull_k = cv.src.iter().find_map(constant);
    if cull_k.is_none() {
        let flags_reg = decode_dynamic_flags_reg(ctx, w, cinst, cv)
            .ok_or("dynamic per-lane cull flags pattern not recognized")?;
        let static_or = match opac_const {
            Some(4) => FORCE_OPAQUE,
            Some(8) => FORCE_NON_OPAQUE,
            Some(other) => return Err(format!("unexpected constant opacity bits {other:#x}")),
            None => 0,
        };
        return Ok(Flags::Dynamic { reg: flags_reg, static_or });
    }
    let cull_flag = match cull_k {
        Some(0) => 0,
        Some(1) => CULL_BACK_FACING_TRIANGLES,
        Some(0xFFFF_FFFF) => CULL_FRONT_FACING_TRIANGLES,
        None => unreachable!(),
        Some(k) => return Err(format!("unexpected cull multiplier {k:#x}")),
    };

    // Decode opacity flag.
    let opac_flag = match opac_const {
        Some(4) => FORCE_OPAQUE,
        Some(8) => FORCE_NON_OPAQUE,
        Some(other) => return Err(format!("unexpected constant opacity bits {other:#x}")),
        None => {
            if has_body {
                0
            } else {
                // No candidate body: check whether the triangle path inspects opacity bits
                // (state bits 4..5 via `v_bfe_u32 _, state, 4, 2`) to cull non-opaque hits,
                // or ignores opacity completely (`FORCE_OPAQUE`).
                let mut reads_opac_bits = false;
                let mut dynamic_opac_cull = false;
                for &b in &ctx.rpo {
                    if !w[b] {
                        continue;
                    }
                    for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                        if skip_body.is_some_and(|r| r.contains(b, i)) {
                            continue;
                        }
                        if inst.name() == "v_bfe_u32"
                            && let Fields::Valu(v) = &inst.fields
                            && v.src.len() == 3
                            && constant(&v.src[1]) == Some(4)
                            && constant(&v.src[2]) == Some(2)
                        {
                            reads_opac_bits = true;
                        }
                        // Dynamic `RAY_FLAG_CULL_NON_OPAQUE` (0x80) per-lane check.
                        if inst.name() == "v_cndmask_b32"
                            && let Fields::Valu(v) = &inst.fields
                            && v.src.len() >= 2
                            && (constant(&v.src[0]) == Some(0x80) || constant(&v.src[1]) == Some(0x80))
                        {
                            dynamic_opac_cull = true;
                        }
                    }
                }
                if dynamic_opac_cull {
                    return Err("dynamic per-lane opacity flags are not supported".into());
                }
                if reads_opac_bits { CULL_NON_OPAQUE } else { FORCE_OPAQUE }
            }
        }
    };

    Ok(Flags::Const(cull_flag | opac_flag))
}

/// Discovered candidate body and its associated commit metadata.
struct DiscoveredBody {
    body: Body,
    range: BodyRange,
    committed_outputs: Vec<(u8, Meaning)>,
    accept_first: bool,
}

/// Searches for a candidate body (`v_cmpx_ne_u32 exec, 1, v_op`, either with a branch
/// `s_cbranch_execz` over a multi-block body or straight-line inside a single block)
/// inside `w`, along with `J`, `decision`, `commit`, `candidates`, and committed registers.
fn find_body(
    ctx: &Ctx,
    rw: &RawWalk,
    ray: &[u8; 7],
    tri_pre: &TriValues,
) -> Result<Option<DiscoveredBody>, String> {
    let w = &rw.blocks;
    // Locate `v_cmpx_ne_u32 exec, 1, v_op` inside `w`.
    enum BodyEntry {
        Branched { guard_blk: usize, body_start: usize, join_blk: usize },
        Inline { blk: usize, cmpx_idx: usize, restore_idx: usize },
    }
    let mut found_entry: Option<BodyEntry> = None;
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        let block = &ctx.p.blocks[b];
        let cmpx_pos = block.insts.iter().position(|inst| {
            inst.name() == "v_cmpx_ne_u32"
                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 2 && (constant(&v.src[0]) == Some(1) || constant(&v.src[1]) == Some(1)))
        });
        let Some(ci) = cmpx_pos else { continue };
        // Branched form: `v_cmpx_ne_u32` at tail followed by `s_cbranch_execz`.
        if let crate::ir::Exit::Branch { taken: join_blk, not_taken: body_start } = block.exit
            && block.insts.last().is_some_and(|i| i.name() == "s_cbranch_execz")
            && ci + 3 >= block.insts.len()
            && w[join_blk]
            && w[body_start]
        {
            found_entry = Some(BodyEntry::Branched { guard_blk: b, body_start, join_blk });
            break;
        }
        // Straight-line form: `v_cmpx_ne_u32` mid-block followed later in the same block by
        // `s_mov_b32 exec_lo, s_saved` / `s_mov_b64 exec, s_saved` restoring EXEC.
        if let Some(restore_idx) = ((ci + 1)..block.insts.len()).find(|&k| {
            matches!(block.insts[k].name(), "s_mov_b32" | "s_mov_b64")
                && block.insts[k].write(Reg::S(EXEC)).is_some()
        }) {
            found_entry = Some(BodyEntry::Inline { blk: b, cmpx_idx: ci, restore_idx });
            break;
        }
    }
    // Pattern B (dynamic-flag walks): `v_cmp_eq_u32 m, 1, v_op` (where `v_op` is
    // `(geom & 1) | v_bfe_u32(state, 4, 2)`), `s_xor_b32 s, m, -1`, `s_and_saveexec_b32 s, s`,
    // `s_cbranch_execz join_blk`.
    if found_entry.is_none() {
        'pat_b: for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            let block = &ctx.p.blocks[b];
            let crate::ir::Exit::Branch { taken: join_blk, not_taken: body_start } = block.exit else {
                continue;
            };
            if !w[join_blk]
                || !w[body_start]
                || !block.insts.last().is_some_and(|i| i.name() == "s_cbranch_execz")
            {
                continue;
            }
            let len = block.insts.len();
            for se_idx in len.saturating_sub(4)..len.saturating_sub(1) {
                let se = &block.insts[se_idx];
                if !matches!(se.name(), "s_and_saveexec_b32" | "s_and_saveexec_b64") {
                    continue;
                }
                let Fields::Sop { src, .. } = &se.fields else { continue };
                let Some(mask_r) = src.first().and_then(|o| regs_of(o).first().copied()) else { continue };
                let Some(mask_v) = se.read(mask_r) else { continue };
                let Some(&(xb, xi)) = ctx.inst_def.get(&mask_v) else { continue };
                let xinst = &ctx.p.blocks[xb].insts[xi];
                let op_mask_v = match &xinst.fields {
                    Fields::Sop { src: xs, .. }
                        if matches!(xinst.name(), "s_xor_b32" | "s_xor_b64") && xs.len() == 2 =>
                    {
                        let other = if constant(&xs[0]) == Some(0xFFFF_FFFF) {
                            Some(&xs[1])
                        } else if constant(&xs[1]) == Some(0xFFFF_FFFF) {
                            Some(&xs[0])
                        } else {
                            None
                        };
                        other.and_then(|o| regs_of(o).first().and_then(|&r| xinst.read(r)))
                    }
                    Fields::Sop { src: xs, .. }
                        if matches!(xinst.name(), "s_not_b32" | "s_not_b64") && xs.len() == 1 =>
                    {
                        regs_of(&xs[0]).first().and_then(|&r| xinst.read(r))
                    }
                    _ => None,
                };
                let Some(op_mask_v) = op_mask_v else { continue };
                let Some(&(cb, ci)) = ctx.inst_def.get(&op_mask_v) else { continue };
                if !w[cb] {
                    continue;
                }
                let cinst = &ctx.p.blocks[cb].insts[ci];
                if !matches!(cinst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32") {
                    continue;
                }
                let Fields::Valu(cv) = &cinst.fields else { continue };
                if cv.src.len() != 2 {
                    continue;
                }
                let op_v = if constant(&cv.src[0]) == Some(1) {
                    regs_of(&cv.src[1]).first().and_then(|&r| cinst.read(r))
                } else if constant(&cv.src[1]) == Some(1) {
                    regs_of(&cv.src[0]).first().and_then(|&r| cinst.read(r))
                } else {
                    None
                };
                let Some(op_v) = op_v else { continue };
                let Some(&(ob, oi)) = ctx.inst_def.get(&op_v) else { continue };
                let oinst = &ctx.p.blocks[ob].insts[oi];
                let is_opacity = match &oinst.fields {
                    Fields::Valu(ov)
                        if (oinst.name() == "v_and_or_b32" && ov.src.len() == 3)
                            || (oinst.name() == "v_or_b32" && ov.src.len() == 2) =>
                    {
                        ov.src.iter().any(|s| {
                            regs_of(s)
                                .first()
                                .and_then(|&r| oinst.read(r))
                                .and_then(|v| ctx.inst_def.get(&v))
                                .is_some_and(|&(fb, fi)| {
                                    let fi_inst = &ctx.p.blocks[fb].insts[fi];
                                    fi_inst.name() == "v_bfe_u32"
                                        && matches!(&fi_inst.fields, Fields::Valu(fv) if fv.src.len() == 3 && constant(&fv.src[1]) == Some(4) && constant(&fv.src[2]) == Some(2))
                                })
                        })
                    }
                    _ => false,
                };
                if is_opacity {
                    found_entry = Some(BodyEntry::Branched { guard_blk: b, body_start, join_blk });
                    break 'pat_b;
                }
            }
        }
    }
    let Some(entry) = found_entry else {
        return Ok(None);
    };

    let (c_pos, j_blk, j_search_from, j_search_to, body_blocks, wb_insts): (
        (usize, usize),
        usize,
        usize,
        usize,
        Vec<bool>,
        &[Inst],
    ) = match entry {
        BodyEntry::Branched { guard_blk, body_start, join_blk } => {
            let mut body_blocks = vec![false; ctx.p.blocks.len()];
            let mut work = vec![body_start];
            body_blocks[body_start] = true;
            while let Some(b) = work.pop() {
                for s in ctx.p.blocks[b].exit.successors() {
                    if s == join_blk {
                        continue;
                    }
                    if !w[s] {
                        return Err("candidate body leaves walk".into());
                    }
                    if !body_blocks[s] {
                        body_blocks[s] = true;
                        work.push(s);
                    }
                }
            }
            let j_preds: Vec<usize> = ctx.p.blocks[join_blk]
                .preds
                .iter()
                .copied()
                .filter(|&pred| pred != guard_blk && body_blocks[pred])
                .collect();
            if j_preds.len() != 1 {
                return Err(format!("candidate body join has {} body predecessors", j_preds.len()));
            }
            let j_blk = j_preds[0];
            let j_len = ctx.p.blocks[j_blk].insts.len();
            ((body_start, 0), j_blk, 0, j_len, body_blocks, &ctx.p.blocks[join_blk].insts)
        }
        BodyEntry::Inline { blk, cmpx_idx, restore_idx } => {
            let mut body_blocks = vec![false; ctx.p.blocks.len()];
            body_blocks[blk] = true;
            let insts = &ctx.p.blocks[blk].insts;
            // Advance C past the walk's inline HitKind/winding/bary setup instructions
            // right after `v_cmpx_ne_u32 exec, 1, v_op` (e.g., `v_mov 0xFE`, `v_cmp_lt_f32 0, rcp`,
            // `v_bfe_u32 state, 1, 1`, `v_cndmask 0xFF, 0xFE`, `v_mul_legacy_f32 rcp * res2/3`).
            let mut c_idx = cmpx_idx + 1;
            while c_idx < restore_idx {
                let inst = &insts[c_idx];
                let name = inst.name();
                let is_setup = match &inst.fields {
                    Fields::Valu(v) if name == "v_mov_b32" => {
                        v.src.first().and_then(constant) == Some(0xFE)
                            || v.src.first().and_then(constant) == Some(0xFF)
                    }
                    Fields::Valu(v) if name == "v_cmp_lt_f32" => {
                        v.src.len() == 2
                            && v.src.iter().any(|o| regs_of(o).first().and_then(|&r| inst.read(r)).is_some_and(|val| tri_pre.rcp.contains(&val)))
                    }
                    Fields::Valu(v) if name == "v_bfe_u32" => {
                        v.src.len() == 3 && constant(&v.src[1]) == Some(1) && constant(&v.src[2]) == Some(1)
                    }
                    Fields::Valu(_) if name == "v_cndmask_b32" => {
                        inst.writes.first().is_some_and(|&(_, wv)| tri_pre.hitkind.contains(&wv))
                    }
                    Fields::Valu(_) if matches!(name, "v_mul_legacy_f32" | "v_mul_f32") => {
                        inst.writes.first().is_some_and(|&(_, wv)| tri_pre.bary_i.contains(&wv) || tri_pre.bary_j.contains(&wv))
                    }
                    _ => false,
                };
                if !is_setup {
                    break;
                }
                c_idx += 1;
            }
            let wb_end = ((restore_idx + 1)..insts.len())
                .find(|&k| insts[k].write(Reg::S(EXEC)).is_some())
                .unwrap_or(insts.len());
            ((blk, c_idx), blk, c_idx, restore_idx, body_blocks, &insts[restore_idx + 1..wb_end])
        }
    };

    let c_offset = ctx.p.blocks[c_pos.0]
        .insts
        .get(c_pos.1)
        .map_or(ctx.p.blocks[c_pos.0].offset, |i| i.machine.offset);

    // Find the commit `v_cmp_{eq,ne}_{u32,i32}` + `v_cndmask_b32` group at the tail of `j_blk`.
    let j_insts = &ctx.p.blocks[j_blk].insts;
    let mut commit_group: Option<(usize, Value, u8, bool, u32, Vec<usize>)> = None;
    for ci in (j_search_from..j_search_to).rev() {
        let cmp = &j_insts[ci];
        let eq = match cmp.name() {
            "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
            "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
            _ => continue,
        };
        let Fields::Valu(cv) = &cmp.fields else { continue };
        let plain = cv.abs == 0
            && cv.neg == 0
            && cv.opsel == 0
            && !cv.clamp
            && cv.omod == 0
            && cv.sdwa.is_none()
            && cv.dpp.is_none();
        if !plain || cv.src.len() != 2 {
            continue;
        }
        let (dec, k) = match (&cv.src[0], &cv.src[1]) {
            (Operand::Vector { reg, dwords: 1 }, c) | (c, Operand::Vector { reg, dwords: 1 }) => {
                let Some(k) = constant(c) else { continue };
                (*reg, k)
            }
            _ => continue,
        };
        let Some(&(_, mask_val)) = cmp.writes.first() else { continue };
        let selects: Vec<usize> = ((ci + 1)..j_search_to)
            .filter(|&si| {
                let s = &j_insts[si];
                if s.name() != "v_cndmask_b32" {
                    return false;
                }
                let Fields::Valu(sv) = &s.fields else { return false };
                let mask_reg = match sv.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                    _ => Reg::S(crate::ir::VCC),
                };
                s.read(mask_reg) == Some(mask_val)
            })
            .collect();
        if !selects.is_empty() {
            commit_group = Some((ci, mask_val, dec, eq, k, selects));
            break;
        }
    }
    let Some((cmp_idx, _mask_val, decision, eq, k, raw_selects)) = commit_group else {
        return Err(format!("could not locate commit select group at J block {:#x}", ctx.p.blocks[j_blk].offset));
    };

    // Identify writebacks `v_mov_b32 v_comm, v_sel_dst` after EXEC restore to map select
    // outputs to loop-carried committed registers.
    let mut writeback_to: HashMap<u8, u8> = HashMap::new();
    for inst in wb_insts {
        if inst.name() == "v_mov_b32"
            && let Fields::Valu(v) = &inst.fields
            && let Some(&Operand::Vector { reg: src, dwords: 1 }) = v.src.first()
            && let Some(&(Reg::V(dst), _)) = inst.writes.first()
        {
            writeback_to.insert(src, dst);
        }
    }

    // Re-analyze triangle values strictly outside the tentative body range `c_pos..(j_blk, cmp_idx)`.
    let tri_test = rw.bottom.unwrap_or(rw.test);
    let tentative_range = BodyRange { c: c_pos, j: (j_blk, cmp_idx), blocks: body_blocks.clone() };
    let tri = analyze_triangle_values(ctx, w, tri_test, Some(&tentative_range)).unwrap_or(TriValues {
        rcp: tri_pre.rcp.clone(),
        t: tri_pre.t.clone(),
        bary_i: tri_pre.bary_i.clone(),
        bary_j: tri_pre.bary_j.clone(),
        hitkind: tri_pre.hitkind.clone(),
        winding: tri_pre.winding.clone(),
        front_bit: tri_pre.front_bit.clone(),
    });

    // Determine `on_set` (whether `src[1]` is the candidate side) by finding the select
    // whose one side is `tri.t` (the candidate t) or whose kept side matches a writeback reg.
    let mut on_set: Option<bool> = None;
    for &si in &raw_selects {
        let s = &j_insts[si];
        let Fields::Valu(sv) = &s.fields else { continue };
        let s0_t = regs_of(&sv.src[0]).first().and_then(|&r| s.read(r)).is_some_and(|v| tri.t.contains(&v));
        let s1_t = regs_of(&sv.src[1]).first().and_then(|&r| s.read(r)).is_some_and(|v| tri.t.contains(&v));
        if s1_t && !s0_t {
            on_set = Some(true);
            break;
        }
        if s0_t && !s1_t {
            on_set = Some(false);
            break;
        }
    }
    if on_set.is_none() {
        for &si in &raw_selects {
            let s = &j_insts[si];
            let Fields::Valu(sv) = &s.fields else { continue };
            let Some(&(Reg::V(dst), _)) = s.writes.first() else { continue };
            let Some(&comm) = writeback_to.get(&dst) else { continue };
            let s0_comm = sv.src[0] == Operand::Vector { reg: comm, dwords: 1 };
            let s1_comm = sv.src[1] == Operand::Vector { reg: comm, dwords: 1 };
            if s0_comm && !s1_comm {
                on_set = Some(true);
                break;
            }
            if s1_comm && !s0_comm {
                on_set = Some(false);
                break;
            }
        }
    }
    let Some(on_set) = on_set else {
        return Err("could not determine commit polarity at J".into());
    };
    let commit = if eq == on_set { Commit::Eq(k) } else { Commit::Ne(k) };

    // Filter out any body-owned `v_cndmask_b32` sharing the decision compare mask
    // (e.g. `v_cndmask_b32 v_min_front, v_min_front, v_min_tmp, s1` in inline front-face bodies,
    // where either operand was computed inside the body rather than pre-body candidate state).
    let selects: Vec<usize> = raw_selects
        .iter()
        .copied()
        .filter(|&si| {
            let s = &j_insts[si];
            let Fields::Valu(sv) = &s.fields else { return false };
            let (keep_op, cand_op) = if on_set { (&sv.src[0], &sv.src[1]) } else { (&sv.src[1], &sv.src[0]) };
            if constant(keep_op) == Some(3) && constant(cand_op) == Some(0) {
                return true;
            }
            let any_body_local = sv.src.iter().take(2).any(|op| {
                regs_of(op).first().and_then(|&r| s.read(r)).is_some_and(|v| {
                    ctx.inst_def.get(&v).is_some_and(|&(db, di)| {
                        body_blocks[db] && (db != c_pos.0 || di >= c_pos.1) && (db != j_blk || di < si)
                    })
                })
            });
            !any_body_local
        })
        .collect();
    let Some(&first_sel) = selects.first() else {
        return Err("no commit selects remained after filtering body-local selects".into());
    };
    // Place J at `cmp_idx` when no body-local select sits between `cmp_idx` and `first_sel`,
    // otherwise right at `first_sel` (keeping the body-local select inside the body).
    let j_idx = if first_sel == cmp_idx + 1 { cmp_idx } else { first_sel };
    let j_offset = j_insts[j_idx].machine.offset;
    let range = BodyRange { c: c_pos, j: (j_blk, j_idx), blocks: body_blocks };

    // Identify instance-pointer values and triangle-pointer values inside `w` (outside body).
    let (inst_ptr_vals, tri_ptr_vals) = identify_pointer_values(ctx, rw, Some(&range));

    // Classify every select in the commit group.
    let mut accept_first = false;
    let mut committed_outputs: Vec<(u8, Meaning)> = Vec::new();
    let mut cand_inst_regs: Vec<Reg> = Vec::new();
    let mut unknown_ptr_selects: Vec<(u8, Reg, Option<Value>)> = Vec::new();

    for &si in &selects {
        let s = &j_insts[si];
        let Fields::Valu(sv) = &s.fields else { continue };
        let (keep_op, cand_op) = if on_set { (&sv.src[0], &sv.src[1]) } else { (&sv.src[1], &sv.src[0]) };
        // Action select `(3, 0)` -> `ACCEPT_FIRST_HIT_AND_END_SEARCH`.
        if constant(keep_op) == Some(3) && constant(cand_op) == Some(0) {
            accept_first = true;
            continue;
        }
        let Some(&(Reg::V(dst), _)) = s.writes.first() else { continue };
        let comm_reg = match *keep_op {
            Operand::Vector { reg, dwords: 1 } => reg,
            _ => writeback_to.get(&dst).copied().unwrap_or(dst),
        };
        let Some(&cand_reg) = regs_of(cand_op).first() else { continue };
        let cand_val = s.read(cand_reg);

        if cand_val.is_some_and(|v| tri.t.contains(&v)) || comm_reg == ray[0] {
            committed_outputs.push((comm_reg, Meaning::CommittedTOrEntry));
        } else if cand_val.is_some_and(|v| tri.bary_i.contains(&v)) {
            committed_outputs.push((comm_reg, Meaning::BaryI));
        } else if cand_val.is_some_and(|v| tri.bary_j.contains(&v)) {
            committed_outputs.push((comm_reg, Meaning::BaryJ));
        } else if cand_val.is_some_and(|v| tri.hitkind.contains(&v)) {
            committed_outputs.push((comm_reg, Meaning::HitKind));
        } else {
            unknown_ptr_selects.push((comm_reg, cand_reg, cand_val));
        }
    }

    // Separate Hit vs Instance among pointer selects.
    let cand_hit = if unknown_ptr_selects.len() == 1 {
        let (comm_reg, cand_reg, _) = unknown_ptr_selects[0];
        let Reg::V(cv) = cand_reg else {
            return Err("candidate triangle pointer at J is not a VGPR".into());
        };
        committed_outputs.push((comm_reg, Meaning::Hit));
        cv
    } else if unknown_ptr_selects.len() == 2 {
        let score_inst = |cand_reg: Reg, cand_val: Option<Value>| -> i32 {
            let mut s = 0;
            if matches!(cand_reg, Reg::S(_)) {
                s += 10;
            }
            if let Some(v) = cand_val {
                if inst_ptr_vals.contains(&v) {
                    s += 5;
                }
                if tri_ptr_vals.contains(&v) {
                    s -= 5;
                }
            }
            // Strong tie-breaker from candidate usage inside the body: an instance pointer
            // feeds `+60` (Base) / `+112` (InstanceIndex) loads directly without passing
            // through a Base load, whereas a triangle pointer is added to a Base load.
            if let Some(cv) = reaching_value_at_c(ctx, &range, cand_reg) {
                s += body_pointer_role_score(ctx, &range, cv);
            }
            s
        };
        let s0 = score_inst(unknown_ptr_selects[0].1, unknown_ptr_selects[0].2);
        let s1 = score_inst(unknown_ptr_selects[1].1, unknown_ptr_selects[1].2);
        let (hit_idx, inst_idx) = if s0 <= s1 { (0, 1) } else { (1, 0) };
        let (hit_comm, hit_cand, _) = unknown_ptr_selects[hit_idx];
        let (inst_comm, inst_cand, _) = unknown_ptr_selects[inst_idx];
        let Reg::V(hcv) = hit_cand else {
            return Err("candidate triangle pointer at J is not a VGPR".into());
        };
        cand_inst_regs.push(inst_cand);
        committed_outputs.push((hit_comm, Meaning::Hit));
        committed_outputs.push((inst_comm, Meaning::Instance));
        hcv
    } else {
        return Err(format!("expected 1 or 2 pointer selects at J, found {}", unknown_ptr_selects.len()));
    };

    // Compute walk-defined registers live into the body at C.
    let walk_defined = walk_defs_outside_body(ctx.p, w, &range);
    let body_live_in = body_live_in_regs(ctx.p, &range);

    // Compute the set of values derived from `inst_ptr_vals` inside `w` (outside body)
    // so pre-shifted 32-bit scalar instance address halves (e.g., `(s62 >> 3) << 6`)
    // are recognized as `Meaning::Instance`.
    let mut inst_derived = inst_ptr_vals.clone();
    for &r in &cand_inst_regs {
        if let Some(v) = reaching_value_at_c(ctx, &range, r) {
            inst_derived.insert(v);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            if !range.phis(b) {
                for ph in &ctx.p.blocks[b].phis {
                    if ph.args.iter().any(|a| inst_derived.contains(a)) {
                        changed |= inst_derived.insert(ph.value);
                    }
                }
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if range.contains(b, i) {
                    continue;
                }
                if let Some(data) = data_sources(inst)
                    && inst.reads.iter().any(|(r, v)| data.contains(r) && inst_derived.contains(v))
                {
                    for &(_, wv) in &inst.writes {
                        changed |= inst_derived.insert(wv);
                    }
                }
            }
        }
    }

    // Classify every walk-defined register live into C.
    let mut candidates: Vec<(Reg, Meaning)> = vec![(Reg::V(cand_hit), Meaning::Hit)];
    for r in body_live_in {
        if r == Reg::S(EXEC)
            || (ctx.p.wave64 && r == Reg::S(EXEC + 1))
            || r == Reg::V(cand_hit)
            || !walk_defined.contains(&r)
        {
            continue;
        }
        // In a commit-and-terminate walk (`accept_first`), a lane that commits never
        // re-enters the candidate body, so any committed output register read inside C..J
        // still holds its pre-walk value at E (not a per-candidate value).
        if accept_first
            && matches!(r, Reg::V(v) if committed_outputs.iter().any(|&(o, _)| o == v))
        {
            continue;
        }
        let Some(val) = reaching_value_at_c(ctx, &range, r) else {
            continue;
        };
        let meaning = if tri.t.contains(&val) {
            Meaning::T
        } else if tri.bary_i.contains(&val) {
            Meaning::BaryI
        } else if tri.bary_j.contains(&val) {
            Meaning::BaryJ
        } else if tri.hitkind.contains(&val) {
            Meaning::HitKind
        } else if tri.winding.contains(&val) {
            Meaning::Zero
        } else if matches!(r, Reg::S(_)) && tri.front_bit.contains(&val) {
            Meaning::FrontFaceBit
        } else if cand_inst_regs.contains(&r) || inst_derived.contains(&val) {
            Meaning::Instance
        } else if let Some(k) = const_value_of(ctx, val) {
            if k == 0 { Meaning::Zero } else { Meaning::Const(k) }
        } else {
            // Omit registers that look live only on path-insensitive CFG paths; `plan::lane_checks`
            // performs exact lane-guarded verification and rejects any genuinely live walk def.
            continue;
        };
        candidates.push((r, meaning));
    }

    Ok(Some(DiscoveredBody {
        body: Body {
            c: c_offset,
            j: j_offset,
            decision,
            commit,
            candidates,
            loads: Vec::new(),
        },
        range,
        committed_outputs,
        accept_first,
    }))
}

/// Identifies SSA value sets of the current instance node pointer and triangle node pointer
/// inside `w` (outside `skip_body`).
fn identify_pointer_values(
    ctx: &Ctx,
    rw: &RawWalk,
    skip_body: Option<&BodyRange>,
) -> (HashSet<Value>, HashSet<Value>) {
    let w = &rw.blocks;
    let mut inst_seeds: Vec<Value> = Vec::new();
    let mut tri_seeds: Vec<Value> = Vec::new();

    let tri_test_pos = rw.bottom.unwrap_or(rw.test);
    let tri_test = &ctx.p.blocks[tri_test_pos.0].insts[tri_test_pos.1];

    if rw.bottom.is_some() {
        // 32-bit form: bottom-level `addr[0]` is the current triangle node pointer.
        if let Fields::Image { addr, .. } = &tri_test.fields
            && let Some(&r0) = regs_of(&addr[0]).first()
            && let Some(v) = tri_test.read(r0)
        {
            tri_seeds.push(v);
            // Also trace back one copy/phi so the popped node register is included.
            if let Some(&(db, di)) = ctx.inst_def.get(&v)
                && ctx.p.blocks[db].insts[di].name() == "v_mov_b32"
                && let Some(sv) = first_operand_value(ctx.p, &ctx.p.blocks[db].insts[di])
            {
                tri_seeds.push(sv);
            }
        }
        // Top-level `addr[0]` is the top-level node pointer; `v_readfirstlane_b32` of it
        // (or a scalar saved when entering the bottom level) holds the current instance pointer.
        let top_test = &ctx.p.blocks[rw.test.0].insts[rw.test.1];
        let mut top_ptrs = HashSet::new();
        if let Fields::Image { addr, .. } = &top_test.fields
            && let Some(&r0) = regs_of(&addr[0]).first()
            && let Some(v) = top_test.read(r0)
        {
            top_ptrs.insert(v);
        }
        // Include any `v_readfirstlane_b32` scalar whose result feeds a `s_lshr_b32 ..., 3`
        // (computing instance byte address) or `s_load_dwordx4` at +48 inside `w`!
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                if inst.name() == "s_lshr_b32"
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src.len() == 2
                    && constant(&src[1]) == Some(3)
                    && let Some(&r0) = regs_of(&src[0]).first()
                    && let Some(sv) = inst.read(r0)
                {
                    inst_seeds.push(sv);
                }
            }
        }
    } else {
        // 64-bit form: the active instance pointer is saved either by
        // `v_cmp_eq_u32 m6, 6, v_type; ...; v_cndmask_b32 v_inst, v_inst, v_node, m6`
        // or by a `v_mov_b32` inside the `v_cmpx_eq_u32 exec, 6` instance block.
        let mut mask6_vals: HashSet<Value> = HashSet::new();
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                if inst.name() == "v_cmp_eq_u32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() == 2
                    && (constant(&v.src[0]) == Some(6) || constant(&v.src[1]) == Some(6))
                    && let Some(&(_, mv)) = inst.writes.first()
                {
                    mask6_vals.insert(mv);
                }
            }
        }
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                if inst.name() == "v_cndmask_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() >= 2
                    && let Some(&(Reg::V(dst_reg), dst)) = inst.writes.first()
                {
                    let mask_reg = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                        _ => Reg::S(crate::ir::VCC),
                    };
                    let self_carry = v.src[..2].contains(&Operand::Vector { reg: dst_reg, dwords: 1 });
                    if self_carry
                        && inst.read(mask_reg).is_some_and(|mv| mask6_vals.contains(&mv))
                        && constant(&v.src[0]).is_none()
                        && constant(&v.src[1]).is_none()
                    {
                        inst_seeds.push(dst);
                    }
                }
            }
        }
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            let block = &ctx.p.blocks[b];
            // Check if this block is the instance-entry block (dominated by `v_cmpx_eq_u32 exec, 6`).
            let is_inst_entry = block.insts.iter().any(|inst| {
                inst.name() == "v_cmpx_eq_u32"
                    && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 2 && (constant(&v.src[0]) == Some(6) || constant(&v.src[1]) == Some(6)))
            });
            if is_inst_entry {
                let mut check_blocks = vec![b];
                if let crate::ir::Exit::Branch { not_taken, .. } = block.exit
                    && w[not_taken]
                {
                    check_blocks.push(not_taken);
                    if let crate::ir::Exit::Branch { not_taken: nt2, .. } = ctx.p.blocks[not_taken].exit
                        && w[nt2]
                    {
                        check_blocks.push(nt2);
                    }
                }
                for cb in check_blocks {
                    for (ci, inst) in ctx.p.blocks[cb].insts.iter().enumerate() {
                        if skip_body.is_some_and(|r| r.contains(cb, ci)) {
                            continue;
                        }
                        if inst.name() == "v_lshrrev_b32"
                            && let Fields::Valu(v) = &inst.fields
                            && v.src.len() == 2
                            && constant(&v.src[0]) == Some(3)
                            && let Some(&r) = regs_of(&v.src[1]).first()
                            && let Some(nv) = inst.read(r)
                        {
                            for (ci2, i2) in ctx.p.blocks[cb].insts.iter().enumerate() {
                                if skip_body.is_some_and(|r| r.contains(cb, ci2)) {
                                    continue;
                                }
                                if i2.name() == "v_mov_b32"
                                    && first_operand_value(ctx.p, i2) == Some(nv)
                                    && let Some(&(_, wv)) = i2.writes.first()
                                {
                                    inst_seeds.push(wv);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Triangle node pointer in 64-bit form: popped node pointer shifted by `>> 3`
        // (and shifted `<< 6`) to address `test` (`image_bvh64_intersect_ray`) or triangle +48!
        if let Fields::Image { addr, .. } = &tri_test.fields {
            let mut visited = HashSet::new();
            let mut q = VecDeque::new();
            for r in addr.iter().flat_map(regs_of).take(2) {
                if let Some(v) = tri_test.read(r) {
                    q.push_back(v);
                }
            }
            let mut steps = 0;
            while let Some(v) = q.pop_front() {
                if !visited.insert(v) || steps > 24 {
                    continue;
                }
                steps += 1;
                if let Some(&(db, di)) = ctx.inst_def.get(&v)
                    && w[db]
                {
                    let d = &ctx.p.blocks[db].insts[di];
                    if d.name() == "v_lshrrev_b32"
                        && let Fields::Valu(fv) = &d.fields
                        && constant(&fv.src[0]) == Some(3)
                        && let Some(&r) = regs_of(&fv.src[1]).first()
                        && let Some(nv) = d.read(r)
                    {
                        tri_seeds.push(nv);
                    } else if let Some(data) = data_sources(d) {
                        for &(r, rv) in &d.reads {
                            if data.contains(&r) {
                                q.push_back(rv);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut inst_vals = follow_copies_in_walk(ctx, w, skip_body, inst_seeds);
    // In 64-bit walks, the saved instance pointer also passes through `v_cndmask_b32 v_inst, v_inst, 0, vcc`
    // when popping back to top level; follow cndmasks that preserve an `inst_vals` register.
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            if skip_body.is_none_or(|r| !r.phis(b)) {
                for ph in &ctx.p.blocks[b].phis {
                    if ph.args.iter().any(|a| inst_vals.contains(a)) {
                        changed |= inst_vals.insert(ph.value);
                    }
                }
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                if inst.name() == "v_cndmask_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() >= 2
                    && v.src[..2].iter().any(|o| regs_of(o).first().and_then(|&r| inst.read(r)).is_some_and(|val| inst_vals.contains(&val)))
                    && v.src[..2].iter().any(|o| constant(o) == Some(0))
                    && let Some(&(_, wv)) = inst.writes.first()
                {
                    changed |= inst_vals.insert(wv);
                }
            }
        }
    }
    let inst_vals = follow_copies_in_walk(ctx, w, skip_body, inst_vals);
    let tri_vals = follow_copies_in_walk(ctx, w, skip_body, tri_seeds);
    (inst_vals, tri_vals)
}

/// Scores whether a candidate pointer value `seed` inside `range` acts as an instance pointer
/// (`> 0`: directly feeds `+60` Base or `+112` InstanceIndex loads) vs a triangle pointer
/// (`< 0`: added to a `global_load_dword` Base load).
fn body_pointer_role_score(ctx: &Ctx, range: &BodyRange, seed: Value) -> i32 {
    let mut derived: HashSet<Value> = HashSet::from([seed]);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &ctx.rpo {
            if !range.blocks[b] {
                continue;
            }
            if range.phis(b) {
                for ph in &ctx.p.blocks[b].phis {
                    if ph.args.iter().any(|a| derived.contains(a)) {
                        changed |= derived.insert(ph.value);
                    }
                }
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if !range.contains(b, i) {
                    continue;
                }
                if let Some(data) = data_sources(inst)
                    && inst.reads.iter().any(|(r, v)| data.contains(r) && derived.contains(v))
                {
                    for &(_, wv) in &inst.writes {
                        changed |= derived.insert(wv);
                    }
                }
            }
        }
    }
    let mut score = 0i32;
    for &b in &ctx.rpo {
        if !range.blocks[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if !range.contains(b, i) || inst.name() != "global_load_dword" {
                continue;
            }
            let Fields::Flat { addr: Some(addr), offset, .. } = &inst.fields else { continue };
            let addr_regs = regs_of(addr);
            if !addr_regs.iter().any(|&r| inst.read(r).is_some_and(|v| derived.contains(&v))) {
                continue;
            }
            if let Some(&r0) = addr_regs.first()
                && let Some(lo) = inst.read(r0)
            {
                if has_addr_offset(ctx, inst, lo, i32::from(*offset), 60)
                    || has_addr_offset(ctx, inst, lo, i32::from(*offset), 112)
                {
                    score += 50;
                }
                // Check if `lo` also depends on a `global_load_dword` result (a Base load),
                // which identifies a triangle load (`Base + (tri >> 3) << 6`).
                if addr_depends_on_global_load(ctx, range, lo) {
                    score -= 50;
                }
            }
        }
    }
    score
}

fn addr_depends_on_global_load(ctx: &Ctx, range: &BodyRange, lo: Value) -> bool {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::from([lo]);
    let mut steps = 0;
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) || steps > 24 {
            continue;
        }
        steps += 1;
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        if !range.contains(b, i) {
            continue;
        }
        let def = &ctx.p.blocks[b].insts[i];
        if def.name() == "global_load_dword" {
            return true;
        }
        if let Some(data) = data_sources(def) {
            for &(r, rv) in &def.reads {
                if data.contains(&r) {
                    queue.push_back(rv);
                }
            }
        }
    }
    false
}

/// Registers defined by `w` outside `range` (instructions only, matching `plan::walk_defs`).
fn walk_defs_outside_body(p: &Program, w: &[bool], range: &BodyRange) -> HashSet<Reg> {
    let mut defined = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for (i, inst) in block.insts.iter().enumerate() {
            if !range.contains(b, i) {
                defined.extend(inst.writes.iter().map(|w| w.0));
            }
        }
    }
    defined
}

/// Registers live into `range.c` from body instructions `range.c..range.j`.
fn body_live_in_regs(p: &Program, range: &BodyRange) -> BTreeSet<Reg> {
    let n = p.blocks.len();
    let mut live_in: Vec<BTreeSet<Reg>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if !range.blocks[b] {
                continue;
            }
            let from = if b == range.c.0 { range.c.1 } else { 0 };
            let (to, mut now) = if b == range.j.0 {
                (range.j.1, BTreeSet::new())
            } else {
                let mut u = BTreeSet::new();
                for s in p.blocks[b].exit.successors() {
                    if range.blocks[s] {
                        u.extend(live_in[s].iter().copied());
                    }
                }
                (p.blocks[b].insts.len(), u)
            };
            for i in (from..to).rev() {
                let inst = &p.blocks[b].insts[i];
                for &(r, _) in &inst.writes {
                    if matches!(r, Reg::S(_) | Reg::Scc) || !super::old_reads(inst).contains(&r) {
                        now.remove(&r);
                    }
                }
                for r in crate::ir::operand_reads(p, inst) {
                    now.insert(r);
                }
            }
            if now != live_in[b] {
                live_in[b] = now;
                changed = true;
            }
        }
    }
    live_in[range.c.0].clone()
}

/// Finds the SSA value that register `r` holds on entry to `range.c`.
fn reaching_value_at_c(ctx: &Ctx, range: &BodyRange, r: Reg) -> Option<Value> {
    // First look for any read of `r` inside `range` whose SSA value was defined outside `range`.
    for &b in &ctx.rpo {
        if !range.blocks[b] {
            continue;
        }
        if range.phis(b) {
            for ph in &ctx.p.blocks[b].phis {
                if ph.reg == r {
                    for &arg in &ph.args {
                        if !value_defined_in_range(ctx, range, arg) {
                            return Some(arg);
                        }
                    }
                }
            }
        }
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        let to = if b == range.j.0 { range.j.1 } else { ctx.p.blocks[b].insts.len() };
        for i in from..to {
            let inst = &ctx.p.blocks[b].insts[i];
            if let Some(v) = inst.read(r)
                && !value_defined_in_range(ctx, range, v)
            {
                return Some(v);
            }
        }
    }
    None
}

fn value_defined_in_range(ctx: &Ctx, range: &BodyRange, v: Value) -> bool {
    if let Some(&(b, i)) = ctx.inst_def.get(&v) {
        return range.contains(b, i);
    }
    if let Some(&(b, _)) = ctx.phi_def.get(&v) {
        return range.phis(b);
    }
    false
}

/// Finds committed outputs and `ACCEPT_FIRST_HIT` for a site WITHOUT a candidate body.
fn find_bodyless_commits(
    ctx: &Ctx,
    rw: &RawWalk,
    ray: &[u8; 7],
    tri: &TriValues,
) -> Result<(Vec<(u8, Meaning)>, bool), String> {
    let w = &rw.blocks;
    let (inst_ptr_vals, tri_ptr_vals) = identify_pointer_values(ctx, rw, None);
    let mut outputs: Vec<(u8, Meaning)> = Vec::new();
    let mut accept_first = false;

    // Locate where `ray[0]` (tmax) is updated from `tri.t` inside `w`.
    let mut commit_site: Option<(usize, usize, Option<Value>)> = None;
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if inst.write(Reg::V(ray[0])).is_none() {
                continue;
            }
            if inst.name() == "v_cndmask_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 2
                && (regs_of(&v.src[0]).first().and_then(|&r| inst.read(r)).is_some_and(|val| tri.t.contains(&val))
                    || regs_of(&v.src[1]).first().and_then(|&r| inst.read(r)).is_some_and(|val| tri.t.contains(&val)))
            {
                let mask_reg = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                    _ => Reg::S(crate::ir::VCC),
                };
                commit_site = Some((b, i, inst.read(mask_reg)));
                break;
            }
            if inst.name() == "v_mov_b32"
                && first_operand_value(ctx.p, inst).is_some_and(|val| tri.t.contains(&val))
            {
                commit_site = Some((b, i, None));
                break;
            }
        }
        if commit_site.is_some() {
            break;
        }
    }
    let Some((cb, ci, cnd_mask)) = commit_site else {
        return Err("could not locate triangle tmax commit".into());
    };
    outputs.push((ray[0], Meaning::CommittedTOrEntry));

    if let Some(mask_val) = cnd_mask {
        // Form 1: `v_cndmask_b32` cluster sharing `mask_val` in block `cb`.
        let mut unknown_ptrs: Vec<(u8, Reg, Option<Value>)> = Vec::new();
        let tmax_inst = &ctx.p.blocks[cb].insts[ci];
        let Fields::Valu(tv) = &tmax_inst.fields else {
            return Err("tmax commit not VALU".into());
        };
        let on_set = regs_of(&tv.src[1])
            .first()
            .and_then(|&r| tmax_inst.read(r))
            .is_some_and(|val| tri.t.contains(&val));

        for (i, inst) in ctx.p.blocks[cb].insts.iter().enumerate() {
            if i == ci || inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            let mask_reg = match v.src.get(2) {
                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                _ => Reg::S(crate::ir::VCC),
            };
            if inst.read(mask_reg) != Some(mask_val) {
                continue;
            }
            let (keep_op, cand_op) = if on_set { (&v.src[0], &v.src[1]) } else { (&v.src[1], &v.src[0]) };
            if constant(keep_op) == Some(3) && constant(cand_op) == Some(0) {
                accept_first = true;
                continue;
            }
            let Some(&(Reg::V(dst), _)) = inst.writes.first() else { continue };
            let Some(&cand_reg) = regs_of(cand_op).first() else { continue };
            let cand_val = inst.read(cand_reg);
            if cand_val.is_some_and(|val| tri.bary_i.contains(&val)) {
                outputs.push((dst, Meaning::BaryI));
            } else if cand_val.is_some_and(|val| tri.bary_j.contains(&val)) {
                outputs.push((dst, Meaning::BaryJ));
            } else if cand_val.is_some_and(|val| tri.hitkind.contains(&val)) {
                outputs.push((dst, Meaning::HitKind));
            } else {
                unknown_ptrs.push((dst, cand_reg, cand_val));
            }
        }
        classify_committed_pointers(&unknown_ptrs, &inst_ptr_vals, &tri_ptr_vals, &mut outputs)?;
    } else {
        // Form 2: `s_and_saveexec_b32`-guarded commit section inside block `cb` (between the
        // saveexec preceding `ci` and the `s_mov_b32 exec, ...` restore after `ci`).
        let insts = &ctx.p.blocks[cb].insts;
        let start = (0..ci)
            .rev()
            .find(|&k| insts[k].name().contains("saveexec") || insts[k].write(Reg::S(EXEC)).is_some())
            .map_or(0, |k| k + 1);
        let end = ((ci + 1)..insts.len())
            .find(|&k| insts[k].write(Reg::S(EXEC)).is_some())
            .unwrap_or(insts.len());
        let mut unknown_ptrs: Vec<(u8, Reg, Option<Value>)> = Vec::new();
        for k in start..end {
            if k == ci {
                continue;
            }
            let inst = &insts[k];
            let Some(&(Reg::V(dst), dst_val)) = inst.writes.first() else { continue };
            if dst == ray[0] {
                continue;
            }
            if tri.hitkind.contains(&dst_val) {
                // Only record the final HitKind register (not intermediate 0xFE before XOR).
                let overwritten_same_reg = insts[(k + 1)..end].iter().any(|later| later.write(Reg::V(dst)).is_some());
                if !overwritten_same_reg {
                    outputs.push((dst, Meaning::HitKind));
                }
            } else if tri.bary_i.contains(&dst_val) {
                outputs.push((dst, Meaning::BaryI));
            } else if tri.bary_j.contains(&dst_val) {
                outputs.push((dst, Meaning::BaryJ));
            } else if inst.name() == "v_mov_b32" {
                let Fields::Valu(v) = &inst.fields else { continue };
                if let Some(&cand_reg) = v.src.first().and_then(|o| regs_of(o).first().copied()).as_ref() {
                    let cand_val = inst.read(cand_reg);
                    if cand_val.is_some_and(|val| tri.bary_i.contains(&val)) {
                        outputs.push((dst, Meaning::BaryI));
                    } else if cand_val.is_some_and(|val| tri.bary_j.contains(&val)) {
                        outputs.push((dst, Meaning::BaryJ));
                    } else if cand_val.is_some_and(|val| tri.hitkind.contains(&val)) {
                        outputs.push((dst, Meaning::HitKind));
                    } else if !tri.winding.contains(&dst_val) {
                        unknown_ptrs.push((dst, cand_reg, cand_val));
                    }
                }
            }
        }
        classify_committed_pointers(&unknown_ptrs, &inst_ptr_vals, &tri_ptr_vals, &mut outputs)?;
    }

    Ok((outputs, accept_first))
}

fn classify_committed_pointers(
    unknown_ptrs: &[(u8, Reg, Option<Value>)],
    inst_ptr_vals: &HashSet<Value>,
    tri_ptr_vals: &HashSet<Value>,
    outputs: &mut Vec<(u8, Meaning)>,
) -> Result<(), String> {
    if unknown_ptrs.len() == 1 {
        outputs.push((unknown_ptrs[0].0, Meaning::Hit));
        return Ok(());
    }
    if unknown_ptrs.len() == 2 {
        let score_inst = |cand_reg: Reg, cand_val: Option<Value>| -> i32 {
            let mut s = 0;
            if matches!(cand_reg, Reg::S(_)) {
                s += 10;
            }
            if let Some(v) = cand_val {
                if inst_ptr_vals.contains(&v) {
                    s += 5;
                }
                if tri_ptr_vals.contains(&v) {
                    s -= 5;
                }
            }
            s
        };
        let s0 = score_inst(unknown_ptrs[0].1, unknown_ptrs[0].2);
        let s1 = score_inst(unknown_ptrs[1].1, unknown_ptrs[1].2);
        let (hit_idx, inst_idx) = if s0 <= s1 { (0, 1) } else { (1, 0) };
        outputs.push((unknown_ptrs[hit_idx].0, Meaning::Hit));
        outputs.push((unknown_ptrs[inst_idx].0, Meaning::Instance));
        return Ok(());
    }
    Err(format!("expected 1 or 2 committed pointer writes, found {}", unknown_ptrs.len()))
}

/// Finds iteration counters (`v = v + 1`) and cap-exceeded flags (set from comparing an
/// iteration counter against a cap inside `w`) that map to `Meaning::Zero`.
fn find_iteration_zero_regs(
    ctx: &Ctx,
    w: &[bool],
    skip_body: Option<&BodyRange>,
    already: &[(u8, Meaning)],
) -> Vec<u8> {
    let mut counter_vals: HashSet<Value> = HashSet::new();
    let mut zero_regs: Vec<u8> = Vec::new();
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            let name = inst.name();
            // `v_add_nc_u32 vX, 1, vX` or `s_add_i32 sX, sX, 1` / `s_add_u32 sX, sX, 1`.
            match &inst.fields {
                Fields::Valu(v) if name == "v_add_nc_u32" && v.src.len() == 2 => {
                    let plus1 = constant(&v.src[0]) == Some(1) || constant(&v.src[1]) == Some(1);
                    if plus1 && let Some(&(Reg::V(dst), dst_v)) = inst.writes.first() {
                        let self_add = v.src.iter().any(|s| *s == Operand::Vector { reg: dst, dwords: 1 });
                        if self_add {
                            counter_vals.insert(dst_v);
                            if !already.iter().any(|o| o.0 == dst) && !zero_regs.contains(&dst) {
                                zero_regs.push(dst);
                            }
                        }
                    }
                }
                Fields::Sop { src, .. } if matches!(name, "s_add_i32" | "s_add_u32") && src.len() == 2 => {
                    let plus1 = constant(&src[0]) == Some(1) || constant(&src[1]) == Some(1);
                    if plus1 && let Some(&(Reg::S(dst), dst_v)) = inst.writes.first() {
                        let self_add = src.iter().any(|s| *s == Operand::Scalar { code: dst, dwords: 1 });
                        if self_add {
                            counter_vals.insert(dst_v);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // Also catch VGPR copies of a scalar iteration counter (`v_mov_b32 vX, s_counter`)
    // and cap-exceeded flag VGPRs derived from comparing an iteration counter against a cap
    // (`s_cmp_*` / `s_cmpk_*` / `v_cmp_*`).
    let counter_vals = follow_copies_in_walk(ctx, w, skip_body, counter_vals);
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if inst.name() == "v_mov_b32"
                && first_operand_value(ctx.p, inst).is_some_and(|v| counter_vals.contains(&v))
                && let Some(&(Reg::V(dst), _)) = inst.writes.first()
                && !already.iter().any(|o| o.0 == dst)
                && !zero_regs.contains(&dst)
            {
                zero_regs.push(dst);
            }
        }
    }
    let mut cap_taint: HashSet<Value> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &ctx.rpo {
            if !w[b] {
                continue;
            }
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                let name = inst.name();
                let reads_counter = inst.reads.iter().any(|(_, v)| counter_vals.contains(v));
                let reads_taint = inst.reads.iter().any(|(_, v)| cap_taint.contains(v));
                if (name.starts_with("v_cmp_") || name.starts_with("s_cmp_") || name.starts_with("s_cmpk_"))
                    && (reads_counter || reads_taint)
                {
                    for &(_, wv) in &inst.writes {
                        changed |= cap_taint.insert(wv);
                    }
                } else if matches!(
                    name,
                    "s_cselect_b32" | "s_cselect_b64" | "v_and_b32" | "s_and_b32" | "s_and_b64" | "v_mov_b32"
                ) && reads_taint
                {
                    for &(_, wv) in &inst.writes {
                        changed |= cap_taint.insert(wv);
                    }
                }
            }
        }
    }
    for &b in &ctx.rpo {
        if !w[b] {
            continue;
        }
        for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
            if skip_body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if inst.name() == "v_cndmask_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 2
                && (constant(&v.src[0]) == Some(0) || constant(&v.src[1]) == Some(0))
                && (constant(&v.src[0]) == Some(0xFFFF_FFFF) || constant(&v.src[1]) == Some(0xFFFF_FFFF))
                && inst.reads.iter().any(|(_, val)| cap_taint.contains(val))
                && let Some(&(Reg::V(dst), _)) = inst.writes.first()
                && !already.iter().any(|o| o.0 == dst)
                && !zero_regs.contains(&dst)
            {
                zero_regs.push(dst);
            }
        }
        // Check if block `b` is branched to by a counter compare and writes `-1` (cap flag).
        let cap_branch_pred = ctx.p.blocks[b].preds.iter().any(|&pred| {
            w[pred]
                && ctx.p.blocks[pred].insts.iter().rev().take(3).any(|inst| {
                    (inst.name().starts_with("s_cmp_") || inst.name().starts_with("v_cmp_"))
                        && inst.reads.iter().any(|(_, v)| counter_vals.contains(v))
                })
        });
        if cap_branch_pred {
            for (i, inst) in ctx.p.blocks[b].insts.iter().enumerate() {
                if skip_body.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.first().and_then(constant) == Some(0xFFFF_FFFF)
                    && let Some(&(Reg::V(dst), _)) = inst.writes.first()
                    && !already.iter().any(|o| o.0 == dst)
                    && !zero_regs.contains(&dst)
                {
                    zero_regs.push(dst);
                }
            }
        }
    }
    zero_regs
}

fn analyze_walk(ctx: &Ctx, rw: &RawWalk) -> Result<PartialSite, String> {
    let is_bvh32 = rw.bottom.is_some();
    let test_inst = &ctx.p.blocks[rw.test.0].insts[rw.test.1];
    let ray = extract_ray(test_inst, is_bvh32)?;
    let view = find_view_load(ctx, rw.test, is_bvh32, &rw.blocks)?;

    let tri_test = rw.bottom.unwrap_or(rw.test);
    let tri_pre = analyze_triangle_values(ctx, &rw.blocks, tri_test, None)?;
    let disc_body = find_body(ctx, rw, &ray, &tri_pre)?;
    let skip_body = disc_body.as_ref().map(|b| &b.range);

    let tri = if skip_body.is_some() {
        analyze_triangle_values(ctx, &rw.blocks, tri_test, skip_body)?
    } else {
        tri_pre
    };
    let tmin = find_tmin(ctx, &rw.blocks, ray[0], &tri, skip_body)?;
    let mask = find_mask(ctx, &rw.blocks, is_bvh32, skip_body)?;
    let mut flags = find_cull_and_opacity_flags(ctx, &rw.blocks, disc_body.is_some(), skip_body)?;

    let (mut candidate_outputs, accept_first) = match &disc_body {
        Some(b) => (b.committed_outputs.clone(), b.accept_first),
        None => find_bodyless_commits(ctx, rw, &ray, &tri)?,
    };
    if accept_first {
        match &mut flags {
            Flags::Const(f) => *f |= ACCEPT_FIRST_HIT_AND_END_SEARCH,
            Flags::Dynamic { static_or, .. } => *static_or |= ACCEPT_FIRST_HIT_AND_END_SEARCH,
        }
    }
    for zr in find_iteration_zero_regs(ctx, &rw.blocks, skip_body, &candidate_outputs) {
        candidate_outputs.push((zr, Meaning::Zero));
    }

    let (body, body_blocks, body_c, body_j) = match disc_body {
        Some(b) => (Some(b.body), Some(b.range.blocks), Some(b.range.c), Some(b.range.j)),
        None => (None, None, None, None),
    };

    Ok(PartialSite {
        e: rw.e,
        x: rw.x,
        entry: ctx.p.blocks[rw.e].offset,
        exit: ctx.p.blocks[rw.x].offset,
        test: test_inst.machine.offset,
        bottom: rw.bottom.map(|(b, i)| ctx.p.blocks[b].insts[i].machine.offset),
        ray,
        view,
        roots: Vec::new(),
        flags,
        mask,
        tmin,
        candidate_outputs,
        outputs: Vec::new(),
        loads: Vec::new(),
        tri_present: Vec::new(),
        body,
        body_blocks,
        body_c,
        body_j,
        group: None,
    })
}

/// Finds all root pointer loads (+48 outside all walks, excluding committed field loads)
/// whose addresses derive from each unique view load, assigning each once to a site using
/// that view.
fn assign_roots(
    ctx: &Ctx,
    in_any_walk: &[bool],
    field_load_offsets: &HashSet<usize>,
    partials: &mut [PartialSite],
) -> Result<(), String> {
    let mut view_sites: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (k, s) in partials.iter().enumerate() {
        view_sites.entry(s.view).or_default().push(k);
    }
    let mut assigned: HashSet<usize> = HashSet::new();
    for (view_off, site_indices) in view_sites {
        let words = view_words(ctx.p, view_off)?;
        let mut from = words;
        while ctx
            .rpo
            .iter()
            .filter(|&&b| !in_any_walk[b])
            .fold(false, |c, &b| super::follow(&ctx.p.blocks[b], &mut from) | c)
        {}
        for &b in &ctx.rpo {
            if in_any_walk[b] {
                continue;
            }
            for inst in &ctx.p.blocks[b].insts {
                if field_load_offsets.contains(&inst.machine.offset) {
                    continue;
                }
                if matches!(inst.name(), "global_load_dword" | "s_load_dword")
                    && super::reads_any(ctx.p, inst, &from)
                    && assigned.insert(inst.machine.offset)
                {
                    let owner = site_indices
                        .iter()
                        .copied()
                        .find(|&k| partials[k].entry >= inst.machine.offset)
                        .unwrap_or(site_indices[0]);
                    partials[owner].roots.push(inst.machine.offset);
                }
            }
        }
    }
    Ok(())
}

/// Filters each site's `candidate_outputs` to those actually live-out at `X`, modeling
/// every walk as its query (and keeping `Meaning::Hit` unconditionally).
fn filter_live_outputs(
    ctx: &Ctx,
    raw_walks: &[RawWalk],
    in_any_walk: &[bool],
    partials: &mut [PartialSite],
) {
    let n = ctx.p.blocks.len();
    let ranges: Vec<Option<BodyRange>> = partials
        .iter()
        .map(|s| {
            Some(BodyRange {
                c: s.body_c?,
                j: s.body_j?,
                blocks: s.body_blocks.clone()?,
            })
        })
        .collect();
    let mut live_in: Vec<BTreeSet<Reg>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if !ctx.reached[b] {
                continue;
            }
            if let Some(k) = partials.iter().position(|s| s.e == b) {
                let mut now = live_in[partials[k].x].clone();
                // Entry outputs + ray inputs + tmin are read at E.
                for &r in &partials[k].ray {
                    now.insert(Reg::V(r));
                }
                if let Tmin::Reg { reg, .. } = partials[k].tmin {
                    now.insert(Reg::V(reg));
                }
                if let Flags::Dynamic { reg, .. } = partials[k].flags {
                    now.insert(reg);
                }
                if let Mask::Reg(reg) = partials[k].mask {
                    now.insert(reg);
                }
                for &(reg, m) in &partials[k].candidate_outputs {
                    if m.reads_entry() {
                        now.insert(Reg::V(reg));
                    }
                }
                if let Some(ref br) = ranges[k] {
                    // Add body non-candidate reads so outer live values flow around E.
                    for r in &live_in[br.c.0] {
                        if !partials[k]
                            .body
                            .as_ref()
                            .is_some_and(|body| body.candidates.iter().any(|c| c.0 == *r))
                        {
                            now.insert(*r);
                        }
                    }
                }
                if now != live_in[b] {
                    live_in[b] = now;
                    changed = true;
                }
                continue;
            }
            if let Some((k, br)) = ranges.iter().enumerate().find_map(|(k, r)| r.as_ref().filter(|r| r.blocks[b]).map(|r| (k, r))) {
                let from = if b == br.c.0 { br.c.1 } else { 0 };
                let (to, mut now) = if b == br.j.0 {
                    let mut after = live_in[partials[k].x].clone();
                    if let Some(body) = &partials[k].body {
                        after.insert(Reg::V(body.decision));
                    }
                    (br.j.1, after)
                } else {
                    let mut u = BTreeSet::new();
                    for s in ctx.p.blocks[b].exit.successors() {
                        u.extend(live_in[s].iter().copied());
                    }
                    (ctx.p.blocks[b].insts.len(), u)
                };
                backward_regs(ctx.p, b, from..to, &mut now);
                if now != live_in[b] {
                    live_in[b] = now;
                    changed = true;
                }
                continue;
            }
            if in_any_walk[b] {
                continue;
            }
            let mut now = BTreeSet::new();
            for s in ctx.p.blocks[b].exit.successors() {
                now.extend(live_in[s].iter().copied());
            }
            backward_regs(ctx.p, b, 0..ctx.p.blocks[b].insts.len(), &mut now);
            if now != live_in[b] {
                live_in[b] = now;
                changed = true;
            }
        }
    }

    for (k, s) in partials.iter_mut().enumerate() {
        let live_x = &live_in[s.x];
        let _ = &raw_walks[k];
        let mut kept: Vec<(u8, Meaning)> = Vec::new();
        for &(reg, meaning) in &s.candidate_outputs {
            if kept.iter().any(|o| o.0 == reg) {
                continue;
            }
            if meaning == Meaning::Hit || live_x.contains(&Reg::V(reg)) {
                kept.push((reg, meaning));
            }
        }
        s.outputs = kept;
    }
}

fn backward_regs(p: &Program, b: usize, range: std::ops::Range<usize>, now: &mut BTreeSet<Reg>) {
    for i in range.rev() {
        let inst = &p.blocks[b].insts[i];
        // Note: be conservative on VGPRs (could be guarded by EXEC) — only remove when
        // definitely dead or scalar; `plan::lane_checks` does exact lane-level checking.
        for &(r, _) in &inst.writes {
            if matches!(r, Reg::S(_) | Reg::Scc) {
                now.remove(&r);
            }
        }
        for r in super::reads_of(p, inst) {
            now.insert(r);
        }
    }
}

/// Discovers candidate field loads inside bodies, committed field loads outside all walks,
/// and site pairs sharing committed field loads using `super::Lanes` + `super::Kept`
/// (exact lane-condition derivation, matching `super::memory_check`).
fn discover_field_loads_and_pairs(
    ctx: &Ctx,
    raw_walks: &[RawWalk],
    st: &crate::structure::Structured,
    res: Option<&crate::resource::Resources>,
    partials: &mut [PartialSite],
) -> Result<HashSet<usize>, String> {
    let walks: Vec<Vec<bool>> = raw_walks.iter().map(|rw| rw.blocks.clone()).collect();
    let ranges: Vec<Option<Range>> = partials
        .iter()
        .map(|s| {
            Some(Range {
                c: s.body_c?,
                j: s.body_j?,
                blocks: s.body_blocks.clone()?,
            })
        })
        .collect();
    let temp_sites: Vec<Site> = partials
        .iter()
        .map(|s| Site {
            entry: s.entry,
            exit: s.exit,
            test: s.test,
            bottom: s.bottom,
            ray: s.ray,
            view: s.view,
            roots: Vec::new(),
            flags: s.flags,
            mask: s.mask,
            tmin: s.tmin,
            outputs: s.outputs.clone(),
            loads: Vec::new(),
            tri_present: Vec::new(),
            body: s.body.clone(),
            group: None,
            view_slot: 0,
            heap_view: false,
            counter_ordinal: None,
        })
        .collect();

    let mut lanes = Lanes::new(ctx.p, st, res)?;
    lanes.set_walks(&walks);
    let base_b = lanes.b.clone();
    let kept = Kept {
        p: ctx.p,
        sites: &temp_sites,
        walks: &walks,
        ranges: &ranges,
        order: ctx.rpo.clone(),
        loop_kills: HashMap::new(),
    };

    // Collect all kept structure-load candidates (`global_load_dword`, plus outside-body
    // `global_load_dwordx3` vertex loads and `global_load_dwordx4` O2W matrix row loads)
    // and post-walk `v_and_b32 _, 7, _` triangle-presence tests.
    let loads: Vec<(usize, usize)> = kept
        .insts()
        .filter(|&(b, i, inst)| {
            let name = inst.name();
            if name == "global_load_dword" {
                return true;
            }
            let in_body = ranges.iter().any(|r| r.as_ref().is_some_and(|r| r.contains(b, i)));
            !in_body && matches!(name, "global_load_dwordx3" | "global_load_dwordx4")
        })
        .map(|(b, i, _)| (b, i))
        .collect();
    let in_body_of: Vec<Option<usize>> = loads
        .iter()
        .map(|&(b, i)| ranges.iter().position(|r| r.as_ref().is_some_and(|r| r.contains(b, i))))
        .collect();
    // Candidate `v_and_b32 v_dst, 7, v_src` instructions outside walks whose destination
    // feeds a `v_cmpx_gt_u32 exec, 4, v_dst` (or `v_cmp_gt_u32 _, 4, v_dst`).
    let tri_present_cands: Vec<(usize, usize)> = kept
        .insts()
        .filter(|&(b, i, inst)| {
            let in_body = ranges.iter().any(|r| r.as_ref().is_some_and(|r| r.contains(b, i)));
            if in_body || inst.name() != "v_and_b32" {
                return false;
            }
            let Fields::Valu(v) = &inst.fields else { return false };
            if v.src.len() != 2 || (constant(&v.src[0]) != Some(7) && constant(&v.src[1]) != Some(7)) {
                return false;
            }
            let Some(&(Reg::V(_), dst_v)) = inst.writes.first() else { return false };
            ctx.uses.get(&dst_v).is_some_and(|us| {
                us.iter().any(|&(ub, ui)| {
                    let u = &ctx.p.blocks[ub].insts[ui];
                    matches!(u.name(), "v_cmpx_gt_u32" | "v_cmp_gt_u32")
                        && matches!(&u.fields, Fields::Valu(uv) if uv.src.len() == 2 && constant(&uv.src[0]) == Some(4))
                })
            })
        })
        .map(|(b, i, _)| (b, i))
        .collect();

    let n_sites = partials.len();
    let n_loads = loads.len();
    let n_tp = tri_present_cands.len();
    // Per-load boolean hits computed one site at a time so transient BDD nodes are
    // reclaimed between sites on large multi-site shaders.
    let mut load_comm_hit: Vec<Vec<usize>> = vec![Vec::new(); n_loads];
    let mut load_comm_inst: Vec<Vec<usize>> = vec![Vec::new(); n_loads];
    let mut load_cand_hit: Vec<bool> = vec![false; n_loads];
    let mut load_cand_inst: Vec<bool> = vec![false; n_loads];
    let mut tp_owners: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_tp];

    for (k, s) in partials.iter().enumerate() {
        let ch_regs: Vec<Reg> = s.outputs.iter().filter(|o| o.1 == Meaning::Hit).map(|o| Reg::V(o.0)).collect();
        let ci_regs: Vec<Reg> = s.outputs.iter().filter(|o| o.1 == Meaning::Instance).map(|o| Reg::V(o.0)).collect();
        let ch = walk_values(ctx.p, &walks[k], ranges[k].as_ref(), &ch_regs);
        let ci = walk_values(ctx.p, &walks[k], ranges[k].as_ref(), &ci_regs);
        if !ch.is_empty() {
            lanes.reset_if_grown(&base_b);
            let derived = kept.derive(&mut lanes, &ch);
            if lanes.b.overflowed() {
                return Err(format!("{TOO_LARGE} (discover_comm_hit)"));
            }
            for (li, &(b, i)) in loads.iter().enumerate() {
                if in_body_of[li].is_none() && kept.reads(&mut lanes, &derived, b, i) {
                    load_comm_hit[li].push(k);
                }
            }
            for (ti, &(b, i)) in tri_present_cands.iter().enumerate() {
                if kept.reads(&mut lanes, &derived, b, i) {
                    tp_owners[ti].insert(k);
                }
            }
        }
        if !ci.is_empty() {
            lanes.reset_if_grown(&base_b);
            let derived = kept.derive(&mut lanes, &ci);
            if lanes.b.overflowed() {
                return Err(format!("{TOO_LARGE} (discover_comm_inst)"));
            }
            for (li, &(b, i)) in loads.iter().enumerate() {
                if in_body_of[li].is_none() && kept.reads(&mut lanes, &derived, b, i) {
                    load_comm_inst[li].push(k);
                }
            }
        }
        if let Some(body) = &s.body {
            let bh_regs: Vec<Reg> = body.candidates.iter().filter(|c| c.1 == Meaning::Hit).map(|c| c.0).collect();
            let bi_regs: Vec<Reg> = body.candidates.iter().filter(|c| c.1 == Meaning::Instance).map(|c| c.0).collect();
            let bh = walk_values(ctx.p, &walks[k], ranges[k].as_ref(), &bh_regs);
            let bi = walk_values(ctx.p, &walks[k], ranges[k].as_ref(), &bi_regs);
            if !bh.is_empty() {
                lanes.reset_if_grown(&base_b);
                let derived = kept.derive(&mut lanes, &bh);
                if lanes.b.overflowed() {
                    return Err(format!("{TOO_LARGE} (discover_cand_hit)"));
                }
                for (li, &(b, i)) in loads.iter().enumerate() {
                    if in_body_of[li] == Some(k) && kept.reads(&mut lanes, &derived, b, i) {
                        load_cand_hit[li] = true;
                    }
                }
            }
            if !bi.is_empty() {
                lanes.reset_if_grown(&base_b);
                let derived = kept.derive(&mut lanes, &bi);
                if lanes.b.overflowed() {
                    return Err(format!("{TOO_LARGE} (discover_cand_inst)"));
                }
                for (li, &(b, i)) in loads.iter().enumerate() {
                    if in_body_of[li] == Some(k) && kept.reads(&mut lanes, &derived, b, i) {
                        load_cand_inst[li] = true;
                    }
                }
            }
        }
    }

    let mut discovered_loads: BTreeMap<usize, (bool, BTreeSet<usize>, Field)> = BTreeMap::new();
    let mut comm_base_seeds: Vec<HashSet<Value>> = vec![HashSet::new(); n_sites];
    let mut cand_base_seeds: Vec<HashSet<Value>> = vec![HashSet::new(); n_sites];

    // Pass 1: discover all `Field::Base` loads (`+60`, or non-triangle `+56`) directly from
    // instance pointers before classifying triangle loads that depend on them.
    for (li, &(b, i)) in loads.iter().enumerate() {
        let inst = &ctx.p.blocks[b].insts[i];
        if inst.name() != "global_load_dword" {
            continue;
        }
        let Fields::Flat { addr: Some(addr), offset, .. } = &inst.fields else { continue };
        let Some(&r0) = regs_of(addr).first() else { continue };
        let Some(lo_val) = inst.read(r0) else { continue };
        let (is_cand, owners, is_tri) = if let Some(bk) = in_body_of[li] {
            if !load_cand_inst[li] {
                continue;
            }
            (true, BTreeSet::from([bk]), load_cand_hit[li])
        } else {
            if load_comm_inst[li].is_empty() {
                continue;
            }
            let owners: BTreeSet<usize> = load_comm_inst[li].iter().copied().collect();
            (false, owners, !load_comm_hit[li].is_empty())
        };
        if classify_field_load(ctx, inst, lo_val, i32::from(*offset), is_tri) == Some(Field::Base) {
            discovered_loads.insert(inst.machine.offset, (is_cand, owners.clone(), Field::Base));
            if let Some(&(_, dst_v)) = inst.writes.first() {
                for &k in &owners {
                    if is_cand {
                        cand_base_seeds[k].insert(dst_v);
                    } else {
                        comm_base_seeds[k].insert(dst_v);
                    }
                }
            }
        }
    }

    let mut load_comm_base: Vec<Vec<usize>> = vec![Vec::new(); n_loads];
    let mut load_cand_base: Vec<bool> = vec![false; n_loads];
    for k in 0..n_sites {
        if !comm_base_seeds[k].is_empty() {
            lanes.reset_if_grown(&base_b);
            let derived = kept.derive(&mut lanes, &comm_base_seeds[k]);
            if lanes.b.overflowed() {
                return Err(format!("{TOO_LARGE} (discover_comm_base)"));
            }
            for (li, &(b, i)) in loads.iter().enumerate() {
                if in_body_of[li].is_none() && kept.reads(&mut lanes, &derived, b, i) {
                    load_comm_base[li].push(k);
                }
            }
        }
        if !cand_base_seeds[k].is_empty() {
            lanes.reset_if_grown(&base_b);
            let derived = kept.derive(&mut lanes, &cand_base_seeds[k]);
            if lanes.b.overflowed() {
                return Err(format!("{TOO_LARGE} (discover_cand_base)"));
            }
            for (li, &(b, i)) in loads.iter().enumerate() {
                if in_body_of[li] == Some(k) && kept.reads(&mut lanes, &derived, b, i) {
                    load_cand_base[li] = true;
                }
            }
        }
    }

    // Pass 2: classify every remaining field load with complete pointer + Base derivations.
    for (li, &(b, i)) in loads.iter().enumerate() {
        let inst = &ctx.p.blocks[b].insts[i];
        if discovered_loads.contains_key(&inst.machine.offset) {
            continue;
        }
        let Fields::Flat { addr: Some(addr), offset, .. } = &inst.fields else { continue };
        let Some(&r0) = regs_of(addr).first() else { continue };
        let Some(lo_val) = inst.read(r0) else { continue };
        let (is_cand, owners, is_tri, reads_hit, reads_base) = if let Some(bk) = in_body_of[li] {
            let reads_inst = load_cand_inst[li];
            let reads_hit = load_cand_hit[li];
            let reads_base = load_cand_base[li];
            if !reads_inst && !reads_hit && !reads_base {
                continue;
            }
            (true, BTreeSet::from([bk]), reads_hit || reads_base, reads_hit, reads_base)
        } else {
            let mut owners = BTreeSet::new();
            let reads_hit = !load_comm_hit[li].is_empty();
            let reads_base = !load_comm_base[li].is_empty();
            owners.extend(load_comm_inst[li].iter().copied());
            owners.extend(load_comm_hit[li].iter().copied());
            owners.extend(load_comm_base[li].iter().copied());
            if owners.is_empty() {
                continue;
            }
            (false, owners, reads_hit || reads_base, reads_hit, reads_base)
        };
        let field = match inst.name() {
            "global_load_dwordx3" => {
                if !reads_base && !reads_hit {
                    continue;
                }
                classify_vertex_load(ctx, lo_val).ok_or_else(|| {
                    format!("unclassified triangle vertex load at {:#x}", inst.machine.offset)
                })?
            }
            "global_load_dwordx4" => {
                if reads_base || reads_hit {
                    return Err(format!(
                        "unexpected triangle/base global_load_dwordx4 at {:#x}",
                        inst.machine.offset
                    ));
                }
                classify_o2w_load(ctx, lo_val, i32::from(*offset)).ok_or_else(|| {
                    format!("unclassified instance matrix load at {:#x}", inst.machine.offset)
                })?
            }
            _ => {
                // `Base << 8 | 60` (no Hit) -> Header60; `tri_base | 60` (Base + Hit) -> TriOrder60.
                if !is_cand && reads_base && has_addr_offset_in(ctx, lo_val, i32::from(*offset), 60) {
                    if reads_hit { Field::TriOrder60 } else { Field::Header60 }
                } else {
                    classify_field_load(ctx, inst, lo_val, i32::from(*offset), is_tri).ok_or_else(|| {
                        format!(
                            "unclassified structure field load at {:#x} (is_tri={is_tri})",
                            inst.machine.offset
                        )
                    })?
                }
            }
        };
        discovered_loads.insert(inst.machine.offset, (is_cand, owners, field));
    }

    // Group sites whose committed pointers feed shared post-walk loads or tri_present tests
    // via union-find (smallest site index in each connected component is the group leader).
    let mut parent: Vec<usize> = (0..n_sites).collect();
    let find_root = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    for (_, (is_cand, owners, _)) in &discovered_loads {
        if *is_cand || owners.len() <= 1 {
            continue;
        }
        let mut it = owners.iter().copied();
        let first = it.next().unwrap();
        for other in it {
            let ra = find_root(&mut parent, first);
            let rb = find_root(&mut parent, other);
            if ra != rb {
                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent[hi] = lo;
            }
        }
    }
    let has_vertex_owners: HashSet<usize> = discovered_loads
        .values()
        .filter(|(is_cand, _, f)| !*is_cand && f.vertex_index().is_some())
        .flat_map(|(_, owners, _)| owners.iter().copied())
        .collect();
    for owners in &tp_owners {
        if owners.len() <= 1 || !owners.iter().any(|k| has_vertex_owners.contains(k)) {
            continue;
        }
        let mut it = owners.iter().copied();
        let first = it.next().unwrap();
        for other in it {
            let ra = find_root(&mut parent, first);
            let rb = find_root(&mut parent, other);
            if ra != rb {
                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent[hi] = lo;
            }
        }
    }
    let mut group_sizes = vec![0usize; n_sites];
    for k in 0..n_sites {
        let r = find_root(&mut parent, k);
        group_sizes[r] += 1;
    }
    for k in 0..n_sites {
        let r = find_root(&mut parent, k);
        partials[k].group = (group_sizes[r] > 1).then_some(r);
    }

    let mut load_offsets = HashSet::with_capacity(discovered_loads.len());
    // Attach loads to their owning site (for a multi-site group, attach committed loads
    // to the group leader so `plan::check_all` shares its field registers).
    for (offset, (is_cand, owners, field)) in discovered_loads {
        load_offsets.insert(offset);
        if is_cand {
            let k = *owners.iter().next().unwrap();
            if let Some(body) = &mut partials[k].body {
                body.loads.push((offset, field));
            }
        } else {
            let k = *owners.iter().next().unwrap();
            let owner = partials[k].group.unwrap_or(k);
            partials[owner].loads.push((offset, field));
        }
    }
    // Attach `tri_present` tests to groups that load triangle vertices.
    for (ti, &(b, i)) in tri_present_cands.iter().enumerate() {
        let owners = &tp_owners[ti];
        if owners.is_empty() || !owners.iter().any(|k| has_vertex_owners.contains(k)) {
            continue;
        }
        let k = *owners.iter().next().unwrap();
        let owner = partials[k].group.unwrap_or(k);
        partials[owner].tri_present.push(ctx.p.blocks[b].insts[i].machine.offset);
    }

    Ok(load_offsets)
}

/// Checks whether byte offset `want` appears in the address arithmetic feeding `lo_val`.
fn has_addr_offset_in(ctx: &Ctx, lo_val: Value, inst_off: i32, want: u32) -> bool {
    if inst_off == want as i32 {
        return true;
    }
    let mut visited = HashSet::new();
    let mut queue = VecDeque::from([lo_val]);
    let mut steps = 0;
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) || steps > 24 {
            continue;
        }
        steps += 1;
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        let def = &ctx.p.blocks[b].insts[i];
        let name = def.name();
        match &def.fields {
            Fields::Valu(valu) if matches!(name, "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32") => {
                for s in &valu.src {
                    if constant(s) == Some(want) {
                        return true;
                    }
                    for r in regs_of(s) {
                        if let Some(rv) = def.read(r) {
                            queue.push_back(rv);
                        }
                    }
                }
            }
            Fields::Valu(_) if name == "v_mov_b32" => {
                if let Some(sv) = first_operand_value(ctx.p, def) {
                    queue.push_back(sv);
                }
            }
            _ => {}
        }
    }
    false
}

/// Classifies a committed `global_load_dwordx4` from an instance pointer (`+0`, `+16`, `+32`)
/// into `O2wRow0`, `O2wRow1`, or `O2wRow2`.
fn classify_o2w_load(ctx: &Ctx, lo_val: Value, inst_off: i32) -> Option<Field> {
    let mut offsets: BTreeSet<u32> = BTreeSet::new();
    if inst_off > 0 {
        offsets.insert(inst_off as u32);
    }
    let mut visited = HashSet::new();
    let mut queue = VecDeque::from([lo_val]);
    let mut steps = 0;
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) || steps > 16 {
            continue;
        }
        steps += 1;
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        let def = &ctx.p.blocks[b].insts[i];
        let name = def.name();
        match &def.fields {
            Fields::Valu(valu) if matches!(name, "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32") => {
                for s in &valu.src {
                    if let Some(c) = constant(s)
                        && matches!(c, 16 | 32 | 48 | 52 | 56 | 60 | 64 | 80 | 96 | 112)
                    {
                        offsets.insert(c);
                    }
                    // Stop walking before the TLAS base addition (`v_add_co_u32` with `s_and` base)
                    // once we leave low-offset `v_or_b32` / `v_mov_b32`.
                    if name == "v_or_b32" {
                        for r in regs_of(s) {
                            if let Some(rv) = def.read(r) {
                                queue.push_back(rv);
                            }
                        }
                    }
                }
            }
            Fields::Valu(_) if name == "v_mov_b32" => {
                if let Some(sv) = first_operand_value(ctx.p, def) {
                    queue.push_back(sv);
                }
            }
            _ => {}
        }
    }
    if offsets.contains(&32) {
        Some(Field::O2wRow2)
    } else if offsets.contains(&16) {
        Some(Field::O2wRow1)
    } else if offsets.is_empty() {
        Some(Field::O2wRow0)
    } else {
        None
    }
}

/// Classifies a committed `global_load_dwordx3` triangle vertex load (`Vertex0`, `Vertex1`,
/// `Vertex2`) by tracing `lo_val` back through `v_add_co_u32(..., 12 * v_bfe(packed, shift, 3))`
/// to identify which vertex-order shift lane (`0x00010218` => Vertex 0, `order << 2` => Vertex 1,
/// `order & 12` => Vertex 2) computes its address.
fn classify_vertex_load(ctx: &Ctx, lo_val: Value) -> Option<Field> {
    // 1. Walk back from `lo_val` through `v_add_co_u32` / `v_add_nc_u32` / `v_mul_u32_u24(_, 12, _)`
    //    to the `v_bfe_u32 _, packed, shift, 3` extracting the 3-bit vertex slot.
    let mut visited = HashSet::new();
    let mut queue = VecDeque::from([lo_val]);
    let mut shift_val: Option<Value> = None;
    let mut steps = 0;
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) || steps > 24 {
            continue;
        }
        steps += 1;
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        let def = &ctx.p.blocks[b].insts[i];
        let name = def.name();
        if name == "v_bfe_u32"
            && let Fields::Valu(valu) = &def.fields
            && valu.src.len() == 3
            && constant(&valu.src[2]) == Some(3)
            && constant(&valu.src[0]).is_none()
            && let Some(&sr) = regs_of(&valu.src[1]).first()
            && let Some(sv) = def.read(sr)
        {
            shift_val = Some(sv);
            break;
        }
        if let Fields::Valu(valu) = &def.fields
            && matches!(name, "v_add_co_u32" | "v_add_nc_u32" | "v_mul_u32_u24" | "v_mov_b32")
        {
            for s in &valu.src {
                for r in regs_of(s) {
                    if let Some(rv) = def.read(r) {
                        queue.push_back(rv);
                    }
                }
            }
        }
    }
    let shift_val = shift_val?;
    // 2. Walk back from `shift_val` up to the `v_lshrrev_b32` reading `TriOrder60` (stopping
    //    at `v_lshrrev_b32` when its second operand is a register — i.e., `order = word >> shift`).
    let mut saw_lut_00010218 = false;
    let mut saw_shl2 = false;
    let mut visited2 = HashSet::new();
    let mut q2 = VecDeque::from([shift_val]);
    let mut steps2 = 0;
    while let Some(v) = q2.pop_front() {
        if !visited2.insert(v) || steps2 > 16 {
            continue;
        }
        steps2 += 1;
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        let def = &ctx.p.blocks[b].insts[i];
        let name = def.name();
        let Fields::Valu(valu) = &def.fields else { continue };
        if name == "v_lshrrev_b32" && valu.src.len() == 2 {
            if constant(&valu.src[1]) == Some(0x0001_0218) {
                saw_lut_00010218 = true;
            }
            // Stop at `order = word >> shift` (both operands are registers).
            if constant(&valu.src[1]).is_none() {
                continue;
            }
        }
        if name == "v_lshlrev_b32" && valu.src.len() == 2 && constant(&valu.src[0]) == Some(2) {
            saw_shl2 = true;
        }
        for s in &valu.src {
            for r in regs_of(s) {
                if let Some(rv) = def.read(r) {
                    q2.push_back(rv);
                }
            }
        }
    }
    if saw_lut_00010218 {
        Some(Field::Vertex0)
    } else if saw_shl2 {
        Some(Field::Vertex1)
    } else {
        Some(Field::Vertex2)
    }
}

/// Classifies a `global_load_dword` through a structure pointer by its byte offset
/// (`+48`, `+52`, `+56`, `+60`, `+112`) and whether it derives from a triangle/base pointer.
fn classify_field_load(ctx: &Ctx, inst: &Inst, lo_val: Value, inst_off: i32, is_tri: bool) -> Option<Field> {
    let mut offsets: BTreeSet<u32> = BTreeSet::new();
    if inst_off > 0 {
        offsets.insert(inst_off as u32);
    }
    let mut visited = HashSet::new();
    let mut queue = VecDeque::from([lo_val]);
    let mut steps = 0;
    while let Some(v) = queue.pop_front() {
        if !visited.insert(v) || steps > 24 {
            continue;
        }
        steps += 1;
        if let Some(&(b, pi)) = ctx.phi_def.get(&v) {
            for &arg in &ctx.p.blocks[b].phis[pi].args {
                queue.push_back(arg);
            }
            continue;
        }
        let Some(&(b, i)) = ctx.inst_def.get(&v) else { continue };
        let def = &ctx.p.blocks[b].insts[i];
        let name = def.name();
        match &def.fields {
            Fields::Valu(valu) if matches!(name, "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32") => {
                for s in &valu.src {
                    if let Some(c) = constant(s)
                        && matches!(c, 48 | 52 | 56 | 60 | 112)
                    {
                        offsets.insert(c);
                    }
                    for r in regs_of(s) {
                        if let Some(rv) = def.read(r) {
                            queue.push_back(rv);
                        }
                    }
                }
            }
            Fields::Sop { src, .. } if matches!(name, "s_or_b32" | "s_add_u32" | "s_add_i32") => {
                for s in src {
                    if let Some(c) = constant(s)
                        && matches!(c, 48 | 52 | 56 | 60 | 112)
                    {
                        offsets.insert(c);
                    }
                    for r in regs_of(s) {
                        if let Some(rv) = def.read(r) {
                            queue.push_back(rv);
                        }
                    }
                }
            }
            Fields::Valu(valu) if name == "v_cndmask_b32" => {
                // Primitive index selects between `addr | 52` and `addr | 56` (or `52` and `56`).
                for s in valu.src.iter().take(2) {
                    if let Some(c) = constant(s)
                        && matches!(c, 48 | 52 | 56 | 60 | 112)
                    {
                        offsets.insert(c);
                    }
                    for r in regs_of(s) {
                        if let Some(rv) = def.read(r) {
                            queue.push_back(rv);
                        }
                    }
                }
            }
            Fields::Valu(_) if name == "v_mov_b32" => {
                if let Some(sv) = first_operand_value(ctx.p, def) {
                    queue.push_back(sv);
                }
            }
            Fields::Sop { .. } if name == "s_mov_b32" => {
                if let Some(sv) = first_operand_value(ctx.p, def) {
                    queue.push_back(sv);
                }
            }
            _ => {}
        }
    }
    if offsets.contains(&112) {
        return Some(Field::InstanceIndex);
    }
    if offsets.contains(&60) {
        return Some(Field::Base);
    }
    if is_tri {
        if offsets.contains(&52) || offsets.contains(&56) {
            return Some(Field::Primitive);
        }
        if offsets.contains(&48) {
            return Some(Field::Geometry);
        }
    } else {
        if offsets.contains(&56) {
            return Some(Field::Base);
        }
        if offsets.contains(&52) {
            return Some(Field::Contribution);
        }
        if offsets.contains(&48) {
            return Some(Field::InstanceId);
        }
    }
    let _ = inst;
    None
}
