//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use super::{
    Attr, Bin, Cast, Const, Func, FxMap, Inst, MdDef, Module, Op, Tag, Term, Ty, TypeDef, V,
    for_each_operand, pred, successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The passes that run when nothing says which: all of them, including
/// [`WIDE`] (coalescing scalar `s_buffer_load_dwordx2..x16` and
/// `global_load_dwordx2..x4` into 4-dword `rawBufferLoad`s).
pub const DEFAULT: u32 = ALL;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// Small inline operand list for [`Key::Call`] and [`Key::Gep`], avoiding a
/// heap allocation for the common <= 8-operand DXIL calls and GEPs.
#[derive(Debug, Clone)]
enum Args {
    Inline(u8, [V; 8]),
    Heap(Box<[V]>),
}

impl Args {
    #[inline]
    fn from_slice(src: &[V]) -> Self {
        if src.len() <= 8 {
            let mut buf = [V::Const(0); 8];
            buf[..src.len()].copy_from_slice(src);
            Self::Inline(src.len() as u8, buf)
        } else {
            Self::Heap(src.into())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[V] {
        match self {
            Self::Inline(n, buf) => &buf[..usize::from(*n)],
            Self::Heap(b) => b,
        }
    }
}

impl PartialEq for Args {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for Args {}

impl std::hash::Hash for Args {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Args),
    Gep(Ty, V, Args),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable).
    idom: Vec<usize>,
    /// Reverse-postorder index per block (`usize::MAX` if unreachable).
    number: Vec<usize>,
}

impl Tree {
    /// Whether block `a` dominates block `b` (both reachable).
    #[inline]
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.number[a] == usize::MAX || self.number[b] == usize::MAX {
            return false;
        }
        while self.number[b] > self.number[a] {
            b = self.idom[b];
        }
        b == a
    }

    /// Lowest common ancestor of reachable blocks `a` and `b` in the dominator tree.
    #[inline]
    fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            while self.number[a] > self.number[b] {
                a = self.idom[a];
            }
            while self.number[b] > self.number[a] {
                b = self.idom[b];
            }
        }
        a
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// Canonicalizes symmetric comparison predicates so `a == b` and `b == a`
/// share the same key in `REUSE` and `FACTS`.
#[inline]
fn cmp_key(p: u8, a: V, b: V) -> (u8, V, V) {
    let commutes = matches!(
        p,
        pred::EQ
            | pred::NE
            | pred::OEQ
            | pred::ONE
            | pred::ORD
            | pred::UNO
            | pred::UEQ
            | pred::UNE
    );
    if commutes && b < a {
        (p, b, a)
    } else {
        (p, a, b)
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: FxMap<V, bool>,
    compares: FxMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Widens a non-NaN IEEE 754 binary16 bit pattern to exact binary32 bits
/// (`dx.op.legacyF16ToF32`); returns `None` for NaNs so payload/quieting stays
/// host-defined.
fn f16_bits_to_f32_bits(h: u16) -> Option<u32> {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    match exp {
        0 if mant == 0 => Some(sign),
        0 => {
            let mut m = mant;
            let mut e = 127 - 14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            Some(sign | (e << 23) | ((m & 0x3FF) << 13))
        }
        31 if mant == 0 => Some(sign | 0x7F80_0000),
        31 => None,
        _ => Some(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, and the result depends on read-only SRV memory that no shader
    /// store, atomic, or barrier in this draw/dispatch can modify. CSE'd across
    /// dominator blocks, stores, and barriers (with a VGPR-pressure dom-hop
    /// guard in large modules).
    RoSrv,
    /// Nothing, but the result depends on memory a store may change
    /// (UAV buffer/texture and `@lds` reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave, quad, and screen-space derivative operations).
    Lanes,
    /// Stores, atomics and outputs: always kept; invalidate cached memory
    /// reads, but cannot change which lanes are active.
    Writes,
    /// Barriers, discards, stream/mesh emissions and unknown calls: always
    /// kept; invalidate both memory reads and lane-dependent operations.
    Other,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        // Memory/output stores and atomics cannot change which lanes are active.
        _ if name.starts_with("bufferStore")
            || name.starts_with("rawBufferStore")
            || name.starts_with("textureStore")
            || name.starts_with("atomicBinOp")
            || name.starts_with("atomicCompareExchange")
            || name.starts_with("storeOutput")
            || name.starts_with("storeVertexOutput")
            || name.starts_with("storePrimitiveOutput")
            || name.starts_with("storePatchConstant") =>
        {
            Effect::Writes
        }
        _ => Effect::Other,
    }
}

/// Per-pass or per-query memoization cache for [`Module::bounded`].
enum BoundCache<'a> {
    Vec {
        f: &'a mut Vec<Option<Option<f32>>>,
        i: &'a mut Vec<Option<Option<f32>>>,
    },
    Map {
        f: FxMap<u32, Option<f32>>,
        i: FxMap<u32, Option<f32>>,
    },
}

impl BoundCache<'_> {
    #[inline]
    fn get_f(&self, id: u32) -> Option<Option<f32>> {
        match self {
            Self::Vec { f, .. } => f.get(id as usize).copied().flatten(),
            Self::Map { f, .. } => f.get(&id).copied(),
        }
    }

    #[inline]
    fn set_f(&mut self, id: u32, val: Option<f32>) {
        match self {
            Self::Vec { f, .. } => {
                if let Some(slot) = f.get_mut(id as usize) {
                    *slot = Some(val);
                }
            }
            Self::Map { f, .. } => {
                f.insert(id, val);
            }
        }
    }

    #[inline]
    fn get_i(&self, id: u32) -> Option<Option<f32>> {
        match self {
            Self::Vec { i, .. } => i.get(id as usize).copied().flatten(),
            Self::Map { i, .. } => i.get(&id).copied(),
        }
    }

    #[inline]
    fn set_i(&mut self, id: u32, val: Option<f32>) {
        match self {
            Self::Vec { i, .. } => {
                if let Some(slot) = i.get_mut(id as usize) {
                    *slot = Some(val);
                }
            }
            Self::Map { i, .. } => {
                i.insert(id, val);
            }
        }
    }
}

/// Pure single-step index transformation canonicalized by [`Module::dedup_handles_lca`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum IdxStep {
    UMin(u32, V, V),
    LShr(V),
    Add(V),
    And(V),
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.fold_wave_is_first_lane();
                    changed |= self.fold_uniform_wave_ops();
                    changed |= self.fold_guard_selects();
                    changed |= self.fold_quad_derivatives();
                    changed |= self.elide_affine_loop_limit();
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
            if passes & REUSE != 0 {
                let mut hoisted = self.hoist_loop_invariant(passes);
                hoisted |= self.dedup_handles_lca();
                hoisted |= self.hoist_diamond_loads(passes);
                if hoisted {
                    for _ in 0..3 {
                        let mut changed = self.merge(passes);
                        if passes & FOLD != 0 {
                            changed |= self.fold_wave_is_first_lane();
                            changed |= self.fold_uniform_wave_ops();
                            changed |= self.fold_guard_selects();
                            changed |= self.fold_quad_derivatives();
                            changed |= self.elide_affine_loop_limit();
                            changed |= self.prune();
                        }
                        if !changed {
                            break;
                        }
                    }
                }
            }
            if passes & LOADS != 0 {
                let mut mem_changed = self.elim_redundant_barriers();
                mem_changed |= self.merge_same_guard_store_diamonds();
                mem_changed |= self.coalesce_raw_buffer_stores();
                if passes & WIDE != 0 {
                    mem_changed |= self.coalesce_raw_buffer_loads();
                }
                if mem_changed {
                    let changed = self.merge(passes);
                    if changed && passes & FOLD != 0 {
                        self.prune();
                    }
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & REUSE != 0 {
            self.sink_pure_to_lca();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
            number,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = cmp_key(opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a 32-bit integer holding IEEE f32 bits (through `Bitcast(Select/Phi)`
    /// and integer sign-bit ops): returns `(exponent_bound, phi_deps)`.
    fn bounded_bits_rec(
        &self,
        x: V,
        depth: u32,
        cache: &mut BoundCache<'_>,
        visiting: &mut Vec<u32>,
        hit_limit: &mut bool,
    ) -> Option<(f32, u64)> {
        if let Some((32, bits)) = self.int_k(x) {
            let k = f32::from_bits(bits as u32);
            return k.is_finite().then(|| (k.abs().max(1e-30).log2().ceil(), 0));
        }
        let V::Inst(j) = x else { return None };
        if let Some(pos) = visiting.iter().position(|&id| id == j) {
            return (pos < 64).then_some((f32::NEG_INFINITY, 1u64 << pos));
        }
        if let Some(cached) = cache.get_i(j) {
            return cached.map(|b| (b, 0));
        }
        let Some(next_depth) = depth.checked_sub(1) else {
            *hit_limit = true;
            return None;
        };
        let mut my_hit = false;
        let res = match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if matches!(self.types[self.type_of(*y).0 as usize], TypeDef::Float) =>
            {
                self.bounded_rec(*y, next_depth, cache, visiting, &mut my_hit)
            }
            // Integer-domain sign-bit negation (`xor 0x80000000`) and abs (`and 0x7fffffff`)
            // preserve float magnitude identically.
            Op::Bin(Bin::Xor, a, b)
                if self.int_k(*a) == Some((32, 0x8000_0000))
                    || self.int_k(*b) == Some((32, 0x8000_0000)) =>
            {
                let src = if self.int_k(*a) == Some((32, 0x8000_0000)) {
                    *b
                } else {
                    *a
                };
                self.bounded_bits_rec(src, next_depth, cache, visiting, &mut my_hit)
            }
            Op::Bin(Bin::And, a, b)
                if self.int_k(*a) == Some((32, 0x7FFF_FFFF))
                    || self.int_k(*b) == Some((32, 0x7FFF_FFFF)) =>
            {
                let src = if self.int_k(*a) == Some((32, 0x7FFF_FFFF)) {
                    *b
                } else {
                    *a
                };
                self.bounded_bits_rec(src, next_depth, cache, visiting, &mut my_hit)
            }
            Op::Select(_, t, f) => {
                if let Some((et, dt)) =
                    self.bounded_bits_rec(*t, next_depth, cache, visiting, &mut my_hit)
                    && let Some((ef, df)) =
                        self.bounded_bits_rec(*f, next_depth, cache, visiting, &mut my_hit)
                {
                    Some((et.max(ef), dt | df))
                } else {
                    None
                }
            }
            Op::Phi(inc) if !inc.is_empty() && visiting.len() < 64 => {
                let slot = visiting.len();
                visiting.push(j);
                let mut hi = f32::NEG_INFINITY;
                let mut deps = 0u64;
                let mut ok = true;
                for &(arg, _) in inc {
                    if let Some((e, d)) =
                        self.bounded_bits_rec(arg, next_depth, cache, visiting, &mut my_hit)
                    {
                        hi = hi.max(e);
                        deps |= d;
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                (ok && hi.is_finite()).then_some((hi, deps & !(1u64 << slot)))
            }
            _ => None,
        };
        *hit_limit |= my_hit;
        match res {
            Some((b, 0)) => cache.set_i(j, Some(b)),
            None if !my_hit && visiting.is_empty() => cache.set_i(j, None),
            _ => {}
        }
        res
    }

    /// Memoized, cycle-safe worker for [`Self::bounded`]: returns `(exp, phi_deps)`
    /// where `phi_deps` is a bitmask of enclosing `visiting` Phi slots that the
    /// bound depends on (only non-expanding ops propagate `phi_deps`).
    fn bounded_rec(
        &self,
        v: V,
        depth: u32,
        cache: &mut BoundCache<'_>,
        visiting: &mut Vec<u32>,
        hit_limit: &mut bool,
    ) -> Option<(f32, u64)> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| (k.abs().max(1e-30).log2().ceil(), 0));
        }
        let V::Inst(i) = v else { return None };
        if let Some(pos) = visiting.iter().position(|&id| id == i) {
            return (pos < 64).then_some((f32::NEG_INFINITY, 1u64 << pos));
        }
        if let Some(cached) = cache.get_f(i) {
            return cached.map(|b| (b, 0));
        }
        let Some(next_depth) = depth.checked_sub(1) else {
            *hit_limit = true;
            return None;
        };
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        let mut my_hit = false;
        let res = match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some((32.0, 0)),
            Op::Cast(Cast::Bitcast, x)
                if matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) =>
            {
                self.bounded_bits_rec(*x, next_depth, cache, visiting, &mut my_hit)
            }
            Op::Bin(Bin::Mul, a, b) => {
                if let Some((ea, da)) =
                    self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit)
                    && let Some((eb, db)) =
                        self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit)
                {
                    match (da, db) {
                        (0, 0) => held(ea + eb).map(|e| (e, 0)),
                        (d, 0) if eb <= 0.0 => Some((ea, d)),
                        (0, d) if ea <= 0.0 => Some((eb, d)),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            Op::Bin(Bin::SDiv, a, b) => {
                if let Some((ba, 0)) =
                    self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit)
                {
                    if let Some(kb) = self.float_k(*b) {
                        // Require a normal non-zero finite divisor: under GPU FTZ, a
                        // subnormal constant flushes to 0.0 and produces Inf/NaN.
                        (kb.abs() >= f32::MIN_POSITIVE && kb.is_finite())
                            .then(|| held(ba - kb.abs().log2().floor()).map(|e| (e, 0)))
                            .flatten()
                    } else {
                        // Any non-NaN divisor bounded below by `lb >= f32::MIN_POSITIVE`
                        // (including +Inf, where `finite / +Inf = ±0.0`).
                        self.min_positive_bound(*b, next_depth)
                            .and_then(|lb| held(ba - lb.log2().floor()).map(|e| (e, 0)))
                    }
                } else {
                    None
                }
            }
            // Negation `fsub(±0.0, x)` preserves magnitude at ZERO exponent cost.
            Op::Bin(Bin::Sub, a, b) if self.float_k(*a).is_some_and(|k| k == 0.0) => {
                self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit)
            }
            // Adding `±0.0` preserves magnitude at ZERO exponent cost.
            Op::Bin(Bin::Add, a, b) if self.float_k(*a).is_some_and(|k| k == 0.0) => {
                self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit)
            }
            Op::Bin(Bin::Add, a, b) if self.float_k(*b).is_some_and(|k| k == 0.0) => {
                self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit)
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                if let Some((ea, 0)) =
                    self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit)
                    && let Some((eb, 0)) =
                        self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit)
                {
                    held(ea.max(eb) + 1.0).map(|e| (e, 0))
                } else {
                    None
                }
            }
            Op::Select(_, a, b) => {
                if let Some((ea, da)) =
                    self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit)
                    && let Some((eb, db)) =
                        self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit)
                {
                    Some((ea.max(eb), da | db))
                } else {
                    None
                }
            }
            Op::Phi(inc) if !inc.is_empty() && visiting.len() < 64 => {
                let slot = visiting.len();
                visiting.push(i);
                let mut hi = f32::NEG_INFINITY;
                let mut deps = 0u64;
                let mut ok = true;
                for &(arg, _) in inc {
                    if let Some((e, d)) =
                        self.bounded_rec(arg, next_depth, cache, visiting, &mut my_hit)
                    {
                        hi = hi.max(e);
                        deps |= d;
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                (ok && hi.is_finite()).then_some((hi, deps & !(1u64 << slot)))
            }
            Op::Call(_, args) => {
                if let Some((_, code)) = args.first().and_then(|c| self.int_k(*c)) {
                    match (code, &args[1..]) {
                        // Saturated (`<= 1.0`), FAbs (preserves magnitude).
                        (7, [_]) => Some((0.0, 0)),
                        (6, [x]) => self.bounded_rec(*x, next_depth, cache, visiting, &mut my_hit),
                        // Exp(21): `2^x` with `|x| <= 2^6 = 64` stays strictly in `[2^-64, 2^64]`.
                        (21, [x]) => self
                            .bounded_rec(*x, next_depth, cache, visiting, &mut my_hit)
                            .and_then(|(bx, d)| (d == 0 && bx <= 6.0).then_some((64.0, 0))),
                        (22 | 12 | 13, [x]) => self
                            .bounded_rec(*x, next_depth, cache, visiting, &mut my_hit)
                            .and_then(|(_, d)| (d == 0).then_some((0.0, 0))),
                        (24, [x]) => self
                            .bounded_rec(*x, next_depth, cache, visiting, &mut my_hit)
                            .and_then(|(bx, d)| {
                                (d == 0 && self.non_negative(*x, next_depth))
                                    .then(|| ((bx * 0.5).ceil(), 0))
                            }),
                        // Rsqrt(25): non-NaN input bounded below by `lb >= 2^-120` has
                        // `0 <= rsqrt(x) <= lb^(-1/2) <= 2^60` (even if `x == +Inf`, `rsqrt(+Inf) = 0`).
                        (25, [x]) => self.min_positive_bound(*x, next_depth).and_then(|lb| {
                            (lb >= 2.0f32.powi(-120))
                                .then(|| held((-0.5 * lb.log2()).ceil()).map(|e| (e, 0)))
                                .flatten()
                        }),
                        (26..=29, [x]) => self
                            .bounded_rec(*x, next_depth, cache, visiting, &mut my_hit)
                            .and_then(|(bx, d)| {
                                (d == 0).then(|| held(bx + 1.0).map(|e| (e, 0))).flatten()
                            }),
                        // FMax(35) / FMin(36): of two numbers; `FMin(non_neg, bounded)`;
                        // or a clamped pair `min(max(x, b1), b2)` with any finite bounded `b1, b2`.
                        (35 | 36, [a, b]) => {
                            let ra = self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit);
                            let rb = self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit);
                            match (ra, rb) {
                                (Some((x, dx)), Some((y, dy))) => Some((
                                    if code == 36
                                        && dx == 0
                                        && dy == 0
                                        && self.non_negative(*a, next_depth)
                                        && self.non_negative(*b, next_depth)
                                    {
                                        x.min(y)
                                    } else {
                                        x.max(y)
                                    },
                                    dx | dy,
                                )),
                                (None, Some((y, 0)))
                                    if code == 36 && self.non_negative(*a, next_depth) =>
                                {
                                    Some((y, 0))
                                }
                                (Some((x, 0)), None)
                                    if code == 36 && self.non_negative(*b, next_depth) =>
                                {
                                    Some((x, 0))
                                }
                                (ra, rb) => {
                                    let other = if code == 35 { 36 } else { 35 };
                                    let pair = match (ra, rb) {
                                        (None, Some((ky, 0))) => Some((*a, ky)),
                                        (Some((kx, 0)), None) => Some((*b, kx)),
                                        _ => None,
                                    };
                                    if let Some((V::Inst(j), k_bound)) = pair
                                        && let Op::Call(_, inner) = &self.insts[j as usize].op
                                        && inner.len() == 3
                                        && inner
                                            .first()
                                            .and_then(|c| self.int_k(*c))
                                            .is_some_and(|(_, ic)| ic == other)
                                    {
                                        let low = self
                                            .bounded_rec(
                                                inner[1],
                                                next_depth,
                                                cache,
                                                visiting,
                                                &mut my_hit,
                                            )
                                            .filter(|&(_, d)| d == 0)
                                            .map(|(e, _)| e)
                                            .or_else(|| {
                                                self.bounded_rec(
                                                    inner[2],
                                                    next_depth,
                                                    cache,
                                                    visiting,
                                                    &mut my_hit,
                                                )
                                                .filter(|&(_, d)| d == 0)
                                                .map(|(e, _)| e)
                                            });
                                        low.map(|l| (k_bound.max(l), 0))
                                    } else {
                                        None
                                    }
                                }
                            }
                        }
                        (46, [a, b, c]) => {
                            if let Some((ea, 0)) =
                                self.bounded_rec(*a, next_depth, cache, visiting, &mut my_hit)
                                && let Some((eb, 0)) =
                                    self.bounded_rec(*b, next_depth, cache, visiting, &mut my_hit)
                                && let Some((ec, 0)) =
                                    self.bounded_rec(*c, next_depth, cache, visiting, &mut my_hit)
                            {
                                held((ea + eb).max(ec) + 1.0).map(|e| (e, 0))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        *hit_limit |= my_hit;
        match res {
            Some((b, 0)) => cache.set_f(i, Some(b)),
            None if !my_hit && visiting.is_empty() => cache.set_f(i, None),
            _ => {}
        }
        res
    }

    fn bounded_with_cache(&self, v: V, depth: u32, cache: &mut BoundCache<'_>) -> Option<f32> {
        let mut visiting = Vec::new();
        let mut hit_limit = false;
        self.bounded_rec(v, depth, cache, &mut visiting, &mut hit_limit)
            .and_then(|(b, deps)| (deps == 0).then_some(b))
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        let mut cache = BoundCache::Map {
            f: FxMap::default(),
            i: FxMap::default(),
        };
        self.bounded_with_cache(v, depth, &mut cache)
    }

    /// Strict normal positive lower bound `lb >= f32::MIN_POSITIVE` such that `v`
    /// is guaranteed NOT `NaN`, NOT negative, and `v >= lb` (note `+Inf` satisfies `>= lb`).
    fn min_positive_bound(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return (k.is_finite() && k >= f32::MIN_POSITIVE).then_some(k);
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |x: V| self.min_positive_bound(x, depth);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(j)) => match self.insts[*j as usize].op {
                Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                _ => None,
            },
            Op::Call(_, args) => match args.first().and_then(|c| self.int_k(*c)).map(|(_, c)| c) {
                // Exp(21): `|x| <= 64` => `2^x >= 2^-64`.
                Some(21) => match args[1..] {
                    [x] => self
                        .bounded(x, depth)
                        .and_then(|bx| (bx <= 6.0).then_some(2.0f32.powi(-64))),
                    _ => None,
                },
                // FMax(35): DXIL `FMax(NaN, finite_pos) = finite_pos`, so one bounded
                // positive operand suffices to guarantee `>= lb` and non-NaN.
                Some(35) => match args[1..] {
                    [a, b] => match (of(a), of(b)) {
                        (Some(la), Some(lb)) => Some(la.max(lb)),
                        (Some(l), None) | (None, Some(l)) => Some(l),
                        (None, None) => None,
                    },
                    _ => None,
                },
                // FMin(36): both operands must be `>= lb` and non-NaN.
                Some(36) => match args[1..] {
                    [a, b] => Some(of(a)?.min(of(b)?)),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Add, a, b) => {
                if self.bounded(*a, depth).is_some() && self.non_negative(*a, depth) {
                    of(*b)
                } else if self.bounded(*b, depth).is_some() && self.non_negative(*b, depth) {
                    of(*a)
                } else {
                    None
                }
            }
            Op::Select(_, t, f) => Some(of(*t)?.min(of(*f)?)),
            _ => None,
        }
    }

    /// Whether a float value is guaranteed finite AND strictly normal non-zero
    /// (`|v| >= f32::MIN_POSITIVE`, never `±0.0`, subnormal, `±Inf`, or `NaN`).
    /// For any such `a`, `legacy_mul(a, b)` is bit-exact with IEEE `FMul(a, b)` for all `b`.
    pub(crate) fn nonzero_finite(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k.abs() >= f32::MIN_POSITIVE;
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        if self.bounded(v, depth + 1).is_some() && self.min_positive_bound(v, depth + 1).is_some() {
            return true;
        }
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(j)) => match self.insts[*j as usize].op {
                Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => {
                    self.nonzero_finite(y, depth)
                }
                _ => false,
            },
            Op::Select(_, t, f) => {
                self.nonzero_finite(*t, depth) && self.nonzero_finite(*f, depth)
            }
            Op::Bin(Bin::Sub, z, x) if self.float_k(*z).is_some_and(|k| k == 0.0) => {
                self.nonzero_finite(*x, depth)
            }
            Op::Call(_, args) => match args.first().and_then(|c| self.int_k(*c)).map(|(_, c)| c) {
                // FAbs(6) preserves `|v|`.
                Some(6) => args.get(1).is_some_and(|&x| self.nonzero_finite(x, depth)),
                // Rsqrt(25): finite `x` (`<= 2^125`) with `min_positive_bound(x) >= 2^-60`
                // has `rsqrt(x) in [2^-62.5, 2^30]` — strictly normal non-zero finite.
                Some(25) => args.get(1).is_some_and(|&x| {
                    self.bounded(x, depth).is_some()
                        && self
                            .min_positive_bound(x, depth)
                            .is_some_and(|lb| lb >= 2.0f32.powi(-60))
                }),
                _ => false,
            },
            _ => false,
        }
    }

    /// Exact compile-time 32-bit constant value of `v`, looking through bitcasts
    /// and zeroing integer identities (`x ^ x`, `x - x`).
    pub(crate) fn const_u32_of(&self, v: V, depth: u32) -> Option<u32> {
        if let Some((32, k)) = self.int_k(v) {
            return Some(k as u32);
        }
        if let Some(f) = self.float_k(v) {
            return Some(f.to_bits());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.const_u32_of(*x, depth),
            Op::Bin(Bin::Xor | Bin::Sub, a, b) if a == b => Some(0),
            Op::Bin(Bin::And | Bin::Mul, a, b)
                if self.const_u32_of(*a, depth) == Some(0)
                    || self.const_u32_of(*b, depth) == Some(0) =>
            {
                Some(0)
            }
            Op::Bin(op, a, b) => {
                let (ka, kb) = (self.const_u32_of(*a, depth)?, self.const_u32_of(*b, depth)?);
                match op {
                    Bin::Add => Some(ka.wrapping_add(kb)),
                    Bin::Sub => Some(ka.wrapping_sub(kb)),
                    Bin::Mul => Some(ka.wrapping_mul(kb)),
                    Bin::And => Some(ka & kb),
                    Bin::Or => Some(ka | kb),
                    Bin::Xor => Some(ka ^ kb),
                    Bin::Shl if kb < 32 => Some(ka.wrapping_shl(kb)),
                    Bin::LShr if kb < 32 => Some(ka.wrapping_shr(kb)),
                    _ => None,
                }
            }
            Op::Select(_, t, f) => {
                let kt = self.const_u32_of(*t, depth)?;
                (self.const_u32_of(*f, depth) == Some(kt)).then_some(kt)
            }
            _ => None,
        }
    }

    /// Whether `v` is `dx.op.binary.i32(UMin=40, x, k)` (in either operand order)
    /// where `x` equals `target` (or both are `dx.op.waveGetLaneIndex` calls).
    pub(crate) fn is_umin_const(&self, v: V, target: V, k: u32) -> bool {
        let V::Inst(i) = v else { return false };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.binary.i32"
            || args.len() != 3
            || self.int_k(args[0]) != Some((32, 40))
        {
            return false;
        }
        let is_wave_lane = |val: V| match val {
            V::Inst(idx) => matches!(
                &self.insts[idx as usize].op,
                Op::Call(cf, _) if self.funcs[*cf as usize].name == "dx.op.waveGetLaneIndex"
            ),
            _ => false,
        };
        let same = |val: V| val == target || (is_wave_lane(val) && is_wave_lane(target));
        let k64 = u64::from(k);
        (same(args[1]) && self.int_k(args[2]) == Some((32, k64)))
            || (same(args[2]) && self.int_k(args[1]) == Some((32, k64)))
    }

    /// Whether knowing `(guard == true)` forces `cond` to be a compile-time
    /// boolean (`Some(true)` or `Some(false)`), looking through `Xor(_, true)`,
    /// `ICmp Eq/NE(_, bool)`, and boolean `And`/`Or`.
    fn guard_implies_cond(&self, guard: V, cond: V, depth: u32) -> Option<bool> {
        if self.cond_implies(guard, true, cond, true, 6) {
            return Some(true);
        }
        if self.cond_implies(guard, true, cond, false, 6) {
            return Some(false);
        }
        let depth = depth.checked_sub(1)?;
        let V::Inst(ci) = cond else { return None };
        match self.insts[ci as usize].op {
            Op::Bin(Bin::Xor, a, b) => match (self.int_k(a), self.int_k(b)) {
                (None, Some((1, 1))) => self.guard_implies_cond(guard, a, depth).map(|r| !r),
                (Some((1, 1)), None) => self.guard_implies_cond(guard, b, depth).map(|r| !r),
                _ => None,
            },
            Op::Cmp(p @ (pred::EQ | pred::NE), a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k != 0),
                    (Some((1, k)), None) => (b, k != 0),
                    _ => return None,
                };
                let invert = (p == pred::EQ) != k;
                self.guard_implies_cond(guard, x, depth)
                    .map(|r| if invert { !r } else { r })
            }
            Op::Bin(Bin::And, a, b) => {
                let ra = self.guard_implies_cond(guard, a, depth);
                let rb = self.guard_implies_cond(guard, b, depth);
                match (ra, rb) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                let ra = self.guard_implies_cond(guard, a, depth);
                let rb = self.guard_implies_cond(guard, b, depth);
                match (ra, rb) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Provable unsigned 32-bit upper bound on `v` implied by `(guard == holds)`
    /// (e.g., `IULT(v, k)` => `k - 1`, `IULE(v, k)` => `k`).
    fn guard_upper_bound(&self, guard: V, holds: bool, v: V, depth: u32) -> Option<u32> {
        let depth = depth.checked_sub(1)?;
        let V::Inst(gi) = guard else { return None };
        match self.insts[gi as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                match (
                    self.guard_upper_bound(a, true, v, depth),
                    self.guard_upper_bound(b, true, v, depth),
                ) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                match (
                    self.guard_upper_bound(a, false, v, depth),
                    self.guard_upper_bound(b, false, v, depth),
                ) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Xor, a, b) => match (self.int_k(a), self.int_k(b)) {
                (None, Some((1, 1))) => self.guard_upper_bound(a, !holds, v, depth),
                (Some((1, 1)), None) => self.guard_upper_bound(b, !holds, v, depth),
                _ => None,
            },
            Op::Cmp(p, a, b) => {
                let p = if holds { p } else { opposite(p) };
                match p {
                    pred::IULT if a == v => self
                        .int_k(b)
                        .and_then(|(bits, k)| (bits == 32).then_some((k as u32).saturating_sub(1))),
                    pred::IULE if a == v => self
                        .int_k(b)
                        .and_then(|(bits, k)| (bits == 32).then_some(k as u32)),
                    pred::IUGT if b == v => self
                        .int_k(a)
                        .and_then(|(bits, k)| (bits == 32).then_some((k as u32).saturating_sub(1))),
                    pred::IUGE if b == v => self
                        .int_k(a)
                        .and_then(|(bits, k)| (bits == 32).then_some(k as u32)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Upper bound on the unsigned 32-bit value of `v`, when statically provable
    /// without 32-bit wraparound. Uses `self.threads` if set on the module.
    pub(crate) fn known_max_u32(&self, v: V, depth: u32) -> Option<u32> {
        self.known_max_u32_under_guard(v, None, self.threads, None, depth)
    }

    /// Like [`Self::known_max_u32`], with optional explicit threadgroup dimensions
    /// and a caller-provided table of known upper bounds (e.g. relabeled console
    /// thread/lane IDs during lowering).
    pub(crate) fn known_max_u32_with(
        &self,
        v: V,
        tg_dims: Option<[u32; 3]>,
        extra: Option<&std::collections::HashMap<V, u32>>,
        depth: u32,
    ) -> Option<u32> {
        self.known_max_u32_under_guard(v, None, tg_dims, extra, depth)
    }

    /// Guard-aware version of [`Self::known_max_u32_with`]: assumes `guard` holds
    /// (`true`) whenever `v` is evaluated. On `Op::Select(cond, a, b)`, recurses
    /// ONLY on `a` when `guard` implies `cond == true`, and ONLY on `b` when
    /// `guard` implies `cond == false` (e.g. `Xor(g, true)` or `ICmp Eq(g, false)`),
    /// and tightens bounds from unsigned range predicates implied by `guard`.
    pub(crate) fn known_max_u32_under_guard(
        &self,
        v: V,
        guard: Option<V>,
        tg_dims: Option<[u32; 3]>,
        extra: Option<&std::collections::HashMap<V, u32>>,
        depth: u32,
    ) -> Option<u32> {
        let g_bound = guard.and_then(|g| self.guard_upper_bound(g, true, v, 6));
        let tighten = |b: Option<u32>| match (b, g_bound) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
        if let Some((bits, k)) = self.int_k(v)
            && bits <= 32
        {
            return tighten(Some(k as u32));
        }
        if let Some(bound) = extra.and_then(|m| m.get(&v).copied()) {
            return tighten(Some(bound));
        }
        let V::Inst(i) = v else { return g_bound };
        let Some(depth) = depth.checked_sub(1) else {
            return g_bound;
        };
        let of = |x: V| self.known_max_u32_under_guard(x, guard, tg_dims, extra, depth);
        let res = match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => {
                let bits = self.int_bits(self.type_of(*x));
                bits.and_then(|bits| {
                    if bits < 32 {
                        let max_ty = ((1u64 << bits) - 1) as u32;
                        Some(of(*x).map_or(max_ty, |m| m.min(max_ty)))
                    } else {
                        of(*x)
                    }
                })
            }
            Op::Bin(Bin::And, a, b) => match (of(*a), of(*b)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            Op::Bin(Bin::LShr, a, b) => self
                .const_u32_of(*b, depth)
                .and_then(|s| (s < 32).then(|| of(*a).unwrap_or(u32::MAX) >> s)),
            Op::Bin(Bin::Add, a, b) => of(*a).and_then(|x| x.checked_add(of(*b)?)),
            Op::Bin(Bin::Mul, a, b) => of(*a).and_then(|x| x.checked_mul(of(*b)?)),
            Op::Bin(Bin::Shl, a, b) => self.const_u32_of(*b, depth).and_then(|s| {
                if s >= 32 {
                    return None;
                }
                let m = of(*a)?;
                (m <= (u32::MAX >> s)).then_some(m << s)
            }),
            Op::Bin(Bin::Or, a, b) => of(*a).and_then(|ma| {
                let mb = of(*b)?;
                let pow_mask = |x: u32| if x == 0 { 0 } else { u32::MAX >> x.leading_zeros() };
                let bit_bound = pow_mask(ma) | pow_mask(mb);
                Some(ma.checked_add(mb).map_or(bit_bound, |s| s.min(bit_bound)))
            }),
            Op::Bin(Bin::UDiv, a, b) => self.int_k(*b).and_then(|(_, d)| {
                let d = u32::try_from(d).ok()?;
                (d > 0).then(|| of(*a).unwrap_or(u32::MAX) / d)
            }),
            Op::Bin(Bin::URem, _, b) => self.int_k(*b).and_then(|(_, d)| {
                let d = u32::try_from(d).ok()?;
                d.checked_sub(1)
            }),
            Op::Select(cond, t, f) => match guard.and_then(|g| self.guard_implies_cond(g, *cond, 4))
            {
                Some(true) => of(*t),
                Some(false) => of(*f),
                None => of(*t).and_then(|mt| Some(mt.max(of(*f)?))),
            },
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let code = args.first().and_then(|&c| self.int_k(c)).map(|(_, c)| c);
                match (name, code) {
                    // UMin(40)
                    ("dx.op.binary.i32", Some(40)) if args.len() == 3 => {
                        match (of(args[1]), of(args[2])) {
                            (Some(x), Some(y)) => Some(x.min(y)),
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        }
                    }
                    // UMax(39)
                    ("dx.op.binary.i32", Some(39)) if args.len() == 3 => {
                        of(args[1]).and_then(|x| Some(x.max(of(args[2])?)))
                    }
                    ("dx.op.flattenedThreadIdInGroup.i32", Some(96)) => tg_dims.and_then(
                        |[x, y, z]| x.checked_mul(y)?.checked_mul(z)?.checked_sub(1),
                    ),
                    ("dx.op.threadIdInGroup.i32", Some(95)) => tg_dims.and_then(|d| {
                        let (_, c) = self.int_k(*args.get(1)?)?;
                        d.get(c as usize)?.checked_sub(1)
                    }),
                    ("dx.op.legacyF32ToF16", Some(130)) => Some(0xFFFF),
                    ("dx.op.unaryBits.i32", Some(31)) => Some(32),
                    _ => None,
                }
            }
            _ => None,
        };
        tighten(res)
    }

    /// Whether a float value is never strictly negative: every finite result is
    /// `>= 0.0` (including `±0.0`; non-finite inputs may still yield `+Inf` or `NaN`).
    pub(crate) fn non_negative(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k >= 0.0;
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        let of = |x: V| self.non_negative(x, depth);
        // Non-negative and guaranteed not NaN (safe as a single operand of DXIL FMax,
        // which skips NaN and would otherwise return the other operand if negative).
        let non_neg_non_nan = |x: V| {
            self.float_k(x).is_some_and(|k| k >= 0.0)
                || matches!(x, V::Inst(j) if matches!(
                    &self.insts[j as usize].op,
                    Op::Cast(Cast::UiToFp, _)
                ) || matches!(
                    &self.insts[j as usize].op,
                    Op::Call(_, a)
                        if a.first()
                            .and_then(|c| self.int_k(*c))
                            .is_some_and(|(_, code)| code == 7)
                ))
                || (self.non_negative(x, depth) && self.bounded(x, depth).is_some())
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Cast(Cast::Bitcast, V::Inst(j)) => match self.insts[*j as usize].op {
                Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                _ => false,
            },
            // FAbs(6), Saturate(7), Exp(21), Frc(22), Sqrt(24).
            Op::Call(_, args) => match args.first().and_then(|c| self.int_k(*c)).map(|(_, c)| c) {
                Some(6 | 7 | 21 | 22 | 24) => true,
                // FMax(35): non-negative if both operands are non-negative, or either
                // is non-negative and cannot be NaN.
                Some(35) => match args[1..] {
                    [a, b] => (of(a) && of(b)) || non_neg_non_nan(a) || non_neg_non_nan(b),
                    _ => false,
                },
                // FMin(36): non-negative if both operands are non-negative.
                Some(36) => match args[1..] {
                    [a, b] => of(a) && of(b),
                    _ => false,
                },
                // FMad(46): `a * b + c` is non-negative when `a * b >= 0` and `c >= 0`.
                Some(46) => match args[1..] {
                    [a, b, c] => (a == b || (of(a) && of(b))) && of(c),
                    _ => false,
                },
                _ => false,
            },
            Op::Bin(Bin::Mul, a, b) => a == b || (of(*a) && of(*b)),
            Op::Bin(Bin::Add, a, b) => of(*a) && of(*b),
            Op::Bin(Bin::SDiv, a, b) => {
                of(*a) && self.float_k(*b).is_some_and(|k| k >= f32::MIN_POSITIVE && k.is_finite())
            }
            Op::Select(_, a, b) => of(*a) && of(*b),
            _ => false,
        }
    }

    /// Whether the upper 16 bits (bits 16..32) of 32-bit integer `v` are guaranteed 0.
    fn zero_hi16(&self, v: V, depth: u32) -> bool {
        if let Some((32, k)) = self.int_k(v) {
            return k >> 16 == 0;
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => self.zero_hi16(*a, depth) || self.zero_hi16(*b, depth),
            Op::Bin(Bin::LShr, _, b) => self.int_k(*b).is_some_and(|(_, s)| (16..32).contains(&s)),
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                self.zero_hi16(*a, depth) && self.zero_hi16(*b, depth)
            }
            Op::Select(_, a, b) => self.zero_hi16(*a, depth) && self.zero_hi16(*b, depth),
            Op::Cast(Cast::ZExt, x) => self.int_bits(self.type_of(*x)).is_some_and(|b| b <= 16),
            Op::Call(f, args) => {
                // `dx.op.legacyF32ToF16` (opcode 130) always returns a value in `0..=0xFFFF`.
                self.funcs[*f as usize].name == "dx.op.legacyF32ToF16"
                    && args
                        .first()
                        .and_then(|c| self.int_k(*c))
                        .is_some_and(|(_, code)| code == 130)
            }
            _ => false,
        }
    }

    /// Whether the lower 16 bits (bits 0..16) of 32-bit integer `v` are guaranteed 0.
    fn zero_lo16(&self, v: V, depth: u32) -> bool {
        if let Some((32, k)) = self.int_k(v) {
            return k & 0xFFFF == 0;
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => self.zero_lo16(*a, depth) || self.zero_lo16(*b, depth),
            Op::Bin(Bin::Shl, _, b) => self.int_k(*b).is_some_and(|(_, s)| (16..32).contains(&s)),
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                self.zero_lo16(*a, depth) && self.zero_lo16(*b, depth)
            }
            Op::Select(_, a, b) => self.zero_lo16(*a, depth) && self.zero_lo16(*b, depth),
            _ => false,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool, bcache: &mut BoundCache<'_>) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match &self.insts[i as usize].op {
            &Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => return Some(self.k(ty, bits, 0)),
                    _ => {}
                }
                // Half-word pack/unpack forwarding for 32-bit integers (eliminates
                // redundant mask/shift/or chains around 16-bit and packed f16 ops).
                if bits == 32 {
                    match (op, ka, kb) {
                        (Bin::And, None, Some(0xFFFF)) | (Bin::And, Some(0xFFFF), None) => {
                            let (x, mask_v) = if kb == Some(0xFFFF) { (a, b) } else { (b, a) };
                            if self.zero_hi16(x, 4) {
                                return Some(x);
                            }
                            if self.zero_lo16(x, 4) {
                                return Some(self.k(ty, 32, 0));
                            }
                            if let V::Inst(j) = x
                                && let Op::Bin(Bin::Or, u, v) = self.insts[j as usize].op
                            {
                                let kept = if self.zero_lo16(u, 4) {
                                    Some(v)
                                } else if self.zero_lo16(v, 4) {
                                    Some(u)
                                } else {
                                    None
                                };
                                if let Some(kept) = kept {
                                    if self.zero_hi16(kept, 4) {
                                        return Some(kept);
                                    }
                                    self.insts[i as usize].op = Op::Bin(Bin::And, kept, mask_v);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        (Bin::And, None, Some(0xFFFF_0000))
                        | (Bin::And, Some(0xFFFF_0000), None) => {
                            let (x, mask_v) =
                                if kb == Some(0xFFFF_0000) { (a, b) } else { (b, a) };
                            if self.zero_lo16(x, 4) {
                                return Some(x);
                            }
                            if self.zero_hi16(x, 4) {
                                return Some(self.k(ty, 32, 0));
                            }
                            if let V::Inst(j) = x
                                && let Op::Bin(Bin::Or, u, v) = self.insts[j as usize].op
                            {
                                let kept = if self.zero_hi16(v, 4) {
                                    Some(u)
                                } else if self.zero_hi16(u, 4) {
                                    Some(v)
                                } else {
                                    None
                                };
                                if let Some(kept) = kept {
                                    if self.zero_lo16(kept, 4) {
                                        return Some(kept);
                                    }
                                    self.insts[i as usize].op = Op::Bin(Bin::And, kept, mask_v);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        (Bin::LShr, None, Some(k)) if (1..32).contains(&k) => {
                            let shift = k as u32;
                            if shift == 16 && self.zero_hi16(a, 4) {
                                return Some(self.k(ty, 32, 0));
                            }
                            if let V::Inst(j) = a {
                                match self.insts[j as usize].op {
                                    Op::Bin(Bin::Shl, y, s)
                                        if self.int_k(s).is_some_and(|(_, sk)| sk == k) =>
                                    {
                                        let keep_mask = u32::MAX >> shift;
                                        if (shift == 16 && self.zero_hi16(y, 4))
                                            || self
                                                .known_max_u32(y, 4)
                                                .is_some_and(|m| m <= keep_mask)
                                        {
                                            return Some(y);
                                        }
                                        let m = self.k(ty, 32, u64::from(keep_mask));
                                        self.insts[i as usize].op = Op::Bin(Bin::And, y, m);
                                        *changed = true;
                                        return None;
                                    }
                                    Op::Bin(Bin::And, u, v) => {
                                        let pair = match (self.int_k(u), self.int_k(v)) {
                                            (None, Some((32, m))) => Some((u, m as u32)),
                                            (Some((32, m)), None) => Some((v, m as u32)),
                                            _ => None,
                                        };
                                        if let Some((V::Inst(sj), m)) = pair
                                            && let Op::Bin(Bin::Shl, y, s) =
                                                self.insts[sj as usize].op
                                            && self.int_k(s).is_some_and(|(_, sk)| sk == k)
                                        {
                                            let new_m = m >> shift;
                                            if new_m == 0 {
                                                return Some(self.k(ty, 32, 0));
                                            }
                                            let km = self.k(ty, 32, u64::from(new_m));
                                            self.insts[i as usize].op = Op::Bin(Bin::And, y, km);
                                            *changed = true;
                                            return None;
                                        }
                                    }
                                    Op::Bin(Bin::Or, u, v) if shift == 16 => {
                                        let kept = if self.zero_hi16(u, 4) {
                                            Some(v)
                                        } else if self.zero_hi16(v, 4) {
                                            Some(u)
                                        } else {
                                            None
                                        };
                                        if let Some(kept) = kept {
                                            if let V::Inst(k_inst) = kept
                                                && let Op::Bin(Bin::Shl, y, s) =
                                                    self.insts[k_inst as usize].op
                                                && self.int_k(s).is_some_and(|(_, sk)| sk == 16)
                                                && self.zero_hi16(y, 4)
                                            {
                                                return Some(y);
                                            }
                                            self.insts[i as usize].op =
                                                Op::Bin(Bin::LShr, kept, b);
                                            *changed = true;
                                            return None;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        (Bin::Shl, None, Some(16)) => {
                            if self.zero_lo16(a, 4) {
                                return Some(self.k(ty, 32, 0));
                            }
                            if let V::Inst(j) = a {
                                match self.insts[j as usize].op {
                                    Op::Bin(Bin::And, u, v) => {
                                        let inner = match (self.int_k(u), self.int_k(v)) {
                                            (None, Some((_, 0xFFFF))) => Some(u),
                                            (Some((_, 0xFFFF)), None) => Some(v),
                                            _ => None,
                                        };
                                        if let Some(inner) = inner {
                                            self.insts[i as usize].op =
                                                Op::Bin(Bin::Shl, inner, b);
                                            *changed = true;
                                            return None;
                                        }
                                    }
                                    Op::Bin(Bin::Or, u, v) => {
                                        let kept = if self.zero_lo16(u, 4) {
                                            Some(v)
                                        } else if self.zero_lo16(v, 4) {
                                            Some(u)
                                        } else {
                                            None
                                        };
                                        if let Some(kept) = kept {
                                            self.insts[i as usize].op =
                                                Op::Bin(Bin::Shl, kept, b);
                                            *changed = true;
                                            return None;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // Associativity of XOR with constants: `(x ^ k1) ^ k2 => x ^ (k1 ^ k2)`.
                if op == Bin::Xor
                    && let Some((other, k2)) = match (ka, kb) {
                        (None, Some(k2)) => Some((a, k2)),
                        (Some(k2), None) => Some((b, k2)),
                        _ => None,
                    }
                    && let V::Inst(j) = other
                    && let Op::Bin(Bin::Xor, u, v) = self.insts[j as usize].op
                {
                    let inner = match (self.int_k(u), self.int_k(v)) {
                        (None, Some((_, k1))) => Some((u, k1)),
                        (Some((_, k1)), None) => Some((v, k1)),
                        _ => None,
                    };
                    if let Some((x, k1)) = inner {
                        let combined = (k1 ^ k2) & all;
                        if combined == 0 {
                            return Some(x);
                        }
                        let k = self.k(ty, bits, combined);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, x, k);
                        *changed = true;
                    }
                }
                // Redundant unsigned upper-bound checks on the same `i32` value:
                // e.g. `(x < end) & (x < lim)` => `x < end` when `known_max_u32(end) <= lim`
                // (collapses merged `LOOP_LIMIT` checks on bounded counters).
                if bits == 1
                    && matches!(op, Bin::And | Bin::Or)
                    && let (V::Inst(ia), V::Inst(ib)) = (a, b)
                    && let (&Op::Cmp(pa, a0, a1), &Op::Cmp(pb, b0, b1)) =
                        (&self.insts[ia as usize].op, &self.insts[ib as usize].op)
                {
                    // Normalize to `(val, bound, strict_lt)` for `And` (`val < bound` / `val <= bound`)
                    // or `(val, bound, strict_gt)` for `Or` (`val >= bound` / `val > bound`).
                    let norm = |p: u8, x: V, y: V, is_and: bool| -> Option<(V, V, bool)> {
                        if is_and {
                            match p {
                                pred::IULT => Some((x, y, true)),
                                pred::IULE => Some((x, y, false)),
                                pred::IUGT => Some((y, x, true)),
                                pred::IUGE => Some((y, x, false)),
                                _ => None,
                            }
                        } else {
                            match p {
                                pred::IUGE => Some((x, y, true)),
                                pred::IUGT => Some((x, y, false)),
                                pred::IULE => Some((y, x, true)),
                                pred::IULT => Some((y, x, false)),
                                _ => None,
                            }
                        }
                    };
                    let is_and = op == Bin::And;
                    if let (Some((va, ba, sa)), Some((vb, bb, sb))) =
                        (norm(pa, a0, a1, is_and), norm(pb, b0, b1, is_and))
                        && va == vb
                        && self.int_bits(self.type_of(va)) == Some(32)
                    {
                        // `a` implies `b` (for `And`, keep `a`; for `Or`, `b` implies `a` so keep `a`):
                        let subsumes = |tight_b: V, tight_s: bool, loose_b: V, loose_s: bool| {
                            let Some((32, lim)) = self.int_k(loose_b) else {
                                return false;
                            };
                            let Some(max_t) = self.known_max_u32(tight_b, 6) else {
                                return false;
                            };
                            let lim = lim as u32;
                            match (tight_s, loose_s) {
                                // `x < end` (or `x >= end`) vs `x < lim` (or `x >= lim`)
                                (true, true) | (false, false) => max_t <= lim,
                                // `x <= end` (or `x > end`) vs `x < lim` (or `x >= lim`)
                                (false, true) => max_t < lim,
                                // `x < end` (or `x >= end`) vs `x <= lim` (or `x > lim`)
                                (true, false) => lim == u32::MAX || max_t <= lim + 1,
                            }
                        };
                        if subsumes(ba, sa, bb, sb) {
                            return Some(a);
                        }
                        if subsumes(bb, sb, ba, sa) {
                            return Some(b);
                        }
                    }
                }
                None
            }
            &Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                // Do not fold comparisons involving subnormals: GPU FTZ flushes
                // them to 0.0 while CPU/WARP may keep them non-zero.
                let is_subnormal = |f: f32| f != 0.0 && f.abs() < f32::MIN_POSITIVE;
                if is_subnormal(x) || is_subnormal(y) {
                    return None;
                }
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            &Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            &Op::Select(mut c, mut t, mut f) => {
                if let Some((_, k)) = self.int_k(c) {
                    return Some(if k != 0 { t } else { f });
                }
                let mut inner = false;
                // A negated condition swaps the arms: `select(!c, t, f) => select(c, f, t)`.
                while let V::Inst(x) = c
                    && let Op::Bin(Bin::Xor, a, b) = self.insts[x as usize].op
                {
                    let next = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((1, 1))) => a,
                        (Some((1, 1)), None) => b,
                        _ => break,
                    };
                    c = next;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                if let Some((_, k)) = self.int_k(c) {
                    return Some(if k != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                // Also unwrap `bitcast(select(c, bitcast(orig) | const, _))` in either arm.
                let unwrap_bc_arm = |m: &mut Self, arm: V, take_true: bool| -> Option<V> {
                    let V::Inst(bi) = arm else { return None };
                    let Op::Cast(Cast::Bitcast, V::Inst(si)) = m.insts[bi as usize].op else {
                        return None;
                    };
                    let Op::Select(c2, st, sf) = m.insts[si as usize].op else {
                        return None;
                    };
                    if c2 != c {
                        return None;
                    }
                    let picked = if take_true { st } else { sf };
                    let from = m.type_of(picked);
                    let to_float = matches!(m.types[ty.0 as usize], TypeDef::Float);
                    match picked {
                        V::Inst(pi) => match m.insts[pi as usize].op {
                            Op::Cast(Cast::Bitcast, orig) if m.type_of(orig) == ty => Some(orig),
                            _ => None,
                        },
                        V::Const(ci) => match m.consts[ci as usize].1 {
                            Const::Int(bits) if to_float && m.int_bits(from) == Some(32) => {
                                Some(m.f32(bits as u32))
                            }
                            Const::Float(bits) if m.int_bits(ty) == Some(32) => {
                                Some(m.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                };
                if let Some(nt) = unwrap_bc_arm(self, t, true) {
                    (t, inner) = (nt, true);
                }
                if let Some(nf) = unwrap_bc_arm(self, f, false) {
                    (f, inner) = (nf, true);
                }
                if t == f {
                    return Some(t);
                }
                // Post-opt bit-exact `legacy_mul` simplification: once `FOLD`,
                // `FACTS`, `REUSE`, and `Bitcast(Select)` have collapsed wrappers,
                // re-query `bounded()` / `nonzero_finite()` to elide provably
                // redundant `fcmp oeq 0.0` guards around `FMul(a, b)`.
                if self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(fi) = f
                    && let Op::Bin(Bin::Mul, a, b) = self.insts[fi as usize].op
                    && matches!(self.types[ty.0 as usize], TypeDef::Float)
                {
                    let zero_cmp_of = |v: V| -> Option<V> {
                        let V::Inst(ci) = v else { return None };
                        let Op::Cmp(pred::OEQ, x, y) = self.insts[ci as usize].op else {
                            return None;
                        };
                        if self.float_k(y).is_some_and(|k| k == 0.0) {
                            Some(x)
                        } else if self.float_k(x).is_some_and(|k| k == 0.0) {
                            Some(y)
                        } else {
                            None
                        }
                    };
                    let legacy_cond = if let Some(x) = zero_cmp_of(c) {
                        if x == a {
                            Some((Some(c), None))
                        } else if x == b {
                            Some((None, Some(c)))
                        } else {
                            None
                        }
                    } else if let V::Inst(ci) = c
                        && let Op::Bin(Bin::Or, l, r) = self.insts[ci as usize].op
                    {
                        match (zero_cmp_of(l), zero_cmp_of(r)) {
                            (Some(x), Some(y)) if x == a && y == b => Some((Some(l), Some(r))),
                            (Some(x), Some(y)) if x == b && y == a => Some((Some(r), Some(l))),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some((az, bz)) = legacy_cond {
                        let (fa, fb) = (
                            self.bounded_with_cache(a, 24, bcache).is_some(),
                            self.bounded_with_cache(b, 24, bcache).is_some(),
                        );
                        if a == b
                            || (fa && fb)
                            || self.nonzero_finite(a, 8)
                            || self.nonzero_finite(b, 8)
                        {
                            return Some(f);
                        }
                        if let (Some(az), Some(bz)) = (az, bz) {
                            if fa && !fb {
                                c = az;
                                inner = true;
                            } else if !fa && fb {
                                c = bz;
                                inner = true;
                            }
                        }
                    }
                }
                if self.int_bits(ty) == Some(1) {
                    let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                    match (kt, kf) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => {
                            let yes = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                            *changed = true;
                            return None;
                        }
                        (Some(1), _) => {
                            if f == c {
                                return Some(c);
                            }
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        (_, Some(0)) => {
                            if t == c {
                                return Some(c);
                            }
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            &Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Push bitcast through `select(c, t, f)` when both arms are
                        // inverse bitcasts or 32-bit constants, collapsing
                        // `bitcast(select(c, bitcast(a), bitcast(b)))` -> `select(c, a, b)`.
                        if let V::Inst(sx) = x
                            && let Op::Select(c, t, f) = self.insts[sx as usize].op
                        {
                            let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                            let from_float = matches!(self.types[from.0 as usize], TypeDef::Float);
                            if (to_float && self.int_bits(from) == Some(32))
                                || (from_float && self.int_bits(ty) == Some(32))
                            {
                                let unwrap = |m: &mut Self, arm: V| -> Option<V> {
                                    match arm {
                                        V::Inst(ai) => match m.insts[ai as usize].op {
                                            Op::Cast(Cast::Bitcast, z) if m.type_of(z) == ty => {
                                                Some(z)
                                            }
                                            _ => None,
                                        },
                                        V::Const(ci) => match m.consts[ci as usize].1 {
                                            Const::Int(bits)
                                                if to_float && m.int_bits(from) == Some(32) =>
                                            {
                                                Some(m.f32(bits as u32))
                                            }
                                            Const::Float(bits) if m.int_bits(ty) == Some(32) => {
                                                Some(m.int_const(ty, i64::from(bits as i32)))
                                            }
                                            _ => None,
                                        },
                                        _ => None,
                                    }
                                };
                                if let (Some(nt), Some(nf)) = (unwrap(self, t), unwrap(self, f)) {
                                    if nt == nf {
                                        return Some(nt);
                                    }
                                    self.insts[i as usize].op = Op::Select(c, nt, nf);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, args) if args.len() == 2 => {
                let (f, op, a) = (*f, args[0], args[1]);
                let fname = self.funcs[f as usize].name.as_str();
                let is_unary_i32 = fname == "dx.op.unary.i32";
                let is_unary_f32 = fname == "dx.op.unary.f32";
                let is_unary_bits = fname == "dx.op.unaryBits.i32";
                let is_f16_to_f32 = fname == "dx.op.legacyF16ToF32";
                if (is_unary_bits || is_unary_i32)
                    && let Some((_, code)) = self.int_k(op)
                    && let Some((32, x)) = self.int_k(a)
                {
                    let x = x as u32;
                    let r = match (is_unary_i32, code) {
                        // Bfrev(30) is `dx.op.unary.i32` in DXIL (also accept `unaryBits.i32`)
                        (_, 30) => x.reverse_bits(),
                        // Countbits(31)
                        (false, 31) => x.count_ones(),
                        // FirstbitLo(32): -1 for 0, else index from LSB
                        (false, 32) => {
                            if x == 0 {
                                u32::MAX
                            } else {
                                x.trailing_zeros()
                            }
                        }
                        // FirstbitHi(33): -1 for 0, else index from MSB (bit 31 = 0)
                        (false, 33) => {
                            if x == 0 {
                                u32::MAX
                            } else {
                                x.leading_zeros()
                            }
                        }
                        // FirstbitSHi(34): -1 for 0 or -1, else first bit differing from sign from MSB
                        (false, 34) => {
                            if x == 0 || x == u32::MAX {
                                u32::MAX
                            } else if (x as i32) < 0 {
                                (!x).leading_zeros()
                            } else {
                                x.leading_zeros()
                            }
                        }
                        _ => return None,
                    };
                    return Some(self.k(ty, 32, u64::from(r)));
                }
                if is_f16_to_f32
                    && self.int_k(op).is_some_and(|(_, code)| code == 131)
                {
                    if let Some((_, h)) = self.int_k(a)
                        && let Some(bits) = f16_bits_to_f32_bits(h as u16)
                    {
                        return Some(self.f32(bits));
                    }
                    if self.zero_lo16(a, 4) {
                        return Some(self.f32(0));
                    }
                    // `legacyF16ToF32` only reads bits 0..16: strip redundant `& 0xFFFF`
                    // or a high-half `Or` partner whose low 16 bits are zero.
                    if let V::Inst(j) = a {
                        let stripped = match self.insts[j as usize].op {
                            Op::Bin(Bin::And, u, v) => match (self.int_k(u), self.int_k(v)) {
                                (None, Some((_, 0xFFFF))) => Some(u),
                                (Some((_, 0xFFFF)), None) => Some(v),
                                _ => None,
                            },
                            Op::Bin(Bin::Or, u, v) => {
                                if self.zero_lo16(u, 4) {
                                    Some(v)
                                } else if self.zero_lo16(v, 4) {
                                    Some(u)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(inner) = stripped {
                            if let Op::Call(_, ref mut call_args) = self.insts[i as usize].op {
                                call_args[1] = inner;
                            }
                            *changed = true;
                        }
                    }
                }
                // `Saturate(FMax(x, x))` / `Saturate(FMin(x, x))` === `Saturate(x)`
                // (bit-exact across all IEEE f32 values including `-0.0`, `±Inf`, and
                // `NaN`, since `Saturate(NaN) == +0.0`), and `Saturate(Saturate(x))`
                // === `Saturate(x)`.
                if is_unary_f32
                    && self.int_k(op) == Some((32, 7))
                    && let V::Inst(j) = a
                {
                    enum SatFold {
                        ReplaceArg(V),
                        ReturnInner,
                    }
                    let fold = match &self.insts[j as usize].op {
                        Op::Call(bf, bargs)
                            if self.funcs[*bf as usize].name == "dx.op.binary.f32"
                                && bargs.len() == 3
                                && matches!(self.int_k(bargs[0]), Some((32, 35 | 36)))
                                && bargs[1] == bargs[2] =>
                        {
                            Some(SatFold::ReplaceArg(bargs[1]))
                        }
                        Op::Call(uf, uargs)
                            if *uf == f
                                && uargs.len() == 2
                                && self.int_k(uargs[0]) == Some((32, 7)) =>
                        {
                            Some(SatFold::ReturnInner)
                        }
                        _ => None,
                    };
                    match fold {
                        Some(SatFold::ReplaceArg(x)) => {
                            if let Op::Call(_, ref mut call_args) = self.insts[i as usize].op {
                                call_args[1] = x;
                            }
                            *changed = true;
                        }
                        Some(SatFold::ReturnInner) => return Some(a),
                        None => {}
                    }
                }
                None
            }
            Op::Call(f, args) if args.len() == 3 => {
                let (f, op, a, b) = (*f, args[0], args[1], args[2]);
                // Constant/uniform `waveActiveBit.i32(120, v, op)`:
                // - `And(0)` / `Or(1)` on uniform `v` => `v` (0 wave ops!)
                // - `Xor(2)` on constant `0` => `0` (0 wave ops!)
                if self.funcs[f as usize].name == "dx.op.waveActiveBit.i32"
                    && self.int_k(op) == Some((32, 120))
                    && let Some((8, bit_op)) = self.int_k(b)
                {
                    match bit_op {
                        0 | 1 if self.is_provably_uniform(a, 8) => return Some(a),
                        2 if self.const_u32_of(a, 4) == Some(0) => {
                            return Some(self.k(ty, 32, 0));
                        }
                        _ => {}
                    }
                }
                if self.funcs[f as usize].name.starts_with("dx.op.binary.")
                    && let Some(bits) = self.int_bits(ty)
                    && let Some((_, code)) = self.int_k(op)
                {
                    if let (Some((ba, x)), Some((bb, y))) = (self.int_k(a), self.int_k(b))
                        && ba == bits
                        && bb == bits
                    {
                        let r = match code {
                            // IMax(37), IMin(38), UMax(39), UMin(40).
                            37 => signed(bits, x).max(signed(bits, y)) as u64,
                            38 => signed(bits, x).min(signed(bits, y)) as u64,
                            39 => x.max(y),
                            40 => x.min(y),
                            _ => return None,
                        };
                        return Some(self.k(ty, bits, r));
                    }
                    if matches!(code, 37..=40) && a == b {
                        return Some(a);
                    }
                    // UMin(40) elision and nested clamp folding for 32-bit unsigned integers.
                    if bits == 32 && code == 40 {
                        let pair = match (self.int_k(a), self.int_k(b)) {
                            (None, Some((32, lim))) => Some((a, b, lim as u32)),
                            (Some((32, lim)), None) => Some((b, a, lim as u32)),
                            _ => None,
                        };
                        if let Some((x, lim_v, lim)) = pair {
                            if lim == 0 {
                                return Some(lim_v);
                            }
                            if lim == u32::MAX
                                || self.known_max_u32(x, 6).is_some_and(|m| m <= lim)
                            {
                                return Some(x);
                            }
                            // Fold `UMin(UMin(y, k1), k2)` -> `UMin(y, min(k1, k2))`.
                            let inner_pair = if let V::Inst(xj) = x
                                && let Op::Call(f2, a2) = &self.insts[xj as usize].op
                                && *f2 == f
                                && a2.len() == 3
                                && self.int_k(a2[0]) == Some((32, 40))
                            {
                                match (self.int_k(a2[1]), self.int_k(a2[2])) {
                                    (None, Some((32, k1))) => Some((a2[1], k1 as u32)),
                                    (Some((32, k1)), None) => Some((a2[2], k1 as u32)),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            if let Some((y, k1)) = inner_pair {
                                if k1 <= lim {
                                    return Some(x);
                                }
                                self.insts[i as usize].op = Op::Call(f, vec![op, y, lim_v]);
                                *changed = true;
                            }
                        }
                    }
                }
                None
            }
            Op::Call(f, args) if args.len() == 4 => {
                let (f, op, val, wop) = (*f, args[0], args[1], args[2]);
                let fname = self.funcs[f as usize].name.as_str();
                let is_wave_active = fname == "dx.op.waveActiveOp.i32";
                let is_wave_prefix = fname == "dx.op.wavePrefixOp.i32";
                // Constant/uniform direct wave-reduction identities (0 wave ops):
                // - `waveActiveOp.i32(119, v, Min=2|Max=3, _)` on uniform `v` => `v`
                // - `waveActiveOp.i32(119, 0, Sum=0, _)` => `0`
                // - `wavePrefixOp.i32(121, 0, Sum=0, _)` => `0`
                if is_wave_active
                    && self.int_k(op) == Some((32, 119))
                    && let Some((8, kind)) = self.int_k(wop)
                {
                    match kind {
                        2 | 3 if self.is_provably_uniform(val, 8) => return Some(val),
                        0 if self.const_u32_of(val, 4) == Some(0) => {
                            return Some(self.k(ty, 32, 0));
                        }
                        _ => {}
                    }
                } else if is_wave_prefix
                    && self.int_k(op) == Some((32, 121))
                    && self.int_k(wop) == Some((8, 0))
                    && self.const_u32_of(val, 4) == Some(0)
                {
                    return Some(self.k(ty, 32, 0));
                }
                None
            }
            _ => None,
        }
    }

    /// Whether `h` is a handle to one of the host's immutable lookup SRVs
    /// (`SLOT_STRIDES` / `SLOT_TABLE_STRIDES` in `ROOT_CBV_SPACE`): shaders
    /// never write to these tables, so reads from them are pure and can be
    /// CSE'd across blocks, stores and barriers by [`REUSE`].
    fn is_immutable_stride_handle(&self, h: V) -> bool {
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*fa as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(c)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fc, c_args) = &self.insts[c as usize].op else {
            return false;
        };
        if self.funcs[*fc as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(&V::Const(bind)) = c_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        if fields.len() != 4 {
            return false;
        }
        let int_of = |id: u32| match self.consts[id as usize].1 {
            Const::Int(x) => Some(x),
            _ => None,
        };
        let (Some(lo), Some(hi), Some(space), Some(res_class)) = (
            int_of(fields[0]),
            int_of(fields[1]),
            int_of(fields[2]),
            int_of(fields[3]),
        ) else {
            return false;
        };
        res_class == 0
            && space == i64::from(crate::emit::shader::ROOT_CBV_SPACE)
            && lo == hi
            && (lo == i64::from(crate::emit::shader::SLOT_STRIDES)
                || lo == i64::from(crate::emit::shader::SLOT_TABLE_STRIDES))
    }

    /// Whether `h` is an annotated handle to a read-only SRV (neither UAV bit `0x1000`
    /// nor globally-coherent bit `0x4000` set), so no thread in the dispatch can write it.
    fn is_readonly_srv_handle(&self, h: V) -> bool {
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*fa as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = a_args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        let Some(&field0) = fields.first() else {
            return false;
        };
        let Const::Int(kind) = self.consts[field0 as usize].1 else {
            return false;
        };
        let base = kind & 0xFF;
        (1..=12).contains(&base) && (kind & 0x5000 == 0)
    }

    /// Whether `op` is a DXIL screen-space derivative (`dx.op.unary.f32`
    /// opcodes `83..=86`: `DerivCoarseX/Y`, `DerivFineX/Y`). These read
    /// neighboring quad lanes and MUST be treated as `Effect::Lanes`, never
    /// pure or hoistable/sinkable across branches.
    fn is_deriv_unary(&self, f: u32, args: &[V]) -> bool {
        self.funcs[f as usize].name == "dx.op.unary.f32"
            && args
                .first()
                .and_then(|&c| self.int_k(c))
                .is_some_and(|(_, code)| (83..=86).contains(&code))
    }

    /// Whether instruction `i` is pure and trap-free (never faults or has
    /// side effects, even when evaluated on inactive lanes).
    fn is_safe_pure(&self, i: u32) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _)
                if self.int_bits(inst.ty).is_some() =>
            {
                false
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Call(f, args) => {
                if self.is_deriv_unary(*f, args) {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                name.starts_with("dx.op.unary.")
                    || name.starts_with("dx.op.binary.")
                    || name.starts_with("dx.op.tertiary.")
                    || name.starts_with("dx.op.unaryBits.")
                    || matches!(name, "dx.op.legacyF16ToF32" | "dx.op.legacyF32ToF16")
            }
            _ => false,
        }
    }

    /// Whether knowing `(cond == holds)` logically implies `(target == expect)`.
    fn cond_implies(&self, cond: V, holds: bool, target: V, expect: bool, depth: u32) -> bool {
        if cond == target {
            return holds == expect;
        }
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(ci) = cond else { return false };
        match self.insts[ci as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                self.cond_implies(a, true, target, expect, depth)
                    || self.cond_implies(b, true, target, expect, depth)
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.cond_implies(a, false, target, expect, depth)
                    || self.cond_implies(b, false, target, expect, depth)
            }
            Op::Bin(Bin::Xor, a, b) => match (self.int_k(a), self.int_k(b)) {
                (None, Some((1, 1))) => self.cond_implies(a, !holds, target, expect, depth),
                (Some((1, 1)), None) => self.cond_implies(b, !holds, target, expect, depth),
                _ => false,
            },
            _ => false,
        }
    }

    /// Guard-select folding:
    /// (a) Whole-value guard-select elimination: simplifies `s = select(g, new, old)`
    ///     whose ONLY observable uses (transitively through safe-pure ops including
    ///     `Cast::Bitcast`) are guarded by `g == true` (in matching arms of `select`
    ///     or in blocks dominated by `g == true`) directly to `new` (and symmetrically
    ///     for `g == false` to `old`).
    /// (b) 1-hop same-condition arm rewriting (looking transparently through
    ///     single-use `Cast::Bitcast`) for selects that still have other unguarded uses.
    fn fold_guard_selects(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        #[derive(Clone, Copy)]
        enum User {
            Inst(u32, usize),
            CondBr(usize),
            PhiEdge(usize),
        }
        let mut users: Vec<Vec<User>> = vec![Vec::new(); self.insts.len()];
        let mut uses = vec![0u32; self.insts.len()];
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &p in &blk.phis {
                def_blk[p as usize] = b;
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(u) = v {
                            uses[u as usize] = uses[u as usize].saturating_add(1);
                            users[u as usize].push(User::PhiEdge(from));
                        }
                    }
                }
            }
            for &i in &blk.body {
                def_blk[i as usize] = b;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                        users[u as usize].push(User::Inst(i, b));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = blk.term {
                uses[u as usize] = uses[u as usize].saturating_add(1);
                users[u as usize].push(User::CondBr(b));
            }
        }

        let block_implies = |b: usize, g: V, expect: bool| -> bool {
            let g_blk = match g {
                V::Inst(gi) => def_blk[gi as usize],
                _ => usize::MAX,
            };
            let mut cur = b;
            while cur != 0 && tree.number[cur] != usize::MAX {
                if let [p] = tree.preds[cur][..]
                    && let Some(Term::CondBr(cond, t, f)) = self.blocks[p].term
                    && t != f
                    && self.cond_implies(cond, cur == t, g, expect, 6)
                {
                    return true;
                }
                if cur == g_blk {
                    break;
                }
                let next = tree.idom[cur];
                if next == cur || next == usize::MAX {
                    break;
                }
                cur = next;
            }
            false
        };

        let only_used_under = |s: u32, g: V, expect: bool| -> bool {
            if users[s as usize].is_empty() {
                return false;
            }
            let mut stack = vec![s];
            let mut seen = Vec::with_capacity(16);
            seen.push(s);
            while let Some(cur) = stack.pop() {
                let cur_v = V::Inst(cur);
                for &u in &users[cur as usize] {
                    match u {
                        User::CondBr(ub) => {
                            if !block_implies(ub, g, expect) {
                                return false;
                            }
                        }
                        User::PhiEdge(pred_b) => {
                            if !block_implies(pred_b, g, expect) {
                                return false;
                            }
                        }
                        User::Inst(ui, ub) => {
                            if block_implies(ub, g, expect) {
                                continue;
                            }
                            if let Op::Select(c2, t2, f2) = self.insts[ui as usize].op
                                && cur_v != c2
                            {
                                let guarded_t = cur_v == t2
                                    && cur_v != f2
                                    && self.cond_implies(c2, true, g, expect, 4);
                                let guarded_f = cur_v == f2
                                    && cur_v != t2
                                    && self.cond_implies(c2, false, g, expect, 4);
                                if guarded_t || guarded_f {
                                    continue;
                                }
                            }
                            if !self.is_safe_pure(ui) {
                                return false;
                            }
                            if !seen.contains(&ui) {
                                if seen.len() >= 64 {
                                    return false;
                                }
                                seen.push(ui);
                                stack.push(ui);
                            }
                        }
                    }
                }
            }
            true
        };

        // Pass (a): replace whole guard-selects whose only observable uses are guarded by `g`.
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut whole_changed = false;
        for &b in &tree.order {
            for &s in &self.blocks[b].body {
                let Op::Select(g, t, f) = self.insts[s as usize].op else {
                    continue;
                };
                if only_used_under(s, g, true) {
                    repl[s as usize] = Some(t);
                    whole_changed = true;
                } else if only_used_under(s, g, false) {
                    repl[s as usize] = Some(f);
                    whole_changed = true;
                }
            }
        }
        if whole_changed {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            return true;
        }

        // Pass (b): 1-hop same-condition arm rewriting (looking through single-use `Bitcast`).
        let mut changed = false;
        for &b in &tree.order {
            for idx in 0..self.blocks[b].body.len() {
                let s = self.blocks[b].body[idx];
                let Op::Select(c, t, f) = self.insts[s as usize].op else {
                    continue;
                };
                for (arm, take_true) in [(t, true), (f, false)] {
                    let V::Inst(mut ai) = arm else { continue };
                    if uses[ai as usize] != 1 {
                        continue;
                    }
                    // Look through a single-use `Bitcast` wrapper on the arm itself.
                    if let Op::Cast(Cast::Bitcast, V::Inst(inner)) = self.insts[ai as usize].op
                        && uses[inner as usize] == 1
                    {
                        ai = inner;
                    }
                    if !self.is_safe_pure(ai) {
                        continue;
                    }
                    let mut op_copy = self.insts[ai as usize].op.clone();
                    let mut did = false;
                    let mut bc_rewrites: Vec<(u32, V)> = Vec::new();
                    map_operands(&mut op_copy, |v| {
                        let V::Inst(oi) = v else { return v };
                        match self.insts[oi as usize].op {
                            Op::Select(c2, it, if_) if c2 == c => {
                                did = true;
                                if take_true { it } else { if_ }
                            }
                            Op::Cast(Cast::Bitcast, V::Inst(si)) if uses[oi as usize] == 1 => {
                                if let Op::Select(c2, it, if_) = self.insts[si as usize].op
                                    && c2 == c
                                {
                                    bc_rewrites.push((oi, if take_true { it } else { if_ }));
                                }
                                v
                            }
                            _ => v,
                        }
                    });
                    if did {
                        self.insts[ai as usize].op = op_copy;
                        changed = true;
                    }
                    for (bc_id, new_src) in bc_rewrites {
                        self.insts[bc_id as usize].op = Op::Cast(Cast::Bitcast, new_src);
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// Whether value `v` is provably wave-uniform across all active lanes at its
    /// definition point (constants, uniform CBV/RO-SRV loads, wave-uniform ops,
    /// `groupId`, and pure arithmetic/extract/bitcast trees over uniform values).
    fn is_provably_uniform(&self, v: V, depth: u32) -> bool {
        let V::Inst(i) = v else {
            return true;
        };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                self.is_provably_uniform(*a, depth) && self.is_provably_uniform(*b, depth)
            }
            Op::Cast(_, a) | Op::Extract(a, _) => self.is_provably_uniform(*a, depth),
            Op::Select(c, a, b) => {
                self.is_provably_uniform(*c, depth)
                    && self.is_provably_uniform(*a, depth)
                    && self.is_provably_uniform(*b, depth)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match name {
                    "dx.op.groupId"
                    | "dx.op.groupId.i32"
                    | "dx.op.waveActiveBallot"
                    | "dx.op.waveAllBitAnd"
                    | "dx.op.waveAllBitOr"
                    | "dx.op.waveAllBitXor"
                    | "dx.op.waveAllOp"
                    | "dx.op.waveActiveAllEqual" => true,
                    _ if name.starts_with("dx.op.waveReadLaneFirst.") => true,
                    _ if name.starts_with("dx.op.waveReadLaneAt.") => {
                        args.get(2).is_some_and(|&lane| self.int_k(lane).is_some())
                    }
                    "dx.op.createHandleFromHeap" => {
                        args.get(3)
                            .and_then(|&nu| self.int_k(nu))
                            .is_some_and(|(_, k)| k == 0)
                            && args
                                .get(1)
                                .is_some_and(|&idx| self.is_provably_uniform(idx, depth))
                    }
                    "dx.op.createHandleFromBinding" => {
                        args.get(3)
                            .and_then(|&nu| self.int_k(nu))
                            .is_some_and(|(_, k)| k == 0)
                            && args
                                .get(2)
                                .is_some_and(|&idx| self.is_provably_uniform(idx, depth))
                    }
                    "dx.op.annotateHandle" => args
                        .get(1)
                        .is_some_and(|&h| self.is_provably_uniform(h, depth)),
                    "dx.op.getDimensions" => {
                        args.get(1)
                            .is_some_and(|&h| self.is_provably_uniform(h, depth))
                            && args
                                .get(2)
                                .is_some_and(|&m| self.is_provably_uniform(m, depth))
                    }
                    _ if name.starts_with("dx.op.cbufferLoadLegacy.") => {
                        args.get(1)
                            .is_some_and(|&h| self.is_provably_uniform(h, depth))
                            && args
                                .get(2)
                                .is_some_and(|&off| self.is_provably_uniform(off, depth))
                    }
                    _ if name.starts_with("dx.op.rawBufferLoad.") => {
                        args.get(1).is_some_and(|&h| {
                            (self.is_readonly_srv_handle(h) || self.is_immutable_stride_handle(h))
                                && self.is_provably_uniform(h, depth)
                        }) && args
                            .get(2)
                            .is_some_and(|&idx| self.is_provably_uniform(idx, depth))
                            && args
                                .get(3)
                                .is_some_and(|&off| self.is_provably_uniform(off, depth))
                    }
                    "dx.op.legacyF16ToF32" | "dx.op.legacyF32ToF16" => args
                        .get(1)
                        .is_some_and(|&a| self.is_provably_uniform(a, depth)),
                    _ if (name.starts_with("dx.op.binary.")
                        || name.starts_with("dx.op.unary.")
                        || name.starts_with("dx.op.unaryBits.")
                        || name.starts_with("dx.op.tertiary."))
                        && !self.is_deriv_unary(*f, args) =>
                    {
                        args.iter()
                            .skip(1)
                            .all(|&a| self.is_provably_uniform(a, depth))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether instruction `i` inside a natural loop may be hoisted safely to the
    /// loop's preheader / immediate dominator.
    fn can_hoist_from_loop(
        &self,
        i: u32,
        in_head: bool,
        dedicated_preheader: bool,
        passes: u32,
    ) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, b)
                if self.int_bits(inst.ty).is_some() =>
            {
                self.int_k(*b).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(..)
            | Op::Cmp(..)
            | Op::Cast(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Call(f, args) => {
                if self.is_deriv_unary(*f, args) {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                match name {
                    // Soundness:
                    // - Uniform handles (`nonUniform == false`) may hoist out of
                    //   conditional loop bodies (`!in_head`) into a `dedicated_preheader`
                    //   ONLY when their index is provably wave-uniform (never hoisting a
                    //   divergent `nonUniform=false` index where inactive lanes could
                    //   corrupt NVIDIA `R2UR`).
                    // - `annotateHandle` and `getDimensions` (`TXQ`) never fault on D3D12
                    //   and only depend on already-loop-invariant operands, so they hoist
                    //   safely into a `dedicated_preheader` even when `!in_head`.
                    // - Read-only SRV memory loads (`cbufferLoadLegacy`, `rawBufferLoad`,
                    //   `bufferLoad`, `textureLoad`, `sampleLevel`) CANNOT alias UAVs,
                    //   `@lds`, or shader outputs, so they hoist across loop writes when
                    //   strictly gated on `dedicated_preheader && in_head` (non-speculative).
                    "dx.op.createHandleFromHeap" => {
                        dedicated_preheader
                            && args
                                .get(3)
                                .and_then(|&nu| self.int_k(nu))
                                .is_some_and(|(_, k)| k == 0)
                            && (in_head
                                || args
                                    .get(1)
                                    .is_some_and(|&idx| self.is_provably_uniform(idx, 8)))
                    }
                    "dx.op.createHandleFromBinding" => {
                        dedicated_preheader
                            && args
                                .get(3)
                                .and_then(|&nu| self.int_k(nu))
                                .is_some_and(|(_, k)| k == 0)
                            && (in_head
                                || args
                                    .get(2)
                                    .is_some_and(|&idx| self.is_provably_uniform(idx, 8)))
                    }
                    "dx.op.annotateHandle" | "dx.op.getDimensions" => dedicated_preheader,
                    "dx.op.legacyF16ToF32" | "dx.op.legacyF32ToF16" => true,
                    _ if name.starts_with("dx.op.cbufferLoadLegacy.") => {
                        dedicated_preheader && in_head
                    }
                    _ if name.starts_with("dx.op.binary.")
                        || name.starts_with("dx.op.unary.")
                        || name.starts_with("dx.op.unaryBits.")
                        || name.starts_with("dx.op.tertiary.") =>
                    {
                        true
                    }
                    _ if name.starts_with("dx.op.rawBufferLoad.") => {
                        dedicated_preheader
                            && in_head
                            && args.get(1).is_some_and(|&h| {
                                self.is_immutable_stride_handle(h)
                                    || (passes & LOADS != 0 && self.is_readonly_srv_handle(h))
                            })
                    }
                    _ if name.starts_with("dx.op.bufferLoad.")
                        || name.starts_with("dx.op.textureLoad.")
                        || name.starts_with("dx.op.sampleLevel.") =>
                    {
                        dedicated_preheader
                            && in_head
                            && passes & LOADS != 0
                            && args.get(1).is_some_and(|&h| self.is_readonly_srv_handle(h))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Natural-loop pure LICM: hoists loop-invariant pure ops, uniform handles
    /// (`nonUniform == false`), `annotateHandle`, `cbufferLoadLegacy`, and
    /// read-only SRV loads (`rawBufferLoad`, `bufferLoad`, `textureLoad`,
    /// `sampleLevel`) out of natural loops (innermost first), even when the
    /// loop body writes UAVs / `@lds` / outputs.
    fn hoist_loop_invariant(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_blk[i as usize] = b;
            }
        }
        let mut loops: std::collections::BTreeMap<usize, Vec<bool>> = Default::default();
        for &latch in &tree.order {
            for &head in successors(self.blocks[latch].term).iter() {
                if !tree.dominates(head, latch) {
                    continue;
                }
                let body = loops.entry(head).or_insert_with(|| vec![false; n]);
                body[head] = true;
                let mut stack = vec![latch];
                while let Some(b) = stack.pop() {
                    if body[b] {
                        continue;
                    }
                    body[b] = true;
                    for &q in &tree.preds[b] {
                        if tree.number[q] != usize::MAX && !body[q] {
                            stack.push(q);
                        }
                    }
                }
            }
        }
        if loops.is_empty() {
            return false;
        }
        let mut ordered_loops: Vec<(usize, Vec<bool>)> = loops.into_iter().collect();
        ordered_loops.sort_by_key(|&(head, ref body)| {
            (
                body.iter().filter(|&&x| x).count(),
                std::cmp::Reverse(tree.number[head]),
            )
        });
        let mut any_changed = false;
        for (head, body) in ordered_loops {
            let outside: Vec<usize> = tree.preds[head]
                .iter()
                .copied()
                .filter(|&p| !body[p])
                .collect();
            let target = if outside.len() == 1 && tree.dominates(outside[0], head) {
                outside[0]
            } else if head != 0 && tree.idom[head] != usize::MAX && !body[tree.idom[head]] {
                tree.idom[head]
            } else {
                continue;
            };
            let dedicated_preheader = outside.len() == 1
                && outside[0] == target
                && matches!(self.blocks[target].term, Some(Term::Br(t)) if t == head);
            let mut loop_changed = true;
            while loop_changed {
                loop_changed = false;
                for &b in &tree.order {
                    if !body[b] {
                        continue;
                    }
                    let old_body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(old_body.len());
                    for i in old_body {
                        let mut inv = self.can_hoist_from_loop(
                            i,
                            b == head,
                            dedicated_preheader,
                            passes,
                        );
                        if inv {
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(op_i) = v {
                                    let ob = def_blk[op_i as usize];
                                    if ob == usize::MAX || body[ob] || !tree.dominates(ob, target) {
                                        inv = false;
                                    }
                                }
                            });
                        }
                        if inv {
                            self.blocks[target].body.push(i);
                            def_blk[i as usize] = target;
                            loop_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
            }
        }
        any_changed
    }

    /// Peels up to 3 pure constant-RHS index steps (`UMin`, `LShr`, `Add`, `And`)
    /// from `idx_v`, returning `(leaf, steps_inner_to_outer)`.
    fn canonicalize_handle_idx(&self, mut v: V) -> (V, Vec<IdxStep>) {
        let mut rev_steps = Vec::with_capacity(3);
        for _ in 0..3 {
            let V::Inst(ci) = v else { break };
            match &self.insts[ci as usize].op {
                Op::Call(cf, cargs)
                    if self.funcs[*cf as usize].name == "dx.op.binary.i32"
                        && cargs.len() == 3
                        && self.int_k(cargs[0]) == Some((32, 40)) =>
                {
                    match (self.int_k(cargs[1]), self.int_k(cargs[2])) {
                        (None, Some((32, _))) => {
                            rev_steps.push(IdxStep::UMin(*cf, cargs[0], cargs[2]));
                            v = cargs[1];
                        }
                        (Some((32, _)), None) => {
                            rev_steps.push(IdxStep::UMin(*cf, cargs[0], cargs[1]));
                            v = cargs[2];
                        }
                        _ => break,
                    }
                }
                Op::Bin(Bin::LShr, a, b) if self.int_k(*b).is_some_and(|(bits, _)| bits == 32) => {
                    rev_steps.push(IdxStep::LShr(*b));
                    v = *a;
                }
                Op::Bin(Bin::Add, a, b) => match (self.int_k(*a), self.int_k(*b)) {
                    (None, Some((32, _))) => {
                        rev_steps.push(IdxStep::Add(*b));
                        v = *a;
                    }
                    (Some((32, _)), None) => {
                        rev_steps.push(IdxStep::Add(*a));
                        v = *b;
                    }
                    _ => break,
                },
                Op::Bin(Bin::And, a, b) => match (self.int_k(*a), self.int_k(*b)) {
                    (None, Some((32, _))) => {
                        rev_steps.push(IdxStep::And(*b));
                        v = *a;
                    }
                    (Some((32, _)), None) => {
                        rev_steps.push(IdxStep::And(*a));
                        v = *b;
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        rev_steps.reverse();
        (v, rev_steps)
    }

    /// Sibling-branch LCA handle deduplication: deduplicates identical
    /// `createHandleFromHeap` (both `nonUniform=false` and `nonUniform=true`,
    /// canonicalizing pure depth-3 index chains `UMin`/`LShr`/`Add`/`And`) and
    /// their matching `annotateHandle` calls to the lowest common ancestor in the
    /// dominator tree.
    ///
    /// Soundness: for `nonUniform == false`, ONLY hoists to a non-member `lca`
    /// when the index leaf is a compile-time constant, so dynamic `nonUniform=false`
    /// handles NEVER hoist above a divergent branch (dominated CSE where `lca` is
    /// already in `group` remains enabled and 100% sound). For `nonUniform == true`,
    /// hoisting to `lca` when the leaf dominates `lca` is always sound.
    fn dedup_handles_lca(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let resolve_in = |repl: &[Option<V>], mut v: V| -> V {
            while let V::Inst(i) = v {
                match repl.get(i as usize).copied().flatten() {
                    Some(r) => v = r,
                    None => break,
                }
            }
            v
        };
        let apply_repl = |m: &mut Self, repl: &[Option<V>]| {
            for blk in &mut m.blocks {
                blk.body
                    .retain(|&i| repl.get(i as usize).copied().flatten().is_none());
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve_in(repl, c), t, f));
                }
            }
            let (blocks, insts) = (&m.blocks, &mut m.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve_in(repl, v));
                }
            }
        };

        let mut any_changed = false;

        // Pass 1: `createHandleFromHeap(218, idx, sampler, nonUniform)`
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![0usize; self.insts.len()];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_blk[p as usize] = b;
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                def_blk[i as usize] = b;
                def_pos[i as usize] = pos + 1;
            }
        }
        type HeapKey = (u32, V, Vec<IdxStep>, V, bool);
        let mut heap_groups: FxMap<HeapKey, Vec<(u32, usize, V)>> = FxMap::default();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if self.funcs[*f as usize].name != "dx.op.createHandleFromHeap" || args.len() != 4 {
                    continue;
                }
                let Some((1, nu_bit)) = self.int_k(args[3]) else {
                    continue;
                };
                let non_uniform = nu_bit != 0;
                let (idx_v, sampler_v) = (args[1], args[2]);
                let (raw_idx, steps) = self.canonicalize_handle_idx(idx_v);
                heap_groups
                    .entry((*f, raw_idx, steps, sampler_v, non_uniform))
                    .or_default()
                    .push((i, b, idx_v));
            }
        }
        let op_doms = |def_blk: &[usize], v: V, lca: usize| match v {
            V::Inst(oi) => {
                let ob = def_blk.get(oi as usize).copied().unwrap_or(usize::MAX);
                ob != usize::MAX && tree.dominates(ob, lca)
            }
            _ => true,
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut pass1_changed = false;
        let mut ordered_groups: Vec<_> =
            heap_groups.into_iter().filter(|(_, g)| g.len() >= 2).collect();
        ordered_groups.sort_by_key(|(_, g)| g[0].0);
        for ((f, raw_idx, steps, sampler_v, non_uniform), group) in ordered_groups {
            let mut lca = group[0].1;
            for &(_, b, _) in &group[1..] {
                lca = tree.lca(lca, b);
            }
            if !op_doms(&def_blk, raw_idx, lca) || !op_doms(&def_blk, sampler_v, lca) {
                continue;
            }
            let canon = if let Some(&(h, _, _)) = group
                .iter()
                .filter(|&&(_, b, _)| b == lca)
                .min_by_key(|&&(h, _, _)| def_pos[h as usize])
            {
                V::Inst(h)
            } else {
                // Soundness Fix #0: never hoist a dynamic `nonUniform == false` handle
                // above a divergent branch into a non-member `lca`.
                if !non_uniform && self.int_k(raw_idx).is_none() {
                    continue;
                }
                let canon_idx = if steps.is_empty() {
                    raw_idx
                } else if let Some(&(_, _, existing_idx)) = group
                    .iter()
                    .find(|&&(_, _, iv)| op_doms(&def_blk, iv, lca))
                {
                    existing_idx
                } else {
                    let mut cur = raw_idx;
                    for step in steps {
                        cur = match step {
                            IdxStep::UMin(cf, op40, lim_v) => {
                                let c = self.call(lca, V::Func(cf), vec![op40, cur, lim_v]);
                                self.tag(c, Tag::Clamp);
                                c
                            }
                            IdxStep::LShr(k) => self.bin(lca, Bin::LShr, cur, k),
                            IdxStep::Add(k) => self.bin(lca, Bin::Add, cur, k),
                            IdxStep::And(k) => self.bin(lca, Bin::And, cur, k),
                        };
                    }
                    cur
                };
                let (op218, nu_v) = (self.i32(218), self.bool(non_uniform));
                self.call(lca, V::Func(f), vec![op218, canon_idx, sampler_v, nu_v])
            };
            for &(h, _, _) in &group {
                if V::Inst(h) != canon {
                    repl[h as usize] = Some(canon);
                    pass1_changed = true;
                }
            }
        }
        if pass1_changed {
            apply_repl(self, &repl);
            any_changed = true;
        }

        // Pass 2: `dx.op.annotateHandle(216, handle, props)`
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![0usize; self.insts.len()];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_blk[p as usize] = b;
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                def_blk[i as usize] = b;
                def_pos[i as usize] = pos + 1;
            }
        }
        let mut ann_groups: FxMap<(u32, V, V), Vec<(u32, usize)>> = FxMap::default();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if self.funcs[*f as usize].name != "dx.op.annotateHandle" || args.len() != 3 {
                    continue;
                }
                ann_groups
                    .entry((*f, args[1], args[2]))
                    .or_default()
                    .push((i, b));
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut pass2_changed = false;
        let mut ordered_ann: Vec<_> =
            ann_groups.into_iter().filter(|(_, g)| g.len() >= 2).collect();
        ordered_ann.sort_by_key(|(_, g)| g[0].0);
        for ((f, h_v, props_v), group) in ordered_ann {
            let mut lca = group[0].1;
            for &(_, b) in &group[1..] {
                lca = tree.lca(lca, b);
            }
            if !op_doms(&def_blk, h_v, lca) || !op_doms(&def_blk, props_v, lca) {
                continue;
            }
            let canon = if let Some(&(a, _)) = group
                .iter()
                .filter(|&&(_, b)| b == lca)
                .min_by_key(|&&(a, _)| def_pos[a as usize])
            {
                V::Inst(a)
            } else {
                let op216 = self.i32(216);
                self.call(lca, V::Func(f), vec![op216, h_v, props_v])
            };
            for &(a, _) in &group {
                if V::Inst(a) != canon {
                    repl[a as usize] = Some(canon);
                    pass2_changed = true;
                }
            }
        }
        if pass2_changed {
            apply_repl(self, &repl);
            any_changed = true;
        }
        any_changed
    }

    /// Anticipatable sibling-diamond PRE: when a block `H` terminates in
    /// `CondBr(_, then_bb, else_bb)` (`then_bb != else_bb`, both strictly
    /// dominated by `H`) and BOTH arms unconditionally execute an identical
    /// `cbufferLoadLegacy.*` or read-only SRV `rawBufferLoad.*` (before any
    /// `Effect::Other` such as `discard`/`barrier`) whose operands all dominate
    /// `H`, hoists ONE copy to the end of `H` (before `CondBr`) and replaces
    /// both arm loads. Capped at `<= 8` hoisted loads per diamond to protect
    /// VGPR pressure; 100% non-speculative (executes on both arms).
    fn hoist_diamond_loads(&mut self, passes: u32) -> bool {
        if self.blocks.len() < 3 {
            return false;
        }
        const MAX_HOIST_PER_DIAMOND: usize = 8;
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_blk[i as usize] = b;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let resolve_in = |repl: &[Option<V>], mut v: V| -> V {
            while let V::Inst(i) = v {
                match repl.get(i as usize).copied().flatten() {
                    Some(r) => v = r,
                    None => break,
                }
            }
            v
        };
        let mut any_changed = false;

        // Walk bottom-up in reverse RPO so inner diamonds hoist into `H` first,
        // allowing an enclosing diamond to hoist the resulting load further up.
        for &h in tree.order.iter().rev() {
            let Some(Term::CondBr(_, then_bb, else_bb)) = self.blocks[h].term else {
                continue;
            };
            if then_bb == else_bb
                || then_bb == h
                || else_bb == h
                || !tree.dominates(h, then_bb)
                || !tree.dominates(h, else_bb)
            {
                continue;
            }
            let scan_arm = |arm: usize, repl: &[Option<V>], def_blk: &[usize]| {
                let mut order: Vec<(u32, Args)> = Vec::new();
                let mut map: FxMap<(u32, Args), Vec<u32>> = FxMap::default();
                for &id in &self.blocks[arm].body {
                    if repl[id as usize].is_some() {
                        continue;
                    }
                    if self.class(&effects, id) == Effect::Other {
                        break;
                    }
                    let Op::Call(f, args) = &self.insts[id as usize].op else {
                        continue;
                    };
                    let name = self.funcs[*f as usize].name.as_str();
                    let is_cbv = name.starts_with("dx.op.cbufferLoadLegacy.");
                    let is_ro_raw = (passes & LOADS != 0)
                        && name.starts_with("dx.op.rawBufferLoad.")
                        && args.get(1).is_some_and(|&hv| {
                            let rh = resolve_in(repl, hv);
                            self.is_readonly_srv_handle(rh) || self.is_immutable_stride_handle(rh)
                        });
                    if !is_cbv && !is_ro_raw {
                        continue;
                    }
                    let mut resolved: Vec<V> = Vec::with_capacity(args.len());
                    let mut all_dom = true;
                    for &a in args {
                        let ra = resolve_in(repl, a);
                        if let V::Inst(oi) = ra {
                            let ob = def_blk.get(oi as usize).copied().unwrap_or(usize::MAX);
                            if ob == usize::MAX || !tree.dominates(ob, h) {
                                all_dom = false;
                                break;
                            }
                        }
                        resolved.push(ra);
                    }
                    if !all_dom {
                        continue;
                    }
                    let key = (*f, Args::from_slice(&resolved));
                    let entry = map.entry(key.clone()).or_insert_with(|| {
                        order.push(key);
                        Vec::new()
                    });
                    entry.push(id);
                }
                (order, map)
            };

            let (then_order, then_map) = scan_arm(then_bb, &repl, &def_blk);
            if then_order.is_empty() {
                continue;
            }
            let (_, else_map) = scan_arm(else_bb, &repl, &def_blk);
            if else_map.is_empty() {
                continue;
            }

            let mut hoisted_here = 0usize;
            for key in then_order {
                if hoisted_here >= MAX_HOIST_PER_DIAMOND {
                    break;
                }
                let (Some(then_ids), Some(else_ids)) = (then_map.get(&key), else_map.get(&key))
                else {
                    continue;
                };
                let (f, ref args_key) = key;
                let new_v = self.call(h, V::Func(f), args_key.as_slice().to_vec());
                def_blk.push(h);
                repl.push(None);
                for &id in then_ids.iter().chain(else_ids) {
                    repl[id as usize] = Some(new_v);
                }
                hoisted_here += 1;
                any_changed = true;
            }
        }

        if !any_changed {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body
                .retain(|&i| repl.get(i as usize).copied().flatten().is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve_in(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve_in(&repl, v));
            }
        }
        true
    }

    /// Eliminates redundant back-to-back `dx.op.barrier(9)` (or `8`) calls when
    /// EVERY incoming path from shader entry passes through a prior barrier with
    /// `(mode & 9) == 9` (threadgroup sync + TGSM fence) and ZERO intervening
    /// LDS (`@lds` load/store/atomic), UAV read/write/atomic, or other
    /// side-effecting calls (`Effect::Writes` / `Effect::Other`).
    fn elim_redundant_barriers(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let barrier_mode = |m: &Self, i: u32| -> Option<u32> {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                return None;
            };
            if m.funcs[*f as usize].name == "dx.op.barrier"
                && args.len() == 2
                && m.int_k(args[0]) == Some((32, 80))
            {
                m.int_k(args[1]).map(|(_, mode)| mode as u32)
            } else {
                None
            }
        };
        let is_ro_srv_read = |m: &Self, i: u32| -> bool {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                return false;
            };
            let name = m.funcs[*f as usize].name.as_str();
            (name.starts_with("dx.op.rawBufferLoad.")
                || name.starts_with("dx.op.bufferLoad.")
                || name.starts_with("dx.op.textureLoad."))
                && args
                    .get(1)
                    .is_some_and(|&h| m.is_readonly_srv_handle(h) || m.is_immutable_stride_handle(h))
        };
        let step_clean = |m: &Self, clean: bool, i: u32| -> (bool, bool) {
            if let Some(mode) = barrier_mode(m, i) {
                if clean && (mode == 9 || mode == 8) {
                    return (true, true); // redundant!
                }
                if (mode & 9) == 9 {
                    return (true, false);
                }
                if mode == 8 || mode == 1 || mode == 2 {
                    return (clean, false);
                }
                return (false, false);
            }
            let dirties = match &m.insts[i as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Load(_) => m.class(&effects, i) != Effect::Pure,
                Op::Call(..) => match m.class(&effects, i) {
                    Effect::Pure | Effect::RoSrv | Effect::Lanes => false,
                    Effect::Reads => !is_ro_srv_read(m, i),
                    Effect::Writes | Effect::Other => true,
                },
                _ => false,
            };
            (if dirties { false } else { clean }, false)
        };

        // Forward must-analysis: top = `true`, entry starts `false`.
        let mut in_clean = vec![false; n];
        let mut out_clean = vec![true; n];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &tree.order {
                let inc = if b == 0 {
                    false
                } else {
                    !tree.preds[b].is_empty() && tree.preds[b].iter().all(|&p| out_clean[p])
                };
                in_clean[b] = inc;
                let mut cur = inc;
                for &i in &self.blocks[b].body {
                    cur = step_clean(self, cur, i).0;
                }
                if out_clean[b] != cur {
                    out_clean[b] = cur;
                    changed = true;
                }
            }
        }

        let mut removed = false;
        for &b in &tree.order {
            let mut cur = in_clean[b];
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(old.len());
            for i in old {
                let (next, redundant) = step_clean(self, cur, i);
                cur = next;
                if redundant {
                    removed = true;
                } else {
                    kept.push(i);
                }
            }
            self.blocks[b].body = kept;
        }
        removed
    }

    /// Merges consecutive same-guard `if (g) { ... }` store diamonds (`A -> T1 -> J1 -> T2 -> J2`)
    /// where `J1` has no phis and contains only trap-free pure instructions, and `T1` contains no
    /// `Effect::Other` (barrier/discard). Eliminates redundant branches and gathers consecutive
    /// guarded `rawBufferStore.i32` calls into a single basic block for coalescing.
    fn merge_same_guard_store_diamonds(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut any_changed = false;
        loop {
            let tree = self.dominator_tree();
            let mut merged_one = false;
            for &a in &tree.order {
                let Some(Term::CondBr(g, t1, j1)) = self.blocks[a].term else {
                    continue;
                };
                if t1 == j1 || t1 == a || j1 == a {
                    continue;
                }
                // `T1` must be a single-pred, phi-free block jumping unconditionally to `J1`
                // with no `Effect::Other` (barriers/discards).
                if tree.preds[t1].len() != 1
                    || tree.preds[t1][0] != a
                    || !self.blocks[t1].phis.is_empty()
                    || !matches!(self.blocks[t1].term, Some(Term::Br(t)) if t == j1)
                {
                    continue;
                }
                if self.blocks[t1]
                    .body
                    .iter()
                    .any(|&i| self.class(&effects, i) == Effect::Other)
                {
                    continue;
                }
                // `J1` must have ONLY `[a, t1]` as preds, zero phis, ONLY trap-free pure
                // instructions, and terminate with `CondBr(g, t2, j2)` on the exact same `g`.
                if tree.preds[j1].len() != 2
                    || !tree.preds[j1].contains(&a)
                    || !tree.preds[j1].contains(&t1)
                    || !self.blocks[j1].phis.is_empty()
                {
                    continue;
                }
                let Some(Term::CondBr(g2, t2, j2)) = self.blocks[j1].term else {
                    continue;
                };
                if g2 != g || t2 == j2 || t2 == t1 || t2 == a || t2 == j1 || j2 == a || j2 == t1 || j2 == j1 {
                    continue;
                }
                if tree.preds[t2].len() != 1
                    || tree.preds[t2][0] != j1
                    || !self.blocks[t2].phis.is_empty()
                    || !matches!(self.blocks[t2].term, Some(Term::Br(t)) if t == j2)
                {
                    continue;
                }
                if self.blocks[t2]
                    .body
                    .iter()
                    .any(|&i| self.class(&effects, i) == Effect::Other)
                {
                    continue;
                }
                let j1_pure = self.blocks[j1].body.iter().all(|&i| {
                    self.is_safe_pure(i)
                        || matches!(
                            &self.insts[i as usize].op,
                            Op::Call(f, _)
                                if matches!(
                                    self.funcs[*f as usize].name.as_str(),
                                    "dx.op.createHandleFromHeap"
                                        | "dx.op.createHandleFromBinding"
                                        | "dx.op.annotateHandle"
                                        | "dx.op.getDimensions"
                                ) || self.funcs[*f as usize]
                                    .name
                                    .starts_with("dx.op.cbufferLoadLegacy.")
                        )
                });
                if !j1_pure {
                    continue;
                }
                // Perform merge: move `J1`'s pure ops to `A`, append `T2`'s body to `T1`,
                // rewire `A -> CondBr(g, T1, J2)` and `T1 -> Br(J2)`.
                let j1_body = std::mem::take(&mut self.blocks[j1].body);
                self.blocks[a].body.extend(j1_body);
                let t2_body = std::mem::take(&mut self.blocks[t2].body);
                self.blocks[t1].body.extend(t2_body);
                self.blocks[a].term = Some(Term::CondBr(g, t1, j2));
                self.blocks[t1].term = Some(Term::Br(j2));
                // Update any phis in `J2` referencing `J1` -> `A` or `T2` -> `T1`.
                let j2_phis = self.blocks[j2].phis.clone();
                for p in j2_phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for (_, from) in inc.iter_mut() {
                            if *from == j1 {
                                *from = a;
                            } else if *from == t2 {
                                *from = t1;
                            }
                        }
                    }
                }
                merged_one = true;
                any_changed = true;
                break;
            }
            if !merged_one {
                break;
            }
        }
        any_changed
    }

    /// Returns `(is_structured, stride, is_coherent)` for an annotated buffer handle.
    fn handle_buf_info(&self, h: V) -> Option<(bool, u32, bool)> {
        let V::Inst(a) = h else { return None };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return None;
        };
        if self.funcs[*fa as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let &V::Const(props) = a_args.get(2)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return None;
        };
        if fields.len() < 2 {
            return None;
        }
        let Const::Int(kind) = self.consts[fields[0] as usize].1 else {
            return None;
        };
        let Const::Int(stride) = self.consts[fields[1] as usize].1 else {
            return None;
        };
        let base = kind & 0xFF;
        let coherent = (kind & 0x4000) != 0;
        match base {
            11 => Some((false, 0, coherent)),
            12 => Some((true, u32::try_from(stride).ok()?, coherent)),
            _ => None,
        }
    }

    /// Provable power-of-2 byte alignment of a 32-bit integer value (`1..=64`).
    fn known_align_u32(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            let k = k as u32;
            return if k == 0 {
                64
            } else {
                1u32 << k.trailing_zeros().min(6)
            };
        }
        let V::Inst(i) = v else { return 1 };
        let Some(depth) = depth.checked_sub(1) else {
            return 1;
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((32, sh)) = self.int_k(b) {
                    let sh = (sh as u32).min(6);
                    let base = self.known_align_u32(a, depth);
                    base.saturating_mul(1u32 << sh).min(64)
                } else {
                    1
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let aa = self.known_align_u32(a, depth);
                let ab = self.known_align_u32(b, depth);
                aa.saturating_mul(ab).min(64)
            }
            Op::Bin(Bin::And, a, b) => {
                let mask_align = |x: V| {
                    self.int_k(x).map_or(1, |(bits, m)| {
                        if bits == 32 && m != 0 {
                            1u32 << (m as u32).trailing_zeros().min(6)
                        } else if bits == 32 {
                            64
                        } else {
                            1
                        }
                    })
                };
                self.known_align_u32(a, depth)
                    .max(self.known_align_u32(b, depth))
                    .max(mask_align(a))
                    .max(mask_align(b))
                    .min(64)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => self
                .known_align_u32(a, depth)
                .min(self.known_align_u32(b, depth)),
            Op::Select(_, t, f) => self
                .known_align_u32(t, depth)
                .min(self.known_align_u32(f, depth)),
            _ => 1,
        }
    }

    /// Decomposes a raw byte address into `(optional_base, const_byte_offset, base_align)`
    /// by flattening wrapping constant `Add` and aligned constant `Or` up to depth 4.
    fn decompose_raw_addr(&self, mut v: V) -> (Option<V>, u32, u32) {
        let mut off = 0u32;
        for _ in 0..4 {
            if let Some((32, k)) = self.int_k(v) {
                return (None, off.wrapping_add(k as u32), 64);
            }
            let V::Inst(i) = v else { break };
            match self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b) => match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) => {
                        off = off.wrapping_add(k as u32);
                        v = a;
                    }
                    (Some((32, k)), None) => {
                        off = off.wrapping_add(k as u32);
                        v = b;
                    }
                    _ => break,
                },
                Op::Bin(Bin::Or, a, b) => match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) if (k as u32) < self.known_align_u32(a, 6) => {
                        off = off.wrapping_add(k as u32);
                        v = a;
                    }
                    (Some((32, k)), None) if (k as u32) < self.known_align_u32(b, 6) => {
                        off = off.wrapping_add(k as u32);
                        v = b;
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        let align = self.known_align_u32(v, 6);
        (Some(v), off, align)
    }

    /// Coalesces contiguous same-block `rawBufferStore.i32(..., mask=1, align=4)`
    /// calls on identical `(handle, base)` covering `{k0, k0+4, k0+8, k0+12}` (in any
    /// permutation, provably 16-byte aligned and non-wrapping) into `mask=15, align=16`,
    /// and remaining `{k0, k0+4}` pairs (provably 8-byte aligned and non-wrapping) into
    /// `mask=3, align=8`.
    fn coalesce_raw_buffer_stores(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum StoreBase {
            Structured(V, V),
            Raw(V, Option<V>),
        }
        #[derive(Clone, Copy)]
        struct Cand {
            inst_id: u32,
            pos: usize,
            func: u32,
            handle: V,
            addr_arg: V,
            elem_off_arg: V,
            val: V,
            base: StoreBase,
            off: u32,
            base_align: u32,
            max_end: u32, // u32::MAX for raw (bounded via alignment no-wrap theorem), stride for structured
            structured: bool,
        }

        let mut any_changed = false;
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut drop_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut rewrites: Vec<(u32, u32, Vec<V>)> = Vec::new();

            // Flush a clean window of candidate stores with no intervening aliasing
            // loads, atomics, barriers, or non-candidate stores.
            let flush_window = |m: &mut Self,
                                window: &mut Vec<Cand>,
                                drop_ids: &mut std::collections::HashSet<u32>,
                                rewrites: &mut Vec<(u32, u32, Vec<V>)>| {
                if window.len() < 2 {
                    window.clear();
                    return;
                }
                let mut used = vec![false; window.len()];
                // Two passes: 4-way (`mask=15, align=16`) first, then 2-way (`mask=3, align=8`).
                for (lanes, mask_val, req_align) in [(4usize, 15u8, 16u32), (2usize, 3u8, 8u32)] {
                    let span = (lanes as u32) * 4;
                    for i in 0..window.len() {
                        if used[i] {
                            continue;
                        }
                        let c0 = window[i];
                        if c0.base_align < req_align {
                            continue;
                        }
                        // Compute aligned group start `k0` (multiple of `req_align`).
                        let k0 = c0.off & !(req_align - 1);
                        if c0.structured && k0.checked_add(span).is_none_or(|e| e > c0.max_end) {
                            continue;
                        }
                        // Collect one store for each lane `k0 + 4*l`, preferring the latest
                        // store if the exact same offset was written twice (skipping if any
                        // duplicate offset exists in the window for safety).
                        let mut slots: [Option<usize>; 4] = [None; 4];
                        let mut dup_conflict = false;
                        for (j, cj) in window.iter().enumerate() {
                            if used[j] || cj.base != c0.base {
                                continue;
                            }
                            let diff = cj.off.wrapping_sub(k0);
                            if diff < span && diff % 4 == 0 {
                                let slot = (diff / 4) as usize;
                                if slots[slot].is_some() {
                                    dup_conflict = true;
                                    break;
                                }
                                slots[slot] = Some(j);
                            }
                        }
                        if dup_conflict || (0..lanes).any(|l| slots[l].is_none()) {
                            continue;
                        }
                        let chosen: Vec<usize> = (0..lanes).map(|l| slots[l].unwrap()).collect();
                        let min_pos = chosen.iter().map(|&idx| window[idx].pos).min().unwrap();
                        let max_pos = chosen.iter().map(|&idx| window[idx].pos).max().unwrap();
                        // Verify NO potentially-aliasing store in `(min_pos..max_pos)` is
                        // reordered across any chosen store (WAW soundness).
                        let alias_free = window.iter().enumerate().all(|(j, other)| {
                            if chosen.contains(&j) || other.pos < min_pos || other.pos > max_pos {
                                return true;
                            }
                            if other.base != c0.base {
                                return false;
                            }
                            // Same `(handle, base)`: provably disjoint iff `other.off` is
                            // outside `[k0, k0 + span)` (and non-wrapping guaranteed by alignment).
                            let d = other.off.wrapping_sub(k0);
                            d >= span
                        });
                        if !alias_free {
                            continue;
                        }
                        let s0 = window[chosen[0]]; // offset k0: supplies base `addr_arg` & `elem_off_arg`
                        let last = *chosen.iter().max_by_key(|&&idx| window[idx].pos).unwrap();
                        let last_c = window[last];
                        let i32t = m.int(32);
                        let iu = m.undef(i32t);
                        let op140 = m.i32(140);
                        let mask_v = m.i8(mask_val);
                        let align_v = m.i32(req_align);
                        let v0 = window[chosen[0]].val;
                        let v1 = window[chosen[1]].val;
                        let v2 = if lanes == 4 { window[chosen[2]].val } else { iu };
                        let v3 = if lanes == 4 { window[chosen[3]].val } else { iu };
                        let new_args = vec![
                            op140,
                            s0.handle,
                            s0.addr_arg,
                            s0.elem_off_arg,
                            v0,
                            v1,
                            v2,
                            v3,
                            mask_v,
                            align_v,
                        ];
                        rewrites.push((last_c.inst_id, last_c.func, new_args));
                        for &idx in &chosen {
                            used[idx] = true;
                            if idx != last {
                                drop_ids.insert(window[idx].inst_id);
                            }
                        }
                    }
                }
                window.clear();
            };

            let mut window: Vec<Cand> = Vec::new();
            for (pos, &inst_id) in body.iter().enumerate() {
                let mut cand = None;
                if let Op::Call(f, args) = &self.insts[inst_id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.rawBufferStore.i32"
                    && args.len() == 10
                    && self.int_k(args[0]) == Some((32, 140))
                    && self.int_k(args[8]) == Some((8, 1))
                    && self.int_k(args[9]) == Some((32, 4))
                    && let Some((is_structured, stride, coherent)) = self.handle_buf_info(args[1])
                    && !coherent
                {
                    if is_structured {
                        if stride >= 8
                            && stride.is_multiple_of(8)
                            && let Some((32, elem_off)) = self.int_k(args[3])
                            && (elem_off as u32).is_multiple_of(4)
                            && (elem_off as u32) + 4 <= stride
                        {
                            let base_align = 1u32 << stride.trailing_zeros().min(6);
                            cand = Some(Cand {
                                inst_id,
                                pos,
                                func: *f,
                                handle: args[1],
                                addr_arg: args[2],
                                elem_off_arg: args[3],
                                val: args[4],
                                base: StoreBase::Structured(args[1], args[2]),
                                off: elem_off as u32,
                                base_align,
                                max_end: stride,
                                structured: true,
                            });
                        }
                    } else if matches!(args[3], V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)) {
                        let (base_opt, off, base_align) = self.decompose_raw_addr(args[2]);
                        if base_align >= 8 && off.is_multiple_of(4) {
                            cand = Some(Cand {
                                inst_id,
                                pos,
                                func: *f,
                                handle: args[1],
                                addr_arg: args[2],
                                elem_off_arg: args[3],
                                val: args[4],
                                base: StoreBase::Raw(args[1], base_opt),
                                off,
                                base_align,
                                max_end: u32::MAX,
                                structured: false,
                            });
                        }
                    }
                }
                if let Some(c) = cand {
                    window.push(c);
                    continue;
                }
                // Check whether this non-candidate instruction could alias/reorder with UAV stores.
                let barrier_or_alias = match &self.insts[inst_id as usize].op {
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Load(_) => self.class(&effects, inst_id) != Effect::Pure,
                    Op::Store(..) => false, // `@lds` store cannot alias UAV buffer
                    Op::Call(f, args) => match self.class(&effects, inst_id) {
                        Effect::Pure | Effect::RoSrv | Effect::Lanes => false,
                        Effect::Reads => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let ro_srv = (name.starts_with("dx.op.rawBufferLoad.")
                                || name.starts_with("dx.op.bufferLoad.")
                                || name.starts_with("dx.op.textureLoad."))
                                && args
                                    .get(1)
                                    .is_some_and(|&h| self.is_readonly_srv_handle(h));
                            !ro_srv
                        }
                        Effect::Writes => {
                            // Output stores cannot alias UAV buffers; any other write flushes.
                            let name = self.funcs[*f as usize].name.as_str();
                            !(name.starts_with("dx.op.storeOutput")
                                || name.starts_with("dx.op.storeVertexOutput")
                                || name.starts_with("dx.op.storePrimitiveOutput")
                                || name.starts_with("dx.op.storePatchConstant"))
                        }
                        Effect::Other => true,
                    },
                    _ => false,
                };
                if barrier_or_alias {
                    flush_window(self, &mut window, &mut drop_ids, &mut rewrites);
                }
            }
            flush_window(self, &mut window, &mut drop_ids, &mut rewrites);

            if !rewrites.is_empty() {
                for (id, func, new_args) in rewrites {
                    self.insts[id as usize].op = Op::Call(func, new_args);
                }
                self.blocks[b].body.retain(|id| !drop_ids.contains(id));
                any_changed = true;
            }
        }
        any_changed
    }

    /// Decomposes a raw byte-buffer load address into `(optional_(base, shl), const_byte_offset)`
    /// by flattening constant `Add` and aligned `Or` (and optional `(x + k) << s` for `s in 1..=6`).
    fn decompose_raw_load_addr(&self, mut v: V) -> (Option<(V, u32)>, u32) {
        let mut off = 0u32;
        for _ in 0..4 {
            if let Some((32, k)) = self.int_k(v) {
                return (None, off.wrapping_add(k as u32));
            }
            let V::Inst(i) = v else { break };
            match self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b) => match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) => {
                        off = off.wrapping_add(k as u32);
                        v = a;
                    }
                    (Some((32, k)), None) => {
                        off = off.wrapping_add(k as u32);
                        v = b;
                    }
                    _ => break,
                },
                Op::Bin(Bin::Or, a, b) => match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) if (k as u32) < self.known_align_u32(a, 6) => {
                        off = off.wrapping_add(k as u32);
                        v = a;
                    }
                    (Some((32, k)), None) if (k as u32) < self.known_align_u32(b, 6) => {
                        off = off.wrapping_add(k as u32);
                        v = b;
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        // Normalize `(x + k) << s` (and aligned `(x | k) << s`) for `s in 1..=6`
        // so `x << 2` and `(x + 1) << 2` share base `(x, 2)` with offsets `0, 4`.
        if let V::Inst(i) = v
            && let Op::Bin(Bin::Shl, mut inner, sh_v) = self.insts[i as usize].op
            && let Some((32, sh)) = self.int_k(sh_v)
            && (1..=6).contains(&(sh as u32))
        {
            let s = sh as u32;
            let limit = 0x8000_0000u32 >> s;
            for _ in 0..2 {
                if let Some((32, k)) = self.int_k(inner)
                    && (k as u32) < limit
                {
                    return (None, off.wrapping_add((k as u32) << s));
                }
                let V::Inst(ii) = inner else { break };
                match self.insts[ii as usize].op {
                    Op::Bin(Bin::Add, a, b) => match (self.int_k(a), self.int_k(b)) {
                        (None, Some((32, k))) if (k as u32) < limit => {
                            off = off.wrapping_add((k as u32) << s);
                            inner = a;
                        }
                        (Some((32, k)), None) if (k as u32) < limit => {
                            off = off.wrapping_add((k as u32) << s);
                            inner = b;
                        }
                        _ => break,
                    },
                    Op::Bin(Bin::Or, a, b) => match (self.int_k(a), self.int_k(b)) {
                        (None, Some((32, k)))
                            if (k as u32) < limit && (k as u32) < self.known_align_u32(a, 6) =>
                        {
                            off = off.wrapping_add((k as u32) << s);
                            inner = a;
                        }
                        (Some((32, k)), None)
                            if (k as u32) < limit && (k as u32) < self.known_align_u32(b, 6) =>
                        {
                            off = off.wrapping_add((k as u32) << s);
                            inner = b;
                        }
                        _ => break,
                    },
                    _ => break,
                }
            }
            return (Some((inner, s)), off);
        }
        (Some((v, 0)), off)
    }

    /// Coalesces adjacent same-block 32-bit `rawBufferLoad.{f32,i32}` calls
    /// (`mask` in `{1, 3, 7}`, `align >= 4`) on identical `(func, handle, base)`
    /// covering contiguous 2-, 3-, or 4-dword runs (`mask = 3 / 7 / 15`, keeping
    /// `align = 4`) without crossing any memory write, atomic, barrier, or
    /// unknown-effect call.
    ///
    /// Caps the instruction-index distance spanned by a merged run
    /// (`MAX_LOAD_MERGE_SPAN_LARGE = 20` for large modules `> 1200` live insts,
    /// `MAX_LOAD_MERGE_SPAN_SMALL = 48` otherwise) so coalescing distant scalar
    /// loads does not keep 4 VGPRs live across long stretches and push high-VGPR
    /// shaders over Ada's 128-VGPR occupancy cliff.
    fn coalesce_raw_buffer_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();

        const LARGE_MODULE_INSTS: usize = 1200;
        const MAX_LOAD_MERGE_SPAN_LARGE: usize = 20;
        const MAX_LOAD_MERGE_SPAN_SMALL: usize = 48;
        let live_insts: usize = tree
            .order
            .iter()
            .map(|&b| self.blocks[b].phis.len() + self.blocks[b].body.len())
            .sum();
        let max_load_merge_span = if live_insts > LARGE_MODULE_INSTS {
            MAX_LOAD_MERGE_SPAN_LARGE
        } else {
            MAX_LOAD_MERGE_SPAN_SMALL
        };

        // Pre-scan uses across all reachable blocks: a candidate load is eligible
        // only when every use is `Op::Extract(_, ch)` with `ch < lanes` (never
        // reading status field 4 or passing the `ResRet` aggregate elsewhere) and
        // at least one channel is actually extracted.
        let n_insts = self.insts.len();
        let mut has_non_extract_use = vec![false; n_insts];
        let mut extract_mask = vec![0u8; n_insts];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), ch) => {
                        let bit = if ch < 4 { 1u8 << ch } else { 0x10 };
                        extract_mask[src as usize] |= bit;
                    }
                    _ => {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(src) = v {
                                has_non_extract_use[src as usize] = true;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = self.blocks[b].term {
                has_non_extract_use[src as usize] = true;
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum LoadBase {
            Structured(u32, V, V),              // (func, handle, struct_idx)
            Raw(u32, V, Option<(V, u32)>, V),   // (func, handle, optional_(base, shl), elem_off_arg)
        }
        #[derive(Clone, Copy)]
        struct Cand {
            inst_id: u32,
            pos: usize,
            func: u32,
            handle: V,
            addr_arg: V,
            elem_off_arg: V,
            base: LoadBase,
            off: u32,
            lanes: u32,
            align: u32,
            max_end: u32,
        }

        let mut extract_remap: FxMap<u32, (u32, u32)> = FxMap::default();
        let mut any_changed = false;

        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            if body.len() < 2 {
                continue;
            }
            let mut def_in_blk: FxMap<u32, usize> = FxMap::default();
            let mut earliest_extract_in_blk: FxMap<u32, usize> = FxMap::default();
            for (pos, &id) in body.iter().enumerate() {
                def_in_blk.insert(id, pos);
                if let Op::Extract(V::Inst(src), _) = self.insts[id as usize].op {
                    earliest_extract_in_blk.entry(src).or_insert(pos);
                }
            }

            let mut drop_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut rewrites: Vec<(u32, u32, Vec<V>)> = Vec::new();

            let flush_window = |m: &mut Self,
                                window: &mut Vec<Cand>,
                                drop_ids: &mut std::collections::HashSet<u32>,
                                rewrites: &mut Vec<(u32, u32, Vec<V>)>,
                                extract_remap: &mut FxMap<u32, (u32, u32)>| {
                if window.len() < 2 {
                    window.clear();
                    return;
                }
                let mut groups: FxMap<LoadBase, Vec<Cand>> = FxMap::default();
                let mut group_order: Vec<LoadBase> = Vec::new();
                for &c in window.iter() {
                    groups
                        .entry(c.base)
                        .or_insert_with(|| {
                            group_order.push(c.base);
                            Vec::new()
                        })
                        .push(c);
                }
                let op_doms_pos = |v: V, pos: usize| match v {
                    V::Inst(oi) => def_in_blk.get(&oi).is_none_or(|&dp| dp < pos),
                    _ => true,
                };
                for base_key in group_order {
                    let Some(cands) = groups.get_mut(&base_key) else {
                        continue;
                    };
                    if cands.len() < 2 {
                        continue;
                    }
                    cands.sort_by_key(|c| (c.off, c.pos));
                    let mut i = 0usize;
                    while i < cands.len() {
                        let c0 = cands[i];
                        let start_off = c0.off;
                        let mut end_off = match start_off.checked_add(c0.lanes * 4) {
                            Some(e) if e <= c0.max_end => e,
                            _ => {
                                i += 1;
                                continue;
                            }
                        };
                        let mut min_pos = c0.pos;
                        let mut max_pos = c0.pos;
                        let mut j = i + 1;
                        while j < cands.len() {
                            let cj = cands[j];
                            if cj.off > end_off {
                                break;
                            }
                            let Some(new_end) = cj.off.checked_add(cj.lanes * 4) else {
                                break;
                            };
                            if new_end > start_off + 16 || new_end > c0.max_end {
                                break;
                            }
                            let new_min = min_pos.min(cj.pos);
                            let new_max = max_pos.max(cj.pos);
                            if new_max - new_min > max_load_merge_span {
                                break;
                            }
                            end_off = end_off.max(new_end);
                            min_pos = new_min;
                            max_pos = new_max;
                            j += 1;
                        }
                        if j - i < 2 {
                            i += 1;
                            continue;
                        }
                        let run = &cands[i..j];
                        let total_lanes = (end_off - start_off) / 4;
                        debug_assert!((1..=4).contains(&total_lanes));
                        // Earliest in-block extract of any load in `run` (extracts in
                        // dominated successor blocks are always dominated by `b`).
                        let earliest_ext = run
                            .iter()
                            .filter_map(|c| earliest_extract_in_blk.get(&c.inst_id).copied())
                            .min()
                            .unwrap_or(body.len());
                        // Pick the earliest candidate in `run` whose position dominates
                        // every extract of `run` AND is dominated by `c0`'s operands.
                        let target = run
                            .iter()
                            .filter(|c| {
                                c.pos < earliest_ext
                                    && op_doms_pos(c0.handle, c.pos)
                                    && op_doms_pos(c0.addr_arg, c.pos)
                                    && op_doms_pos(c0.elem_off_arg, c.pos)
                            })
                            .min_by_key(|c| c.pos)
                            .copied();
                        let Some(target) = target else {
                            i += 1;
                            continue;
                        };
                        let new_mask = ((1u32 << total_lanes) - 1) as u8;
                        let new_align = run
                            .iter()
                            .map(|c| c.align)
                            .min()
                            .unwrap_or(4)
                            .min(4);
                        let op139 = m.i32(139);
                        let mask_v = m.i8(new_mask);
                        let align_v = m.i32(new_align);
                        rewrites.push((
                            target.inst_id,
                            c0.func,
                            vec![
                                op139,
                                c0.handle,
                                c0.addr_arg,
                                c0.elem_off_arg,
                                mask_v,
                                align_v,
                            ],
                        ));
                        for &c in run {
                            let shift = (c.off - start_off) / 4;
                            extract_remap.insert(c.inst_id, (target.inst_id, shift));
                            if c.inst_id != target.inst_id {
                                drop_ids.insert(c.inst_id);
                            }
                        }
                        i = j;
                    }
                }
                window.clear();
            };

            let mut window: Vec<Cand> = Vec::new();
            for (pos, &inst_id) in body.iter().enumerate() {
                let mut cand = None;
                if let Op::Call(f, args) = &self.insts[inst_id as usize].op
                    && matches!(
                        self.funcs[*f as usize].name.as_str(),
                        "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
                    )
                    && args.len() == 6
                    && self.int_k(args[0]) == Some((32, 139))
                    && let Some((8, mask)) = self.int_k(args[4])
                    && let Some(lanes) = match mask {
                        1 => Some(1u32),
                        3 => Some(2u32),
                        7 => Some(3u32),
                        _ => None,
                    }
                    && let Some((32, align)) = self.int_k(args[5])
                    && (align as u32) >= 4
                    && !has_non_extract_use[inst_id as usize]
                    && extract_mask[inst_id as usize] != 0
                    && (extract_mask[inst_id as usize] & !((1u8 << lanes) - 1)) == 0
                    && let Some((is_structured, stride, coherent)) = self.handle_buf_info(args[1])
                    && !coherent
                {
                    let align = align as u32;
                    if is_structured {
                        if stride >= 8
                            && stride.is_multiple_of(4)
                            && let Some((32, elem_off)) = self.int_k(args[3])
                            && (elem_off as u32).is_multiple_of(4)
                            && (elem_off as u32)
                                .checked_add(lanes * 4)
                                .is_some_and(|e| e <= stride)
                        {
                            cand = Some(Cand {
                                inst_id,
                                pos,
                                func: *f,
                                handle: args[1],
                                addr_arg: args[2],
                                elem_off_arg: args[3],
                                base: LoadBase::Structured(*f, args[1], args[2]),
                                off: elem_off as u32,
                                lanes,
                                align,
                                max_end: stride,
                            });
                        }
                    } else {
                        let valid_elem_off = matches!(
                            args[3],
                            V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                        ) || self.int_k(args[3]) == Some((32, 0));
                        if valid_elem_off {
                            let (base_opt, off) = self.decompose_raw_load_addr(args[2]);
                            if off.is_multiple_of(4)
                                && off
                                    .checked_add(lanes * 4)
                                    .is_some_and(|e| e <= 0x8000_0000)
                            {
                                cand = Some(Cand {
                                    inst_id,
                                    pos,
                                    func: *f,
                                    handle: args[1],
                                    addr_arg: args[2],
                                    elem_off_arg: args[3],
                                    base: LoadBase::Raw(*f, args[1], base_opt, args[3]),
                                    off,
                                    lanes,
                                    align,
                                    max_end: 0x8000_0000,
                                });
                            }
                        }
                    }
                }
                if let Some(c) = cand {
                    window.push(c);
                    continue;
                }
                // Stop coalescing across ANY memory write, atomic, barrier, or
                // unknown-effect call (only pure/lane/read-only ops pass through).
                let barrier_or_write = match &self.insts[inst_id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(..) => matches!(
                        self.class(&effects, inst_id),
                        Effect::Writes | Effect::Other
                    ),
                    _ => false,
                };
                if barrier_or_write {
                    flush_window(
                        self,
                        &mut window,
                        &mut drop_ids,
                        &mut rewrites,
                        &mut extract_remap,
                    );
                }
            }
            flush_window(
                self,
                &mut window,
                &mut drop_ids,
                &mut rewrites,
                &mut extract_remap,
            );

            if !rewrites.is_empty() {
                for (id, func, new_args) in rewrites {
                    self.insts[id as usize].op = Op::Call(func, new_args);
                }
                self.blocks[b].body.retain(|id| !drop_ids.contains(id));
                any_changed = true;
            }
        }

        if !extract_remap.is_empty() {
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if let Op::Extract(V::Inst(src), ch) = self.insts[id as usize].op
                        && let Some(&(new_id, shift)) = extract_remap.get(&src)
                    {
                        self.insts[id as usize].op = Op::Extract(V::Inst(new_id), ch + shift);
                    }
                }
            }
        }
        any_changed
    }

    /// Pure LCA sinking: moves pure defs (`attributeAtVertex`, `loadInput`,
    /// `cbufferLoadLegacy`, `createHandleFromHeap`, `annotateHandle`, `Extract`,
    /// `Select`, `Cmp`, pure `Bin`/`Cast`) whose uses all reside strictly beneath
    /// `def_blk` in the dominator tree down to the dominator-tree LCA of all use
    /// blocks (`use_lca`, treating `Phi` uses as using in their incoming
    /// predecessor block) — or right before their unique use when single-use in
    /// `use_lca` — to shorten cross-block live ranges and cut VGPR pressure.
    ///
    /// Soundness & VGPR-pressure invariants:
    /// 1. Never sinks a `Phi` or into an empty back-edge latch block.
    /// 2. Never enters ANY natural loop that `def_blk` is not already inside
    ///    (`loops(use_lca) ⊆ loops(def_blk)`), and bails on any irreducible
    ///    back-edge, so loop-invariant work is NEVER pushed into a loop.
    /// 3. Never sinks a direct operand of a cross-lane / quad / derivative /
    ///    implicit-derivative-sample op across a branch (inactive lanes must
    ///    still initialize it in uniform control flow).
    /// 4. Requires at most 1 distinct `V::Inst` operand with total use count 1
    ///    (`sole_ops <= 1`), so sinking never trades 1 live VGPR for 2 sole-use
    ///    live VGPRs across blocks (`attributeAtVertex`/`loadInput`/`cbufferLoadLegacy`
    ///    have 0 sole VGPR operands -> always shrink live VGPRs!) while chains
    ///    cascade cleanly down in reverse-RPO order.
    fn sink_pure_to_lca(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();

        // Discover every natural loop body; bail conservatively on any irreducible back-edge.
        let mut loops: Vec<Vec<bool>> = Vec::new();
        let mut loop_map: std::collections::BTreeMap<usize, usize> = Default::default();
        for &latch in &tree.order {
            for &head in successors(self.blocks[latch].term).iter() {
                if tree.number[head] == usize::MAX {
                    continue;
                }
                if !tree.dominates(head, latch) {
                    if tree.number[head] <= tree.number[latch] {
                        return false;
                    }
                    continue;
                }
                let idx = *loop_map.entry(head).or_insert_with(|| {
                    let id = loops.len();
                    loops.push(vec![false; n]);
                    id
                });
                let body = &mut loops[idx];
                body[head] = true;
                let mut stack = vec![latch];
                while let Some(b) = stack.pop() {
                    if body[b] {
                        continue;
                    }
                    body[b] = true;
                    for &q in &tree.preds[b] {
                        if tree.number[q] != usize::MAX && !body[q] {
                            stack.push(q);
                        }
                    }
                }
            }
        }

        #[derive(Clone, Copy)]
        enum UseRef {
            Inst(u32),
            Term(usize),
            PhiEdge(usize),
        }

        let is_cross_lane_user = |m: &Self, id: u32| -> bool {
            if m.class(&effects, id) == Effect::Lanes {
                return true;
            }
            matches!(
                &m.insts[id as usize].op,
                Op::Call(f, _) if {
                    let name = m.funcs[*f as usize].name.as_str();
                    name.starts_with("dx.op.sample.")
                        || name.starts_with("dx.op.sampleBias.")
                        || name.starts_with("dx.op.sampleCmp.")
                        || name.starts_with("dx.op.calculateLOD.")
                }
            )
        };

        let n_insts = self.insts.len();
        let mut cur_blk = vec![usize::MAX; n_insts];
        let mut use_count = vec![0u32; n_insts];
        let mut users_of: Vec<Vec<UseRef>> = vec![Vec::new(); n_insts];
        let mut lane_user = vec![false; n_insts];

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                cur_blk[p as usize] = b;
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(src) = v {
                            let idx = src as usize;
                            use_count[idx] = use_count[idx].saturating_add(1);
                            users_of[idx].push(UseRef::PhiEdge(from));
                        }
                    }
                }
            }
            for &i in &self.blocks[b].body {
                cur_blk[i as usize] = b;
                let cross_lane = is_cross_lane_user(self, i);
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(src) = v {
                        let idx = src as usize;
                        use_count[idx] = use_count[idx].saturating_add(1);
                        users_of[idx].push(UseRef::Inst(i));
                        if cross_lane {
                            lane_user[idx] = true;
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = self.blocks[b].term {
                let idx = src as usize;
                use_count[idx] = use_count[idx].saturating_add(1);
                users_of[idx].push(UseRef::Term(b));
            }
        }

        let is_sinkable = |m: &Self, i: u32| -> bool {
            let inst = &m.insts[i as usize];
            match &inst.op {
                Op::Bin(
                    Bin::Add
                    | Bin::Sub
                    | Bin::Mul
                    | Bin::Shl
                    | Bin::LShr
                    | Bin::AShr
                    | Bin::Or
                    | Bin::And
                    | Bin::Xor,
                    _,
                    _,
                ) => {
                    m.int_bits(inst.ty).is_some()
                        || matches!(
                            (&inst.op, &m.types[inst.ty.0 as usize]),
                            (Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, _, _), TypeDef::Float)
                        )
                }
                Op::Cast(kind, _) => !matches!(kind, Cast::Bitcast),
                Op::Cmp(..) | Op::Select(..) => true,
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    name.starts_with("dx.op.attributeAtVertex.")
                        || name.starts_with("dx.op.loadInput.")
                        || name.starts_with("dx.op.cbufferLoadLegacy.")
                }
                _ => false,
            }
        };

        let mut sunk = vec![false; n_insts];
        let mut top_of_blk: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut before_inst: FxMap<u32, Vec<u32>> = FxMap::default();
        let mut before_term: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut modified_blk = vec![false; n];
        let mut any_changed = false;

        // Walk blocks in reverse RPO and instructions bottom-up so chains
        // (`idx -> Shl -> Add -> load`, `cbuf -> Extract`) cascade cleanly in
        // one linear pass while maintaining strict topological order.
        for &def_blk in tree.order.iter().rev() {
            for &i in self.blocks[def_blk].body.iter().rev() {
                if users_of[i as usize].is_empty()
                    || lane_user[i as usize]
                    || !is_sinkable(self, i)
                {
                    continue;
                }
                let mut use_lca: Option<usize> = None;
                let mut ok = true;
                for &u in &users_of[i as usize] {
                    let ub = match u {
                        UseRef::Inst(ui) => cur_blk[ui as usize],
                        UseRef::Term(b) | UseRef::PhiEdge(b) => b,
                    };
                    if ub == usize::MAX || tree.number[ub] == usize::MAX {
                        ok = false;
                        break;
                    }
                    use_lca = Some(match use_lca {
                        None => ub,
                        Some(acc) => tree.lca(acc, ub),
                    });
                }
                let Some(use_lca) = use_lca.filter(|_| ok) else {
                    continue;
                };
                if use_lca == def_blk || !tree.dominates(def_blk, use_lca) {
                    continue;
                }
                // Strictly forbid entering any loop that `def_blk` is not already inside.
                if loops.iter().any(|body| body[use_lca] && !body[def_blk]) {
                    continue;
                }
                // Preserve empty back-edge latch blocks so `bitcode::write` can fold them.
                if self.blocks[use_lca].body.is_empty()
                    && matches!(self.blocks[use_lca].term, Some(Term::Br(h)) if tree.dominates(h, use_lca))
                {
                    continue;
                }
                // Never trade 1 live VGPR (`i`) for 2+ distinct sole-use live VGPR operands.
                let mut sole_ops = 0u32;
                let mut seen = [u32::MAX; 8];
                let mut seen_len = 0usize;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(oi) = v
                        && !seen[..seen_len].contains(&oi)
                    {
                        if seen_len < seen.len() {
                            seen[seen_len] = oi;
                            seen_len += 1;
                        }
                        if use_count[oi as usize] == 1 {
                            sole_ops += 1;
                        }
                    }
                });
                if sole_ops > 1 {
                    continue;
                }
                sunk[i as usize] = true;
                cur_blk[i as usize] = use_lca;
                modified_blk[def_blk] = true;
                modified_blk[use_lca] = true;
                any_changed = true;
                if users_of[i as usize].len() == 1 {
                    match users_of[i as usize][0] {
                        UseRef::Inst(ui) if cur_blk[ui as usize] == use_lca => {
                            before_inst.entry(ui).or_default().push(i);
                        }
                        UseRef::Term(_) | UseRef::PhiEdge(_) => {
                            before_term[use_lca].push(i);
                        }
                        UseRef::Inst(_) => {
                            top_of_blk[use_lca].push(i);
                        }
                    }
                } else {
                    top_of_blk[use_lca].push(i);
                }
            }
        }

        if !any_changed {
            return false;
        }

        let mut stack: Vec<(u32, bool)> = Vec::new();
        for &b in &tree.order {
            if !modified_blk[b] {
                continue;
            }
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut new_body =
                Vec::with_capacity(old.len() + top_of_blk[b].len() + before_term[b].len());
            let mut emit = |root: u32, out: &mut Vec<u32>| {
                stack.push((root, false));
                while let Some((node, expanded)) = stack.pop() {
                    if expanded {
                        out.push(node);
                    } else {
                        stack.push((node, true));
                        if let Some(deps) = before_inst.get(&node) {
                            for &d in deps {
                                stack.push((d, false));
                            }
                        }
                    }
                }
            };
            for &t in top_of_blk[b].iter().rev() {
                emit(t, &mut new_body);
            }
            for id in old {
                if !sunk[id as usize] {
                    emit(id, &mut new_body);
                }
            }
            for &t in before_term[b].iter().rev() {
                emit(t, &mut new_body);
            }
            self.blocks[b].body = new_body;
        }
        true
    }

    /// Same-block peephole folding `icmp eq (lane_id, FirstbitLo(waveActiveBallot(true).x))`
    /// (and the `LOCAL_WAVES` `(cl, Add(FirstbitLo(waveActiveBallot(true).x), And(cl, 32)))`
    /// form) directly into a single `dx.op.waveIsFirstLane()` instruction when no
    /// `Effect::Other` (barrier/discard) intervenes in the same block.
    fn fold_wave_is_first_lane(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let is_lane_idx = |m: &Self, v: V| -> bool {
            let V::Inst(i) = v else { return false };
            matches!(
                &m.insts[i as usize].op,
                Op::Call(f, args)
                    if m.funcs[*f as usize].name == "dx.op.waveGetLaneIndex"
                        && args.first().and_then(|&c| m.int_k(c)) == Some((32, 111))
            )
        };
        let is_console_lane = |m: &Self, v: V| -> bool {
            let is_flat = |x: V| match x {
                V::Inst(j) => matches!(
                    &m.insts[j as usize].op,
                    Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.flattenedThreadIdInGroup.i32"
                            && args.first().and_then(|&c| m.int_k(c)) == Some((32, 96))
                ),
                _ => false,
            };
            let is_rank = |x: V| match x {
                V::Inst(j) => matches!(
                    &m.insts[j as usize].op,
                    Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.wavePrefixOp.i32"
                            && args.len() == 4
                            && m.int_k(args[0]) == Some((32, 121))
                            && m.int_k(args[1]) == Some((32, 1))
                            && m.int_k(args[2]) == Some((8, 0))
                            && m.int_k(args[3]) == Some((8, 1))
                ),
                _ => false,
            };
            if is_flat(v) && m.threads.is_some_and(|[x, y, z]| x <= 64 && y == 1 && z == 1) {
                return true;
            }
            let V::Inst(i) = v else { return false };
            if let Op::Bin(Bin::And, a, b) = m.insts[i as usize].op {
                let inner = match (m.int_k(a), m.int_k(b)) {
                    (None, Some((32, 63))) => Some(a),
                    (Some((32, 63)), None) => Some(b),
                    _ => None,
                };
                if let Some(inner) = inner {
                    if is_flat(inner) && m.threads.is_some_and(|[_, y, z]| y == 1 && z == 1) {
                        return true;
                    }
                    if let V::Inst(ai) = inner
                        && let Op::Bin(Bin::Add, x, y) = m.insts[ai as usize].op
                        && (is_rank(x) || is_rank(y) || is_lane_idx(m, x) || is_lane_idx(m, y))
                    {
                        return true;
                    }
                }
            }
            false
        };
        let mut to_fold: Vec<u32> = Vec::new();
        for &b in &tree.order {
            let mut ballot_true: std::collections::HashSet<V> = std::collections::HashSet::new();
            let mut ballot_lo: std::collections::HashSet<V> = std::collections::HashSet::new();
            let mut ballot_nonzero: std::collections::HashSet<V> = std::collections::HashSet::new();
            let mut first_lo: std::collections::HashSet<V> = std::collections::HashSet::new();
            let mut local_first: FxMap<V, V> = FxMap::default(); // val -> cl
            for &i in &self.blocks[b].body {
                if self.class(&effects, i) == Effect::Other {
                    ballot_true.clear();
                    ballot_lo.clear();
                    ballot_nonzero.clear();
                    first_lo.clear();
                    local_first.clear();
                    continue;
                }
                match &self.insts[i as usize].op {
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                            && args.len() == 2
                            && self.int_k(args[0]) == Some((32, 116))
                            && self.int_k(args[1]) == Some((1, 1)) =>
                    {
                        ballot_true.insert(V::Inst(i));
                    }
                    Op::Extract(src, 0) if ballot_true.contains(src) => {
                        ballot_lo.insert(V::Inst(i));
                    }
                    &Op::Cmp(pred::NE, a, b)
                        if (ballot_lo.contains(&a) && self.int_k(b) == Some((32, 0)))
                            || (ballot_lo.contains(&b) && self.int_k(a) == Some((32, 0))) =>
                    {
                        ballot_nonzero.insert(V::Inst(i));
                    }
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                            && args.len() == 2
                            && self.int_k(args[0]) == Some((32, 32))
                            && ballot_lo.contains(&args[1]) =>
                    {
                        first_lo.insert(V::Inst(i));
                    }
                    Op::Bin(Bin::Add | Bin::Or, a, b) => {
                        let pair = if first_lo.contains(a) {
                            Some(*b)
                        } else if first_lo.contains(b) {
                            Some(*a)
                        } else {
                            None
                        };
                        if let Some(V::Inst(bi)) = pair
                            && let Op::Bin(Bin::And, x, y) = self.insts[bi as usize].op
                        {
                            let cl = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((32, 32))) => Some(x),
                                (Some((32, 32)), None) => Some(y),
                                _ => None,
                            };
                            if let Some(cl) = cl
                                && is_console_lane(self, cl)
                            {
                                local_first.insert(V::Inst(i), cl);
                            }
                        }
                    }
                    &Op::Select(cond, t, _) if ballot_nonzero.contains(&cond) => {
                        if let Some(&cl) = local_first.get(&t) {
                            local_first.insert(V::Inst(i), cl);
                        }
                    }
                    &Op::Cmp(pred::EQ, a, b) => {
                        let matched = (is_lane_idx(self, a) && first_lo.contains(&b))
                            || (is_lane_idx(self, b) && first_lo.contains(&a))
                            || local_first.get(&b).is_some_and(|&cl| cl == a)
                            || local_first.get(&a).is_some_and(|&cl| cl == b);
                        if matched {
                            to_fold.push(i);
                        }
                    }
                    _ => {}
                }
            }
        }
        if to_fold.is_empty() {
            return false;
        }
        let (i1t, i32t) = (self.int(1), self.int(32));
        let fty = self.func_ty(i1t, vec![i32t]);
        self.ptr(fty);
        let V::Func(fid) = self.function("dx.op.waveIsFirstLane", fty, Some(Attr::NoUnwind), false)
        else {
            unreachable!()
        };
        let op110 = self.i32(110);
        for i in to_fold {
            self.insts[i as usize].op = Op::Call(fid, vec![op110]);
        }
        true
    }

    /// Allocates an instruction in `self.insts` without appending it to any
    /// block body, for passes that splice prelude ops directly before an
    /// in-place rewritten instruction.
    fn emit_detached(&mut self, ty: Ty, op: Op) -> u32 {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op, fmf: 0 });
        id
    }

    /// Constant/uniform wave-reduction peephole:
    /// - `waveActiveOp.i32(119, 1, Sum=0, _)` -> `dx.op.waveAllOp(135, i1 true)`
    /// - `waveActiveOp.i32(119, uniform_v, Sum=0, _)` -> `Mul(v, waveAllOp(135, true))`
    /// - `waveActiveBit.i32(120, uniform_v, Xor=2)` -> `Select((waveAllOp(135, true) & 1) != 0, v, 0)`
    /// - `wavePrefixOp.i32(121, uniform_v != 1, Sum=0, _)` -> `Mul(v, wavePrefixOp.i32(121, 1, 0, 1))`
    /// (Idempotent uniform reductions `Min`/`Max`/`And`/`Or` and constant-0 sums/xors
    /// fold directly to `v` / `0` inside [`Self::simplify`].)
    fn fold_uniform_wave_ops(&mut self) -> bool {
        if self.blocks.is_empty()
            || !self.funcs.iter().any(|f| {
                matches!(
                    f.name.as_str(),
                    "dx.op.waveActiveOp.i32"
                        | "dx.op.waveActiveBit.i32"
                        | "dx.op.wavePrefixOp.i32"
                )
            })
        {
            return false;
        }
        enum WaveFold {
            CountOnly,
            MulCount(V),
            XorParity(V),
            MulPrefixRank(V, u32),
        }
        let tree = self.dominator_tree();
        let mut plan: Vec<(usize, Vec<(u32, WaveFold)>)> = Vec::new();
        let mut need_wave_all = false;
        for &b in &tree.order {
            let mut blk_folds: Vec<(u32, WaveFold)> = Vec::new();
            for &id in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let fname = self.funcs[*f as usize].name.as_str();
                match (fname, args.as_slice()) {
                    ("dx.op.waveActiveOp.i32", &[op, val, kind, _sop])
                        if self.int_k(op) == Some((32, 119))
                            && self.int_k(kind) == Some((8, 0)) =>
                    {
                        if let Some(k) = self.const_u32_of(val, 4) {
                            if k == 1 {
                                blk_folds.push((id, WaveFold::CountOnly));
                                need_wave_all = true;
                            } else if k != 0 {
                                blk_folds.push((id, WaveFold::MulCount(val)));
                                need_wave_all = true;
                            }
                        } else if self.is_provably_uniform(val, 8) {
                            blk_folds.push((id, WaveFold::MulCount(val)));
                            need_wave_all = true;
                        }
                    }
                    ("dx.op.waveActiveBit.i32", &[op, val, kind])
                        if self.int_k(op) == Some((32, 120))
                            && self.int_k(kind) == Some((8, 2))
                            && self.const_u32_of(val, 4) != Some(0)
                            && self.is_provably_uniform(val, 8) =>
                    {
                        blk_folds.push((id, WaveFold::XorParity(val)));
                        need_wave_all = true;
                    }
                    ("dx.op.wavePrefixOp.i32", &[op, val, kind, sop])
                        if self.int_k(op) == Some((32, 121))
                            && self.int_k(kind) == Some((8, 0))
                            && self.int_k(sop).is_some_and(|(bits, _)| bits == 8)
                            && !matches!(self.const_u32_of(val, 4), Some(0 | 1))
                            && self.is_provably_uniform(val, 8) =>
                    {
                        blk_folds.push((id, WaveFold::MulPrefixRank(val, *f)));
                    }
                    _ => {}
                }
            }
            if !blk_folds.is_empty() {
                plan.push((b, blk_folds));
            }
        }
        if plan.is_empty() {
            return false;
        }
        let (i1t, i32t) = (self.int(1), self.int(32));
        let wave_all_fid = if need_wave_all {
            let fty = self.func_ty(i32t, vec![i32t, i1t]);
            self.ptr(fty);
            let V::Func(fid) = self.function("dx.op.waveAllOp", fty, Some(Attr::NoUnwind), false)
            else {
                unreachable!()
            };
            Some(fid)
        } else {
            None
        };
        let (k0, k1, op121, op135, yes, k8_0, k8_1) = (
            self.i32(0),
            self.i32(1),
            self.i32(121),
            self.i32(135),
            self.bool(true),
            self.i8(0),
            self.i8(1),
        );
        for (b, blk_folds) in plan {
            let mut fold_map: FxMap<u32, WaveFold> = blk_folds.into_iter().collect();
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old.len() + fold_map.len() * 3);
            for id in old {
                match fold_map.remove(&id) {
                    Some(WaveFold::CountOnly) => {
                        let fid = wave_all_fid.expect("waveAllOp declared");
                        self.insts[id as usize].op = Op::Call(fid, vec![op135, yes]);
                        new_body.push(id);
                    }
                    Some(WaveFold::MulCount(v)) => {
                        let fid = wave_all_fid.expect("waveAllOp declared");
                        let cnt = self.emit_detached(i32t, Op::Call(fid, vec![op135, yes]));
                        new_body.push(cnt);
                        self.insts[id as usize].op = Op::Bin(Bin::Mul, v, V::Inst(cnt));
                        new_body.push(id);
                    }
                    Some(WaveFold::XorParity(v)) => {
                        let fid = wave_all_fid.expect("waveAllOp declared");
                        let cnt = self.emit_detached(i32t, Op::Call(fid, vec![op135, yes]));
                        let bit = self.emit_detached(i32t, Op::Bin(Bin::And, V::Inst(cnt), k1));
                        let odd = self.emit_detached(i1t, Op::Cmp(pred::NE, V::Inst(bit), k0));
                        new_body.extend([cnt, bit, odd]);
                        self.insts[id as usize].op = Op::Select(V::Inst(odd), v, k0);
                        new_body.push(id);
                    }
                    Some(WaveFold::MulPrefixRank(v, pref_fid)) => {
                        let rank = self.emit_detached(
                            i32t,
                            Op::Call(pref_fid, vec![op121, k1, k8_0, k8_1]),
                        );
                        new_body.push(rank);
                        self.insts[id as usize].op = Op::Bin(Bin::Mul, v, V::Inst(rank));
                        new_body.push(id);
                    }
                    None => new_body.push(id),
                }
            }
            self.blocks[b].body = new_body;
        }
        true
    }

    /// Whether this module is provably a Pixel Shader where DXIL screen-space
    /// derivative intrinsics (`dx.op.unary.f32` opcodes `83..=86`) are legal.
    /// Rejects Compute/Mesh (`self.threads.is_some()` or `@lds`), non-`"ps"`
    /// `dx.shaderModel` metadata, and any CS/MS/GS/VS-only DXIL intrinsics.
    fn is_pixel_shader_for_deriv(&self) -> bool {
        if self.threads.is_some() || self.globals.iter().any(|g| g.space == 3) {
            return false;
        }
        for (name, nodes) in &self.named {
            if name == "dx.shaderModel" {
                let is_ps = nodes.first().is_some_and(|md| {
                    matches!(
                        self.mds.get(md.0 as usize),
                        Some(MdDef::Node(ops))
                            if ops.first().and_then(|o| *o).is_some_and(|sm| {
                                matches!(self.mds.get(sm.0 as usize), Some(MdDef::Str(s)) if s == "ps")
                            })
                    )
                });
                if !is_ps {
                    return false;
                }
            }
        }
        for f in &self.funcs {
            let n = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
            if n.starts_with("threadId")
                || n.starts_with("groupId")
                || n.starts_with("flattenedThreadIdInGroup")
                || n.starts_with("barrier")
                || n.starts_with("setMeshOutputCounts")
                || n.starts_with("storeVertexOutput")
                || n.starts_with("storePrimitiveOutput")
                || n.starts_with("emitIndices")
                || n.starts_with("emitStream")
                || n.starts_with("cutStream")
                || n.starts_with("vertexId")
                || n.starts_with("instanceId")
            {
                return false;
            }
        }
        true
    }

    /// 4-bit quad-lane truth mask (bit `l` = quad lane `l in 0..4`) for a
    /// boolean condition over `waveGetLaneIndex() & {1, 2, 3}`, as emitted by
    /// `lower.rs::quad_read`.
    fn quad_lane_mask(&self, cond: V, depth: u32) -> Option<u8> {
        if let Some((1, k)) = self.int_k(cond) {
            return Some(if k != 0 { 0xF } else { 0 });
        }
        let depth = depth.checked_sub(1)?;
        let V::Inst(ci) = cond else { return None };
        let is_lane_idx = |v: V| match v {
            V::Inst(j) => matches!(
                &self.insts[j as usize].op,
                Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex"
                        && args.first().and_then(|&c| self.int_k(c)) == Some((32, 111))
            ),
            _ => false,
        };
        let lane_and_mask = |v: V| -> Option<u32> {
            let V::Inst(j) = v else { return None };
            let Op::Bin(Bin::And, a, b) = self.insts[j as usize].op else {
                return None;
            };
            match (self.int_k(a), self.int_k(b)) {
                (None, Some((32, m))) if is_lane_idx(a) && (1..=3).contains(&m) => Some(m as u32),
                (Some((32, m)), None) if is_lane_idx(b) && (1..=3).contains(&m) => Some(m as u32),
                _ => None,
            }
        };
        match self.insts[ci as usize].op {
            Op::Cmp(p @ (pred::EQ | pred::NE | pred::IULT | pred::IULE | pred::IUGT | pred::IUGE), a, b) => {
                let (m, k, swapped) = match (lane_and_mask(a), self.int_k(b), lane_and_mask(b), self.int_k(a))
                {
                    (Some(m), Some((32, k)), _, _) => (m, k as u32, false),
                    (_, _, Some(m), Some((32, k))) => (m, k as u32, true),
                    _ => return None,
                };
                let p = if swapped {
                    match p {
                        pred::IULT => pred::IUGT,
                        pred::IULE => pred::IUGE,
                        pred::IUGT => pred::IULT,
                        pred::IUGE => pred::IULE,
                        other => other,
                    }
                } else {
                    p
                };
                let mut mask = 0u8;
                for lane in 0..4u8 {
                    let lhs = u32::from(lane) & m;
                    let holds = match p {
                        pred::EQ => lhs == k,
                        pred::NE => lhs != k,
                        pred::IULT => lhs < k,
                        pred::IULE => lhs <= k,
                        pred::IUGT => lhs > k,
                        pred::IUGE => lhs >= k,
                        _ => false,
                    };
                    if holds {
                        mask |= 1u8 << lane;
                    }
                }
                Some(mask)
            }
            Op::Bin(Bin::Or, a, b) => {
                Some(self.quad_lane_mask(a, depth)? | self.quad_lane_mask(b, depth)?)
            }
            Op::Bin(Bin::And, a, b) => {
                Some(self.quad_lane_mask(a, depth)? & self.quad_lane_mask(b, depth)?)
            }
            Op::Bin(Bin::Xor, a, b) => {
                Some(self.quad_lane_mask(a, depth)? ^ self.quad_lane_mask(b, depth)?)
            }
            _ => None,
        }
    }

    /// Native DXIL screen-space derivative peephole (Pixel Shaders ONLY):
    /// folds same-block `quadReadLaneAt` / `quadOp` + `fsub` derivative pairs
    /// (with no intervening `Effect::Other` such as `discard`/`barrier`) into
    /// native `dx.op.unary.f32` (`DerivCoarseX=83`, `DerivCoarseY=84`,
    /// `DerivFineX=85`, `DerivFineY=86`), eliminating quad-shuffle ALU and
    /// allowing `WAVE_OPS` to be cleared when no other wave/quad ops remain.
    fn fold_quad_derivatives(&mut self) -> bool {
        if self.blocks.is_empty()
            || !self.is_pixel_shader_for_deriv()
            || !self.funcs.iter().any(|f| f.name.starts_with("dx.op.quad"))
        {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum QuadVal {
            Lane(V, u8), // quadReadLaneAt(x, lane in 0..=3)
            FineXHi(V),  // [1, 1, 3, 3]
            FineXLo(V),  // [0, 0, 2, 2]
            FineYHi(V),  // [2, 3, 2, 3]
            FineYLo(V),  // [0, 1, 0, 1]
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let strip_bitcast = |mut v: V| -> V {
            while let V::Inst(j) = v {
                if let Op::Cast(Cast::Bitcast, inner) = self.insts[j as usize].op
                    && matches!(
                        self.types[self.type_of(inner).0 as usize],
                        TypeDef::Float | TypeDef::Int(32)
                    )
                {
                    v = inner;
                } else {
                    break;
                }
            }
            v
        };
        #[derive(Clone, Copy)]
        struct DerivMatch {
            id: u32,
            opcode: u32,
            src: V,
            reversed: bool,
        }
        let mut plan: Vec<(usize, Vec<DerivMatch>)> = Vec::new();
        for &b in &tree.order {
            let mut quad_op_map: FxMap<V, (V, u8)> = FxMap::default();
            let mut quad_val_map: FxMap<V, QuadVal> = FxMap::default();
            let mut blk_matches: Vec<DerivMatch> = Vec::new();
            for &id in &self.blocks[b].body {
                if self.class(&effects, id) == Effect::Other {
                    quad_op_map.clear();
                    quad_val_map.clear();
                    continue;
                }
                let inst = &self.insts[id as usize];
                match &inst.op {
                    Op::Call(f, args) if args.len() == 3 => {
                        let fname = self.funcs[*f as usize].name.as_str();
                        if matches!(fname, "dx.op.quadReadLaneAt.i32" | "dx.op.quadReadLaneAt.f32")
                            && self.int_k(args[0]) == Some((32, 122))
                            && let Some((32, lane)) = self.int_k(args[2])
                            && lane <= 3
                        {
                            quad_val_map.insert(
                                V::Inst(id),
                                QuadVal::Lane(strip_bitcast(args[1]), lane as u8),
                            );
                        } else if matches!(fname, "dx.op.quadOp.i32" | "dx.op.quadOp.f32")
                            && self.int_k(args[0]) == Some((32, 123))
                            && let Some((8, kind)) = self.int_k(args[2])
                            && kind <= 1
                        {
                            quad_op_map.insert(V::Inst(id), (strip_bitcast(args[1]), kind as u8));
                        }
                    }
                    &Op::Select(cond, t, f) => {
                        let matched = if let Some(&(x, kind)) = quad_op_map.get(&t)
                            && strip_bitcast(f) == x
                        {
                            Some((x, kind, false))
                        } else if let Some(&(x, kind)) = quad_op_map.get(&f)
                            && strip_bitcast(t) == x
                        {
                            Some((x, kind, true))
                        } else {
                            None
                        };
                        if let Some((x, kind, inverted)) = matched
                            && let Some(raw_mask) = self.quad_lane_mask(cond, 6)
                        {
                            let mask = if inverted { (!raw_mask) & 0xF } else { raw_mask };
                            let qv = match (kind, mask) {
                                (0, 0b0101) => Some(QuadVal::FineXHi(x)),
                                (0, 0b1010) => Some(QuadVal::FineXLo(x)),
                                (1, 0b0011) => Some(QuadVal::FineYHi(x)),
                                (1, 0b1100) => Some(QuadVal::FineYLo(x)),
                                _ => None,
                            };
                            if let Some(qv) = qv {
                                quad_val_map.insert(V::Inst(id), qv);
                            }
                        }
                    }
                    &Op::Cast(Cast::Bitcast, src) => {
                        if let Some(&qv) = quad_val_map.get(&src) {
                            quad_val_map.insert(V::Inst(id), qv);
                        }
                        if let Some(&qo) = quad_op_map.get(&src) {
                            quad_op_map.insert(V::Inst(id), qo);
                        }
                    }
                    &Op::Bin(op @ (Bin::Sub | Bin::Add), a, b)
                        if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) =>
                    {
                        let unwrap_fneg = |v: V| -> Option<V> {
                            let V::Inst(ni) = v else { return None };
                            match self.insts[ni as usize].op {
                                Op::Bin(Bin::Sub, z, r)
                                    if self
                                        .float_k(z)
                                        .is_some_and(|k| k.to_bits() == 0x8000_0000) =>
                                {
                                    Some(r)
                                }
                                _ => None,
                            }
                        };
                        let pair = if op == Bin::Sub {
                            Some((a, b))
                        } else if let Some(r) = unwrap_fneg(b) {
                            Some((a, r))
                        } else {
                            unwrap_fneg(a).map(|r| (b, r))
                        };
                        if let Some((lhs, rhs)) = pair
                            && let (Some(&ql), Some(&qr)) =
                                (quad_val_map.get(&lhs), quad_val_map.get(&rhs))
                        {
                            let deriv = match (ql, qr) {
                                (QuadVal::Lane(x1, 1), QuadVal::Lane(x0, 0)) if x1 == x0 => {
                                    Some((83u32, x1, false))
                                }
                                (QuadVal::Lane(x0, 0), QuadVal::Lane(x1, 1)) if x1 == x0 => {
                                    Some((83u32, x1, true))
                                }
                                (QuadVal::Lane(x2, 2), QuadVal::Lane(x0, 0)) if x2 == x0 => {
                                    Some((84u32, x2, false))
                                }
                                (QuadVal::Lane(x0, 0), QuadVal::Lane(x2, 2)) if x2 == x0 => {
                                    Some((84u32, x2, true))
                                }
                                (QuadVal::FineXHi(x1), QuadVal::FineXLo(x0)) if x1 == x0 => {
                                    Some((85u32, x1, false))
                                }
                                (QuadVal::FineXLo(x0), QuadVal::FineXHi(x1)) if x1 == x0 => {
                                    Some((85u32, x1, true))
                                }
                                (QuadVal::FineYHi(x1), QuadVal::FineYLo(x0)) if x1 == x0 => {
                                    Some((86u32, x1, false))
                                }
                                (QuadVal::FineYLo(x0), QuadVal::FineYHi(x1)) if x1 == x0 => {
                                    Some((86u32, x1, true))
                                }
                                _ => None,
                            };
                            if let Some((opcode, src, reversed)) = deriv {
                                blk_matches.push(DerivMatch {
                                    id,
                                    opcode,
                                    src,
                                    reversed,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !blk_matches.is_empty() {
                plan.push((b, blk_matches));
            }
        }
        if plan.is_empty() {
            return false;
        }
        let (i32t, f32t) = (self.int(32), self.float());
        let fty = self.func_ty(f32t, vec![i32t, f32t]);
        self.ptr(fty);
        let V::Func(unary_fid) = self.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false)
        else {
            unreachable!()
        };
        let neg_zero = self.f32(0x8000_0000);
        for (b, blk_matches) in plan {
            let mut match_map: FxMap<u32, DerivMatch> = blk_matches
                .into_iter()
                .map(|m| (m.id, m))
                .collect();
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old.len() + match_map.len() * 2);
            for id in old {
                let Some(DerivMatch {
                    opcode,
                    src: x,
                    reversed,
                    ..
                }) = match_map.remove(&id)
                else {
                    new_body.push(id);
                    continue;
                };
                let xf = if matches!(self.types[self.type_of(x).0 as usize], TypeDef::Float) {
                    x
                } else if let V::Inst(xi) = x
                    && let Op::Cast(Cast::Bitcast, orig) = self.insts[xi as usize].op
                    && matches!(self.types[self.type_of(orig).0 as usize], TypeDef::Float)
                {
                    orig
                } else if let Some((32, bits)) = self.int_k(x) {
                    self.f32(bits as u32)
                } else {
                    let bc = self.emit_detached(f32t, Op::Cast(Cast::Bitcast, x));
                    new_body.push(bc);
                    V::Inst(bc)
                };
                let arg_f = if reversed {
                    let neg = self.emit_detached(f32t, Op::Bin(Bin::Sub, neg_zero, xf));
                    new_body.push(neg);
                    V::Inst(neg)
                } else {
                    xf
                };
                let op_v = self.i32(opcode);
                self.insts[id as usize].op = Op::Call(unary_fid, vec![op_v, arg_f]);
                self.insts[id as usize].fmf = 0;
                new_body.push(id);
            }
            self.blocks[b].body = new_body;
        }
        true
    }

    /// Affine `LOOP_LIMIT` counter folding & elision:
    /// When a synthetic zero-based step-1 counter phi (`0, c+1`) runs alongside
    /// a title step-1 IV (`start, i+1` or `start, i-1`) in the same natural
    /// loop header:
    /// 1. If the latch branch proves the title IV exits in `<= limit` iterations
    ///    without 32-bit wraparound (`end_max - start <= limit`), drops the
    ///    redundant `LOOP_LIMIT` check from the latch condition.
    /// 2. Otherwise, if `start` is a non-zero constant (or countdown), rewrites
    ///    `c_next` to `i_next - start` (or `start - i_next`) and removes the
    ///    redundant loop-carried counter phi `c`.
    fn elide_affine_loop_limit(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut use_count = vec![0u32; n_insts];
        let mut def_blk = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        let mut cmp_user: Vec<Option<u32>> = vec![None; n_insts];

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_blk[p as usize] = b;
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                def_blk[id as usize] = b;
                def_pos[id as usize] = pos + 1;
                let is_cmp = matches!(self.insts[id as usize].op, Op::Cmp(..));
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                        if is_cmp {
                            cmp_user[src as usize] = Some(id);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = self.blocks[b].term {
                use_count[src as usize] = use_count[src as usize].saturating_add(1);
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Step1 {
            Plus1(u32),
            Minus1(u32),
        }
        #[derive(Clone, Copy)]
        struct IvInfo {
            phi: u32,
            start: V,
            step: Step1,
        }

        let mut any_changed = false;
        let order = tree.order.clone();
        for head in order {
            if self.blocks[head].phis.len() < 2 {
                continue;
            }
            let mut outside: Vec<usize> = Vec::new();
            let mut latches: Vec<usize> = Vec::new();
            for &p in &tree.preds[head] {
                if tree.number[p] == usize::MAX {
                    continue;
                }
                if tree.dominates(head, p) {
                    latches.push(p);
                } else {
                    outside.push(p);
                }
            }
            if outside.is_empty() || latches.len() != 1 {
                continue;
            }
            let latch = latches[0];
            let expected_edges = outside.len() + 1;

            let mut ivs: Vec<IvInfo> = Vec::new();
            for &p in &self.blocks[head].phis {
                if self.int_bits(self.insts[p as usize].ty) != Some(32) {
                    continue;
                }
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    continue;
                };
                if inc.len() != expected_edges {
                    continue;
                }
                let mut start_opt: Option<V> = None;
                let mut latch_val: Option<V> = None;
                let mut valid = true;
                for &(v, from) in inc {
                    if from == latch {
                        if latch_val.replace(v).is_some() {
                            valid = false;
                            break;
                        }
                    } else if outside.contains(&from) {
                        match start_opt {
                            None => start_opt = Some(v),
                            Some(s) if s == v => {}
                            Some(_) => {
                                valid = false;
                                break;
                            }
                        }
                    } else {
                        valid = false;
                        break;
                    }
                }
                let (Some(start), Some(V::Inst(next_id))) = (start_opt, latch_val) else {
                    continue;
                };
                if !valid {
                    continue;
                }
                let step = match self.insts[next_id as usize].op {
                    Op::Bin(Bin::Add, a, b)
                        if (a == V::Inst(p) && self.int_k(b) == Some((32, 1)))
                            || (b == V::Inst(p) && self.int_k(a) == Some((32, 1))) =>
                    {
                        Some(Step1::Plus1(next_id))
                    }
                    Op::Bin(Bin::Sub, a, b)
                        if a == V::Inst(p) && self.int_k(b) == Some((32, 1)) =>
                    {
                        Some(Step1::Minus1(next_id))
                    }
                    _ => None,
                };
                if let Some(step) = step {
                    ivs.push(IvInfo {
                        phi: p,
                        start,
                        step,
                    });
                }
            }
            if ivs.len() < 2 {
                continue;
            }

            let proves_bounded = |m: &Self, cond: V, is_keep: bool, iv: IvInfo, lim: u32| -> bool {
                let mut stack = vec![(cond, 4u32)];
                while let Some((cur, depth)) = stack.pop() {
                    let V::Inst(ci) = cur else { continue };
                    match m.insts[ci as usize].op {
                        Op::Bin(Bin::And, a, b) if is_keep && depth > 0 => {
                            stack.push((a, depth - 1));
                            stack.push((b, depth - 1));
                        }
                        Op::Bin(Bin::Or, a, b) if !is_keep && depth > 0 => {
                            stack.push((a, depth - 1));
                            stack.push((b, depth - 1));
                        }
                        Op::Cmp(p, a, b) => {
                            let Some((32, s)) = m.int_k(iv.start) else {
                                continue;
                            };
                            let s = s as u32;
                            match iv.step {
                                Step1::Plus1(iv_next) if s < u32::MAX => {
                                    // Normalize to `(lhs, end, strict_lt)` for keep (`lhs < end`
                                    // or `lhs <= end`) and `(lhs, end, strict_ge)` for stop
                                    // (`lhs >= end` or `lhs > end`).
                                    let norm = if is_keep {
                                        match p {
                                            pred::IULT => Some((a, b, true)),
                                            pred::IULE => Some((a, b, false)),
                                            pred::IUGT => Some((b, a, true)),
                                            pred::IUGE => Some((b, a, false)),
                                            _ => None,
                                        }
                                    } else {
                                        match p {
                                            pred::IUGE => Some((a, b, true)),
                                            pred::IUGT => Some((a, b, false)),
                                            pred::IULE => Some((b, a, true)),
                                            pred::IULT => Some((b, a, false)),
                                            _ => None,
                                        }
                                    };
                                    let Some((lhs, end, strict)) = norm else {
                                        continue;
                                    };
                                    let Some(e_max) = m.known_max_u32(end, 6) else {
                                        continue;
                                    };
                                    if lhs == V::Inst(iv_next) {
                                        if strict && e_max < u32::MAX && e_max.saturating_sub(s) <= lim {
                                            return true;
                                        }
                                        if !strict
                                            && e_max < u32::MAX - 1
                                            && e_max.saturating_sub(s) < lim
                                        {
                                            return true;
                                        }
                                    } else if lhs == V::Inst(iv.phi)
                                        && strict
                                        && e_max < u32::MAX
                                        && e_max.saturating_sub(s) < lim
                                    {
                                        return true;
                                    }
                                }
                                Step1::Minus1(iv_next) if (1..=lim).contains(&s) => {
                                    let matched = if is_keep {
                                        matches!(
                                            p,
                                            pred::NE | pred::IUGT
                                                if a == V::Inst(iv_next)
                                                    && m.int_k(b) == Some((32, 0))
                                        ) || matches!(
                                            p,
                                            pred::NE | pred::IULT
                                                if b == V::Inst(iv_next)
                                                    && m.int_k(a) == Some((32, 0))
                                        )
                                    } else {
                                        matches!(
                                            p,
                                            pred::EQ | pred::IULE
                                                if a == V::Inst(iv_next)
                                                    && m.int_k(b) == Some((32, 0))
                                        ) || matches!(
                                            p,
                                            pred::EQ | pred::IUGE
                                                if b == V::Inst(iv_next)
                                                    && m.int_k(a) == Some((32, 0))
                                        )
                                    };
                                    if matched {
                                        return true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                false
            };

            let mut removed_phis: Vec<u32> = Vec::new();
            for &cand in &ivs {
                let Step1::Plus1(c_next) = cand.step else {
                    continue;
                };
                if self.int_k(cand.start) != Some((32, 0))
                    || use_count[cand.phi as usize] != 1
                    || use_count[c_next as usize] != 2
                {
                    continue;
                }
                let Some(cmp_id) = cmp_user[c_next as usize] else {
                    continue;
                };
                if use_count[cmp_id as usize] != 1 {
                    continue;
                }
                let limit_cmp = match self.insts[cmp_id as usize].op {
                    Op::Cmp(pred::IULT, a, b)
                        if a == V::Inst(c_next) =>
                    {
                        self.int_k(b)
                            .and_then(|(bits, k)| (bits == 32 && k >= 1).then_some((true, k as u32)))
                    }
                    Op::Cmp(pred::IUGT, a, b)
                        if b == V::Inst(c_next) =>
                    {
                        self.int_k(a)
                            .and_then(|(bits, k)| (bits == 32 && k >= 1).then_some((true, k as u32)))
                    }
                    Op::Cmp(pred::IUGE, a, b)
                        if a == V::Inst(c_next) =>
                    {
                        self.int_k(b)
                            .and_then(|(bits, k)| (bits == 32 && k >= 1).then_some((false, k as u32)))
                    }
                    Op::Cmp(pred::IULE, a, b)
                        if b == V::Inst(c_next) =>
                    {
                        self.int_k(a)
                            .and_then(|(bits, k)| (bits == 32 && k >= 1).then_some((false, k as u32)))
                    }
                    _ => None,
                };
                let Some((is_keep, lim)) = limit_cmp else {
                    continue;
                };

                // Pass 1: if the latch branch's title condition proves exit in `<= lim`
                // iterations via another step-1 IV in `head`, drop the `LOOP_LIMIT` check.
                let mut elided_check = false;
                if let Some(Term::CondBr(V::Inst(br_cond), t_blk, f_blk)) = self.blocks[latch].term
                {
                    let title_cond = if is_keep && t_blk == head && f_blk != head {
                        match self.insts[br_cond as usize].op {
                            Op::Bin(Bin::And, a, b) if a == V::Inst(cmp_id) => Some(b),
                            Op::Bin(Bin::And, a, b) if b == V::Inst(cmp_id) => Some(a),
                            _ => None,
                        }
                    } else if !is_keep && f_blk == head && t_blk != head {
                        match self.insts[br_cond as usize].op {
                            Op::Bin(Bin::Or, a, b) if a == V::Inst(cmp_id) => Some(b),
                            Op::Bin(Bin::Or, a, b) if b == V::Inst(cmp_id) => Some(a),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(title) = title_cond
                        && ivs.iter().any(|&iv| {
                            iv.phi != cand.phi
                                && !removed_phis.contains(&iv.phi)
                                && proves_bounded(self, title, is_keep, iv, lim)
                        })
                    {
                        self.blocks[latch].term = Some(Term::CondBr(title, t_blk, f_blk));
                        if use_count[br_cond as usize] == 1 {
                            for rm in [br_cond, cmp_id, c_next] {
                                let rb = def_blk[rm as usize];
                                if rb != usize::MAX {
                                    self.blocks[rb].body.retain(|&x| x != rm);
                                }
                            }
                            removed_phis.push(cand.phi);
                        }
                        elided_check = true;
                        any_changed = true;
                    }
                }
                if elided_check {
                    continue;
                }

                // Pass 2: if another step-1 IV in `head` has a constant `start` and
                // `iv_next` dominates `c_next`, replace `c_next` with `iv_next - start`
                // (or `start - iv_next`) and drop the redundant loop-carried phi `cand.phi`.
                let c_blk = def_blk[c_next as usize];
                let c_pos = def_pos[c_next as usize];
                let donor = ivs.iter().copied().find(|&iv| {
                    if iv.phi == cand.phi || removed_phis.contains(&iv.phi) {
                        return false;
                    }
                    let Some((32, s)) = self.int_k(iv.start) else {
                        return false;
                    };
                    let iv_next = match iv.step {
                        Step1::Plus1(n) if s != 0 => n,
                        Step1::Minus1(n) => n,
                        _ => return false,
                    };
                    let ib = def_blk[iv_next as usize];
                    ib != usize::MAX
                        && ((ib == c_blk && def_pos[iv_next as usize] < c_pos)
                            || (ib != c_blk && tree.dominates(ib, c_blk)))
                });
                if let Some(iv) = donor {
                    self.insts[c_next as usize].op = match iv.step {
                        Step1::Plus1(iv_next) => Op::Bin(Bin::Sub, V::Inst(iv_next), iv.start),
                        Step1::Minus1(iv_next) => Op::Bin(Bin::Sub, iv.start, V::Inst(iv_next)),
                    };
                    removed_phis.push(cand.phi);
                    any_changed = true;
                }
            }
            if !removed_phis.is_empty() {
                self.blocks[head]
                    .phis
                    .retain(|p| !removed_phis.contains(p));
            }
        }
        any_changed
    }

    #[cfg(test)]
    pub(crate) fn ret_block_count(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| matches!(b.term, Some(Term::Ret)))
            .count()
    }

    #[cfg(test)]
    pub(crate) fn call_count(&self, name: &str) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| {
                matches!(
                    &self.insts[id as usize].op,
                    Op::Call(f, _) if self.funcs[*f as usize].name == name
                )
            })
            .count()
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                if self.is_deriv_unary(*f, args) {
                    return Effect::Lanes;
                }
                let eff = effects[*f as usize];
                if eff == Effect::Reads {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name.starts_with("dx.op.rawBufferLoad.")
                        && args.get(1).is_some_and(|&h| self.is_immutable_stride_handle(h))
                    {
                        Effect::Pure
                    } else if (name.starts_with("dx.op.rawBufferLoad.")
                        || name.starts_with("dx.op.bufferLoad.")
                        || name.starts_with("dx.op.textureLoad.")
                        || name.starts_with("dx.op.sampleLevel.")
                        || name.starts_with("dx.op.textureGather."))
                        && args.get(1).is_some_and(|&h| self.is_readonly_srv_handle(h))
                    {
                        Effect::RoSrv
                    } else {
                        eff
                    }
                } else {
                    eff
                }
            }
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.fmf, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (p, a, b) = cmp_key(*p, *a, *b);
                Key::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, Args::from_slice(args)),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, Args::from_slice(idx)),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: FxMap<Key, V> = FxMap::default();
        // Read-only SRV loads dominating the current block (unaffected by UAV
        // stores or barriers; in large modules > 1,200 live insts, reuse is
        // capped at <= 6 dom-tree hops to protect Ada's 128-VGPR cliff).
        const LARGE_MODULE_INSTS: usize = 1200;
        const MAX_RO_SRV_DOM_HOPS_LARGE: u32 = 6;
        let live_insts: usize = tree
            .order
            .iter()
            .map(|&b| self.blocks[b].phis.len() + self.blocks[b].body.len())
            .sum();
        let large_module = live_insts > LARGE_MODULE_INSTS;
        type RoEntry = (V, u32, usize);
        let mut ro_known: FxMap<Key, RoEntry> = FxMap::default();
        // The reads of the block being walked since its last store/barrier.
        let mut read: FxMap<Key, V> = FxMap::default();
        // The wave/quad operations of the block being walked since its last
        // barrier/discard (unaffected by plain memory stores).
        let mut lanes: FxMap<Key, V> = FxMap::default();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        let mut bf_cache: Vec<Option<Option<f32>>> = vec![None; self.insts.len()];
        let mut bi_cache: Vec<Option<Option<f32>>> = vec![None; self.insts.len()];
        enum Step {
            Enter(usize, u32),
            Leave(Vec<Key>, Vec<(Key, Option<RoEntry>)>, Learned),
        }
        let mut steps = vec![Step::Enter(0, 0)];
        while let Some(step) = steps.pop() {
            let (b, depth) = match step {
                Step::Enter(b, depth) => (b, depth),
                Step::Leave(keys, ro_undo, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for (k, prev) in ro_undo.into_iter().rev() {
                        match prev {
                            Some(old) => {
                                ro_known.insert(k, old);
                            }
                            None => {
                                ro_known.remove(&k);
                            }
                        }
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            let mut ro_undo: Vec<(Key, Option<RoEntry>)> = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            lanes.clear();
            // Two joins of the same values from the same blocks are one;
            // also CSE identical loop induction variables (`phi [init, pre],
            // [add/sub(phi, step), latch]`) so duplicate synthetic `LOOP_LIMIT`
            // counters reuse the title's counter `phi + add`.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
                enum IvEdge {
                    Val(V),
                    SelfVal,
                    AddSelf(V),
                    SubSelf(V),
                }
                let mut joins: FxMap<Vec<(usize, V)>, V> = FxMap::default();
                let mut iv_joins: FxMap<(Ty, Vec<(usize, IvEdge)>), V> = FxMap::default();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                    if self.int_bits(ty).is_some() {
                        let mut has_step = false;
                        let mut iv_key: Vec<(usize, IvEdge)> = incoming
                            .iter()
                            .map(|&(v, from)| {
                                let v = resolve(&repl, v);
                                if v == V::Inst(p) {
                                    return (from, IvEdge::SelfVal);
                                }
                                if let V::Inst(ni) = v {
                                    match self.insts[ni as usize].op {
                                        Op::Bin(Bin::Add, a, b) => {
                                            let (ra, rb) = (resolve(&repl, a), resolve(&repl, b));
                                            if ra == V::Inst(p) {
                                                has_step = true;
                                                return (from, IvEdge::AddSelf(rb));
                                            }
                                            if rb == V::Inst(p) {
                                                has_step = true;
                                                return (from, IvEdge::AddSelf(ra));
                                            }
                                        }
                                        Op::Bin(Bin::Sub, a, b) => {
                                            let (ra, rb) = (resolve(&repl, a), resolve(&repl, b));
                                            if ra == V::Inst(p) {
                                                has_step = true;
                                                return (from, IvEdge::SubSelf(rb));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                (from, IvEdge::Val(v))
                            })
                            .collect();
                        if has_step {
                            iv_key.sort();
                            match iv_joins.get(&(ty, iv_key.clone())) {
                                Some(&first) => {
                                    repl[p as usize] = Some(first);
                                    changed = true;
                                }
                                None => {
                                    iv_joins.insert((ty, iv_key), V::Inst(p));
                                }
                            }
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let mut op_mutated = false;
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    if bit != v {
                        changed = true;
                        op_mutated = true;
                    }
                    bit
                });
                if op_mutated {
                    bf_cache[i as usize] = None;
                    bi_cache[i as usize] = None;
                }
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&cmp_key(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0 {
                    let mut sim_changed = false;
                    let mut bcache = BoundCache::Vec {
                        f: &mut bf_cache,
                        i: &mut bi_cache,
                    };
                    let simplified = self.simplify(i, &mut sim_changed, &mut bcache);
                    if sim_changed {
                        changed = true;
                        bf_cache[i as usize] = None;
                        bi_cache[i as usize] = None;
                    }
                    if let Some(v) = simplified {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                }
                let class = self.class(&effects, i);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                if class == Effect::RoSrv
                    && passes & (REUSE | LOADS) != 0
                    && let Some(key) = self.key(i)
                {
                    let reuse_cross_blk = passes & REUSE != 0;
                    if let Some(&(first, def_depth, def_blk)) = ro_known.get(&key) {
                        let allowed = def_blk == b
                            || (reuse_cross_blk
                                && (!large_module
                                    || depth.saturating_sub(def_depth)
                                        <= MAX_RO_SRV_DOM_HOPS_LARGE));
                        if allowed {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                    }
                    let prev = ro_known.insert(key.clone(), (V::Inst(i), depth, b));
                    ro_undo.push((key, prev));
                }
                // Reads of memory (until a store/barrier), and wave operations
                // (until a barrier/discard or block end): the block's own
                // earlier one.
                if passes & LOADS != 0
                    && let Some(key) = self.key(i)
                {
                    match class {
                        Effect::Reads => {
                            if let Some(&first) = read.get(&key) {
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            read.insert(key, V::Inst(i));
                        }
                        Effect::Lanes => {
                            if let Some(&first) = lanes.get(&key) {
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            lanes.insert(key, V::Inst(i));
                        }
                        _ => {}
                    }
                }
                match class {
                    Effect::Writes => read.clear(),
                    Effect::Other => {
                        read.clear();
                        lanes.clear();
                    }
                    _ => {}
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, ro_undo, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c, depth + 1));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => matches!(effects[*f as usize], Effect::Writes | Effect::Other),
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn algebraic_sub_xor_and_boolean_select_folds() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one, two, three) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let (k1, k2) = (m.i32(0x00FF_00AA), m.i32(0x0F0F_00AA));
        let (yes, no) = (m.bool(true), m.bool(false));

        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let d = m.cmp(b, pred::EQ, x, three);

        // Sub(x, x) => 0 and Xor(x, x) => 0.
        let sub_self = m.bin(b, Bin::Sub, x, x);
        let xor_self = m.bin(b, Bin::Xor, y, y);

        // Xor(Xor(x, k1), k2) => Xor(x, k1 ^ k2) and Xor(Xor(x, k1), k1) => x.
        let x1 = m.bin(b, Bin::Xor, x, k1);
        let x_combined = m.bin(b, Bin::Xor, k2, x1);
        let x_cancel = m.bin(b, Bin::Xor, x1, k1);

        // Select(Xor(c, true), x, y) => Select(c, y, x).
        let nc = m.bin(b, Bin::Xor, c, yes);
        let swapped = m.select(b, nc, x, y);

        // Boolean selects: Or, And, Xor(c, true), and Select(!c, false, true) => c.
        let b_or = m.select(b, c, yes, d);
        let b_and = m.select(b, c, d, no);
        let b_not = m.select(b, c, no, yes);
        let b_id = m.select(b, nc, no, yes);

        let z_or = m.cast(b, Cast::ZExt, b_or, i32t);
        let z_and = m.cast(b, Cast::ZExt, b_and, i32t);
        let z_not = m.cast(b, Cast::ZExt, b_not, i32t);
        let z_id = m.cast(b, Cast::ZExt, b_id, i32t);

        m.call(b, writes, vec![sub_self, xor_self]);
        m.call(b, writes, vec![x_combined, x_cancel]);
        m.call(b, writes, vec![swapped, z_or]);
        m.call(b, writes, vec![z_and, z_not]);
        m.call(b, writes, vec![z_id, zero]);
        m.terminate(b, Term::Ret);

        let before = run(&m, &[5, 9, 3, 0]);
        m.optimise(FOLD | DEAD);
        assert_eq!(run(&m, &[5, 9, 3, 0]), before);

        let st = stores(&m, b);
        assert_eq!(st[0], [zero, zero], "sub(x, x) and xor(y, y) fold to 0");
        assert_eq!(st[1][1], x, "(x ^ k1) ^ k1 cancels to x");

        let V::Inst(comb_i) = st[1][0] else { panic!() };
        let k12 = m.i32(0x00FF_00AA ^ 0x0F0F_00AA);
        assert!(
            matches!(m.insts[comb_i as usize].op, Op::Bin(Bin::Xor, a, b) if (a, b) == (x, k12)),
            "expected Xor(x, k1 ^ k2), got {:?}",
            m.insts[comb_i as usize].op
        );

        let V::Inst(sw_i) = st[2][0] else { panic!() };
        assert!(
            matches!(m.insts[sw_i as usize].op, Op::Select(cc, t, f) if (cc, t, f) == (c, y, x)),
            "expected Select(c, y, x), got {:?}",
            m.insts[sw_i as usize].op
        );

        let zext_src = |v: V| -> &Op {
            let V::Inst(zi) = v else { panic!() };
            let Op::Cast(Cast::ZExt, inner) = m.insts[zi as usize].op else { panic!() };
            let V::Inst(ii) = inner else { panic!() };
            &m.insts[ii as usize].op
        };
        assert!(matches!(zext_src(st[2][1]), Op::Bin(Bin::Or, a, b) if (*a, *b) == (c, d)));
        assert!(matches!(zext_src(st[3][0]), Op::Bin(Bin::And, a, b) if (*a, *b) == (c, d)));
        assert!(matches!(zext_src(st[3][1]), Op::Bin(Bin::Xor, a, b) if (*a, *b) == (c, yes)));
        let V::Inst(zid_i) = st[4][0] else { panic!() };
        assert!(matches!(m.insts[zid_i as usize].op, Op::Cast(Cast::ZExt, a) if a == c));
        m.write();
    }

    #[test]
    fn commutative_compare_is_reused_and_learned() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let eq1 = m.cmp(b, pred::EQ, x, y);
        let eq2 = m.cmp(b, pred::EQ, y, x);
        let ne1 = m.cmp(b, pred::NE, x, y);
        let ne2 = m.cmp(b, pred::NE, y, x);
        let z1 = m.cast(b, Cast::ZExt, eq2, i32t);
        let z2 = m.cast(b, Cast::ZExt, ne2, i32t);
        m.call(b, writes, vec![z1, z2]);

        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(eq1, then, other));
        let ne_then = m.cmp(then, pred::NE, y, x);
        let sel_then = m.select(then, ne_then, x, y);
        m.call(then, writes, vec![sel_then, sel_then]);
        m.terminate(then, Term::Br(join));

        let ne_other = m.cmp(other, pred::NE, y, x);
        let sel_other = m.select(other, ne_other, x, y);
        m.call(other, writes, vec![sel_other, sel_other]);
        m.terminate(other, Term::Br(join));
        m.terminate(join, Term::Ret);

        let _ = ne1;
        m.optimise(FOLD | REUSE | FACTS | DEAD);
        let V::Inst(z1i) = stores(&m, b)[0][0] else { panic!() };
        let V::Inst(z2i) = stores(&m, b)[0][1] else { panic!() };
        assert!(matches!(m.insts[z1i as usize].op, Op::Cast(Cast::ZExt, v) if v == eq1));
        assert!(matches!(m.insts[z2i as usize].op, Op::Cast(Cast::ZExt, v) if v == ne1));
        // Inside `then` (where x == y), `y != x` folded to false -> stores y.
        assert_eq!(stores(&m, then), [[y, y]]);
        // Inside `other` (where x != y), `y != x` folded to true -> stores x.
        assert_eq!(stores(&m, other), [[x, x]]);
        m.write();
    }

    #[test]
    fn binary_int_minmax_constants_fold() {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (neg, pos) = (m.i32(0x8000_0000), m.i32(5));
        let (op_imax, op_imin, op_umax, op_umin) = (m.i32(37), m.i32(38), m.i32(39), m.i32(40));

        let imax = m.call(b, bin_fn, vec![op_imax, neg, pos]);
        let imin = m.call(b, bin_fn, vec![op_imin, neg, pos]);
        let umax = m.call(b, bin_fn, vec![op_umax, neg, pos]);
        let umin = m.call(b, bin_fn, vec![op_umin, neg, pos]);
        let dyn_v = m.call(b, reads, vec![pos, pos]);
        let dyn_min = m.call(b, bin_fn, vec![op_umin, dyn_v, pos]);

        m.call(b, writes, vec![imax, imin]);
        m.call(b, writes, vec![umax, umin]);
        m.call(b, writes, vec![dyn_min, pos]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let st = stores(&m, b);
        assert_eq!(st[0], [pos, neg], "IMax(INT_MIN, 5) = 5, IMin = INT_MIN");
        assert_eq!(st[1], [neg, pos], "UMax(0x8000_0000, 5) = 0x8000_0000, UMin = 5");
        assert_eq!(st[2][0], dyn_min, "non-constant UMin stays");
        assert_eq!(body(&m, b), 5, "read, dynamic UMin, and 3 stores");
        m.write();
    }

    #[test]
    fn wave_operations_survive_stores_but_not_barriers_or_discards() {
        let mut k = kit();
        let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let wave_fn = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let dty = k.m.func_ty(void, vec![i32t, i1t]);
        k.m.ptr(dty);
        let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);

        let (one, two, op_b, op_d, yes) = (k.m.i32(1), k.m.i32(2), k.m.i32(80), k.m.i32(82), k.m.bool(true));
        let w1 = k.m.call(k.b, wave_fn, vec![one, two]);
        let r1 = k.m.call(k.b, k.reads, vec![one, one]);
        // Plain memory store invalidates `r1` but NOT `w1`.
        k.m.call(k.b, k.writes, vec![w1, r1]);
        let w2 = k.m.call(k.b, wave_fn, vec![one, two]);
        let r2 = k.m.call(k.b, k.reads, vec![one, one]);
        k.m.call(k.b, k.writes, vec![w2, r2]);
        // Barrier invalidates both `read` and `lanes`.
        k.m.call(k.b, barrier, vec![op_b, one]);
        let w3 = k.m.call(k.b, wave_fn, vec![one, two]);
        k.m.call(k.b, k.writes, vec![w3, one]);
        // Discard changes active lanes, so it also invalidates `lanes`.
        k.m.call(k.b, discard, vec![op_d, yes]);
        let w4 = k.m.call(k.b, wave_fn, vec![one, two]);
        k.m.call(k.b, k.writes, vec![w4, one]);

        let next = k.m.new_block();
        k.m.terminate(k.b, Term::Br(next));
        // Block boundary clears `lanes`.
        let w5 = k.m.call(next, wave_fn, vec![one, two]);
        k.m.call(next, k.writes, vec![w5, one]);
        k.m.terminate(next, Term::Ret);

        k.m.optimise(LOADS | DEAD);
        let st = stores(&k.m, k.b);
        assert_eq!(st[0], [w1, r1]);
        assert_eq!(st[1][0], w1, "wave op reused across memory store");
        assert_eq!(st[1][1], r2, "memory load NOT reused across memory store");
        assert_eq!(st[2][0], w3, "wave op NOT reused across barrier");
        assert_eq!(st[3][0], w4, "wave op NOT reused across discard");
        assert_eq!(stores(&k.m, next)[0][0], w5, "wave op NOT reused across block boundary");
        k.m.write();
    }

    #[test]
    fn args_inline_and_heap_equality_and_hashing() {
        let mut map: FxMap<Args, u32> = FxMap::default();
        let small: Vec<V> = (0..8).map(V::Inst).collect();
        let large: Vec<V> = (0..10).map(V::Inst).collect();
        let a_empty = Args::from_slice(&[]);
        let a_small = Args::from_slice(&small);
        let a_large = Args::from_slice(&large);
        assert!(matches!(a_empty, Args::Inline(0, _)));
        assert!(matches!(a_small, Args::Inline(8, _)));
        assert!(matches!(a_large, Args::Heap(_)));
        map.insert(a_empty.clone(), 0);
        map.insert(a_small.clone(), 8);
        map.insert(a_large.clone(), 10);
        assert_eq!(map.get(&Args::from_slice(&[])), Some(&0));
        assert_eq!(map.get(&Args::from_slice(&small)), Some(&8));
        assert_eq!(map.get(&Args::from_slice(&large)), Some(&10));
        assert_ne!(a_small, Args::from_slice(&small[..7]));
    }

    #[test]
    fn slot_strides_loads_are_pure_and_cse_across_stores_barriers_and_blocks() {
        let mut m = Module::default();
        let (void, i1t, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let create_ty = m.func_ty(handle, vec![i32t, bind, i32t, i1t]);
        m.ptr(create_ty);
        let create_fn = m.function("dx.op.createHandleFromBinding", create_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let store_ty = m.func_ty(void, vec![i32t, f32t, f32t, f32t]);
        m.ptr(store_ty);
        let store_fn = m.function("dx.op.rawBufferStore.f32", store_ty, Some(Attr::NoUnwind), false);
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bar_ty);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let b1 = m.new_block();
        let make_buf = |m: &mut Module, slot: u32, is_uav: bool| {
            let r = m.i32(slot);
            let space = m.i32(crate::emit::shader::ROOT_CBV_SPACE);
            let cls = m.i8(u8::from(is_uav));
            let b_agg = m.aggregate(bind, &[r, r, space, cls]);
            let op_create = m.i32(217);
            let non_u = m.bool(false);
            let h = m.call(b0, create_fn, vec![op_create, b_agg, r, non_u]);
            let p0 = m.i32(if is_uav { 11 | 0x1000 } else { 11 });
            let p1 = m.i32(0);
            let p_agg = m.aggregate(props, &[p0, p1]);
            let op_ann = m.i32(216);
            m.call(b0, ann_fn, vec![op_ann, h, p_agg])
        };
        let h_strides = make_buf(&mut m, u32::from(crate::emit::shader::SLOT_STRIDES), false);
        let h_ro_srv = make_buf(&mut m, 0, false);
        let h_uav = make_buf(&mut m, 1, true);

        let (op_load, op_store, op_bar) = (m.i32(139), m.i32(140), m.i32(80));
        let (off, undef, mask, align, mode) = (m.i32(16), m.undef(i32t), m.i8(1), m.i32(4), m.i32(9));

        let s1 = m.call(b0, load_fn, vec![op_load, h_strides, off, undef, mask, align]);
        let r1 = m.call(b0, load_fn, vec![op_load, h_ro_srv, off, undef, mask, align]);
        let u1 = m.call(b0, load_fn, vec![op_load, h_uav, off, undef, mask, align]);
        let sf1 = m.extract(b0, s1, 0);
        let rf1 = m.extract(b0, r1, 0);
        let uf1 = m.extract(b0, u1, 0);
        m.call(b0, store_fn, vec![op_store, sf1, rf1, uf1]);
        m.call(b0, bar_fn, vec![op_bar, mode]);
        m.terminate(b0, Term::Br(b1));

        // Dominated block after a store and barrier: SLOT_STRIDES (`Effect::Pure`)
        // AND regular RO-SRV (`Effect::RoSrv`) both CSE with `b0`, while the UAV
        // load `u2` (`Effect::Reads`) must remain distinct.
        let s2 = m.call(b1, load_fn, vec![op_load, h_strides, off, undef, mask, align]);
        let r2 = m.call(b1, load_fn, vec![op_load, h_ro_srv, off, undef, mask, align]);
        let u2 = m.call(b1, load_fn, vec![op_load, h_uav, off, undef, mask, align]);
        let sf2 = m.extract(b1, s2, 0);
        let rf2 = m.extract(b1, r2, 0);
        let uf2 = m.extract(b1, u2, 0);
        m.call(b1, store_fn, vec![op_store, sf2, rf2, uf2]);
        m.terminate(b1, Term::Ret);

        m.optimise(REUSE | LOADS | DEAD);
        let st1 = stores(&m, b1);
        assert_eq!(st1[0][1], sf1, "SLOT_STRIDES load CSE'd across store, barrier, and block");
        assert_eq!(st1[0][2], rf1, "regular RO-SRV load CSE'd across store, barrier, and block");
        assert_ne!(st1[0][3], uf1, "UAV load NOT CSE'd across store/barrier/block");
        m.write();
    }

    #[test]
    fn half_word_forwarding_and_f16_constant_folding() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let wty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(wty);
        let writes = m.function("dx.op.bufferStore.i32", wty, Some(Attr::NoUnwind), false);
        let to_f16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        m.ptr(to_f16_ty);
        let to_f16 = m.function("dx.op.legacyF32ToF16", to_f16_ty, Some(Attr::ReadNone), false);
        let to_f32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(to_f32_ty);
        let to_f32 = m.function("dx.op.legacyF16ToF32", to_f32_ty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (k130, k131, k16, mask_lo, mask_hi) = (
            m.i32(130),
            m.i32(131),
            m.i32(16),
            m.i32(0xFFFF),
            m.i32(0xFFFF_0000),
        );
        let (one, two, three) = (m.i32(1), m.i32(2), m.i32(3));
        let raw_a = m.call(b, reads, vec![one, one]);
        let raw_b = m.call(b, reads, vec![two, two]);
        let raw_c = m.call(b, reads, vec![three, three]);
        let fa = m.cast(b, Cast::Bitcast, raw_a, f32t);
        let fb = m.cast(b, Cast::Bitcast, raw_b, f32t);

        // Pack two legacyF32ToF16 results into one dword, then unpack both halves.
        let h_lo = m.call(b, to_f16, vec![k130, fa]);
        let h_hi = m.call(b, to_f16, vec![k130, fb]);
        let h_lo_masked = m.bin(b, Bin::And, h_lo, mask_lo);
        let h_hi_shl = m.bin(b, Bin::Shl, h_hi, k16);
        let packed = m.bin(b, Bin::Or, h_lo_masked, h_hi_shl);

        // Unpack low via `& 0xFFFF` and high via `>> 16` -> both forward directly to `h_lo` / `h_hi`.
        let unp_lo = m.bin(b, Bin::And, packed, mask_lo);
        let unp_hi = m.bin(b, Bin::LShr, packed, k16);
        // `legacyF16ToF32(packed)` forwards directly to `legacyF16ToF32(h_lo)`.
        let f_from_packed = m.call(b, to_f32, vec![k131, packed]);
        let f_from_packed_i = m.cast(b, Cast::Bitcast, f_from_packed, i32t);

        // Consecutive low-half overwrites: `((raw_c & 0xFFFF_0000) | h_lo) & 0xFFFF_0000` => `raw_c & 0xFFFF_0000`.
        let c_hi = m.bin(b, Bin::And, raw_c, mask_hi);
        let w1 = m.bin(b, Bin::Or, c_hi, h_lo);
        let w2_hi = m.bin(b, Bin::And, w1, mask_hi);

        // Constant folding of `legacyF16ToF32`: 1.0 (0x3C00), -0.0 (0x8000), subnormal 2^-24 (0x0001),
        // +Inf (0x7C00), and NaN (0x7E00, intentionally left unfolded).
        let c_one = m.i32(0x3C00);
        let c_nzero = m.i32(0x8000);
        let c_sub = m.i32(0x0001);
        let c_inf = m.i32(0x7C00);
        let c_nan = m.i32(0x7E00);
        let f_one = m.call(b, to_f32, vec![k131, c_one]);
        let f_nzero = m.call(b, to_f32, vec![k131, c_nzero]);
        let f_sub = m.call(b, to_f32, vec![k131, c_sub]);
        let f_inf = m.call(b, to_f32, vec![k131, c_inf]);
        let f_nan = m.call(b, to_f32, vec![k131, c_nan]);
        let i_one = m.cast(b, Cast::Bitcast, f_one, i32t);
        let i_nzero = m.cast(b, Cast::Bitcast, f_nzero, i32t);
        let i_sub = m.cast(b, Cast::Bitcast, f_sub, i32t);
        let i_inf = m.cast(b, Cast::Bitcast, f_inf, i32t);
        let i_nan = m.cast(b, Cast::Bitcast, f_nan, i32t);

        m.call(b, writes, vec![unp_lo, unp_hi]);
        m.call(b, writes, vec![f_from_packed_i, w2_hi]);
        m.call(b, writes, vec![i_one, i_nzero]);
        m.call(b, writes, vec![i_sub, i_inf]);
        m.call(b, writes, vec![i_nan, one]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let st = stores(&m, b);
        assert_eq!(st[0], [h_lo, h_hi], "packed halves forward directly to legacyF32ToF16 results");
        assert_eq!(st[1][1], c_hi, "consecutive low-half overwrite drops dead Or");
        let V::Inst(bc_i) = st[1][0] else { panic!() };
        let Op::Cast(Cast::Bitcast, call_v) = m.insts[bc_i as usize].op else { panic!() };
        let V::Inst(call_i) = call_v else { panic!() };
        assert!(
            matches!(&m.insts[call_i as usize].op, Op::Call(_, args) if args[1] == h_lo),
            "legacyF16ToF32(packed) forwards directly to h_lo"
        );
        assert_eq!(st[2][0], m.i32(1.0f32.to_bits()));
        assert_eq!(st[2][1], m.i32(0x8000_0000));
        assert_eq!(st[3][0], m.i32(2.0f32.powi(-24).to_bits()));
        assert_eq!(st[3][1], m.i32(f32::INFINITY.to_bits()));
        assert!(matches!(st[4][0], V::Inst(_)), "NaN legacyF16ToF32 stays unfolded");
        m.write();
    }

    #[test]
    fn non_negative_and_bounded_cover_sdiv_sqrt_and_fmax() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let uty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(uty);
        let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
        let bty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bty);
        let binary = m.function("dx.op.binary.f32", bty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let one = m.i32(1);
        let u = m.call(b, reads, vec![one, one]);
        let f_dyn = m.cast(b, Cast::Bitcast, u, f32t);
        let f_u = m.cast(b, Cast::UiToFp, u, f32t);
        let f_s = m.cast(b, Cast::SiToFp, u, f32t);
        let k_zero = m.f32(0.0f32.to_bits());
        let k_neg = m.f32((-1.0f32).to_bits());
        let k_three = m.f32(3.0f32.to_bits());
        let k_tiny = m.f32(1e-40f32.to_bits());
        let (op_abs, op_sat, op_sqrt, op_fmax) = (m.i32(6), m.i32(7), m.i32(24), m.i32(35));

        let sq = m.bin(b, Bin::Mul, f_s, f_s);
        let sat = m.call(b, unary, vec![op_sat, f_dyn]);
        let abs_dyn = m.call(b, unary, vec![op_abs, f_dyn]);
        let div_ok = m.bin(b, Bin::SDiv, f_u, k_three);
        let div_zero = m.bin(b, Bin::SDiv, f_u, k_zero);
        let div_tiny = m.bin(b, Bin::SDiv, f_u, k_tiny);
        let div_zero_sub = m.bin(b, Bin::SDiv, k_zero, k_tiny);
        let k_min_pos = m.f32(f32::MIN_POSITIVE.to_bits());
        let div_min_pos = m.bin(b, Bin::SDiv, k_zero, k_min_pos);
        let sqrt_ok = m.call(b, unary, vec![op_sqrt, div_ok]);
        let sqrt_signed = m.call(b, unary, vec![op_sqrt, f_s]);
        let max_zero = m.call(b, binary, vec![op_fmax, f_dyn, k_zero]);
        let max_abs_neg = m.call(b, binary, vec![op_fmax, abs_dyn, k_neg]);
        m.terminate(b, Term::Ret);

        assert!(m.non_negative(f_u, 8));
        assert!(!m.non_negative(f_s, 8));
        assert!(m.non_negative(sq, 8));
        assert!(m.non_negative(sat, 8));
        assert!(m.non_negative(max_zero, 8));
        // `abs(f_dyn)` may be NaN, so `FMax(abs(f_dyn), -1.0)` can return -1.0.
        assert!(!m.non_negative(max_abs_neg, 8));
        assert!(!m.non_negative(div_tiny, 8), "subnormal divisor flushes to 0 under FTZ");
        assert!(m.bounded(div_ok, 12).is_some());
        assert!(m.bounded(div_zero, 12).is_none());
        assert!(m.bounded(div_tiny, 12).is_none(), "tiny divisor can overflow to Inf");
        assert!(
            m.bounded(div_zero_sub, 12).is_none(),
            "0.0 / subnormal becomes 0.0 / 0.0 = NaN under GPU FTZ"
        );
        assert!(
            m.bounded(div_min_pos, 12).is_some(),
            "normal f32::MIN_POSITIVE divisor does not flush under FTZ"
        );
        assert!(m.bounded(sqrt_ok, 12).is_some());
        assert!(m.bounded(sqrt_signed, 12).is_none(), "sqrt of negative yields NaN");
    }

    #[test]
    fn known_max_u32_handles_arithmetic_thread_ids_and_rejects_overflow() {
        let mut m = Module::default();
        m.threads = Some([8, 4, 2]); // 64 threads total
        let (void, i32t) = (m.void(), m.int(32));
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let flat_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(flat_ty);
        let flat_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            flat_ty,
            Some(Attr::ReadNone),
            false,
        );
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function(
            "dx.op.threadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (k0, k1, k2, k4, k40, k95, k96) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(4),
            m.i32(40),
            m.i32(95),
            m.i32(96),
        );
        let dyn_x = m.call(b, reads, vec![k0, k1]);
        let flat = m.call(b, flat_fn, vec![k96]);
        let tid_x = m.call(b, tid_fn, vec![k95, k0]);
        let tid_y = m.call(b, tid_fn, vec![k95, k1]);
        let flat_shl = m.bin(b, Bin::Shl, flat, k2); // <= 63 << 2 = 252
        let flat_off = m.bin(b, Bin::Add, flat_shl, k4); // <= 256
        let (k_wrap, k28, k3ff, k24, k500) = (
            m.i32(u32::MAX - 10),
            m.i32(28),
            m.i32(0x3FF),
            m.i32(24),
            m.i32(500),
        );
        let wrap_add = m.bin(b, Bin::Add, flat_shl, k_wrap);
        let wrap_shl = m.bin(b, Bin::Shl, flat, k28); // 63 << 28 overflows u32
        let masked = m.bin(b, Bin::And, dyn_x, k3ff);
        let shifted = m.bin(b, Bin::LShr, dyn_x, k24);
        let clamped = m.call(b, bin_fn, vec![k40, dyn_x, k500]);
        let bit = m.cmp(b, pred::EQ, dyn_x, k0);
        let zext_bit = m.cast(b, Cast::ZExt, bit, i32t);
        let sel = m.select(b, bit, tid_x, tid_y);
        m.terminate(b, Term::Ret);

        assert_eq!(m.known_max_u32(flat, 8), Some(63));
        assert_eq!(m.known_max_u32(tid_x, 8), Some(7));
        assert_eq!(m.known_max_u32(tid_y, 8), Some(3));
        assert_eq!(m.known_max_u32(flat_shl, 8), Some(252));
        assert_eq!(m.known_max_u32(flat_off, 8), Some(256));
        assert_eq!(m.known_max_u32(wrap_add, 8), None, "wrapping add must not bound");
        assert_eq!(m.known_max_u32(wrap_shl, 8), None, "wrapping shl must not bound");
        assert_eq!(m.known_max_u32(masked, 8), Some(0x3FF));
        assert_eq!(m.known_max_u32(shifted, 8), Some(0xFF));
        assert_eq!(m.known_max_u32(clamped, 8), Some(500));
        assert_eq!(m.known_max_u32(zext_bit, 8), Some(1));
        assert_eq!(m.known_max_u32(sel, 8), Some(7));
    }

    #[test]
    fn licm_hoists_uniform_handles_cbuffer_and_srv_loads_but_keeps_nonuniform_and_uav_in_loop() {
        let mut m = Module::default();
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
        m.ptr(cb_ty);
        let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t]);
        m.ptr(raw_ty);
        let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let store_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(store_ty);
        let sink = m.function("dx.op.storeOutput.i32", store_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let pre = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();

        let (k0, k1, k4, k59, k139, k216, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(59),
            m.i32(139),
            m.i32(216),
            m.i32(218),
        );
        let (no, yes) = (m.bool(false), m.bool(true));
        let (k11, k_uav_prop, k13, k7) = (m.i32(11), m.i32(0x500b), m.i32(13), m.i32(7));
        let srv_props = m.aggregate(props, &[k11, k0]);
        let uav_props = m.aggregate(props, &[k_uav_prop, k0]); // coherent UAV
        let cbv_props = m.aggregate(props, &[k13, k0]);

        m.terminate(pre, Term::Br(head));

        let iv = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        // Uniform handles + cbuffer + read-only SRV load -> must hoist to `pre`.
        let h_srv = m.call(head, heap_fn, vec![k218, k1, no, no]);
        let a_srv = m.call(head, ann_fn, vec![k216, h_srv, srv_props]);
        let r_srv = m.call(head, raw_fn, vec![k139, a_srv, k0, k4]);
        let v_srv = m.extract(head, r_srv, 0);

        let h_cbv = m.call(head, heap_fn, vec![k218, k4, no, no]);
        let a_cbv = m.call(head, ann_fn, vec![k216, h_cbv, cbv_props]);
        let r_cbv = m.call(head, cb_fn, vec![k59, a_cbv, k0]);
        let v_cbv = m.extract(head, r_cbv, 0);

        // Non-uniform handle -> MUST remain in `head`.
        let h_nu = m.call(head, heap_fn, vec![k218, k1, no, yes]);
        let a_nu = m.call(head, ann_fn, vec![k216, h_nu, srv_props]);
        let r_nu = m.call(head, raw_fn, vec![k139, a_nu, iv, k4]);
        let v_nu = m.extract(head, r_nu, 0);

        // Coherent UAV load -> MUST remain in `head` (could be a cross-group spin-wait).
        let h_uav = m.call(head, heap_fn, vec![k218, k7, no, no]);
        let a_uav = m.call(head, ann_fn, vec![k216, h_uav, uav_props]);
        let r_uav = m.call(head, raw_fn, vec![k139, a_uav, k0, k4]);
        let v_uav = m.extract(head, r_uav, 0);

        let sum1 = m.bin(head, Bin::Add, acc, v_srv);
        let sum2 = m.bin(head, Bin::Add, sum1, v_cbv);
        let sum3 = m.bin(head, Bin::Add, sum2, v_nu);
        let sum4 = m.bin(head, Bin::Add, sum3, v_uav);
        let next = m.bin(head, Bin::Add, iv, k1);
        let keep = m.cmp(head, pred::IULT, next, k4);
        m.terminate(head, Term::CondBr(keep, head, exit));
        m.set_phi(iv, vec![(k0, pre), (next, head)]);
        m.set_phi(acc, vec![(k0, pre), (sum4, head)]);

        m.call(exit, sink, vec![k0, sum4]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        let in_blk = |blk: usize, v: V| match v {
            V::Inst(id) => m.blocks[blk].body.contains(&id),
            _ => false,
        };
        assert!(in_blk(pre, h_srv), "uniform SRV handle hoisted to preheader");
        assert!(in_blk(pre, a_srv), "uniform SRV annotateHandle hoisted to preheader");
        assert!(in_blk(pre, r_srv), "read-only SRV rawBufferLoad hoisted to preheader");
        assert!(in_blk(pre, r_cbv), "cbufferLoadLegacy hoisted to preheader");
        assert!(in_blk(head, h_nu), "nonUniform=true handle must stay inside loop");
        assert!(in_blk(head, r_uav), "coherent UAV load must stay inside loop");
        m.write();
    }

    #[test]
    fn dedup_handles_lca_hoists_clamped_sibling_handles_and_annotations() {
        let mut m = Module::default();
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t]);
        m.ptr(raw_ty);
        let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let store_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(store_ty);
        let sink = m.function("dx.op.storeOutput.i32", store_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();

        let (k0, k1, k4, k5, k7, k40, k64, k139, k216, k218, k_lim) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(5),
            m.i32(7),
            m.i32(40),
            m.i32(64),
            m.i32(139),
            m.i32(216),
            m.i32(218),
            m.i32(999_999),
        );
        let (no, yes) = (m.bool(false), m.bool(true));
        let k11 = m.i32(11);
        let srv_props = m.aggregate(props, &[k11, k0]);

        let raw_idx = m.call(entry, reads, vec![k0, k0]);
        let dom_idx = m.call(entry, reads, vec![k0, k1]);
        // Case B (dominated dynamic nonUniform=false): in entry AND in left -> CSEs to 1!
        let h_dom_e = m.call(entry, heap_fn, vec![k218, dom_idx, no, no]);
        let a_dom_e = m.call(entry, ann_fn, vec![k216, h_dom_e, srv_props]);
        let r_dom_e = m.call(entry, raw_fn, vec![k139, a_dom_e, k0, k4]);
        let v_dom_e = m.extract(entry, r_dom_e, 0);

        let cond = m.cmp(entry, pred::NE, raw_idx, k0);
        m.terminate(entry, Term::CondBr(cond, left, right));

        // Case A (Soundness Fix #0b): dynamic nonUniform=false across sibling branches
        // MUST NOT hoist to non-member LCA `entry` (stays 2!).
        let c1 = m.call(left, bin_fn, vec![k40, raw_idx, k_lim]);
        let h1 = m.call(left, heap_fn, vec![k218, c1, no, no]);
        let a1 = m.call(left, ann_fn, vec![k216, h1, srv_props]);
        let r1 = m.call(left, raw_fn, vec![k139, a1, k0, k4]);
        let v1 = m.extract(left, r1, 0);

        // Case B duplicate inside `left` (dominated by `h_dom_e` in `entry`).
        let h_dom_l = m.call(left, heap_fn, vec![k218, dom_idx, no, no]);
        let a_dom_l = m.call(left, ann_fn, vec![k216, h_dom_l, srv_props]);
        let r_dom_l = m.call(left, raw_fn, vec![k139, a_dom_l, k4, k4]);
        let v_dom_l = m.extract(left, r_dom_l, 0);

        // Case C (constant nonUniform=false across siblings): safe to hoist to `entry` (1!).
        let hc1 = m.call(left, heap_fn, vec![k218, k7, no, no]);
        let ac1 = m.call(left, ann_fn, vec![k216, hc1, srv_props]);
        let rc1 = m.call(left, raw_fn, vec![k139, ac1, k0, k4]);
        let vc1 = m.extract(left, rc1, 0);

        // Case D (Fix #6: dynamic nonUniform=true with depth-3 index chain):
        // UMin(LShr(Add(raw_idx, 64), 5), lim) -> hoists & reconstructs at `entry` (1!).
        let d1_add = m.bin(left, Bin::Add, raw_idx, k64);
        let d1_shr = m.bin(left, Bin::LShr, d1_add, k5);
        let d1_cl = m.call(left, bin_fn, vec![k40, d1_shr, k_lim]);
        let hnu1 = m.call(left, heap_fn, vec![k218, d1_cl, no, yes]);
        let anu1 = m.call(left, ann_fn, vec![k216, hnu1, srv_props]);
        let rnu1 = m.call(left, raw_fn, vec![k139, anu1, k0, k4]);
        let vnu1 = m.extract(left, rnu1, 0);

        let ls1 = m.bin(left, Bin::Add, v1, v_dom_l);
        let ls2 = m.bin(left, Bin::Add, vc1, vnu1);
        let lsum = m.bin(left, Bin::Add, ls1, ls2);
        m.terminate(left, Term::Br(join));

        // Right sibling counterparts for Cases A, C, D:
        let c2 = m.call(right, bin_fn, vec![k40, raw_idx, k_lim]);
        let h2 = m.call(right, heap_fn, vec![k218, c2, no, no]);
        let a2 = m.call(right, ann_fn, vec![k216, h2, srv_props]);
        let r2 = m.call(right, raw_fn, vec![k139, a2, k4, k4]);
        let v2 = m.extract(right, r2, 0);

        let hc2 = m.call(right, heap_fn, vec![k218, k7, no, no]);
        let ac2 = m.call(right, ann_fn, vec![k216, hc2, srv_props]);
        let rc2 = m.call(right, raw_fn, vec![k139, ac2, k4, k4]);
        let vc2 = m.extract(right, rc2, 0);

        let d2_add = m.bin(right, Bin::Add, raw_idx, k64);
        let d2_shr = m.bin(right, Bin::LShr, d2_add, k5);
        let d2_cl = m.call(right, bin_fn, vec![k40, d2_shr, k_lim]);
        let hnu2 = m.call(right, heap_fn, vec![k218, d2_cl, no, yes]);
        let anu2 = m.call(right, ann_fn, vec![k216, hnu2, srv_props]);
        let rnu2 = m.call(right, raw_fn, vec![k139, anu2, k4, k4]);
        let vnu2 = m.extract(right, rnu2, 0);

        let rs1 = m.bin(right, Bin::Add, v2, vc2);
        let rsum = m.bin(right, Bin::Add, rs1, vnu2);
        m.terminate(right, Term::Br(join));

        let out = m.phi(join, i32t);
        m.set_phi(out, vec![(lsum, left), (rsum, right)]);
        let final_out = m.bin(join, Bin::Add, out, v_dom_e);
        m.call(join, sink, vec![k0, final_out]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        let count_calls_in = |blk: usize, name: &str| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, _) if m.funcs[*f as usize].name == name
                    )
                })
                .count()
        };
        let count_calls = |name: &str| -> usize {
            (0..m.blocks.len()).map(|b| count_calls_in(b, name)).sum()
        };
        // Expected handles:
        // - entry: 3 (Case B dominated `dom_idx`, Case C hoisted const `7`, Case D hoisted depth-3 `nonUniform=true`)
        // - left: 1 (Case A dynamic `nonUniform=false` NOT hoisted!)
        // - right: 1 (Case A dynamic `nonUniform=false` NOT hoisted!)
        // Total = 5 (down from 8!).
        assert_eq!(
            count_calls_in(entry, "dx.op.createHandleFromHeap"),
            3,
            "entry should hold dominated nonUniform=false + hoisted const nonUniform=false + hoisted nonUniform=true"
        );
        assert_eq!(
            count_calls_in(left, "dx.op.createHandleFromHeap"),
            1,
            "left must keep its dynamic nonUniform=false handle (Soundness Fix #0b)"
        );
        assert_eq!(
            count_calls_in(right, "dx.op.createHandleFromHeap"),
            1,
            "right must keep its dynamic nonUniform=false handle (Soundness Fix #0b)"
        );
        assert_eq!(count_calls("dx.op.annotateHandle"), 5, "annotations match handles 1:1");
        assert_eq!(
            count_calls_in(entry, "dx.op.binary.i32"),
            1,
            "depth-3 nonUniform=true UMin clamp reconstructed once in entry"
        );
        m.write();
    }

    #[test]
    fn legacy_mul_post_opt_and_nonzero_finite_are_bit_exact() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let uty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(uty);
        let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
        let bty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bty);
        let binary = m.function("dx.op.binary.f32", bty, Some(Attr::ReadNone), false);
        let wty = m.func_ty(void, vec![i32t, f32t]);
        m.ptr(wty);
        let sink = m.function("dx.op.storeOutput.f32", wty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (k0, k1, op_exp, op_rsqrt, op_fmax, op_fmin) = (
            m.i32(0),
            m.i32(1),
            m.i32(21),
            m.i32(25),
            m.i32(35),
            m.i32(36),
        );
        let raw_a = m.call(b, reads, vec![k0, k0]);
        let raw_b = m.call(b, reads, vec![k0, k1]);
        let dyn_a = m.cast(b, Cast::Bitcast, raw_a, f32t);
        let dyn_b = m.cast(b, Cast::Bitcast, raw_b, f32t);
        let f_u = m.cast(b, Cast::UiToFp, raw_a, f32t);
        let k_zero = m.f32(0.0f32.to_bits());
        let k_eps = m.f32(1e-5f32.to_bits());
        let k_sub = m.f32(1e-40f32.to_bits());
        let k_inf = m.f32(f32::INFINITY.to_bits());
        let k_nan = m.f32(f32::NAN.to_bits());

        // Nonzero-finite derivations:
        let k_four = m.f32(4.0f32.to_bits());
        let add_pos = m.bin(b, Bin::Add, f_u, k_eps); // finite >= 1e-5
        let clamped_small = m.call(b, binary, vec![op_fmin, f_u, k_four]); // [0, 4]
        let exp_small = m.call(b, unary, vec![op_exp, clamped_small]); // [1, 16]
        let dot_safe = m.call(b, binary, vec![op_fmax, f_u, k_eps]); // bounded & >= 1e-5
        let rsqrt_safe = m.call(b, unary, vec![op_rsqrt, dot_safe]); // nonzero_finite!
        // Unsafe derivations:
        let fmin_dyn = m.call(b, binary, vec![op_fmin, dyn_a, k_four]); // dyn_a could be -Inf!
        let dyn_sq = m.bin(b, Bin::Mul, dyn_a, dyn_a);
        let fmin_nonneg = m.call(b, binary, vec![op_fmin, dyn_sq, k_four]);

        assert!(m.nonzero_finite(add_pos, 8));
        assert!(m.nonzero_finite(exp_small, 8));
        assert!(m.nonzero_finite(rsqrt_safe, 8));
        assert!(m.bounded(fmin_nonneg, 8).is_some());
        assert!(m.bounded(fmin_dyn, 8).is_none(), "FMin(-Inf, 4.0) = -Inf is not bounded");
        assert!(!m.nonzero_finite(k_zero, 8));
        assert!(!m.nonzero_finite(k_sub, 8), "subnormal flushes to 0 under FTZ");
        assert!(!m.nonzero_finite(k_inf, 8));
        assert!(!m.nonzero_finite(k_nan, 8));

        // Emit `legacy_mul` select patterns and verify post-opt folding:
        let emit_legacy = |m: &mut Module, x: V, y: V| {
            let prod = m.bin(b, Bin::Mul, x, y);
            let xz = m.cmp(b, pred::OEQ, x, k_zero);
            let yz = m.cmp(b, pred::OEQ, y, k_zero);
            let anyz = m.bin(b, Bin::Or, xz, yz);
            m.select(b, anyz, k_zero, prod)
        };
        // 1. `rsqrt_safe * dyn_b`: `rsqrt_safe` is nonzero_finite -> folds completely to FMul!
        let lm_fold = emit_legacy(&mut m, rsqrt_safe, dyn_b);
        // 2. `fmin_nonneg * dyn_b`: `fmin_nonneg` is bounded (can be 0) -> trims to single OEQ(fmin_nonneg, 0)!
        let lm_trim = emit_legacy(&mut m, fmin_nonneg, dyn_b);
        // 3. `dyn_a * k_sub`: subnormal is NOT nonzero_finite and dyn_a is unbounded -> MUST keep select!
        let lm_sub = emit_legacy(&mut m, dyn_a, k_sub);

        let k2 = m.i32(2);
        m.call(b, sink, vec![k0, lm_fold]);
        m.call(b, sink, vec![k1, lm_trim]);
        m.call(b, sink, vec![k2, lm_sub]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);

        let sink_args: Vec<V> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.storeOutput.f32" => {
                    Some(args[1])
                }
                _ => None,
            })
            .collect();
        // 1. Folded directly to `Op::Bin(Bin::Mul, ..)` (no Select!)
        assert!(
            matches!(sink_args[0], V::Inst(id) if matches!(m.insts[id as usize].op, Op::Bin(Bin::Mul, ..))),
            "nonzero_finite legacy_mul should fold to plain FMul"
        );
        // 2. Trimmed to single `OEQ` condition (no `Or`!)
        assert!(
            matches!(
                sink_args[1],
                V::Inst(id) if matches!(
                    m.insts[id as usize].op,
                    Op::Select(V::Inst(ci), ..) if matches!(m.insts[ci as usize].op, Op::Cmp(pred::OEQ, ..))
                )
            ),
            "one-side-bounded legacy_mul should drop Or and check only bounded factor"
        );
        // 3. Subnormal factor MUST still keep its Select guard!
        assert!(
            matches!(sink_args[2], V::Inst(id) if matches!(m.insts[id as usize].op, Op::Select(..))),
            "subnormal factor must NOT fold legacy_mul"
        );
        m.write();
    }

    #[test]
    fn bitcast_select_push_through_and_one_hop_guard_select_fold() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let wty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(wty);
        let sink = m.function("dx.op.storeOutput.i32", wty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![k0, k0]);
        let y = m.call(b, reads, vec![k0, k1]);
        let old = m.call(b, reads, vec![k0, k2]);
        let g = m.cmp(b, pred::NE, x, k0);

        // 1. `bitcast(select(g, bitcast(f1), bitcast(f2)))` -> `select(g, f1, f2)`
        let f1 = m.cast(b, Cast::UiToFp, x, f32t);
        let f2 = m.cast(b, Cast::UiToFp, y, f32t);
        let i1 = m.cast(b, Cast::Bitcast, f1, i32t);
        let i2 = m.cast(b, Cast::Bitcast, f2, i32t);
        let isel = m.select(b, g, i1, i2);
        let fsel = m.cast(b, Cast::Bitcast, isel, f32t);
        let out_f = m.cast(b, Cast::Bitcast, fsel, i32t);

        // 2. 1-hop same-condition guard select:
        //    v1 = select(g, x, old); v2 = add(v1, k1); v3 = select(g, v2, old)
        //    -> `v2` rewrites to `add(x, k1)` and `v1` becomes dead!
        let v1 = m.select(b, g, x, old);
        let v2 = m.bin(b, Bin::Add, v1, k1);
        let v3 = m.select(b, g, v2, old);

        m.call(b, sink, vec![k0, out_f]);
        m.call(b, sink, vec![k1, v3]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);

        // `v1` should be completely dead; only 2 selects remain (`fsel` pushed & `v3`).
        let sel_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(sel_count, 2, "inner guard select v1 should be eliminated");
        let add_uses_x = m.blocks[b].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::Add, a, _) if a == x)
        });
        assert!(add_uses_x, "1-hop guard select should rewrite add(select(g, x, old), 1) to add(x, 1)");
        m.write();
    }

    #[test]
    fn unary_bits_const_fold_umin_elision_and_lshr_shl_folds() {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let ub_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(ub_ty);
        let ub_fn = m.function("dx.op.unaryBits.i32", ub_ty, Some(Attr::ReadNone), false);
        let u_fn = m.function("dx.op.unary.i32", ub_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let wty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(wty);
        let sink = m.function("dx.op.storeOutput.i32", wty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (k0, k40) = (m.i32(0), m.i32(40));
        let dyn_x = m.call(b, reads, vec![k0, k0]);

        // unary/unaryBits const folds: Bfrev(30 via unary.i32), Countbits(31), FirstbitLo(32), FirstbitHi(33), FirstbitSHi(34)
        let (k30, k31, k32, k33, k34) = (m.i32(30), m.i32(31), m.i32(32), m.i32(33), m.i32(34));
        let (v_bfrev, v_cnt, v_flo, v_fhi, v_fshi_neg, v_fshi_zero) = (
            m.i32(0x8000_0001),
            m.i32(0x00FF_000F),
            m.i32(0x0000_0010),
            m.i32(0x0000_0001),
            m.i32(0xFFFF_FFFE),
            m.i32(0),
        );
        let bfrev = m.call(b, u_fn, vec![k30, v_bfrev]);
        let cnt = m.call(b, ub_fn, vec![k31, v_cnt]);
        let flo = m.call(b, ub_fn, vec![k32, v_flo]);
        let fhi = m.call(b, ub_fn, vec![k33, v_fhi]);
        let fshi_neg = m.call(b, ub_fn, vec![k34, v_fshi_neg]);
        let fshi_zero = m.call(b, ub_fn, vec![k34, v_fshi_zero]);

        // UMin elision when bounded by And(x, 0xFFFF) <= 999999
        let (k_ffff, k_999999, k100, k50, k8, k4, k_0ff0) = (
            m.i32(0xFFFF),
            m.i32(999_999),
            m.i32(100),
            m.i32(50),
            m.i32(8),
            m.i32(4),
            m.i32(0x0FF0),
        );
        let bounded = m.bin(b, Bin::And, dyn_x, k_ffff);
        let umin_elided = m.call(b, bin_fn, vec![k40, bounded, k_999999]);

        // Nested UMin(UMin(x, 100), 50) -> UMin(x, 50)
        let umin1 = m.call(b, bin_fn, vec![k40, dyn_x, k100]);
        let umin2 = m.call(b, bin_fn, vec![k40, umin1, k50]);

        // LShr(Shl(x, 8), 8) -> And(x, 0x00FF_FFFF)
        let shl8 = m.bin(b, Bin::Shl, dyn_x, k8);
        let shr8 = m.bin(b, Bin::LShr, shl8, k8);

        // LShr(And(Shl(x, 4), 0x0000_0FF0), 4) -> And(x, 0xFF)
        let shl4 = m.bin(b, Bin::Shl, dyn_x, k4);
        let and4 = m.bin(b, Bin::And, shl4, k_0ff0);
        let shr4 = m.bin(b, Bin::LShr, and4, k4);

        for (idx, val) in [
            bfrev, cnt, flo, fhi, fshi_neg, fshi_zero, umin_elided, umin2, shr8, shr4,
        ]
        .into_iter()
        .enumerate()
        {
            let k_idx = m.i32(idx as u32);
            m.call(b, sink, vec![k_idx, val]);
        }
        m.terminate(b, Term::Ret);

        m.optimise(ALL);

        let vals: Vec<V> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.storeOutput.i32" => {
                    Some(args[1])
                }
                _ => None,
            })
            .collect();
        assert_eq!(vals[0], m.i32(0x8000_0001u32.reverse_bits()));
        assert_eq!(vals[1], m.i32(12));
        assert_eq!(vals[2], m.i32(4));
        assert_eq!(vals[3], m.i32(31));
        assert_eq!(vals[4], m.i32(31));
        assert_eq!(vals[5], m.i32(u32::MAX));
        assert_eq!(vals[6], bounded, "UMin(And(x, 0xFFFF), 999999) elided");
        assert!(
            matches!(
                vals[7],
                V::Inst(id) if matches!(
                    &m.insts[id as usize].op,
                    Op::Call(_, args) if args[1] == dyn_x && m.int_k(args[2]) == Some((32, 50))
                )
            ),
            "nested UMin collapsed directly to UMin(dyn_x, 50)"
        );
        assert!(
            matches!(
                vals[8],
                V::Inst(id) if matches!(
                    m.insts[id as usize].op,
                    Op::Bin(Bin::And, a, mask_v) if a == dyn_x && m.int_k(mask_v) == Some((32, 0x00FF_FFFF))
                )
            ),
            "LShr(Shl(x, 8), 8) folded to And(x, 0x00FF_FFFF)"
        );
        assert!(
            matches!(
                vals[9],
                V::Inst(id) if matches!(
                    m.insts[id as usize].op,
                    Op::Bin(Bin::And, a, mask_v) if a == dyn_x && m.int_k(mask_v) == Some((32, 0xFF))
                )
            ),
            "LShr(And(Shl(x, 4), 0x0FF0), 4) folded to And(x, 0xFF)"
        );
        m.write();
    }

    /// Soundness Fix #0a + W6B-R1: LICM hoists loop-invariant pure ALU, provably
    /// wave-uniform `createHandleFromHeap(false)`, `annotateHandle`, and
    /// `getDimensions` (`TXQ`) out of conditional loop blocks (`!in_head`) into a
    /// `dedicated_preheader`, while keeping divergent `createHandleFromHeap(false)`,
    /// `cbufferLoadLegacy`, and `rawBufferLoad` gated on `in_head` and blocking
    /// ALL of them when `!dedicated_preheader`.
    #[test]
    fn licm_soundness_rejects_conditional_and_non_dedicated_preheader_hoists() {
        // Part 1: dedicated preheader, conditional block inside loop (`!in_head`).
        let mut m = Module::default();
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let dim_ret = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);

        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
        m.ptr(cb_ty);
        let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t]);
        m.ptr(raw_ty);
        let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let dim_ty = m.func_ty(dim_ret, vec![i32t, handle, i32t]);
        m.ptr(dim_ty);
        let dim_fn = m.function("dx.op.getDimensions", dim_ty, Some(Attr::ReadOnly), false);
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let lane_reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let store_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(store_ty);
        let sink = m.function("dx.op.storeOutput.i32", store_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let pre = m.new_block();
        let head = m.new_block();
        let cond_blk = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();

        let (k0, k1, k2, k4, k59, k72, k139, k216, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(4),
            m.i32(59),
            m.i32(72),
            m.i32(139),
            m.i32(216),
            m.i32(218),
        );
        let no = m.bool(false);
        let (k11, k13) = (m.i32(11), m.i32(13));
        let srv_props = m.aggregate(props, &[k11, k0]);
        let cbv_props = m.aggregate(props, &[k13, k0]);

        // Preheader provides a uniform dynamic index (from CBV), a divergent per-lane
        // index (from `bufferLoad`), and a pre-existing SRV handle.
        let h_pre_cb = m.call(pre, heap_fn, vec![k218, k0, no, no]);
        let a_pre_cb = m.call(pre, ann_fn, vec![k216, h_pre_cb, cbv_props]);
        let r_pre = m.call(pre, cb_fn, vec![k59, a_pre_cb, k0]);
        let dyn_idx = m.extract(pre, r_pre, 0);
        let div_idx = m.call(pre, lane_reads, vec![k0, k1]);
        let h_pre_srv = m.call(pre, heap_fn, vec![k218, k1, no, no]);
        let a_pre_srv = m.call(pre, ann_fn, vec![k216, h_pre_srv, srv_props]);
        m.terminate(pre, Term::Br(head));

        let iv = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let take_cond = m.cmp(head, pred::NE, iv, k0);
        m.terminate(head, Term::CondBr(take_cond, cond_blk, latch));

        // Inside conditional block (`!in_head`):
        // - Pure ALU `dyn_idx + 2` CAN hoist to `pre`.
        // - Uniform `createHandleFromHeap(false)` + `annotateHandle` + `getDimensions` CAN hoist to `pre`.
        // - Divergent `createHandleFromHeap(false, div_idx)` MUST NOT hoist (Lucia flicker safety!).
        // - `cbufferLoadLegacy` / `rawBufferLoad` MUST NOT hoist out of `!in_head`!
        let pure_alu = m.bin(cond_blk, Bin::Add, dyn_idx, k2);
        let h_cond = m.call(cond_blk, heap_fn, vec![k218, dyn_idx, no, no]);
        let a_cond = m.call(cond_blk, ann_fn, vec![k216, h_cond, srv_props]);
        let h_div_cond = m.call(cond_blk, heap_fn, vec![k218, div_idx, no, no]);
        let a_div_cond = m.call(cond_blk, ann_fn, vec![k216, h_div_cond, srv_props]);
        let d_cond = m.call(cond_blk, dim_fn, vec![k72, a_pre_srv, k0]);
        let d_val = m.extract(cond_blk, d_cond, 0);
        let cb_cond = m.call(cond_blk, cb_fn, vec![k59, a_pre_cb, dyn_idx]);
        let cb_val = m.extract(cond_blk, cb_cond, 0);
        let r_cond = m.call(cond_blk, raw_fn, vec![k139, a_cond, k0, k4]);
        let r_val = m.extract(cond_blk, r_cond, 0);
        let r_div = m.call(cond_blk, raw_fn, vec![k139, a_div_cond, k0, k4]);
        let r_div_val = m.extract(cond_blk, r_div, 0);
        let s1 = m.bin(cond_blk, Bin::Add, pure_alu, d_val);
        let s2 = m.bin(cond_blk, Bin::Add, cb_val, r_val);
        let s3 = m.bin(cond_blk, Bin::Add, s1, s2);
        let cond_sum = m.bin(cond_blk, Bin::Add, s3, r_div_val);
        m.terminate(cond_blk, Term::Br(latch));

        let step = m.phi(latch, i32t);
        m.set_phi(step, vec![(k0, head), (cond_sum, cond_blk)]);
        let next_acc = m.bin(latch, Bin::Add, acc, step);
        let next_iv = m.bin(latch, Bin::Add, iv, k1);
        let keep = m.cmp(latch, pred::IULT, next_iv, k4);
        m.terminate(latch, Term::CondBr(keep, head, exit));
        m.set_phi(iv, vec![(k0, pre), (next_iv, latch)]);
        m.set_phi(acc, vec![(k0, pre), (next_acc, latch)]);

        m.call(exit, sink, vec![k0, next_acc]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        let in_blk = |m: &Module, blk: usize, v: V| match v {
            V::Inst(id) => m.blocks[blk].body.contains(&id),
            _ => false,
        };
        assert!(in_blk(&m, pre, pure_alu), "pure ALU should hoist out of conditional block");
        assert!(
            in_blk(&m, pre, h_cond),
            "uniform createHandleFromHeap(false) should hoist to dedicated preheader"
        );
        assert!(
            in_blk(&m, pre, a_cond),
            "annotateHandle on hoisted handle should hoist to dedicated preheader"
        );
        assert!(
            in_blk(&m, pre, d_cond),
            "getDimensions on loop-invariant handle should hoist to dedicated preheader"
        );
        assert!(
            in_blk(&m, cond_blk, h_div_cond),
            "divergent createHandleFromHeap(false) must NOT hoist out of !in_head"
        );
        assert!(
            in_blk(&m, cond_blk, a_div_cond),
            "annotateHandle on non-hoisted divergent handle must stay in cond_blk"
        );
        assert!(in_blk(&m, cond_blk, cb_cond), "cbufferLoadLegacy must NOT hoist out of !in_head");
        assert!(in_blk(&m, cond_blk, r_cond), "rawBufferLoad must NOT hoist out of !in_head");
        m.write();

        // Part 2: non-dedicated preheader (`entry` branches conditionally to `head` OR `exit`).
        let mut m2 = Module::default();
        let (void, i1t, i32t) = (m2.void(), m2.int(1), m2.int(32));
        let handle = m2.named_struct("dx.types.Handle", vec![i32t]);
        let props = m2.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m2.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let heap_ty = m2.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m2.ptr(heap_ty);
        let heap_fn = m2.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m2.func_ty(handle, vec![i32t, handle, props]);
        m2.ptr(ann_ty);
        let ann_fn = m2.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m2.func_ty(res_ret, vec![i32t, handle, i32t, i32t]);
        m2.ptr(raw_ty);
        let raw_fn = m2.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let rty = m2.func_ty(i32t, vec![i32t, i32t]);
        m2.ptr(rty);
        let reads = m2.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let store_ty = m2.func_ty(void, vec![i32t, i32t]);
        m2.ptr(store_ty);
        let sink = m2.function("dx.op.storeOutput.i32", store_ty, Some(Attr::NoUnwind), false);
        let main_ty = m2.func_ty(void, vec![]);
        m2.ptr(main_ty);
        m2.function("main", main_ty, None, true);

        let entry = m2.new_block();
        let head = m2.new_block();
        let exit = m2.new_block();
        let (k0, k1, k4, k11, k139, k216, k218) = (
            m2.i32(0),
            m2.i32(1),
            m2.i32(4),
            m2.i32(11),
            m2.i32(139),
            m2.i32(216),
            m2.i32(218),
        );
        let no = m2.bool(false);
        let srv_props = m2.aggregate(props, &[k11, k0]);

        let dyn_x = m2.call(entry, reads, vec![k0, k0]);
        let enter_loop = m2.cmp(entry, pred::NE, dyn_x, k0);
        // `entry` is NOT a dedicated preheader (it has CondBr to head/exit)!
        m2.terminate(entry, Term::CondBr(enter_loop, head, exit));

        let iv = m2.phi(head, i32t);
        let acc = m2.phi(head, i32t);
        let h_loop = m2.call(head, heap_fn, vec![k218, dyn_x, no, no]);
        let a_loop = m2.call(head, ann_fn, vec![k216, h_loop, srv_props]);
        let r_loop = m2.call(head, raw_fn, vec![k139, a_loop, k0, k4]);
        let v_loop = m2.extract(head, r_loop, 0);
        let next_acc = m2.bin(head, Bin::Add, acc, v_loop);
        let next_iv = m2.bin(head, Bin::Add, iv, k1);
        let keep = m2.cmp(head, pred::IULT, next_iv, k4);
        m2.terminate(head, Term::CondBr(keep, head, exit));
        m2.set_phi(iv, vec![(k0, entry), (next_iv, head)]);
        m2.set_phi(acc, vec![(k0, entry), (next_acc, head)]);

        let out = m2.phi(exit, i32t);
        m2.set_phi(out, vec![(k0, entry), (next_acc, head)]);
        m2.call(exit, sink, vec![k0, out]);
        m2.terminate(exit, Term::Ret);

        m2.optimise(ALL);

        assert!(
            in_blk(&m2, head, h_loop),
            "createHandleFromHeap must NOT hoist into non-dedicated preheader"
        );
        assert!(
            in_blk(&m2, head, r_loop),
            "rawBufferLoad must NOT hoist into non-dedicated preheader"
        );
        m2.write();
    }

    /// Fix #2B: `elim_redundant_barriers` removes redundant `barrier(9)`/`barrier(8)`
    /// across pure ALU, RO-SRV reads, and pure diamonds, while preserving barriers
    /// across `@lds` stores/loads/atomics, UAV writes, loop backedges with LDS writes,
    /// and stronger barrier modes (`barrier(11)`).
    #[test]
    fn elim_redundant_barriers_removes_noop_and_keeps_intervening_mem() {
        let mut m = Module::default();
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bar_ty);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t]);
        m.ptr(raw_ty);
        let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let store_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(store_ty);
        let sink = m.function("dx.op.storeOutput.i32", store_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);

        let b0 = m.new_block();
        let b_left = m.new_block();
        let b_right = m.new_block();
        let b_join = m.new_block();

        let (k0, k1, k4, k8, k9, k11, k80, k139, k216, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(8),
            m.i32(9),
            m.i32(11),
            m.i32(80),
            m.i32(139),
            m.i32(216),
            m.i32(218),
        );
        let no = m.bool(false);
        let srv_props = m.aggregate(props, &[k11, k0]);

        let h_srv = m.call(b0, heap_fn, vec![k218, k0, no, no]);
        let a_srv = m.call(b0, ann_fn, vec![k216, h_srv, srv_props]);
        let ptr0 = m.element(b0, lds, k0);
        m.store(b0, ptr0, k1);
        // Barrier #1 (kept: after LDS store)
        m.call(b0, bar_fn, vec![k80, k9]);
        // Only RO-SRV read + pure ALU between barrier #1 and #2:
        let r = m.call(b0, raw_fn, vec![k139, a_srv, k0, k4]);
        let v = m.extract(b0, r, 0);
        // Barrier #2 (REDUNDANT -> removed!)
        m.call(b0, bar_fn, vec![k80, k9]);
        // Barrier #3 (mode 8, REDUNDANT -> removed!)
        m.call(b0, bar_fn, vec![k80, k8]);
        // Barrier #4 (mode 11 has UAV fence bit 2 -> MUST BE KEPT!)
        m.call(b0, bar_fn, vec![k80, k11]);

        let cond = m.cmp(b0, pred::NE, v, k0);
        m.terminate(b0, Term::CondBr(cond, b_left, b_right));

        // Left arm: pure ALU only (clean stays true).
        let vl = m.bin(b_left, Bin::Add, v, k1);
        m.terminate(b_left, Term::Br(b_join));

        // Right arm: loads from `@lds` (dirties clean!).
        let ptr1 = m.element(b_right, lds, k1);
        let vr = m.load(b_right, ptr1);
        m.terminate(b_right, Term::Br(b_join));

        let out = m.phi(b_join, i32t);
        m.set_phi(out, vec![(vl, b_left), (vr, b_right)]);
        // Barrier #5 (KEPT because right arm read LDS!)
        m.call(b_join, bar_fn, vec![k80, k9]);
        // Barrier #6 (REDUNDANT immediately after #5 -> removed!)
        m.call(b_join, bar_fn, vec![k80, k9]);
        m.call(b_join, sink, vec![k0, out]);
        m.terminate(b_join, Term::Ret);

        m.optimise(ALL);

        let bars: Vec<u32> = m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.barrier" => {
                    m.int_k(args[1]).map(|(_, mode)| mode as u32)
                }
                _ => None,
            })
            .collect();
        // Kept: #1 (9), #4 (11), #5 (9). Removed: #2 (9), #3 (8), #6 (9).
        assert_eq!(bars, vec![9, 11, 9], "expected redundant barriers removed and real barriers kept");
        m.write();
    }

    /// Fix #3B: `fold_guard_selects` collapses multi-step `select(g, new, old)` chains
    /// transparently through `Cast::Bitcast` AND multi-use ALU fanout + `CondBr(g, then, else)`
    /// guarded uses, while preserving any select with an unguarded observable use.
    #[test]
    fn fold_guard_selects_eliminates_bitcast_chains_and_guarded_only_uses() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let wty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(wty);
        let sink = m.function("dx.op.storeOutput.i32", wty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let then_b = m.new_block();
        let join = m.new_block();

        let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let x = m.call(entry, reads, vec![k0, k0]);
        let y = m.call(entry, reads, vec![k0, k1]);
        let z = m.call(entry, reads, vec![k0, k3]);
        let old = m.call(entry, reads, vec![k0, k2]);
        let g = m.cmp(entry, pred::NE, x, k0);

        // Chain 1: `s1 = select(g, x, old)` -> `f1 = bitcast(s1)` -> fanout to TWO float ops
        // (`f_add = f1 + f1`, `f_mul = f1 * f1`) -> bitcast back -> `select(g, ..., old)`.
        // Every observable use of `s1` is guarded by `g` -> `s1` MUST collapse!
        let s1 = m.select(entry, g, x, old);
        let f1 = m.cast(entry, Cast::Bitcast, s1, f32t);
        let f_add = m.bin(entry, Bin::Add, f1, f1);
        let f_mul = m.bin(entry, Bin::Mul, f1, f1);
        let f_comb = m.bin(entry, Bin::Add, f_add, f_mul);
        let i_comb = m.cast(entry, Cast::Bitcast, f_comb, i32t);
        let s_out1 = m.select(entry, g, i_comb, old);

        // Chain 2: `s2 = select(g, y, old)` ONLY used inside `then_b` dominated by `CondBr(g, then_b, join)`.
        // `s2` MUST collapse directly to `y`!
        let s2 = m.select(entry, g, y, old);

        // Chain 3 (negative): `s3 = select(g, z, old)` has an UNGUARDED sink in `join` -> MUST STAY!
        let s3 = m.select(entry, g, z, old);

        m.call(entry, sink, vec![k0, s_out1]);
        m.terminate(entry, Term::CondBr(g, then_b, join));

        let s2_plus = m.bin(then_b, Bin::Add, s2, k1);
        m.call(then_b, sink, vec![k1, s2_plus]);
        m.terminate(then_b, Term::Br(join));

        m.call(join, sink, vec![k2, s3]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        let total_selects: usize = m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        // Only `s_out1` (final guarded output) and `s3` (unguarded observable use) should remain!
        assert_eq!(
            total_selects, 2,
            "inner bitcast fanout select `s1` and branch-dominated select `s2` must both collapse"
        );
        let then_uses_y = m.blocks[then_b].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::Add, a, _) if a == y)
        });
        assert!(then_uses_y, "branch-dominated use of s2 must rewrite directly to y");
        m.write();
    }

    /// Fix #4a: `bounded()` memoizes at depth 24, treats `fsub(-0.0, x)` at zero
    /// exponent cost, bounds `Saturate` and non-const clamped `FMin(FMax(dyn, b1), b2)`,
    /// and proves non-expanding loop `Phi`s bounded while rejecting expanding loop `Phi`s.
    #[test]
    fn bounded_memoized_negation_clamped_minmax_and_loop_phi() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let uty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(uty);
        let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
        let bty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bty);
        let binary = m.function("dx.op.binary.f32", bty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let pre = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();

        let (k0, k1, k4) = (m.i32(0), m.i32(1), m.i32(4));
        let (op_sat, op_fmax, op_fmin) = (m.i32(7), m.i32(35), m.i32(36));
        let (f_neg0, f_one, f_two, f_ten) = (
            m.f32(0x8000_0000),
            m.f32(1.0f32.to_bits()),
            m.f32(2.0f32.to_bits()),
            m.f32(10.0f32.to_bits()),
        );

        let raw = m.call(pre, reads, vec![k0, k0]);
        let dyn_f = m.cast(pre, Cast::Bitcast, raw, f32t);
        let sat = m.call(pre, unary, vec![op_sat, dyn_f]); // bounded <= 1.0
        // 20-deep negation chain (`fsub(-0.0, x)`): zero exponent growth + depth 24!
        let mut neg_chain = sat;
        for _ in 0..20 {
            neg_chain = m.bin(pre, Bin::Sub, f_neg0, neg_chain);
        }
        // Clamped dynamic float between two finite (non-constant) bounds `b1` and `b2`.
        let b1 = m.bin(pre, Bin::Mul, sat, f_ten); // bounded <= 10.0
        let b2 = m.bin(pre, Bin::Add, b1, f_one); // bounded <= 11.0
        let clamped_lo = m.call(pre, binary, vec![op_fmax, dyn_f, b1]); // >= b1 (still unbounded above!)
        let clamped_both = m.call(pre, binary, vec![op_fmin, clamped_lo, b2]); // bounded <= 11.0!
        m.terminate(pre, Term::Br(head));

        // Loop header with:
        // 1. Non-expanding f32 Phi (`FMax(phi, sat)`): bounded!
        // 2. Non-expanding i32-bitcast Phi (`select(cond, bitcast(sat), phi_i)`): bounded!
        // 3. Expanding f32 Phi (`phi_add + 1.0`): unbounded -> MUST be `None`!
        // 4. Expanding f32 Phi (`phi_mul * 2.0`): unbounded -> MUST be `None`!
        let iv = m.phi(head, i32t);
        let phi_safe = m.phi(head, f32t);
        let phi_bits = m.phi(head, i32t);
        let phi_add = m.phi(head, f32t);
        let phi_mul = m.phi(head, f32t);

        let next_safe = m.call(head, binary, vec![op_fmax, phi_safe, sat]);
        let sat_bits = m.cast(head, Cast::Bitcast, sat, i32t);
        let cond = m.cmp(head, pred::NE, iv, k0);
        let next_bits = m.select(head, cond, sat_bits, phi_bits);
        let phi_bits_f = m.cast(head, Cast::Bitcast, phi_bits, f32t);
        let next_add = m.bin(head, Bin::Add, phi_add, f_one);
        let next_mul = m.bin(head, Bin::Mul, phi_mul, f_two);
        let next_iv = m.bin(head, Bin::Add, iv, k1);
        let keep = m.cmp(head, pred::IULT, next_iv, k4);
        m.terminate(head, Term::CondBr(keep, head, exit));
        m.set_phi(iv, vec![(k0, pre), (next_iv, head)]);
        m.set_phi(phi_safe, vec![(f_one, pre), (next_safe, head)]);
        m.set_phi(phi_bits, vec![(sat_bits, pre), (next_bits, head)]);
        m.set_phi(phi_add, vec![(f_one, pre), (next_add, head)]);
        m.set_phi(phi_mul, vec![(f_one, pre), (next_mul, head)]);
        m.terminate(exit, Term::Ret);

        assert_eq!(m.bounded(sat, 24), Some(0.0), "sat <= 2^0 = 1.0");
        assert_eq!(
            m.bounded(neg_chain, 24),
            Some(0.0),
            "20-deep fsub(-0.0, x) negation chain must keep exact exponent bound 0.0 (2^0 = 1.0) with zero growth"
        );
        assert!(
            m.bounded(clamped_lo, 24).is_none(),
            "single-sided FMax(dyn, b1) is unbounded above (+Inf)"
        );
        assert!(
            m.bounded(clamped_both, 24).is_some_and(|e| e <= 5.0),
            "two-sided FMin(FMax(dyn, b1), b2) with finite bounds must be bounded (<= 2^5)"
        );
        assert_eq!(
            m.bounded(phi_safe, 24),
            Some(0.0),
            "non-expanding FMax loop Phi must be bounded at exponent 0.0 (2^0 = 1.0)"
        );
        assert_eq!(
            m.bounded(phi_bits_f, 24),
            Some(0.0),
            "non-expanding i32-bitcast select loop Phi must be bounded at exponent 0.0 (2^0 = 1.0)"
        );
        assert!(
            m.bounded(phi_add, 24).is_none(),
            "expanding FAdd loop Phi must NOT be marked bounded"
        );
        assert!(
            m.bounded(phi_mul, 24).is_none(),
            "expanding FMul(2.0) loop Phi must NOT be marked bounded"
        );
    }

    /// Fix #5: `merge_same_guard_store_diamonds` + `coalesce_raw_buffer_stores`
    /// merge consecutive same-guard store diamonds and coalesce permuted aligned
    /// 4-way (`mask=15, align=16`) and 2-way (`mask=3, align=8`) scalar stores
    /// on both raw and structured buffers while rejecting unaligned or aliasing stores.
    #[test]
    fn coalesce_raw_buffer_stores_merges_diamonds_and_vectorizes_aligned_runs() {
        let mut m = Module::default();
        let (void, i1t, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_load_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t]);
        m.ptr(raw_load_ty);
        let raw_load_fn =
            m.function("dx.op.rawBufferLoad.i32", raw_load_ty, Some(Attr::ReadOnly), false);
        let raw_st_ty = m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
        );
        m.ptr(raw_st_ty);
        let raw_st_fn =
            m.function("dx.op.rawBufferStore.i32", raw_st_ty, Some(Attr::NoUnwind), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let iu = m.undef(i32t);
        let (k0, k1, k2, k4, k8, k12, k16, k32, k139, k140, k216, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(4),
            m.i32(8),
            m.i32(12),
            m.i32(16),
            m.i32(32),
            m.i32(139),
            m.i32(140),
            m.i32(216),
            m.i32(218),
        );
        let m1 = m.i8(1);
        let no = m.bool(false);
        let k_uav_raw = m.i32(11 | 0x1000);
        let k_uav_struct = m.i32(12 | 0x1000);
        let uav_raw_props = m.aggregate(props, &[k_uav_raw, k0]);
        let uav_struct_props = m.aggregate(props, &[k_uav_struct, k32]);

        let b0 = m.new_block();
        let idx = m.call(b0, reads, vec![k0, k0]);
        let idx2 = m.call(b0, reads, vec![k0, k1]);
        let v0 = m.call(b0, reads, vec![k1, k0]);
        let v1 = m.call(b0, reads, vec![k1, k1]);
        let v2 = m.call(b0, reads, vec![k1, k2]);
        let v3 = m.call(b0, reads, vec![k1, k4]);
        let g = m.cmp(b0, pred::NE, idx, k0);

        let h_raw = m.call(b0, heap_fn, vec![k218, k0, no, no]);
        let a_raw = m.call(b0, ann_fn, vec![k216, h_raw, uav_raw_props]);
        let h_str = m.call(b0, heap_fn, vec![k218, k1, no, no]);
        let a_str = m.call(b0, ann_fn, vec![k216, h_str, uav_struct_props]);

        // Case 1: 4 consecutive same-guard diamonds writing permuted {+8, +0, +12, +4}
        // to 16B-aligned `base = idx << 4` -> merges diamonds + coalesces to 1 `mask=15, align=16`!
        let base16 = m.bin(b0, Bin::Shl, idx, k4);
        let mut cur = b0;
        for (off_c, val) in [(k8, v2), (k0, v0), (k12, v3), (k4, v1)] {
            let then_b = m.new_block();
            let join_b = m.new_block();
            let addr = if off_c == k0 {
                base16
            } else {
                m.bin(cur, Bin::Add, base16, off_c)
            };
            m.terminate(cur, Term::CondBr(g, then_b, join_b));
            m.call(
                then_b,
                raw_st_fn,
                vec![k140, a_raw, addr, iu, val, iu, iu, iu, m1, k4],
            );
            m.terminate(then_b, Term::Br(join_b));
            cur = join_b;
        }

        // Case 2: Structured buffer (`stride = 32`) with 4-way {+0, +4, +8, +12} AND 2-way {+16, +20}.
        for (off_c, val) in [(k0, v0), (k4, v1), (k8, v2), (k12, v3)] {
            m.call(
                cur,
                raw_st_fn,
                vec![k140, a_str, idx, off_c, val, iu, iu, iu, m1, k4],
            );
        }
        let k20 = m.i32(20);
        m.call(cur, raw_st_fn, vec![k140, a_str, idx, k16, v0, iu, iu, iu, m1, k4]);
        m.call(cur, raw_st_fn, vec![k140, a_str, idx, k20, v1, iu, iu, iu, m1, k4]);

        // Case 3 (negative — alignment): `idx << 2` is only 4B-aligned -> MUST stay 4 scalar stores!
        let base4 = m.bin(cur, Bin::Shl, idx, k2);
        for (off_c, val) in [(k0, v0), (k4, v1), (k8, v2), (k12, v3)] {
            let addr = if off_c == k0 {
                base4
            } else {
                m.bin(cur, Bin::Add, base4, off_c)
            };
            m.call(
                cur,
                raw_st_fn,
                vec![k140, a_raw, addr, iu, val, iu, iu, iu, m1, k4],
            );
        }

        // Case 4 (negative — intervening UAV load blocks coalescing):
        let base16_b = m.bin(cur, Bin::Shl, idx2, k4);
        let addr_b4 = m.bin(cur, Bin::Add, base16_b, k4);
        m.call(cur, raw_st_fn, vec![k140, a_raw, base16_b, iu, v0, iu, iu, iu, m1, k4]);
        let r_mid = m.call(cur, raw_load_fn, vec![k139, a_raw, base16_b, k4]);
        let r_mid_v = m.extract(cur, r_mid, 0);
        m.call(cur, raw_st_fn, vec![k140, a_raw, addr_b4, iu, v1, iu, iu, iu, m1, k4]);
        m.call(cur, sink, vec![k0, r_mid_v]);
        m.terminate(cur, Term::Ret);

        m.optimise(ALL);

        let mut stores: Vec<(u8, u32)> = Vec::new();
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &m.insts[id as usize].op
                    && m.funcs[*f as usize].name == "dx.op.rawBufferStore.i32"
                {
                    let mask = m.int_k(args[8]).unwrap().1 as u8;
                    let align = m.int_k(args[9]).unwrap().1 as u32;
                    stores.push((mask, align));
                }
            }
        }
        // Expected stores:
        // - Case 1: 1 x (15, 16) (4 guarded diamonds merged & coalesced!)
        // - Case 2: 1 x (15, 16) + 1 x (3, 8)
        // - Case 3: 4 x (1, 4) (unaligned base4 NOT coalesced)
        // - Case 4: 2 x (1, 4) (intervening UAV load prevented coalescing)
        assert_eq!(stores.iter().filter(|&&x| x == (15, 16)).count(), 2, "stores={stores:?}");
        assert_eq!(stores.iter().filter(|&&x| x == (3, 8)).count(), 1, "stores={stores:?}");
        assert_eq!(stores.iter().filter(|&&x| x == (1, 4)).count(), 6, "stores={stores:?}");
        m.write();
    }

    /// Fix #7: `fold_wave_is_first_lane` folds same-block
    /// `icmp eq(lane, FirstbitLo(waveActiveBallot(true).x))` AND the `LOCAL_WAVES`
    /// form `(cl == FirstbitLo(...) + (cl & 32))` to `dx.op.waveIsFirstLane(110)`,
    /// and does NOT fold across an intervening barrier.
    #[test]
    fn fold_wave_is_first_lane_in_same_block_and_respects_barriers() {
        let mut m = Module::default();
        m.threads = Some([64, 1, 1]);
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);

        let lane_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(lane_ty);
        let lane_fn = m.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadOnly), false);
        let flat_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            lane_ty,
            Some(Attr::ReadNone),
            false,
        );
        let bal_ty = m.func_ty(four, vec![i32t, i1t]);
        m.ptr(bal_ty);
        let bal_fn = m.function("dx.op.waveActiveBallot", bal_ty, Some(Attr::NoUnwind), false);
        let ub_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(ub_ty);
        let ub_fn = m.function("dx.op.unaryBits.i32", ub_ty, Some(Attr::ReadNone), false);
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bar_ty);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let b_div = m.new_block();
        let b_exit = m.new_block();
        let (k0, k1, k2, k3, k9, k32, k80, k96, k111, k116) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(9),
            m.i32(32),
            m.i32(80),
            m.i32(96),
            m.i32(111),
            m.i32(116),
        );
        let yes = m.bool(true);

        // 1. Native Wave32 form: `lane == FirstbitLo(waveActiveBallot(true).x)` -> folds!
        let lane = m.call(b, lane_fn, vec![k111]);
        let bal1 = m.call(b, bal_fn, vec![k116, yes]);
        let lo1 = m.extract(b, bal1, 0);
        let ff1 = m.call(b, ub_fn, vec![k32, lo1]);
        let cmp1 = m.cmp(b, pred::EQ, lane, ff1);
        let z1 = m.cast(b, Cast::ZExt, cmp1, i32t);

        // 2. LOCAL_WAVES form: `flat == FirstbitLo(bal.x) + (flat & 32)` -> folds!
        let flat = m.call(b, flat_fn, vec![k96]);
        let half = m.bin(b, Bin::And, flat, k32);
        let ff2 = m.bin(b, Bin::Add, ff1, half);
        let cmp2 = m.cmp(b, pred::EQ, flat, ff2);
        let z2 = m.cast(b, Cast::ZExt, cmp2, i32t);

        // 3. Separate ballot before a barrier whose compare ONLY happens after the barrier
        //    (so merge() cannot CSE it with `cmp1`): MUST NOT fold across the barrier!
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let lptr = m.element(b, lds, k0);
        m.store(b, lptr, k1);
        m.call(b, bar_fn, vec![k80, k9]);
        let bal2 = m.call(b, bal_fn, vec![k116, yes]);
        let lo2 = m.extract(b, bal2, 0);
        let ff_pre_bar = m.call(b, ub_fn, vec![k32, lo2]);
        m.store(b, lptr, k2);
        m.call(b, bar_fn, vec![k80, k9]);
        let cmp_post_bar = m.cmp(b, pred::EQ, lane, ff_pre_bar);
        let z3 = m.cast(b, Cast::ZExt, cmp_post_bar, i32t);

        m.call(b, sink, vec![k0, z1]);
        m.call(b, sink, vec![k1, z2]);
        m.call(b, sink, vec![k2, z3]);
        // Divergent branch into `b_div`: comparing against a ballot from `b` MUST NOT fold!
        let div_cond = m.cmp(b, pred::NE, lane, k0);
        m.terminate(b, Term::CondBr(div_cond, b_div, b_exit));

        let bal3 = m.call(b_div, bal_fn, vec![k116, yes]);
        let lo3 = m.extract(b_div, bal3, 0);
        let ff3 = m.call(b_div, ub_fn, vec![k32, lo3]);
        // Same-block inside `b_div` folds; cross-block (`ff_pre_bar` from `b`) does NOT!
        let cmp_div_same = m.cmp(b_div, pred::EQ, lane, ff3);
        let z4 = m.cast(b_div, Cast::ZExt, cmp_div_same, i32t);
        m.call(b_div, sink, vec![k3, z4]);
        m.terminate(b_div, Term::Br(b_exit));
        m.terminate(b_exit, Term::Ret);

        m.optimise(ALL);

        let is_first_count = m.call_count("dx.op.waveIsFirstLane");
        let eq_count: usize = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(pred::EQ, ..)))
            .count();
        // `cmp1` & `cmp2` fold and CSE to 1 `waveIsFirstLane` in `b`; `cmp_div_same` folds
        // to 1 `waveIsFirstLane` in `b_div` (total 2); `cmp_post_bar` stays an `icmp eq` (1).
        assert_eq!(
            is_first_count, 2,
            "same-block forms in b (CSE'd to 1) and b_div (1) must fold to 2 waveIsFirstLane calls"
        );
        assert_eq!(eq_count, 1, "post-barrier compare must NOT fold to waveIsFirstLane");
        m.write();
    }

    /// Fix #8A: Identical-IV `Phi` CSE merges duplicate loop induction variables
    /// (`phi [0, pre], [add(phi, 1), latch]`), eliminating redundant synthetic
    /// `LOOP_LIMIT` counters that duplicate the title's own counter.
    #[test]
    fn identical_iv_phi_cse_merges_duplicate_loop_counters() {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let pre = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();
        let (k0, k1, k1000) = (m.i32(0), m.i32(1), m.i32(1000));
        let limit = m.call(pre, reads, vec![k0, k0]);
        m.terminate(pre, Term::Br(head));

        // Two structurally identical IVs: title `iv_a` and synthetic `iv_b`.
        let iv_a = m.phi(head, i32t);
        let iv_b = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let next_a = m.bin(head, Bin::Add, iv_a, k1);
        let next_b = m.bin(head, Bin::Add, iv_b, k1);
        let next_acc = m.bin(head, Bin::Add, acc, iv_a);
        let c1 = m.cmp(head, pred::IULT, next_a, limit);
        let c2 = m.cmp(head, pred::IULT, next_b, k1000);
        let keep = m.bin(head, Bin::And, c1, c2);
        m.terminate(head, Term::CondBr(keep, head, exit));
        m.set_phi(iv_a, vec![(k0, pre), (next_a, head)]);
        m.set_phi(iv_b, vec![(k0, pre), (next_b, head)]);
        m.set_phi(acc, vec![(k0, pre), (next_acc, head)]);

        m.call(exit, sink, vec![k0, next_acc]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        // `iv_a` and `iv_b` merge into 1 IV phi -> 2 phis total in `head` (1 IV + 1 `acc`).
        assert_eq!(
            m.blocks[head].phis.len(),
            2,
            "duplicate IV phis must merge into a single IV phi (+ acc)"
        );
        m.write();
    }

    /// W7-B: `coalesce_raw_buffer_loads` merges consecutive constant-offset,
    /// affine `Add(base, 72/76)` & `Add(base, 124/128/132)`, shifted `(idx+k)<<2`,
    /// StructuredBuffer `elem_off` loads, and vec2+scalar runs into wide
    /// `mask = 3 / 7 / 15` loads (preserving `align = 4`) with accurate
    /// `ExtractValue` channel remapping.
    #[test]
    fn coalesce_raw_buffer_loads_constant_affine_structured_and_shl() {
        let mut m = Module::default();
        let (void, i1t, i8t, i32t, f32t) =
            (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_i_ty = m.func_ty(res_i32, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        m.ptr(load_i_ty);
        let load_i_fn = m.function("dx.op.rawBufferLoad.i32", load_i_ty, Some(Attr::ReadOnly), false);
        let load_f_ty = m.func_ty(res_f32, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        m.ptr(load_f_ty);
        let load_f_fn = m.function("dx.op.rawBufferLoad.f32", load_f_ty, Some(Attr::ReadOnly), false);
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let (k0, k1, k2, k4, k8, k12, k32, k72, k76, k124, k128, k132) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(4),
            m.i32(8),
            m.i32(12),
            m.i32(32),
            m.i32(72),
            m.i32(76),
            m.i32(124),
            m.i32(128),
            m.i32(132),
        );
        let (k139, k216, k218) = (m.i32(139), m.i32(216), m.i32(218));
        let iu = m.undef(i32t);
        let m1 = m.i8(1);
        let m3 = m.i8(3);
        let no = m.bool(false);
        let k_srv_raw = m.i32(11);
        let k_srv_str = m.i32(12);
        let srv_raw_props = m.aggregate(props, &[k_srv_raw, k0]);
        let srv_str_props = m.aggregate(props, &[k_srv_str, k32]);

        let base = m.call(b0, reads, vec![k0, k0]);
        let idx = m.call(b0, reads, vec![k0, k1]);
        let h_raw = m.call(b0, heap_fn, vec![k218, k0, no, no]);
        let a_raw = m.call(b0, ann_fn, vec![k216, h_raw, srv_raw_props]);
        let h_str = m.call(b0, heap_fn, vec![k218, k1, no, no]);
        let a_str = m.call(b0, ann_fn, vec![k216, h_str, srv_str_props]);

        // 1. Constant ByteAddressBuffer offsets {0, 4, 8, 12} -> 1 vec4 (mask=15, align=4).
        let mut c_exts = Vec::new();
        for off in [k0, k4, k8, k12] {
            let l = m.call(b0, load_i_fn, vec![k139, a_raw, off, iu, m1, k4]);
            c_exts.push(m.extract(b0, l, 0));
        }

        // 2. Affine `bvh_skinning` pattern: `base+72, base+76` -> vec2 (mask=3, align=4)
        //    AND `base+124, base+128, base+132` -> vec3 (mask=7, align=4) on `.f32`!
        let mut f_exts = Vec::new();
        for off in [k72, k76, k124, k128, k132] {
            let addr = m.bin(b0, Bin::Add, base, off);
            let l = m.call(b0, load_f_fn, vec![k139, a_raw, addr, iu, m1, k4]);
            let fv = m.extract(b0, l, 0);
            f_exts.push(m.cast(b0, Cast::Bitcast, fv, i32t));
        }

        // 3. Shifted index `(idx << 2)` and `((idx + 1) << 2)` -> vec2 (mask=3, align=4).
        let sh0 = m.bin(b0, Bin::Shl, idx, k2);
        let idx1 = m.bin(b0, Bin::Add, idx, k1);
        let sh1 = m.bin(b0, Bin::Shl, idx1, k2);
        let l_sh0 = m.call(b0, load_i_fn, vec![k139, a_raw, sh0, iu, m1, k4]);
        let l_sh1 = m.call(b0, load_i_fn, vec![k139, a_raw, sh1, iu, m1, k4]);
        let e_sh0 = m.extract(b0, l_sh0, 0);
        let e_sh1 = m.extract(b0, l_sh1, 0);

        // 4. StructuredBuffer (`stride=32`): vec2 at `elem_off=0` + scalar at `elem_off=8`
        //    -> vec3 (mask=7, align=4)!
        let l_st0 = m.call(b0, load_i_fn, vec![k139, a_str, idx, k0, m3, k4]);
        let l_st2 = m.call(b0, load_i_fn, vec![k139, a_str, idx, k8, m1, k4]);
        let e_st0 = m.extract(b0, l_st0, 0);
        let e_st1 = m.extract(b0, l_st0, 1);
        let e_st2 = m.extract(b0, l_st2, 0);

        let mut acc = c_exts[0];
        for &v in c_exts[1..]
            .iter()
            .chain(&f_exts)
            .chain(&[e_sh0, e_sh1, e_st0, e_st1, e_st2])
        {
            acc = m.bin(b0, Bin::Add, acc, v);
        }
        m.call(b0, sink, vec![k0, acc]);
        m.terminate(b0, Term::Ret);

        m.optimise(ALL);

        let mut loads: Vec<(String, u8, u32)> = Vec::new();
        for &id in &m.blocks[b0].body {
            if let Op::Call(f, args) = &m.insts[id as usize].op {
                let name = &m.funcs[*f as usize].name;
                if name.starts_with("dx.op.rawBufferLoad.") {
                    let mask = m.int_k(args[4]).unwrap().1 as u8;
                    let align = m.int_k(args[5]).unwrap().1 as u32;
                    loads.push((name.clone(), mask, align));
                }
            }
        }
        // Expected coalesced loads (13 -> 5):
        // - 1 x .i32 (mask=15, align=4) for const 0,4,8,12
        // - 1 x .f32 (mask=3,  align=4) for base+72,76
        // - 1 x .f32 (mask=7,  align=4) for base+124,128,132
        // - 1 x .i32 (mask=3,  align=4) for idx<<2, (idx+1)<<2
        // - 1 x .i32 (mask=7,  align=4) for struct elem_off 0..8 + 8
        assert_eq!(loads.len(), 5, "loads={loads:?}");
        assert_eq!(
            loads
                .iter()
                .filter(|(n, mask, align)| n == "dx.op.rawBufferLoad.i32" && *mask == 15 && *align == 4)
                .count(),
            1,
            "loads={loads:?}"
        );
        assert_eq!(
            loads
                .iter()
                .filter(|(n, mask, align)| n == "dx.op.rawBufferLoad.f32" && *mask == 3 && *align == 4)
                .count(),
            1,
            "loads={loads:?}"
        );
        assert_eq!(
            loads
                .iter()
                .filter(|(n, mask, align)| n == "dx.op.rawBufferLoad.f32" && *mask == 7 && *align == 4)
                .count(),
            1,
            "loads={loads:?}"
        );
        assert_eq!(
            loads
                .iter()
                .filter(|(n, mask, align)| n == "dx.op.rawBufferLoad.i32" && *mask == 3 && *align == 4)
                .count(),
            1,
            "loads={loads:?}"
        );
        assert_eq!(
            loads
                .iter()
                .filter(|(n, mask, align)| n == "dx.op.rawBufferLoad.i32" && *mask == 7 && *align == 4)
                .count(),
            1,
            "loads={loads:?}"
        );
        // Verify constant vec4 load's 4 extracts now address channels 0, 1, 2, 3 of the merged load.
        let mut const_channels: Vec<u32> = c_exts
            .iter()
            .map(|&v| match v {
                V::Inst(id) => match m.insts[id as usize].op {
                    Op::Extract(_, ch) => ch,
                    ref op => panic!("expected Extract, got {op:?}"),
                },
                _ => panic!("expected Inst"),
            })
            .collect();
        const_channels.sort_unstable();
        assert_eq!(const_channels, [0, 1, 2, 3]);
        m.write();
    }

    /// W7-B negative tests: `coalesce_raw_buffer_loads` MUST NOT merge across
    /// `rawBufferStore`, `atomicBinOp`, `barrier`, or `@lds` `Op::Store`, and MUST NOT
    /// merge non-consecutive offsets (`0, 8`), different handles, `globallycoherent`
    /// handles, negative wrap offsets, or status-checked (`Extract(_, 4)`) loads.
    #[test]
    fn coalesce_raw_buffer_loads_respects_aliasing_barriers_and_negatives() {
        let mut m = Module::default();
        let (void, i1t, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_i32, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
        );
        m.ptr(st_ty);
        let st_fn = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let atom_ty = m.func_ty(i32t, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t]);
        m.ptr(atom_ty);
        let atom_fn = m.function("dx.op.atomicBinOp.i32", atom_ty, Some(Attr::NoUnwind), false);
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bar_ty);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let (k0, k1, k2, k4, k11, k80, k139, k140, k216, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(4),
            m.i32(11),
            m.i32(80),
            m.i32(139),
            m.i32(140),
            m.i32(216),
            m.i32(218),
        );
        let iu = m.undef(i32t);
        let m1 = m.i8(1);
        let no = m.bool(false);
        let k_uav_raw = m.i32(11 | 0x1000);
        let k_coh_raw = m.i32(11 | 0x5000);
        let k78 = m.i32(78);
        let uav_props = m.aggregate(props, &[k_uav_raw, k0]);
        let coh_props = m.aggregate(props, &[k_coh_raw, k0]);

        let h0 = m.call(b0, heap_fn, vec![k218, k0, no, no]);
        let a0 = m.call(b0, ann_fn, vec![k216, h0, uav_props]);
        let h1 = m.call(b0, heap_fn, vec![k218, k1, no, no]);
        let a1 = m.call(b0, ann_fn, vec![k216, h1, uav_props]);
        let h2 = m.call(b0, heap_fn, vec![k218, k2, no, no]);
        let a_coh = m.call(b0, ann_fn, vec![k216, h2, coh_props]);

        let mut vals = Vec::new();
        // 1. Intervening `rawBufferStore` blocks merging `off:0` and `off:4`.
        let l1 = m.call(b0, load_fn, vec![k139, a0, k0, iu, m1, k4]);
        vals.push(m.extract(b0, l1, 0));
        m.call(b0, st_fn, vec![k140, a0, k4, iu, k1, iu, iu, iu, m1, k4]);
        let l2 = m.call(b0, load_fn, vec![k139, a0, k4, iu, m1, k4]);
        vals.push(m.extract(b0, l2, 0));

        // 2. Intervening `atomicBinOp` blocks merging `off:16` and `off:20` (gap from `4`!).
        let (k16, k20) = (m.i32(16), m.i32(20));
        let l3 = m.call(b0, load_fn, vec![k139, a0, k16, iu, m1, k4]);
        vals.push(m.extract(b0, l3, 0));
        let a_res = m.call(b0, atom_fn, vec![k78, a0, k0, k20, iu, iu, k1]);
        vals.push(a_res);
        let l4 = m.call(b0, load_fn, vec![k139, a0, k20, iu, m1, k4]);
        vals.push(m.extract(b0, l4, 0));

        // 3. Intervening UAV `barrier(11)` blocks merging `off:32` and `off:36`.
        let (k32, k36) = (m.i32(32), m.i32(36));
        let l5 = m.call(b0, load_fn, vec![k139, a0, k32, iu, m1, k4]);
        vals.push(m.extract(b0, l5, 0));
        m.call(b0, bar_fn, vec![k80, k11]);
        let l6 = m.call(b0, load_fn, vec![k139, a0, k36, iu, m1, k4]);
        vals.push(m.extract(b0, l6, 0));

        // 4. Intervening `@lds` `Op::Store` blocks merging `off:48` and `off:52`.
        let (k48, k52) = (m.i32(48), m.i32(52));
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let lptr = m.element(b0, lds, k0);
        let l7 = m.call(b0, load_fn, vec![k139, a0, k48, iu, m1, k4]);
        vals.push(m.extract(b0, l7, 0));
        m.store(b0, lptr, k1);
        let l8 = m.call(b0, load_fn, vec![k139, a0, k52, iu, m1, k4]);
        vals.push(m.extract(b0, l8, 0));

        // 5. Non-consecutive offsets (`64` and `72`), different handles (`a0` vs `a1`),
        //    globallycoherent handle (`a_coh`), status-checked (`Extract(_, 4)`), and
        //    negative wrap-around (`base + (-4)` and `base`).
        let (k64, k68, k72, k84, k88, k_neg4) = (
            m.i32(64),
            m.i32(68),
            m.i32(72),
            m.i32(84),
            m.i32(88),
            m.i32(0xFFFF_FFFC),
        );
        let l9 = m.call(b0, load_fn, vec![k139, a0, k64, iu, m1, k4]);
        let l10 = m.call(b0, load_fn, vec![k139, a0, k72, iu, m1, k4]);
        let l11 = m.call(b0, load_fn, vec![k139, a1, k68, iu, m1, k4]);
        let l12 = m.call(b0, load_fn, vec![k139, a_coh, k0, iu, m1, k4]);
        let l13 = m.call(b0, load_fn, vec![k139, a_coh, k4, iu, m1, k4]);
        let l14 = m.call(b0, load_fn, vec![k139, a0, k84, iu, m1, k4]);
        let l15 = m.call(b0, load_fn, vec![k139, a0, k88, iu, m1, k4]);
        let neg_addr = m.bin(b0, Bin::Add, a_res, k_neg4);
        let l16 = m.call(b0, load_fn, vec![k139, a0, neg_addr, iu, m1, k4]);
        let l17 = m.call(b0, load_fn, vec![k139, a0, a_res, iu, m1, k4]);
        vals.push(m.extract(b0, l9, 0));
        vals.push(m.extract(b0, l10, 0));
        vals.push(m.extract(b0, l11, 0));
        vals.push(m.extract(b0, l12, 0));
        vals.push(m.extract(b0, l13, 0));
        vals.push(m.extract(b0, l14, 0));
        vals.push(m.extract(b0, l14, 4)); // CheckAccessFullyMapped status!
        vals.push(m.extract(b0, l15, 0));
        vals.push(m.extract(b0, l16, 0));
        vals.push(m.extract(b0, l17, 0));

        let mut acc = vals[0];
        for &v in &vals[1..] {
            acc = m.bin(b0, Bin::Add, acc, v);
        }
        m.call(b0, sink, vec![k0, acc]);
        m.terminate(b0, Term::Ret);

        m.optimise(ALL);

        let load_masks: Vec<u8> = m.blocks[b0]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some(m.int_k(args[4]).unwrap().1 as u8)
                }
                _ => None,
            })
            .collect();
        // All 17 loads MUST stay scalar (`mask = 1`)!
        assert_eq!(load_masks.len(), 17, "load_masks={load_masks:?}");
        assert!(
            load_masks.iter().all(|&mask| mask == 1),
            "no negative case may merge: {load_masks:?}"
        );
        m.write();
    }

    /// W8-4 (1a): `coalesce_raw_buffer_loads` caps the instruction-index span
    /// of merged runs (`48` in small modules, `20` in large modules `> 1200`
    /// live instructions) so distant scalar loads split into tight runs rather
    /// than keeping 4 VGPRs live across long stretches.
    #[test]
    fn coalesce_raw_buffer_loads_span_cap_splits_distant_runs_and_tightens_in_large_modules() {
        let run_case = |extra_tail_insts: usize| -> Vec<u8> {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
            let handle = m.named_struct("dx.types.Handle", vec![i32t]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let heap_fn =
                m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
            m.ptr(ann_ty);
            let ann_fn =
                m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let load_ty = m.func_ty(res_i32, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(load_ty);
            let load_fn =
                m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(rty);
            let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b0 = m.new_block();
            let (k0, k3, k4, k8, k12, k32, k36, k64, k68, k139, k216, k218) = (
                m.i32(0),
                m.i32(3),
                m.i32(4),
                m.i32(8),
                m.i32(12),
                m.i32(32),
                m.i32(36),
                m.i32(64),
                m.i32(68),
                m.i32(139),
                m.i32(216),
                m.i32(218),
            );
            let iu = m.undef(i32t);
            let m1 = m.i8(1);
            let no = m.bool(false);
            let k_srv_raw = m.i32(11);
            let srv_props = m.aggregate(props, &[k_srv_raw, k0]);
            let h = m.call(b0, heap_fn, vec![k218, k0, no, no]);
            let a = m.call(b0, ann_fn, vec![k216, h, srv_props]);

            let mut filler = m.call(b0, reads, vec![k0, k0]);
            let emit_filler = |m: &mut Module, filler: &mut V, n: usize, salt: u32| {
                for step in 0..n {
                    let c = m.i32(salt + step as u32 + 1);
                    *filler = if step.is_multiple_of(2) {
                        m.bin(b0, Bin::Mul, *filler, k3)
                    } else {
                        m.bin(b0, Bin::Xor, *filler, c)
                    };
                }
            };

            let mut vals = Vec::new();
            // Group 1: offsets {0, 4} separated by 60 insts (> 48) from {8, 12}
            // -> ALWAYS splits into two tight vec2s (mask=3, mask=3), never one vec4!
            for off in [k0, k4] {
                let l = m.call(b0, load_fn, vec![k139, a, off, iu, m1, k4]);
                vals.push(m.extract(b0, l, 0));
            }
            emit_filler(&mut m, &mut filler, 60, 0);
            for off in [k8, k12] {
                let l = m.call(b0, load_fn, vec![k139, a, off, iu, m1, k4]);
                vals.push(m.extract(b0, l, 0));
            }

            // Group 2: offsets {32, 36} separated by 30 insts (<= 48, > 20):
            // merges in small module, stays scalar in large (> 1200 insts) module!
            let l32 = m.call(b0, load_fn, vec![k139, a, k32, iu, m1, k4]);
            vals.push(m.extract(b0, l32, 0));
            emit_filler(&mut m, &mut filler, 30, 100);
            let l36 = m.call(b0, load_fn, vec![k139, a, k36, iu, m1, k4]);
            vals.push(m.extract(b0, l36, 0));

            // Group 3: offsets {64, 68} separated by 4 insts (<= 20): merges in both!
            let l64 = m.call(b0, load_fn, vec![k139, a, k64, iu, m1, k4]);
            vals.push(m.extract(b0, l64, 0));
            emit_filler(&mut m, &mut filler, 4, 200);
            let l68 = m.call(b0, load_fn, vec![k139, a, k68, iu, m1, k4]);
            vals.push(m.extract(b0, l68, 0));

            emit_filler(&mut m, &mut filler, extra_tail_insts, 1000);

            let mut acc = filler;
            for v in vals {
                acc = m.bin(b0, Bin::Add, acc, v);
            }
            m.call(b0, sink, vec![k0, acc]);
            m.terminate(b0, Term::Ret);

            m.optimise(ALL);
            let masks: Vec<u8> = m.blocks[b0]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                        Some(m.int_k(args[4]).unwrap().1 as u8)
                    }
                    _ => None,
                })
                .collect();
            m.write();
            masks
        };

        // Small module (< 1200 insts): Group 1 -> [3, 3], Group 2 -> [3], Group 3 -> [3].
        assert_eq!(
            run_case(0),
            [3, 3, 3, 3],
            "small module splits >48-span vec4 into two vec2s and merges <=48-span pairs"
        );
        // Large module (> 1200 insts): Group 1 -> [3, 3], Group 2 -> [1, 1], Group 3 -> [3].
        assert_eq!(
            run_case(1250),
            [3, 3, 1, 1, 3],
            "large module (>1200 insts) caps load merge span at 20"
        );
    }

    /// W8-4 (1b): `sink_single_use_to_use` sinks single-use pure integer
    /// address chains into dominated IF arms and same-loop branches, keeps
    /// 2-sole-operand merges and Phi inputs in place, and NEVER sinks into a
    /// loop (neither from a preheader nor from a dominating sibling loop of the
    /// same loop depth).
    #[test]
    fn sink_single_use_to_use_shortens_diamonds_and_never_enters_loops() {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let then_b = m.new_block();
        let other_b = m.new_block();
        let join_b = m.new_block();
        let loop_a = m.new_block();
        let loop_b_head = m.new_block();
        let loop_b_then = m.new_block();
        let loop_b_latch = m.new_block();
        let exit_b = m.new_block();

        let (k0, k1, k2, k3, k4, k16, k32, k64, k128, k256) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(16),
            m.i32(32),
            m.i32(64),
            m.i32(128),
            m.i32(256),
        );

        let idx = m.call(entry, reads, vec![k0, k0]);
        let cond = m.cmp(entry, pred::NE, idx, k0);
        // Case A: single-use address chain (`idx -> sh -> addr`) used only in `then_b` -> BOTH sink!
        let sh = m.bin(entry, Bin::Shl, idx, k2);
        let addr = m.bin(entry, Bin::Add, sh, k16);
        // Case B: two sole-use operands (`la`, `lb`) -> `two_sole` MUST NOT sink (would trade 1 VGPR for 2)!
        let la = m.call(entry, reads, vec![k1, k0]);
        let lb = m.call(entry, reads, vec![k1, k1]);
        let two_sole = m.bin(entry, Bin::Add, la, lb);
        // Case F: single use is a Phi edge `(phi_src, then_b)` in `join_b` -> sinks
        // into the incoming predecessor `then_b` (NEVER into `join_b`!).
        let phi_src = m.bin(entry, Bin::Add, idx, k256);
        // Case G: Phi reads `phi_both` from BOTH arms -> LCA is `entry` -> stays in `entry`!
        let k512 = m.i32(512);
        let phi_both = m.bin(entry, Bin::Add, idx, k512);
        m.terminate(entry, Term::CondBr(cond, then_b, other_b));

        m.call(then_b, sink, vec![k0, addr]);
        m.call(then_b, sink, vec![k1, two_sole]);
        m.terminate(then_b, Term::Br(join_b));

        m.call(other_b, sink, vec![k0, idx]);
        m.terminate(other_b, Term::Br(join_b));

        // `join_b` is the dedicated preheader for Loop A.
        let jp = m.phi(join_b, i32t);
        m.set_phi(jp, vec![(phi_src, then_b), (phi_both, other_b)]);
        let jp_both = m.phi(join_b, i32t);
        m.set_phi(jp_both, vec![(phi_both, then_b), (idx, other_b)]);
        m.call(join_b, sink, vec![k2, jp]);
        m.call(join_b, sink, vec![k3, jp_both]);
        // Case C: loop-invariant op in `join_b`, single use inside `loop_a` -> MUST stay in `join_b`!
        let inv_a = m.bin(join_b, Bin::Add, idx, k64);
        m.terminate(join_b, Term::Br(loop_a));

        // Loop A (depth 1): exits to Loop B (sibling loop, ALSO depth 1, dominated by `loop_a`!).
        let iv_a = m.phi(loop_a, i32t);
        let next_a = m.bin(loop_a, Bin::Add, iv_a, k1);
        let use_inv = m.bin(loop_a, Bin::Add, iv_a, inv_a);
        m.call(loop_a, sink, vec![k3, use_inv]);
        // Case D: op inside Loop A (depends on `iv_a` so LICM cannot hoist it) with single use
        // inside sibling Loop B -> MUST stay in `loop_a` (NEVER sink into sibling Loop B)!
        let from_loop_a = m.bin(loop_a, Bin::Add, iv_a, k128);
        let keep_a = m.cmp(loop_a, pred::IULT, next_a, k4);
        m.terminate(loop_a, Term::CondBr(keep_a, loop_a, loop_b_head));
        m.set_phi(iv_a, vec![(k0, join_b), (next_a, loop_a)]);

        // Loop B (depth 1) with an internal IF-diamond (`loop_b_head -> loop_b_then -> loop_b_latch`).
        let iv_b = m.phi(loop_b_head, i32t);
        let use_from_a = m.bin(loop_b_head, Bin::Add, iv_b, from_loop_a);
        m.call(loop_b_head, sink, vec![k4, use_from_a]);
        // Case E: op in `loop_b_head` used ONLY in `loop_b_then` (same loop B!) -> DOES sink into `loop_b_then`!
        let in_loop_addr = m.bin(loop_b_head, Bin::Add, iv_b, k32);
        let b_cond = m.cmp(loop_b_head, pred::NE, iv_b, k0);
        m.terminate(loop_b_head, Term::CondBr(b_cond, loop_b_then, loop_b_latch));

        m.call(loop_b_then, sink, vec![k1, in_loop_addr]);
        m.terminate(loop_b_then, Term::Br(loop_b_latch));

        let next_b = m.bin(loop_b_latch, Bin::Add, iv_b, k1);
        let keep_b = m.cmp(loop_b_latch, pred::IULT, next_b, k4);
        m.terminate(loop_b_latch, Term::CondBr(keep_b, loop_b_head, exit_b));
        m.set_phi(iv_b, vec![(k0, loop_a), (next_b, loop_b_latch)]);

        m.terminate(exit_b, Term::Ret);

        m.optimise(ALL);

        let in_blk = |blk: usize, v: V| match v {
            V::Inst(id) => m.blocks[blk].body.contains(&id),
            _ => false,
        };
        assert!(in_blk(then_b, sh), "single-use Shl must cascade into then_b");
        assert!(in_blk(then_b, addr), "single-use Add must sink into then_b");
        assert!(!in_blk(entry, sh) && !in_blk(entry, addr), "sunk chain must leave entry");
        assert!(in_blk(entry, two_sole), "2-sole-operand Add must NOT sink across blocks");
        assert!(
            in_blk(then_b, phi_src) && !in_blk(join_b, phi_src),
            "single-edge Phi input must sink to its incoming predecessor then_b, never join_b"
        );
        assert!(
            in_blk(entry, phi_both),
            "Phi input used across both incoming predecessors must stay at LCA entry"
        );
        assert!(in_blk(join_b, inv_a), "loop-invariant Add must NEVER sink into loop_a");
        assert!(
            in_blk(loop_a, from_loop_a),
            "op in loop_a must NEVER sink into sibling loop_b_head of same depth"
        );
        assert!(
            in_blk(loop_b_then, in_loop_addr),
            "same-loop single-use Add must sink into loop_b_then"
        );
        m.write();
    }

    /// W9-S1 Pass 1A & 1B: Global RO-SRV Dominator CSE (`rawBufferLoad`,
    /// `bufferLoad`, `textureLoad`, `sampleLevel`, `textureGather`) across
    /// blocks, stores, and barriers; large-module (`> 1200` live insts) `<= 6`
    /// dom-hop cap with fresh-load shadowing; and UAV-independent RO-SRV LICM
    /// across loop UAV/`@lds` writes while keeping UAV loads un-CSE'd and in-loop.
    #[test]
    fn ro_srv_dominator_cse_dom_hop_cap_and_uav_independent_licm() {
        // Subtest A: all 5 RO-SRV load ops CSE across UAV/LDS stores, barrier,
        // and dominated branch, while UAV `rawBufferLoad` does NOT CSE.
        {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t, f32t) =
                (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let handle = m.named_struct("dx.types.Handle", vec![i32t]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let raw_ty = m.func_ty(res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw_fn = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
            let buf_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t]);
            m.ptr(buf_ty);
            let buf_fn = m.function("dx.op.bufferLoad.i32", buf_ty, Some(Attr::ReadOnly), false);
            let tex_ty = m.func_ty(res_f, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i32t]);
            m.ptr(tex_ty);
            let tex_fn = m.function("dx.op.textureLoad.f32", tex_ty, Some(Attr::ReadOnly), false);
            let sl_ty = m.func_ty(
                res_f,
                vec![i32t, handle, handle, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t],
            );
            m.ptr(sl_ty);
            let sl_fn = m.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
            let gath_ty = m.func_ty(
                res_f,
                vec![i32t, handle, handle, f32t, f32t, f32t, f32t, i32t, i32t, i32t],
            );
            m.ptr(gath_ty);
            let gath_fn = m.function("dx.op.textureGather.f32", gath_ty, Some(Attr::ReadOnly), false);
            let st_ty = m.func_ty(
                void,
                vec![i32t, handle, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t],
            );
            m.ptr(st_ty);
            let st_fn = m.function("dx.op.rawBufferStore.f32", st_ty, Some(Attr::NoUnwind), false);
            let bar_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(bar_ty);
            let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
            let sink_ty = m.func_ty(void, vec![i32t, f32t]);
            m.ptr(sink_ty);
            let sink_f = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let arr = m.array(4, i32t);
            let lds = m.global("lds", arr, 3);

            let b0 = m.new_block();
            let b1 = m.new_block();
            let b2 = m.new_block();

            let (k0, k1, k2, k3, k4, k10, k11, k14) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(3),
                m.i32(4),
                m.i32(10),
                m.i32(11),
                m.i32(14),
            );
            let (k62, k66, k68, k73, k80, k139, k140, k216, k218) = (
                m.i32(62),
                m.i32(66),
                m.i32(68),
                m.i32(73),
                m.i32(80),
                m.i32(139),
                m.i32(140),
                m.i32(216),
                m.i32(218),
            );
            let k_uav = m.i32(11 | 0x1000);
            let (no, yes, m1) = (m.bool(false), m.bool(true), m.i8(1));
            let (iu, fu, f0) = (m.undef(i32t), m.undef(f32t), m.f32(0));

            let raw_srv_p = m.aggregate(props, &[k11, k0]);
            let buf_srv_p = m.aggregate(props, &[k10, k0]);
            let tex_srv_p = m.aggregate(props, &[k2, k0]);
            let samp_p = m.aggregate(props, &[k14, k0]);
            let uav_p = m.aggregate(props, &[k_uav, k0]);

            let mk_h = |m: &mut Module, idx: V, is_samp: V, p: V| {
                let h = m.call(b0, heap_fn, vec![k218, idx, is_samp, no]);
                m.call(b0, ann_fn, vec![k216, h, p])
            };
            let a_raw = mk_h(&mut m, k0, no, raw_srv_p);
            let a_buf = mk_h(&mut m, k1, no, buf_srv_p);
            let a_tex = mk_h(&mut m, k2, no, tex_srv_p);
            let a_samp = mk_h(&mut m, k0, yes, samp_p);
            let a_uav = mk_h(&mut m, k3, no, uav_p);

            let emit_all = |m: &mut Module, blk: usize| -> (V, V) {
                let lr = m.call(blk, raw_fn, vec![k139, a_raw, k0, iu, m1, k4]);
                let lb = m.call(blk, buf_fn, vec![k68, a_buf, k0, iu]);
                let lt = m.call(blk, tex_fn, vec![k66, a_tex, k0, k0, k0, iu, iu, iu, iu]);
                let ls = m.call(blk, sl_fn, vec![k62, a_tex, a_samp, f0, f0, fu, fu, iu, iu, iu, f0]);
                let lg = m.call(blk, gath_fn, vec![k73, a_tex, a_samp, f0, f0, fu, fu, k0, k0, k0]);
                let lu = m.call(blk, raw_fn, vec![k139, a_uav, k0, iu, m1, k4]);
                let er = m.extract(blk, lr, 0);
                let eb_i = m.extract(blk, lb, 0);
                let eb = m.cast(blk, Cast::Bitcast, eb_i, f32t);
                let et = m.extract(blk, lt, 0);
                let es = m.extract(blk, ls, 0);
                let eg = m.extract(blk, lg, 0);
                let eu = m.extract(blk, lu, 0);
                let s1 = m.bin(blk, Bin::Add, er, eb);
                let s2 = m.bin(blk, Bin::Add, et, es);
                let s3 = m.bin(blk, Bin::Add, eg, eu);
                let s12 = m.bin(blk, Bin::Add, s1, s2);
                (m.bin(blk, Bin::Add, s12, s3), eb_i)
            };

            let (sum0, cond_src) = emit_all(&mut m, b0);
            m.call(b0, sink_f, vec![k0, sum0]);
            // Intervening UAV store, LDS store, and full barrier(11).
            m.call(b0, st_fn, vec![k140, a_uav, k0, iu, sum0, fu, fu, fu, m1, k4]);
            let lptr = m.element(b0, lds, k0);
            m.store(b0, lptr, cond_src);
            m.call(b0, bar_fn, vec![k80, k11]);
            let cond = m.cmp(b0, pred::NE, cond_src, k0);
            m.terminate(b0, Term::CondBr(cond, b1, b2));

            let (sum1, _) = emit_all(&mut m, b1);
            m.call(b1, sink_f, vec![k1, sum1]);
            m.terminate(b1, Term::Ret);
            m.terminate(b2, Term::Ret);

            m.optimise(ALL);
            // RO-SRV `rawBufferLoad` CSE'd (1) + UAV `rawBufferLoad` kept distinct (2) = 3 total!
            assert_eq!(m.call_count("dx.op.rawBufferLoad.f32"), 3);
            assert_eq!(m.call_count("dx.op.bufferLoad.i32"), 1);
            assert_eq!(m.call_count("dx.op.textureLoad.f32"), 1);
            assert_eq!(m.call_count("dx.op.sampleLevel.f32"), 1);
            assert_eq!(m.call_count("dx.op.textureGather.f32"), 1);
            m.write();
        }

        // Subtest B: Large-module (> 1200 live insts) `<= 6` dom-hop cap + shadowing.
        {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
            let handle = m.named_struct("dx.types.Handle", vec![i32t]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let raw_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(rty);
            let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let blks: Vec<usize> = (0..9).map(|_| m.new_block()).collect();
            let exit = m.new_block();
            let (k0, k3, k4, k11, k139, k216, k218) = (
                m.i32(0),
                m.i32(3),
                m.i32(4),
                m.i32(11),
                m.i32(139),
                m.i32(216),
                m.i32(218),
            );
            let (no, iu, m1) = (m.bool(false), m.undef(i32t), m.i8(1));
            let srv_p = m.aggregate(props, &[k11, k0]);
            let h = m.call(blks[0], heap_fn, vec![k218, k0, no, no]);
            let a_srv = m.call(blks[0], ann_fn, vec![k216, h, srv_p]);
            let dyn_v = m.call(blks[0], reads, vec![k0, k0]);

            // Inflate live instructions above 1,200 in `blks[0]`.
            let mut filler = dyn_v;
            for step in 0..1250u32 {
                let c = m.i32(step + 1);
                filler = if step.is_multiple_of(2) {
                    m.bin(blks[0], Bin::Mul, filler, k3)
                } else {
                    m.bin(blks[0], Bin::Xor, filler, c)
                };
            }
            m.call(blks[0], sink, vec![k0, filler]);

            let emit_ro = |m: &mut Module, blk: usize, slot: u32| {
                let l = m.call(blk, raw_fn, vec![k139, a_srv, k0, iu, m1, k4]);
                let v = m.extract(blk, l, 0);
                let s = m.i32(slot);
                m.call(blk, sink, vec![s, v]);
            };
            // Depth 0 (`r0`), depth 6 (reuses `r0`), depth 7 (fresh `r7`, > 6 hops), depth 8 (reuses `r7`).
            emit_ro(&mut m, blks[0], 1);
            for d in 0..8usize {
                let tag = m.i32(10 + d as u32);
                let cond = m.cmp(blks[d], pred::NE, dyn_v, tag);
                m.terminate(blks[d], Term::CondBr(cond, blks[d + 1], exit));
            }
            emit_ro(&mut m, blks[6], 2);
            emit_ro(&mut m, blks[7], 3);
            emit_ro(&mut m, blks[8], 4);
            m.terminate(blks[8], Term::Br(exit));
            m.terminate(exit, Term::Ret);

            m.optimise(REUSE | LOADS | DEAD);
            let raw_in = |blk: usize| {
                m.blocks[blk]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"
                        )
                    })
                    .count()
            };
            assert_eq!(raw_in(blks[0]), 1, "original load at depth 0");
            assert_eq!(raw_in(blks[6]), 0, "depth 6 (6 <= 6 hops) reuses depth 0");
            assert_eq!(raw_in(blks[7]), 1, "depth 7 (7 > 6 hops) stays fresh and shadows");
            assert_eq!(raw_in(blks[8]), 0, "depth 8 (1 <= 6 hops from depth 7) reuses depth 7");
            assert_eq!(m.call_count("dx.op.rawBufferLoad.i32"), 2);
            m.write();
        }

        // Subtest C: UAV-independent RO-SRV LICM hoists `rawBufferLoad`, `bufferLoad`,
        // `textureLoad`, and `sampleLevel` out of a loop that writes UAV + `@lds`,
        // while keeping the UAV `rawBufferLoad` inside `head`.
        {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t, f32t) =
                (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let handle = m.named_struct("dx.types.Handle", vec![i32t]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let raw_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
            let buf_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t]);
            m.ptr(buf_ty);
            let buf_fn = m.function("dx.op.bufferLoad.i32", buf_ty, Some(Attr::ReadOnly), false);
            let tex_ty = m.func_ty(res_f, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i32t]);
            m.ptr(tex_ty);
            let tex_fn = m.function("dx.op.textureLoad.f32", tex_ty, Some(Attr::ReadOnly), false);
            let sl_ty = m.func_ty(
                res_f,
                vec![i32t, handle, handle, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t],
            );
            m.ptr(sl_ty);
            let sl_fn = m.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
            let st_ty = m.func_ty(
                void,
                vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
            );
            m.ptr(st_ty);
            let st_fn = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let arr = m.array(8, i32t);
            let lds = m.global("lds", arr, 3);

            let pre = m.new_block();
            let head = m.new_block();
            let exit = m.new_block();

            let (k0, k1, k2, k3, k4, k10, k11, k14) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(3),
                m.i32(4),
                m.i32(10),
                m.i32(11),
                m.i32(14),
            );
            let (k62, k66, k68, k139, k140, k216, k218) = (
                m.i32(62),
                m.i32(66),
                m.i32(68),
                m.i32(139),
                m.i32(140),
                m.i32(216),
                m.i32(218),
            );
            let k_uav = m.i32(11 | 0x1000);
            let (no, yes, m1, iu, fu, f0) = (
                m.bool(false),
                m.bool(true),
                m.i8(1),
                m.undef(i32t),
                m.undef(f32t),
                m.f32(0),
            );
            let raw_srv_p = m.aggregate(props, &[k11, k0]);
            let buf_srv_p = m.aggregate(props, &[k10, k0]);
            let tex_srv_p = m.aggregate(props, &[k2, k0]);
            let samp_p = m.aggregate(props, &[k14, k0]);
            let uav_p = m.aggregate(props, &[k_uav, k0]);

            let mk_h = |m: &mut Module, idx: V, is_samp: V, p: V| {
                let h = m.call(pre, heap_fn, vec![k218, idx, is_samp, no]);
                m.call(pre, ann_fn, vec![k216, h, p])
            };
            let a_raw = mk_h(&mut m, k0, no, raw_srv_p);
            let a_buf = mk_h(&mut m, k1, no, buf_srv_p);
            let a_tex = mk_h(&mut m, k2, no, tex_srv_p);
            let a_samp = mk_h(&mut m, k0, yes, samp_p);
            let a_uav = mk_h(&mut m, k3, no, uav_p);
            m.terminate(pre, Term::Br(head));

            let iv = m.phi(head, i32t);
            let acc = m.phi(head, i32t);
            let l_raw = m.call(head, raw_fn, vec![k139, a_raw, k0, iu, m1, k4]);
            let l_buf = m.call(head, buf_fn, vec![k68, a_buf, k0, iu]);
            let l_tex = m.call(head, tex_fn, vec![k66, a_tex, k0, k0, k0, iu, iu, iu, iu]);
            let l_sl = m.call(head, sl_fn, vec![k62, a_tex, a_samp, f0, f0, fu, fu, iu, iu, iu, f0]);
            let l_uav = m.call(head, raw_fn, vec![k139, a_uav, k0, iu, m1, k4]);

            // Loop writes BOTH a UAV and `@lds` — RO-SRV loads must STILL hoist!
            m.call(head, st_fn, vec![k140, a_uav, k0, iu, iv, iu, iu, iu, m1, k4]);
            let lptr = m.element(head, lds, iv);
            m.store(head, lptr, iv);

            let vr = m.extract(head, l_raw, 0);
            let vb = m.extract(head, l_buf, 0);
            let vt_f = m.extract(head, l_tex, 0);
            let vt = m.cast(head, Cast::Bitcast, vt_f, i32t);
            let vs_f = m.extract(head, l_sl, 0);
            let vs = m.cast(head, Cast::Bitcast, vs_f, i32t);
            let vu = m.extract(head, l_uav, 0);
            let s1 = m.bin(head, Bin::Add, acc, vr);
            let s2 = m.bin(head, Bin::Add, s1, vb);
            let s3 = m.bin(head, Bin::Add, s2, vt);
            let s4 = m.bin(head, Bin::Add, s3, vs);
            let next_acc = m.bin(head, Bin::Add, s4, vu);
            let next_iv = m.bin(head, Bin::Add, iv, k1);
            let keep = m.cmp(head, pred::IULT, next_iv, k4);
            m.terminate(head, Term::CondBr(keep, head, exit));
            m.set_phi(iv, vec![(k0, pre), (next_iv, head)]);
            m.set_phi(acc, vec![(k0, pre), (next_acc, head)]);

            m.call(exit, sink, vec![k0, next_acc]);
            m.terminate(exit, Term::Ret);

            m.optimise(ALL);
            let in_blk = |blk: usize, v: V| match v {
                V::Inst(id) => m.blocks[blk].body.contains(&id),
                _ => false,
            };
            assert!(in_blk(pre, l_raw), "RO-SRV rawBufferLoad hoists despite UAV/LDS writes");
            assert!(in_blk(pre, l_buf), "RO-SRV bufferLoad hoists despite UAV/LDS writes");
            assert!(in_blk(pre, l_tex), "RO-SRV textureLoad hoists despite UAV/LDS writes");
            assert!(in_blk(pre, l_sl), "RO-SRV sampleLevel hoists despite UAV/LDS writes");
            assert!(in_blk(head, l_uav), "UAV rawBufferLoad must stay inside loop");
            m.write();
        }
    }

    /// W9-S1 Pass 1C: Anticipatable sibling-diamond PRE (`hoist_diamond_loads`)
    /// hoists identical `cbufferLoadLegacy` and RO-SRV `rawBufferLoad` from both
    /// arms of `CondBr` diamonds (including nested diamonds bottom-up), enforces
    /// the `<= 8` per-diamond cap, and skips UAV loads and post-`discard` loads.
    #[test]
    fn hoist_diamond_loads_pre_nested_cap_and_barriers() {
        // Case 1: Cap at <= 8 loads per diamond; skip UAV and post-discard loads.
        {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
            let handle = m.named_struct("dx.types.Handle", vec![i32t]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
            m.ptr(cb_ty);
            let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
            let raw_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
            let disc_ty = m.func_ty(void, vec![i32t, i1t]);
            m.ptr(disc_ty);
            let disc_fn = m.function("dx.op.discard", disc_ty, Some(Attr::NoUnwind), false);
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(rty);
            let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let h = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let join = m.new_block();

            let (k0, k1, k2, k4, k11, k13, k59, k82, k99, k139, k216, k218) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(4),
                m.i32(11),
                m.i32(13),
                m.i32(59),
                m.i32(82),
                m.i32(99),
                m.i32(139),
                m.i32(216),
                m.i32(218),
            );
            let k_uav = m.i32(11 | 0x1000);
            let (no, iu, m1) = (m.bool(false), m.undef(i32t), m.i8(1));
            let cbv_p = m.aggregate(props, &[k13, k0]);
            let srv_p = m.aggregate(props, &[k11, k0]);
            let uav_p = m.aggregate(props, &[k_uav, k0]);

            let a_cbv = {
                let x = m.call(h, heap_fn, vec![k218, k0, no, no]);
                m.call(h, ann_fn, vec![k216, x, cbv_p])
            };
            let a_srv = {
                let x = m.call(h, heap_fn, vec![k218, k1, no, no]);
                m.call(h, ann_fn, vec![k216, x, srv_p])
            };
            let a_uav = {
                let x = m.call(h, heap_fn, vec![k218, k2, no, no]);
                m.call(h, ann_fn, vec![k216, x, uav_p])
            };
            let dyn_v = m.call(h, reads, vec![k0, k0]);
            let cond = m.cmp(h, pred::NE, dyn_v, k0);
            let cond_d = m.cmp(h, pred::EQ, dyn_v, k2);
            m.terminate(h, Term::CondBr(cond, left, right));

            let emit_arm = |m: &mut Module, blk: usize, has_discard: bool| -> V {
                let mut acc = k0;
                // 5 identical CBV loads + 5 identical RO-SRV loads (10 total; cap = 8).
                for idx in 0..5u32 {
                    let off = m.i32(idx);
                    let l = m.call(blk, cb_fn, vec![k59, a_cbv, off]);
                    let v = m.extract(blk, l, 0);
                    acc = m.bin(blk, Bin::Add, acc, v);
                }
                for idx in 0..5u32 {
                    let off = m.i32(idx * 16);
                    let l = m.call(blk, raw_fn, vec![k139, a_srv, off, iu, m1, k4]);
                    let v = m.extract(blk, l, 0);
                    acc = m.bin(blk, Bin::Add, acc, v);
                }
                // Identical UAV load: must NOT hoist.
                let lu = m.call(blk, raw_fn, vec![k139, a_uav, k0, iu, m1, k4]);
                let vu = m.extract(blk, lu, 0);
                acc = m.bin(blk, Bin::Add, acc, vu);
                if has_discard {
                    m.call(blk, disc_fn, vec![k82, cond_d]);
                }
                // Post-discard CBV load (offset 99): must NOT hoist past `discard`.
                let l99 = m.call(blk, cb_fn, vec![k59, a_cbv, k99]);
                let v99 = m.extract(blk, l99, 0);
                m.bin(blk, Bin::Add, acc, v99)
            };

            let l_sum = emit_arm(&mut m, left, true);
            m.terminate(left, Term::Br(join));
            let r_sum = emit_arm(&mut m, right, false);
            m.terminate(right, Term::Br(join));

            let out = m.phi(join, i32t);
            m.set_phi(out, vec![(l_sum, left), (r_sum, right)]);
            m.call(join, sink, vec![k0, out]);
            m.terminate(join, Term::Ret);

            m.optimise(REUSE | LOADS | DEAD);
            let count_in = |blk: usize, name: &str| {
                m.blocks[blk]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, _) if m.funcs[*f as usize].name == name
                        )
                    })
                    .count()
            };
            assert_eq!(count_in(h, "dx.op.cbufferLoadLegacy.i32"), 5, "5 pre-discard CBVs hoist");
            assert_eq!(
                count_in(h, "dx.op.rawBufferLoad.i32"),
                3,
                "cap=8 hoists 3 of 5 RO-SRV loads (5 CBV + 3 RO-SRV = 8)"
            );
            assert_eq!(count_in(left, "dx.op.cbufferLoadLegacy.i32"), 1, "post-discard CBV stays");
            assert_eq!(count_in(right, "dx.op.cbufferLoadLegacy.i32"), 1, "post-discard CBV stays");
            assert_eq!(
                count_in(left, "dx.op.rawBufferLoad.i32"),
                3,
                "2 capped RO-SRVs + 1 UAV stay in left"
            );
            assert_eq!(
                count_in(right, "dx.op.rawBufferLoad.i32"),
                3,
                "2 capped RO-SRVs + 1 UAV stay in right"
            );
            m.write();
        }

        // Case 2: Nested diamonds hoist bottom-up all the way to the outer header `h0`.
        {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
            let handle = m.named_struct("dx.types.Handle", vec![i32t]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
            m.ptr(cb_ty);
            let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
            let raw_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(rty);
            let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let h0 = m.new_block();
            let h1 = m.new_block();
            let l1 = m.new_block();
            let l2 = m.new_block();
            let r0 = m.new_block();
            let join = m.new_block();

            let (k0, k1, k2, k4, k11, k13, k59, k139, k216, k218) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(4),
                m.i32(11),
                m.i32(13),
                m.i32(59),
                m.i32(139),
                m.i32(216),
                m.i32(218),
            );
            let (no, iu, m1) = (m.bool(false), m.undef(i32t), m.i8(1));
            let cbv_p = m.aggregate(props, &[k13, k0]);
            let srv_p = m.aggregate(props, &[k11, k0]);
            let a_cbv = {
                let x = m.call(h0, heap_fn, vec![k218, k0, no, no]);
                m.call(h0, ann_fn, vec![k216, x, cbv_p])
            };
            let a_srv = {
                let x = m.call(h0, heap_fn, vec![k218, k1, no, no]);
                m.call(h0, ann_fn, vec![k216, x, srv_p])
            };
            let d = m.call(h0, reads, vec![k0, k0]);
            let c0 = m.cmp(h0, pred::NE, d, k0);
            let c1 = m.cmp(h0, pred::NE, d, k1);
            m.terminate(h0, Term::CondBr(c0, h1, r0));
            m.terminate(h1, Term::CondBr(c1, l1, l2));

            let emit_leaf = |m: &mut Module, blk: usize, salt: V| -> V {
                let lc = m.call(blk, cb_fn, vec![k59, a_cbv, k0]);
                let lr = m.call(blk, raw_fn, vec![k139, a_srv, k0, iu, m1, k4]);
                let vc = m.extract(blk, lc, 0);
                let vr = m.extract(blk, lr, 0);
                let s = m.bin(blk, Bin::Add, vc, vr);
                m.bin(blk, Bin::Add, s, salt)
            };
            let vl1 = emit_leaf(&mut m, l1, k0);
            m.terminate(l1, Term::Br(join));
            let vl2 = emit_leaf(&mut m, l2, k1);
            m.terminate(l2, Term::Br(join));
            let vr0 = emit_leaf(&mut m, r0, k2);
            m.terminate(r0, Term::Br(join));

            let out = m.phi(join, i32t);
            m.set_phi(out, vec![(vl1, l1), (vl2, l2), (vr0, r0)]);
            m.call(join, sink, vec![k0, out]);
            m.terminate(join, Term::Ret);

            m.optimise(REUSE | LOADS | DEAD);
            assert_eq!(m.call_count("dx.op.cbufferLoadLegacy.i32"), 1);
            assert_eq!(m.call_count("dx.op.rawBufferLoad.i32"), 1);
            assert_eq!(
                m.blocks[h0]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, _)
                                if matches!(
                                    m.funcs[*f as usize].name.as_str(),
                                    "dx.op.cbufferLoadLegacy.i32" | "dx.op.rawBufferLoad.i32"
                                )
                        )
                    })
                    .count(),
                2,
                "nested diamond PRE hoists both loads all the way to h0"
            );
            m.write();
        }
    }

    /// W9-S1 Pass 2: Native DXIL screen-space derivative peephole
    /// (`dx.op.unary.f32` opcodes `83..=86`) folds PS `quadReadLaneAt` and
    /// `quadOp + Select` coarse/fine derivative pairs (normal and reversed) and
    /// clears `usage().wave_ops`, while strictly rejecting Compute shaders
    /// (`threads`, `dx.shaderModel = "cs"`, `threadId`), intervening `discard`,
    /// cross-block quad ops, and non-derivative `quadOp(x) - x`.
    #[test]
    fn fold_quad_derivatives_ps_coarse_fine_and_rejects_cs_discard_cross_block() {
        // Subtest A: Pixel Shader with all 8 coarse/fine (forward + reversed) forms.
        {
            let mut m = Module::default();
            let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
            let load_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
            m.ptr(load_ty);
            let load_in = m.function("dx.op.loadInput.f32", load_ty, Some(Attr::ReadNone), false);
            let qla_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(qla_ty);
            let qla = m.function("dx.op.quadReadLaneAt.i32", qla_ty, Some(Attr::NoUnwind), false);
            let qop_ty = m.func_ty(i32t, vec![i32t, i32t, i8t]);
            m.ptr(qop_ty);
            let qop = m.function("dx.op.quadOp.i32", qop_ty, Some(Attr::NoUnwind), false);
            let lane_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(lane_ty);
            let lane_fn = m.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, f32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            // Explicit `"ps"` metadata (model 6.6).
            let ps_s = m.md_str("ps");
            let sm = m.md_node(vec![Some(ps_s)]);
            m.named_md("dx.shaderModel", vec![sm]);

            let b = m.new_block();
            let (k0, k1, k2, k3, k4, k111, k122, k123) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(3),
                m.i32(4),
                m.i32(111),
                m.i32(122),
                m.i32(123),
            );
            let (c0, c1, iu, neg_zero) = (m.i8(0), m.i8(1), m.undef(i32t), m.f32(0x8000_0000));
            let xs: Vec<V> = (0..8u32)
                .map(|row| {
                    let r = m.i32(row);
                    m.call(b, load_in, vec![k4, k0, r, c0, iu])
                })
                .collect();
            let xis: Vec<V> = xs
                .iter()
                .map(|&x| m.cast(b, Cast::Bitcast, x, i32t))
                .collect();

            let lane = m.call(b, lane_fn, vec![k111]);
            let at = m.bin(b, Bin::And, lane, k3);
            let eq0 = m.cmp(b, pred::EQ, at, k0);
            let eq1 = m.cmp(b, pred::EQ, at, k1);
            let eq2 = m.cmp(b, pred::EQ, at, k2);
            let eq3 = m.cmp(b, pred::EQ, at, k3);
            let m_fx_hi = m.bin(b, Bin::Or, eq0, eq2); // lanes 0,2 read across X -> [1,1,3,3]
            let m_fx_lo = m.bin(b, Bin::Or, eq1, eq3); // lanes 1,3 read across X -> [0,0,2,2]
            let m_fy_hi = m.bin(b, Bin::Or, eq0, eq1); // lanes 0,1 read across Y -> [2,3,2,3]
            let m_fy_lo = m.bin(b, Bin::Or, eq2, eq3); // lanes 2,3 read across Y -> [0,1,0,1]

            // 0: CoarseX forward (83)
            let q0_1 = m.call(b, qla, vec![k122, xis[0], k1]);
            let q0_0 = m.call(b, qla, vec![k122, xis[0], k0]);
            let f0_1 = m.cast(b, Cast::Bitcast, q0_1, f32t);
            let f0_0 = m.cast(b, Cast::Bitcast, q0_0, f32t);
            let d0 = m.bin(b, Bin::Sub, f0_1, f0_0);

            // 1: CoarseX reversed (83, negated input)
            let q1_0 = m.call(b, qla, vec![k122, xis[1], k0]);
            let q1_1 = m.call(b, qla, vec![k122, xis[1], k1]);
            let f1_0 = m.cast(b, Cast::Bitcast, q1_0, f32t);
            let f1_1 = m.cast(b, Cast::Bitcast, q1_1, f32t);
            let d1 = m.bin(b, Bin::Sub, f1_0, f1_1);

            // 2: CoarseY forward (84)
            let q2_2 = m.call(b, qla, vec![k122, xis[2], k2]);
            let q2_0 = m.call(b, qla, vec![k122, xis[2], k0]);
            let f2_2 = m.cast(b, Cast::Bitcast, q2_2, f32t);
            let f2_0 = m.cast(b, Cast::Bitcast, q2_0, f32t);
            let d2 = m.bin(b, Bin::Sub, f2_2, f2_0);

            // 3: CoarseY reversed via `fadd(q0, fsub(-0.0, q2))` (84)
            let q3_2 = m.call(b, qla, vec![k122, xis[3], k2]);
            let q3_0 = m.call(b, qla, vec![k122, xis[3], k0]);
            let f3_2 = m.cast(b, Cast::Bitcast, q3_2, f32t);
            let f3_0 = m.cast(b, Cast::Bitcast, q3_0, f32t);
            let neg_f3_2 = m.bin(b, Bin::Sub, neg_zero, f3_2);
            let d3 = m.bin(b, Bin::Add, f3_0, neg_f3_2);

            // 4: FineX forward (85)
            let q4_x = m.call(b, qop, vec![k123, xis[4], c0]);
            let hi4 = m.select(b, m_fx_hi, q4_x, xis[4]);
            let lo4 = m.select(b, m_fx_lo, q4_x, xis[4]);
            let fhi4 = m.cast(b, Cast::Bitcast, hi4, f32t);
            let flo4 = m.cast(b, Cast::Bitcast, lo4, f32t);
            let d4 = m.bin(b, Bin::Sub, fhi4, flo4);

            // 5: FineX reversed (85)
            let q5_x = m.call(b, qop, vec![k123, xis[5], c0]);
            let hi5 = m.select(b, m_fx_hi, q5_x, xis[5]);
            let lo5 = m.select(b, m_fx_lo, q5_x, xis[5]);
            let fhi5 = m.cast(b, Cast::Bitcast, hi5, f32t);
            let flo5 = m.cast(b, Cast::Bitcast, lo5, f32t);
            let d5 = m.bin(b, Bin::Sub, flo5, fhi5);

            // 6: FineY forward (86)
            let q6_y = m.call(b, qop, vec![k123, xis[6], c1]);
            let hi6 = m.select(b, m_fy_hi, q6_y, xis[6]);
            let lo6 = m.select(b, m_fy_lo, q6_y, xis[6]);
            let fhi6 = m.cast(b, Cast::Bitcast, hi6, f32t);
            let flo6 = m.cast(b, Cast::Bitcast, lo6, f32t);
            let d6 = m.bin(b, Bin::Sub, fhi6, flo6);

            // 7: FineY reversed (86)
            let q7_y = m.call(b, qop, vec![k123, xis[7], c1]);
            let hi7 = m.select(b, m_fy_hi, q7_y, xis[7]);
            let lo7 = m.select(b, m_fy_lo, q7_y, xis[7]);
            let fhi7 = m.cast(b, Cast::Bitcast, hi7, f32t);
            let flo7 = m.cast(b, Cast::Bitcast, lo7, f32t);
            let d7 = m.bin(b, Bin::Sub, flo7, fhi7);

            for (slot, d) in [d0, d1, d2, d3, d4, d5, d6, d7].into_iter().enumerate() {
                let s = m.i32(slot as u32);
                m.call(b, sink, vec![s, d]);
            }
            m.terminate(b, Term::Ret);

            m.optimise(ALL);

            let mut deriv_ops: Vec<u32> = m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.unary.f32" => {
                        m.int_k(args[0]).map(|(_, code)| code as u32)
                    }
                    _ => None,
                })
                .collect();
            deriv_ops.sort_unstable();
            assert_eq!(
                deriv_ops,
                vec![83, 83, 84, 84, 85, 85, 86, 86],
                "all 8 coarse/fine PS derivative pairs must lower to dx.op.unary.f32(83..=86)"
            );
            assert_eq!(m.call_count("dx.op.quadReadLaneAt.i32"), 0);
            assert_eq!(m.call_count("dx.op.quadOp.i32"), 0);
            assert_eq!(m.call_count("dx.op.waveGetLaneIndex"), 0);
            assert!(
                !m.usage().wave_ops,
                "WAVE_OPS flag must clear once quad shuffles fold to native derivs"
            );
            m.write();
        }

        // Subtest B: Soundness rejections (CS `threads`, `dx.shaderModel="cs"`, `threadId`,
        // intervening `discard`, cross-block `quadReadLaneAt`, non-derivative `quadOp - x`).
        let run_cs_reject = |set_threads: bool, set_cs_md: bool, use_tid: bool| -> usize {
            let mut m = Module::default();
            if set_threads {
                m.threads = Some([64, 1, 1]);
            }
            let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
            let load_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
            m.ptr(load_ty);
            let load_in = m.function("dx.op.loadInput.f32", load_ty, Some(Attr::ReadNone), false);
            let qla_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(qla_ty);
            let qla = m.function("dx.op.quadReadLaneAt.i32", qla_ty, Some(Attr::NoUnwind), false);
            let tid_fn = if use_tid {
                let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
                m.ptr(tid_ty);
                Some(m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false))
            } else {
                None
            };
            let sink_ty = m.func_ty(void, vec![i32t, f32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            if set_cs_md {
                let cs_s = m.md_str("cs");
                let sm = m.md_node(vec![Some(cs_s)]);
                m.named_md("dx.shaderModel", vec![sm]);
            }
            let b = m.new_block();
            let (k0, k1, k4, k93, k122, c0, iu) = (
                m.i32(0),
                m.i32(1),
                m.i32(4),
                m.i32(93),
                m.i32(122),
                m.i8(0),
                m.undef(i32t),
            );
            let xi = if let Some(tid_fn) = tid_fn {
                m.call(b, tid_fn, vec![k93, k0])
            } else {
                let xf = m.call(b, load_in, vec![k4, k0, k0, c0, iu]);
                m.cast(b, Cast::Bitcast, xf, i32t)
            };
            let q1 = m.call(b, qla, vec![k122, xi, k1]);
            let q0 = m.call(b, qla, vec![k122, xi, k0]);
            let f1 = m.cast(b, Cast::Bitcast, q1, f32t);
            let f0 = m.cast(b, Cast::Bitcast, q0, f32t);
            let d = m.bin(b, Bin::Sub, f1, f0);
            m.call(b, sink, vec![k0, d]);
            m.terminate(b, Term::Ret);
            m.optimise(ALL);
            m.write();
            m.call_count("dx.op.unary.f32")
        };
        assert_eq!(run_cs_reject(false, false, false), 1, "PS control case folds to DerivCoarseX");
        assert_eq!(run_cs_reject(true, false, false), 0, "threads.is_some() rejects deriv");
        assert_eq!(run_cs_reject(false, true, false), 0, "dx.shaderModel=cs rejects deriv");
        assert_eq!(run_cs_reject(false, false, true), 0, "threadId intrinsic rejects deriv");

        // PS negative cases: intervening `discard`, cross-block, and `quadOp(x) - x`.
        {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t, f32t) =
                (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let load_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
            m.ptr(load_ty);
            let load_in = m.function("dx.op.loadInput.f32", load_ty, Some(Attr::ReadNone), false);
            let qla_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(qla_ty);
            let qla = m.function("dx.op.quadReadLaneAt.i32", qla_ty, Some(Attr::NoUnwind), false);
            let qop_ty = m.func_ty(i32t, vec![i32t, i32t, i8t]);
            m.ptr(qop_ty);
            let qop = m.function("dx.op.quadOp.i32", qop_ty, Some(Attr::NoUnwind), false);
            let disc_ty = m.func_ty(void, vec![i32t, i1t]);
            m.ptr(disc_ty);
            let disc = m.function("dx.op.discard", disc_ty, Some(Attr::NoUnwind), false);
            let sink_ty = m.func_ty(void, vec![i32t, f32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b0 = m.new_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let (k0, k1, k2, k4, k82, k122, k123, c0, iu) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(4),
                m.i32(82),
                m.i32(122),
                m.i32(123),
                m.i8(0),
                m.undef(i32t),
            );
            let x = m.call(b0, load_in, vec![k4, k0, k0, c0, iu]);
            let xi = m.cast(b0, Cast::Bitcast, x, i32t);
            let cond = m.cmp(b0, pred::NE, xi, k0);

            // (1) Non-derivative `QuadReadAcrossX(x) - x` (`[1,0,3,2] - [0,1,2,3]`): NOT deriv!
            let qx = m.call(b0, qop, vec![k123, xi, c0]);
            let fqx = m.cast(b0, Cast::Bitcast, qx, f32t);
            let d_raw = m.bin(b0, Bin::Sub, fqx, x);
            m.call(b0, sink, vec![k0, d_raw]);

            // (2) Intervening `discard` between `quadReadLaneAt` and `fsub`: MUST NOT fold!
            let q1 = m.call(b0, qla, vec![k122, xi, k1]);
            let q0 = m.call(b0, qla, vec![k122, xi, k0]);
            m.call(b0, disc, vec![k82, cond]);
            let f1 = m.cast(b0, Cast::Bitcast, q1, f32t);
            let f0 = m.cast(b0, Cast::Bitcast, q0, f32t);
            let d_disc = m.bin(b0, Bin::Sub, f1, f0);
            m.call(b0, sink, vec![k1, d_disc]);

            // (3) Cross-block: `quadReadLaneAt` in `b0`, `fsub` in `b1`: MUST NOT fold!
            let q1_cb = m.call(b0, qla, vec![k122, xi, k1]);
            let q0_cb = m.call(b0, qla, vec![k122, xi, k0]);
            m.terminate(b0, Term::CondBr(cond, b1, b2));

            let f1_cb = m.cast(b1, Cast::Bitcast, q1_cb, f32t);
            let f0_cb = m.cast(b1, Cast::Bitcast, q0_cb, f32t);
            let d_cb = m.bin(b1, Bin::Sub, f1_cb, f0_cb);
            m.call(b1, sink, vec![k2, d_cb]);
            m.terminate(b1, Term::Ret);
            m.terminate(b2, Term::Ret);

            m.optimise(ALL);
            assert_eq!(
                m.call_count("dx.op.unary.f32"),
                0,
                "discard, cross-block, and raw quadOp-x must NEVER emit deriv intrinsics"
            );
            m.write();
        }
    }

    /// W9-S1 Pass 3: Pure LCA sinking (`sink_pure_to_lca`) sinks multi-use
    /// `attributeAtVertex`, `loadInput`, `cbufferLoadLegacy`, `createHandleFromHeap`,
    /// `annotateHandle`, `Extract`, and `Select` down to their dominator-tree
    /// `use_lca` in valid topological order, while pinning direct operands of
    /// implicit-derivative `sample` and `DerivCoarseX` in their defining block.
    #[test]
    fn sink_pure_to_lca_multi_use_handles_inputs_and_cross_lane_pin() {
        let mut m = Module::default();
        let (void, i1t, i8t, i32t, f32t) =
            (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
        m.ptr(cb_ty);
        let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let raw_ty = m.func_ty(res_i, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        m.ptr(raw_ty);
        let raw_fn = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let attr_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i8t]);
        m.ptr(attr_ty);
        let attr_fn = m.function("dx.op.attributeAtVertex.f32", attr_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.loadInput.f32", load_ty, Some(Attr::ReadNone), false);
        let samp_ty = m.func_ty(
            res_f,
            vec![i32t, handle, handle, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t],
        );
        m.ptr(samp_ty);
        let samp_fn = m.function("dx.op.sample.f32", samp_ty, Some(Attr::ReadOnly), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(un_ty);
        let un_fn = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let sink_i_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_i_ty);
        let sink_i = m.function("dx.op.storeOutput.i32", sink_i_ty, Some(Attr::NoUnwind), false);
        let sink_f_ty = m.func_ty(void, vec![i32t, f32t]);
        m.ptr(sink_f_ty);
        let sink_f = m.function("dx.op.storeOutput.f32", sink_f_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let then_b = m.new_block();
        let sub1 = m.new_block();
        let sub2 = m.new_block();
        let else_b = m.new_block();

        let (k0, k1, k2, k3, k4, k5, k9, k10) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(9),
            m.i32(10),
        );
        let (k11, k13, k14, k16, k59, k60, k83, k137, k139, k216, k218) = (
            m.i32(11),
            m.i32(13),
            m.i32(14),
            m.i32(16),
            m.i32(59),
            m.i32(60),
            m.i32(83),
            m.i32(137),
            m.i32(139),
            m.i32(216),
            m.i32(218),
        );
        let (no, yes, c0, m1, iu, fu) = (
            m.bool(false),
            m.bool(true),
            m.i8(0),
            m.i8(1),
            m.undef(i32t),
            m.undef(f32t),
        );
        let cbv_p = m.aggregate(props, &[k13, k0]);
        let srv_p = m.aggregate(props, &[k11, k0]);
        let tex_p = m.aggregate(props, &[k2, k0]);
        let samp_p = m.aggregate(props, &[k14, k0]);

        let dyn_v = m.call(entry, reads, vec![k0, k0]);
        let x_a = m.call(entry, reads, vec![k0, k1]);
        let x_b = m.call(entry, reads, vec![k0, k2]);
        // Keep `x_a` and `x_b` multi-use so `sel` has <= 1 sole-use operand.
        m.call(entry, sink_i, vec![k9, x_a]);
        m.call(entry, sink_i, vec![k10, x_b]);

        // Shared CBV handle (used in `else_b` AND in `cb_then`).
        let h_cbv = m.call(entry, heap_fn, vec![k218, k0, no, no]);
        let a_cbv = m.call(entry, ann_fn, vec![k216, h_cbv, cbv_p]);
        // Texture + sampler handles for `dx.op.sample.f32` in `then_b`.
        let h_tex = m.call(entry, heap_fn, vec![k218, k2, no, no]);
        let a_tex = m.call(entry, ann_fn, vec![k216, h_tex, tex_p]);
        let h_samp = m.call(entry, heap_fn, vec![k218, k0, yes, no]);
        let a_samp = m.call(entry, ann_fn, vec![k216, h_samp, samp_p]);

        // Pure defs in `entry` used ONLY beneath `then_b` (`sub1` & `sub2` -> LCA = `then_b`):
        let attr_v = m.call(entry, attr_fn, vec![k137, k0, k0, c0, c0]);
        let inp_v = m.call(entry, load_fn, vec![k4, k0, k1, c0, iu]);
        let cb_v = m.call(entry, cb_fn, vec![k59, a_cbv, k0]);
        let cb_e0 = m.extract(entry, cb_v, 0);
        let cb_e1 = m.extract(entry, cb_v, 1);
        let h_sub = m.call(entry, heap_fn, vec![k218, k1, no, no]);
        let a_sub = m.call(entry, ann_fn, vec![k216, h_sub, srv_p]);
        let c_sel = m.cmp(entry, pred::NE, dyn_v, k2);
        let sel_v = m.select(entry, c_sel, x_a, x_b);

        // Cross-lane pins: `uv` feeds `dx.op.sample.f32` and `dv` feeds `DerivCoarseX` in `then_b`
        // -> BOTH MUST stay pinned in `entry`!
        let uv_pin = m.call(entry, load_fn, vec![k4, k0, k2, c0, iu]);
        let dv_pin = m.call(entry, load_fn, vec![k4, k0, k3, c0, iu]);

        let cond0 = m.cmp(entry, pred::NE, dyn_v, k0);
        let cond1 = m.cmp(entry, pred::NE, dyn_v, k1);
        m.terminate(entry, Term::CondBr(cond0, then_b, else_b));

        // `then_b`: runs cross-lane ops, then splits into `sub1` / `sub2`.
        let tex_r = m.call(then_b, samp_fn, vec![k60, a_tex, a_samp, uv_pin, uv_pin, fu, fu, iu, iu, iu, fu]);
        let tex_x = m.extract(then_b, tex_r, 0);
        let deriv_x = m.call(then_b, un_fn, vec![k83, dv_pin]);
        let tx_sum = m.bin(then_b, Bin::Add, tex_x, deriv_x);
        m.call(then_b, sink_f, vec![k0, tx_sum]);
        m.terminate(then_b, Term::CondBr(cond1, sub1, sub2));

        // `sub1` and `sub2`: both use `attr_v`, `inp_v`, `a_sub`, `sel_v`; each takes 1 extract of `cb_v`.
        let r_sub1 = m.call(sub1, raw_fn, vec![k139, a_sub, k0, iu, m1, k4]);
        let r_sub1_x = m.extract(sub1, r_sub1, 0);
        let f_sub1 = m.bin(sub1, Bin::Add, attr_v, inp_v);
        let i_sub1 = m.bin(sub1, Bin::Add, cb_e0, sel_v);
        let i_sub1 = m.bin(sub1, Bin::Add, i_sub1, r_sub1_x);
        m.call(sub1, sink_f, vec![k1, f_sub1]);
        m.call(sub1, sink_i, vec![k2, i_sub1]);
        m.terminate(sub1, Term::Ret);

        let r_sub2 = m.call(sub2, raw_fn, vec![k139, a_sub, k16, iu, m1, k4]);
        let r_sub2_x = m.extract(sub2, r_sub2, 0);
        let f_sub2 = m.bin(sub2, Bin::Add, attr_v, inp_v);
        let i_sub2 = m.bin(sub2, Bin::Add, cb_e1, sel_v);
        let i_sub2 = m.bin(sub2, Bin::Add, i_sub2, r_sub2_x);
        m.call(sub2, sink_f, vec![k3, f_sub2]);
        m.call(sub2, sink_i, vec![k4, i_sub2]);
        m.terminate(sub2, Term::Ret);

        // `else_b`: uses `a_cbv` (different offset) so `a_cbv` stays in `entry`.
        let cb_else = m.call(else_b, cb_fn, vec![k59, a_cbv, k1]);
        let cb_else_x = m.extract(else_b, cb_else, 0);
        m.call(else_b, sink_i, vec![k5, cb_else_x]);
        m.terminate(else_b, Term::Ret);

        m.optimise(ALL);

        let pos_in = |blk: usize, v: V| -> Option<usize> {
            let V::Inst(id) = v else { return None };
            m.blocks[blk].body.iter().position(|&x| x == id)
        };
        assert!(pos_in(then_b, attr_v).is_some(), "attributeAtVertex sinks to LCA then_b");
        assert!(pos_in(then_b, inp_v).is_some(), "loadInput sinks to LCA then_b");
        // Extracts stay glued immediately after their aggregate load so 4-dword
        // `CBufRet`/`ResRet` structs die immediately instead of bloating VGPRs.
        assert!(pos_in(entry, cb_v).is_some(), "cbufferLoadLegacy stays with its extracts in entry");
        assert!(pos_in(entry, cb_e0).is_some(), "Extract 0 stays glued to cb_v in entry");
        assert!(pos_in(entry, cb_e1).is_some(), "Extract 1 stays glued to cb_v in entry");
        assert!(pos_in(then_b, sel_v).is_some(), "multi-use Select sinks to LCA then_b");
        // Uniform heap handles stay hoisted in `entry` to preserve Ada UR hoisting
        // and descriptor-fetch latency hiding ahead of divergent branches.
        let p_h = pos_in(entry, h_sub).expect("createHandleFromHeap stays hoisted in entry");
        let p_a = pos_in(entry, a_sub).expect("annotateHandle stays hoisted in entry");
        assert!(p_h < p_a, "handle must precede annotateHandle in entry");
        assert!(
            pos_in(entry, uv_pin).is_some(),
            "direct operand of dx.op.sample must stay pinned in entry"
        );
        assert!(
            pos_in(entry, dv_pin).is_some(),
            "direct operand of DerivCoarseX must stay pinned in entry"
        );
        m.write();
    }

    /// W9-S1 Pass 4: Constant/uniform `waveActiveOp`/`waveActiveBit`/`wavePrefixOp`
    /// folding (`waveAllOp(135, true)`, idempotent `Min`/`Max`/`And`/`Or` -> `v`,
    /// `Xor` -> parity select, prefix `k` -> `Mul(k, prefix(1))`, divergent untouched)
    /// AND affine `LOOP_LIMIT` elision + counter-phi elimination + wrap safety +
    /// redundant unsigned range-check folding.
    #[test]
    fn fold_uniform_wave_ops_and_elide_affine_loop_limit() {
        // Subtest A: Constant/uniform wave op folding (keeping divergent ops intact).
        {
            let mut m = Module::default();
            m.threads = Some([64, 1, 1]);
            let (void, i8t, i32t) = (m.void(), m.int(8), m.int(32));
            let id_ty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(id_ty);
            let gid_fn = m.function("dx.op.groupId.i32", id_ty, Some(Attr::ReadNone), false);
            let tid_fn = m.function("dx.op.threadId.i32", id_ty, Some(Attr::ReadNone), false);
            let wa_ty = m.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
            m.ptr(wa_ty);
            let wa_fn = m.function("dx.op.waveActiveOp.i32", wa_ty, Some(Attr::NoUnwind), false);
            let wp_fn = m.function("dx.op.wavePrefixOp.i32", wa_ty, Some(Attr::NoUnwind), false);
            let wb_ty = m.func_ty(i32t, vec![i32t, i32t, i8t]);
            m.ptr(wb_ty);
            let wb_fn = m.function("dx.op.waveActiveBit.i32", wb_ty, Some(Attr::NoUnwind), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k4, k93, k94, k119, k120, k121) = (
                m.i32(0),
                m.i32(1),
                m.i32(4),
                m.i32(93),
                m.i32(94),
                m.i32(119),
                m.i32(120),
                m.i32(121),
            );
            let (c0, c1, c2, c3) = (m.i8(0), m.i8(1), m.i8(2), m.i8(3));

            let u = m.call(b, gid_fn, vec![k94, k0]); // provably wave-uniform
            let d = m.call(b, tid_fn, vec![k93, k0]); // divergent

            // Uniform folds:
            let w_cnt = m.call(b, wa_fn, vec![k119, k1, c0, c1]); // -> waveAllOp(135, true)
            let w_sum = m.call(b, wa_fn, vec![k119, u, c0, c1]); // -> Mul(u, cnt)
            let w_min = m.call(b, wa_fn, vec![k119, u, c2, c1]); // -> u (0 wave ops)
            let w_max = m.call(b, wa_fn, vec![k119, u, c3, c1]); // -> u (0 wave ops)
            let w_and = m.call(b, wb_fn, vec![k120, u, c0]); // -> u (0 wave ops)
            let w_or = m.call(b, wb_fn, vec![k120, u, c1]); // -> u (0 wave ops)
            let w_xor = m.call(b, wb_fn, vec![k120, u, c2]); // -> Select((cnt&1)!=0, u, 0)
            let w_pfx = m.call(b, wp_fn, vec![k121, k4, c0, c1]); // -> Mul(4, prefix(1))
            // Divergent ops (MUST stay untouched!):
            let w_div_sum = m.call(b, wa_fn, vec![k119, d, c0, c1]);
            let w_div_and = m.call(b, wb_fn, vec![k120, d, c0]);

            for (slot, val) in [
                w_cnt, w_sum, w_min, w_max, w_and, w_or, w_xor, w_pfx, w_div_sum, w_div_and,
            ]
            .into_iter()
            .enumerate()
            {
                let s = m.i32(slot as u32);
                m.call(b, sink, vec![s, val]);
            }
            m.terminate(b, Term::Ret);

            m.optimise(ALL);
            assert_eq!(
                m.call_count("dx.op.waveActiveOp.i32"),
                1,
                "only the divergent waveActiveOp.i32 remains"
            );
            assert_eq!(
                m.call_count("dx.op.waveActiveBit.i32"),
                1,
                "only the divergent waveActiveBit.i32 remains"
            );
            assert_eq!(
                m.call_count("dx.op.waveAllOp"),
                1,
                "3 uniform waveAllOp(135, true) calls CSE to 1"
            );
            assert_eq!(m.call_count("dx.op.wavePrefixOp.i32"), 1);
            // Verify the remaining `wavePrefixOp` has constant `1` as its value operand.
            let pfx_val = m.blocks[b]
                .body
                .iter()
                .find_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.wavePrefixOp.i32" => {
                        m.int_k(args[1]).map(|(_, k)| k)
                    }
                    _ => None,
                });
            assert_eq!(pfx_val, Some(1), "prefix(4) rewritten to Mul(4, prefix(1))");
            m.write();
        }

        // Subtest B: Affine `LOOP_LIMIT` elision & counter-phi folding.
        let run_loop_case = |start: u32, end_const: Option<u32>, countdown: bool, lim: u32| -> (usize, bool) {
            let mut m = Module::default();
            let (void, i32t) = (m.void(), m.int(32));
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(rty);
            let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let pre = m.new_block();
            let head = m.new_block();
            let exit = m.new_block();
            let (k0, k1, k_start, k_lim) = (m.i32(0), m.i32(1), m.i32(start), m.i32(lim));
            let end_v = match end_const {
                Some(e) => m.i32(e),
                None => m.call(pre, reads, vec![k0, k0]),
            };
            m.terminate(pre, Term::Br(head));

            let iv = m.phi(head, i32t);
            let c = m.phi(head, i32t);
            let acc = m.phi(head, i32t);
            let iv_next = if countdown {
                m.bin(head, Bin::Sub, iv, k1)
            } else {
                m.bin(head, Bin::Add, iv, k1)
            };
            let c_next = m.bin(head, Bin::Add, c, k1);
            let next_acc = m.bin(head, Bin::Add, acc, iv);
            let title_cmp = if countdown {
                m.cmp(head, pred::NE, iv_next, k0)
            } else {
                m.cmp(head, pred::IULT, iv_next, end_v)
            };
            let lim_cmp = m.cmp(head, pred::IULT, c_next, k_lim);
            let keep = m.bin(head, Bin::And, title_cmp, lim_cmp);
            m.terminate(head, Term::CondBr(keep, head, exit));
            m.set_phi(iv, vec![(k_start, pre), (iv_next, head)]);
            m.set_phi(c, vec![(k0, pre), (c_next, head)]);
            m.set_phi(acc, vec![(k0, pre), (next_acc, head)]);

            m.call(exit, sink, vec![k0, next_acc]);
            m.terminate(exit, Term::Ret);

            m.optimise(ALL);
            let has_lim_cmp = m.blocks[head].body.iter().any(|&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Cmp(pred::IULT, _, b) if m.int_k(b) == Some((32, u64::from(lim)))
                )
            });
            m.write();
            (m.blocks[head].phis.len(), has_lim_cmp)
        };

        // 1. start=10, end=20, lim=128 (10 <= 128): check + counter phi both elided!
        assert_eq!(run_loop_case(10, Some(20), false, 128), (2, false));
        // 2. start=10, dynamic unbounded end, lim=128: check kept, counter phi dropped via `Sub`!
        assert_eq!(run_loop_case(10, None, false, 128), (2, true));
        // 3. start=10, end=200, lim=128 (190 > 128): check kept, counter phi dropped via `Sub`!
        assert_eq!(run_loop_case(10, Some(200), false, 128), (2, true));
        // 4. Countdown start=16, lim=128 (16 <= 128): check + counter phi both elided!
        assert_eq!(run_loop_case(16, None, true, 128), (2, false));
        // 5. Countdown start=0 (wraps to u32::MAX!): check MUST stay!
        assert_eq!(run_loop_case(0, None, true, 128), (2, true));

        // Subtest C: Redundant unsigned range-check fold in `simplify()`:
        // `(x < (y & 63)) & (x < 128)` -> `x < (y & 63)`.
        {
            let mut m = Module::default();
            let (void, i32t) = (m.void(), m.int(32));
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(rty);
            let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            let (k0, k1, k63, k128) = (m.i32(0), m.i32(1), m.i32(63), m.i32(128));
            let x = m.call(b, reads, vec![k0, k0]);
            let y = m.call(b, reads, vec![k0, k1]);
            let end = m.bin(b, Bin::And, y, k63);
            let c1 = m.cmp(b, pred::IULT, x, end);
            let c2 = m.cmp(b, pred::IULT, x, k128);
            let both = m.bin(b, Bin::And, c1, c2);
            let z = m.cast(b, Cast::ZExt, both, i32t);
            m.call(b, sink, vec![k0, z]);
            m.terminate(b, Term::Ret);
            m.optimise(FOLD | DEAD);
            assert_eq!(m.cmp_pred_count(pred::IULT), 1, "redundant `< 128` check folded away");
            m.write();
        }
    }

    /// W9-S1 Pass 5: `known_max_u32_under_guard` resolves `Op::Select` arms
    /// under direct, inverted (`Xor(_, true)` / `ICmp Eq(_, false)`), and
    /// conjunctive (`And`) guards, and extracts upper bounds from unsigned
    /// range predicates (`IULT`/`IULE`).
    #[test]
    fn known_max_u32_under_guard_resolves_guarded_selects_and_range_predicates() {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let reads = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k10, k31, k200, k256) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(10),
            m.i32(31),
            m.i32(200),
            m.i32(256),
        );
        let (yes, no) = (m.bool(true), m.bool(false));

        let unbounded = m.call(b, reads, vec![k0, k0]);
        let bounded = m.bin(b, Bin::And, unbounded, k31);
        let g = m.cmp(b, pred::NE, unbounded, k1);
        let other_g = m.cmp(b, pred::NE, unbounded, k2);
        let both_g = m.bin(b, Bin::And, g, other_g);
        let not_g = m.bin(b, Bin::Xor, g, yes);
        let eq_false = m.cmp(b, pred::EQ, g, no);

        let sel_direct = m.select(b, g, bounded, unbounded);
        let sel_not = m.select(b, not_g, unbounded, bounded);
        let sel_eqf = m.select(b, eq_false, unbounded, bounded);

        let lt256 = m.cmp(b, pred::IULT, unbounded, k256);
        let le200 = m.cmp(b, pred::IULE, unbounded, k200);
        let plus10 = m.bin(b, Bin::Add, unbounded, k10);
        m.terminate(b, Term::Ret);

        // Without guard: unbounded arm kills all three Select bounds.
        assert_eq!(m.known_max_u32_with(sel_direct, None, None, 8), None);
        assert_eq!(m.known_max_u32_with(sel_not, None, None, 8), None);
        assert_eq!(m.known_max_u32_with(sel_eqf, None, None, 8), None);

        // Under `g`, `both_g`, or unrelated `other_g`:
        assert_eq!(m.known_max_u32_under_guard(sel_direct, Some(g), None, None, 8), Some(31));
        assert_eq!(m.known_max_u32_under_guard(sel_direct, Some(both_g), None, None, 8), Some(31));
        assert_eq!(m.known_max_u32_under_guard(sel_direct, Some(other_g), None, None, 8), None);
        assert_eq!(m.known_max_u32_under_guard(sel_not, Some(g), None, None, 8), Some(31));
        assert_eq!(m.known_max_u32_under_guard(sel_eqf, Some(g), None, None, 8), Some(31));

        // Unsigned range predicates in `guard`:
        assert_eq!(m.known_max_u32_under_guard(unbounded, Some(lt256), None, None, 8), Some(255));
        assert_eq!(m.known_max_u32_under_guard(unbounded, Some(le200), None, None, 8), Some(200));
        assert_eq!(m.known_max_u32_under_guard(plus10, Some(lt256), None, None, 8), Some(265));
        m.write();
    }

    /// W9-S1 Pass 6: `Saturate(FMax(x, x))` / `Saturate(FMin(x, x))` ->
    /// `Saturate(x)` and `Saturate(Saturate(z))` -> `Saturate(z)`, while
    /// preserving `Saturate(FMax(x, y))` for distinct `x != y`.
    #[test]
    fn saturate_fmax_self_and_nested_saturate_fold_bit_exact() {
        let mut m = Module::default();
        let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
        let load_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_in = m.function("dx.op.loadInput.f32", load_ty, Some(Attr::ReadNone), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(un_ty);
        let un_f = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bin_ty);
        let bin_f = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, f32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k3, k4, k7, k35, k36, c0, iu) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(7),
            m.i32(35),
            m.i32(36),
            m.i8(0),
            m.undef(i32t),
        );
        let x = m.call(b, load_in, vec![k4, k0, k0, c0, iu]);
        let y = m.call(b, load_in, vec![k4, k0, k1, c0, iu]);
        let z = m.call(b, load_in, vec![k4, k0, k2, c0, iu]);

        // 1. Saturate(FMax(x, x)) -> Saturate(x)
        let fmax_xx = m.call(b, bin_f, vec![k35, x, x]);
        let s1 = m.call(b, un_f, vec![k7, fmax_xx]);
        // 2. Saturate(FMin(y, y)) -> Saturate(y)
        let fmin_yy = m.call(b, bin_f, vec![k36, y, y]);
        let s2 = m.call(b, un_f, vec![k7, fmin_yy]);
        // 3. Saturate(Saturate(z)) -> Saturate(z)
        let sz = m.call(b, un_f, vec![k7, z]);
        let s3 = m.call(b, un_f, vec![k7, sz]);
        // 4. Saturate(FMax(x, y)) (distinct operands) -> FMax MUST stay!
        let fmax_xy = m.call(b, bin_f, vec![k35, x, y]);
        let s4 = m.call(b, un_f, vec![k7, fmax_xy]);

        m.call(b, sink, vec![k0, s1]);
        m.call(b, sink, vec![k1, s2]);
        m.call(b, sink, vec![k2, s3]);
        m.call(b, sink, vec![k3, s4]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert_eq!(
            m.call_count("dx.op.binary.f32"),
            1,
            "FMax(x,x) and FMin(y,y) eliminated, while FMax(x,y) stays"
        );
        assert_eq!(
            m.call_count("dx.op.unary.f32"),
            4,
            "nested Saturate(Saturate(z)) collapsed from 5 to 4 Saturates"
        );
        m.write();
    }
}
