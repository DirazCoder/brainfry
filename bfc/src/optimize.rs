use bfformat::Op;
use std::collections::{BTreeMap, BTreeSet};

const INITIAL_TAPE_SIZE: i128 = 30_000;
const TAPE_LIMIT: i128 = 1 << 30;

/// Runs optimization passes to a fixed point and resolves jumps after each
/// structural rewrite.
///
/// Pass order is load-bearing:
///
/// 1. `fold_runs` / `fold_zero_loops` / `fold_scan_loops` /
///    `fold_generalized_linear_loops` canonicalize the raw parse into folded
///    runs, `Zero`, `Scan` and `MulAdd` groups.
/// 2. `window_pointer_ops` converts pointer walks into fixed-offset stores
///    plus one final move, and `fold_constant_stores` merges same-offset
///    stores so the value passes see one write per cell.
/// 3. `symbolic_execute` and `unroll_small_loops` delete or unroll whole
///    loops whose trip count is statically known, feeding
///    `eliminate_dead_code` longer straight-line runs of exact values.
/// 4. `eliminate_dead_stores` finishes with a backward liveness sweep that
///    removes stores no surviving read can ever observe.
///
/// Each pass either strictly shrinks the op list or rewrites it into a form
/// the remaining passes only simplify further, so the fixed-point loop
/// terminates: the tuple (loop count, op count) decreases lexicographically
/// across iterations and no pass invents new brackets.
pub fn optimize(ops: Vec<Op>) -> Vec<Op> {
    let mut current = ops;
    loop {
        let previous = current.clone();
        current = fold_runs(&current);
        current = fold_zero_loops(current);
        current = fold_scan_loops(current);
        current = fold_generalized_linear_loops(current);
        current = window_pointer_ops(&current);
        current = fold_constant_stores(current);
        current = resolve_jumps(current);
        current = symbolic_execute(current);
        current = resolve_jumps(current);
        current = unroll_small_loops(current);
        current = resolve_jumps(current);
        current = eliminate_dead_code(current);
        current = eliminate_dead_stores(current);
        current = resolve_jumps(current);
        if current == previous {
            return current;
        }
    }
}

fn fold_runs(ops: &[Op]) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        match ops[i] {
            Op::Add(_) => {
                let mut total = 0u64;
                while let Some(Op::Add(n)) = ops.get(i).copied() {
                    total += n as u64;
                    i += 1;
                }
                push_add_sub(&mut out, total, true);
            }
            Op::Sub(_) => {
                let mut total = 0u64;
                while let Some(Op::Sub(n)) = ops.get(i).copied() {
                    total += n as u64;
                    i += 1;
                }
                push_add_sub(&mut out, total, false);
            }
            Op::MoveRight(_) => {
                let mut total = 0u64;
                while let Some(Op::MoveRight(n)) = ops.get(i).copied() {
                    total += n as u64;
                    i += 1;
                }
                push_move(&mut out, total, true);
            }
            Op::MoveLeft(_) => {
                let mut total = 0u64;
                while let Some(Op::MoveLeft(n)) = ops.get(i).copied() {
                    total += n as u64;
                    i += 1;
                }
                push_move(&mut out, total, false);
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    out
}

fn push_add_sub(out: &mut Vec<Op>, total: u64, is_add: bool) {
    let mut remaining = total;
    while remaining > 0 {
        let chunk = remaining.min(u8::MAX as u64) as u8;
        out.push(if is_add {
            Op::Add(chunk)
        } else {
            Op::Sub(chunk)
        });
        remaining -= chunk as u64;
    }
}

fn push_move(out: &mut Vec<Op>, total: u64, is_right: bool) {
    let mut remaining = total;
    while remaining > 0 {
        let chunk = remaining.min(u32::MAX as u64) as u32;
        out.push(if is_right {
            Op::MoveRight(chunk)
        } else {
            Op::MoveLeft(chunk)
        });
        remaining -= chunk as u64;
    }
}

fn fold_zero_loops(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        let has_odd_step = match ops.get(i + 1) {
            Some(Op::Add(n) | Op::Sub(n)) => n & 1 == 1,
            _ => false,
        };
        if matches!(ops.get(i), Some(Op::JumpIfZero { .. }))
            && has_odd_step
            && matches!(ops.get(i + 2), Some(Op::JumpIfNonZero { .. }))
        {
            out.push(Op::Zero);
            i += 3;
        } else {
            out.push(ops[i]);
            i += 1;
        }
    }
    out
}

fn fold_scan_loops(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        let stride = match (ops.get(i), ops.get(i + 1), ops.get(i + 2)) {
            (
                Some(Op::JumpIfZero { .. }),
                Some(Op::MoveRight(n)),
                Some(Op::JumpIfNonZero { .. }),
            ) if *n <= i32::MAX as u32 => Some(*n as i32),
            (
                Some(Op::JumpIfZero { .. }),
                Some(Op::MoveLeft(n)),
                Some(Op::JumpIfNonZero { .. }),
            ) if *n <= i32::MAX as u32 => Some(-(*n as i32)),
            _ => None,
        };
        if let Some(stride) = stride {
            out.push(Op::Scan { stride });
            i += 3;
        } else {
            out.push(ops[i]);
            i += 1;
        }
    }
    out
}

/// Converts terminating linear loops into wrapping multiply-adds. The
/// counter step must be odd modulo 256; target updates may add or subtract.
fn fold_generalized_linear_loops(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        if let Some((end, deltas)) = find_linear_loop(&ops, i) {
            for (offset, factor) in deltas {
                out.push(Op::MulAdd { offset, factor });
            }
            out.push(Op::ZeroAt { offset: 0 });
            i = end;
        } else {
            out.push(ops[i]);
            i += 1;
        }
    }
    out
}

fn find_linear_loop(ops: &[Op], start: usize) -> Option<(usize, Vec<(isize, u8)>)> {
    if !matches!(ops.get(start), Some(Op::JumpIfZero { .. })) {
        return None;
    }

    let mut pointer = 0i64;
    let mut cells: BTreeMap<i64, (u8, bool)> = BTreeMap::new();
    let mut i = start + 1;
    loop {
        match ops.get(i)? {
            Op::Add(n) => {
                let cell = cells.entry(pointer).or_insert((0, false));
                cell.0 = cell.0.wrapping_add(*n);
                cell.1 = true;
                i += 1;
            }
            Op::Sub(n) => {
                let cell = cells.entry(pointer).or_insert((0, false));
                cell.0 = cell.0.wrapping_sub(*n);
                cell.1 = true;
                i += 1;
            }
            Op::MoveRight(n) => {
                pointer += *n as i64;
                cells.entry(pointer).or_insert((0, false));
                i += 1;
            }
            Op::MoveLeft(n) => {
                pointer -= *n as i64;
                cells.entry(pointer).or_insert((0, false));
                i += 1;
            }
            Op::JumpIfNonZero { .. } => break,
            _ => return None,
        }
    }

    if pointer != 0 {
        return None;
    }
    let step = cells.get(&0)?.0;
    if step & 1 == 0 || cells.values().any(|(_, written)| !written) {
        return None;
    }
    let inverse = inverse_mod_256(step);
    let deltas = cells
        .into_iter()
        .filter_map(|(offset, (delta, _))| {
            (offset != 0).then_some((offset as isize, delta.wrapping_neg().wrapping_mul(inverse)))
        })
        .collect();
    Some((i + 1, deltas))
}

fn inverse_mod_256(value: u8) -> u8 {
    let mut inverse = 1u8;
    inverse = inverse.wrapping_mul(2u8.wrapping_sub(value.wrapping_mul(inverse)));
    inverse = inverse.wrapping_mul(2u8.wrapping_sub(value.wrapping_mul(inverse)));
    inverse = inverse.wrapping_mul(2u8.wrapping_sub(value.wrapping_mul(inverse)));
    inverse = inverse.wrapping_mul(2u8.wrapping_sub(value.wrapping_mul(inverse)));
    inverse
}

fn is_window_op(op: Op) -> bool {
    matches!(
        op,
        Op::Add(_) | Op::Sub(_) | Op::MoveRight(_) | Op::MoveLeft(_) | Op::Zero
    )
}

/// Replaces straight-line pointer movement with fixed-offset accesses and a
/// single final pointer move. BoundsCheck preserves each intermediate move's
/// underflow and growth behavior before any stores in the window execute.
fn window_pointer_ops(ops: &[Op]) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        if !is_window_op(ops[i]) {
            out.push(ops[i]);
            i += 1;
            continue;
        }

        let start = i;
        while i < ops.len() && is_window_op(ops[i]) {
            i += 1;
        }
        let segment = &ops[start..i];
        let Some(transformed) = window_segment(segment) else {
            out.extend_from_slice(segment);
            continue;
        };
        out.extend(transformed);
    }
    out
}

fn window_segment(segment: &[Op]) -> Option<Vec<Op>> {
    let mut pointer = 0i128;
    let mut min_offset = 0i128;
    let mut max_offset = 0i128;
    let mut moved = false;
    let mut stores = Vec::with_capacity(segment.len());
    for op in segment {
        match *op {
            Op::MoveRight(n) => {
                pointer += n as i128;
                max_offset = max_offset.max(pointer);
                moved |= n != 0;
            }
            Op::MoveLeft(n) => {
                pointer -= n as i128;
                min_offset = min_offset.min(pointer);
                moved |= n != 0;
            }
            Op::Add(delta) => stores.push(Op::AddAt {
                offset: pointer as isize,
                delta,
            }),
            Op::Sub(delta) => stores.push(Op::AddAt {
                offset: pointer as isize,
                delta: delta.wrapping_neg(),
            }),
            Op::Zero => stores.push(Op::ZeroAt {
                offset: pointer as isize,
            }),
            _ => return None,
        }
    }
    if stores.is_empty() {
        return None;
    }
    if !window_fits(pointer, min_offset, max_offset) {
        return None;
    }
    let mut out = Vec::with_capacity(stores.len() + 2);
    if moved {
        out.push(Op::BoundsCheck {
            min_offset: min_offset as isize,
            max_offset: max_offset as isize,
        });
    }
    out.extend(stores);
    if pointer > 0 {
        out.push(Op::MoveRight(pointer as u32));
    } else if pointer < 0 {
        out.push(Op::MoveLeft(pointer.unsigned_abs() as u32));
    }
    Some(out)
}

fn window_fits(pointer: i128, min_offset: i128, max_offset: i128) -> bool {
    pointer.unsigned_abs() <= u32::MAX as u128
        && min_offset >= isize::MIN as i128
        && max_offset <= isize::MAX as i128
}

fn fold_constant_stores(ops: Vec<Op>) -> Vec<Op> {
    let mut out: Vec<Op> = Vec::with_capacity(ops.len());
    for op in ops {
        let mut next = op;
        while let Some(previous) = out.last().copied() {
            let Some(combined) = combine_stores(previous, next) else {
                break;
            };
            out.pop();
            next = combined;
        }
        out.push(next);
    }
    out
}

fn combine_stores(previous: Op, next: Op) -> Option<Op> {
    match (previous, next) {
        (Op::ZeroAt { offset: a }, Op::AddAt { offset: b, delta }) if a == b => Some(Op::SetAt {
            offset: a,
            value: delta,
        }),
        (Op::ZeroAt { offset: a }, Op::ZeroAt { offset: b }) if a == b => {
            Some(Op::ZeroAt { offset: a })
        }
        (Op::ZeroAt { offset: a }, Op::SetAt { offset: b, value }) if a == b => {
            Some(Op::SetAt { offset: a, value })
        }
        (
            Op::AddAt {
                offset: a,
                delta: x,
            },
            Op::AddAt {
                offset: b,
                delta: y,
            },
        ) if a == b => Some(Op::AddAt {
            offset: a,
            delta: x.wrapping_add(y),
        }),
        (Op::AddAt { offset: a, .. }, Op::ZeroAt { offset: b }) if a == b => {
            Some(Op::ZeroAt { offset: a })
        }
        (Op::AddAt { offset: a, .. }, Op::SetAt { offset: b, value }) if a == b => {
            Some(Op::SetAt { offset: a, value })
        }
        (
            Op::SetAt {
                offset: a,
                value: x,
            },
            Op::AddAt { offset: b, delta },
        ) if a == b => Some(Op::SetAt {
            offset: a,
            value: x.wrapping_add(delta),
        }),
        (Op::SetAt { offset: a, .. }, Op::ZeroAt { offset: b }) if a == b => {
            Some(Op::ZeroAt { offset: a })
        }
        (Op::SetAt { offset: a, .. }, Op::SetAt { offset: b, value }) if a == b => {
            Some(Op::SetAt { offset: a, value })
        }
        _ => None,
    }
}

#[derive(Clone)]
struct KnownCells {
    default: Option<u8>,
    cells: BTreeMap<i128, Option<u8>>,
}

impl KnownCells {
    fn initially_zero() -> Self {
        Self {
            default: Some(0),
            cells: BTreeMap::new(),
        }
    }

    fn unknown() -> Self {
        Self {
            default: None,
            cells: BTreeMap::new(),
        }
    }

    fn get(&self, address: i128) -> Option<u8> {
        if address < 0 {
            None
        } else {
            self.cells.get(&address).copied().unwrap_or(self.default)
        }
    }

    fn set(&mut self, address: i128, value: Option<u8>) {
        if address >= 0 {
            self.cells.insert(address, value);
        }
    }

    fn reset_at_zero(&mut self) {
        *self = Self::unknown();
        self.set(0, Some(0));
    }
}

/// Forward known-value analysis. Control-flow joins and dynamic scans are
/// rebased conservatively; only provably skipped zero-cell loops are deleted.
fn eliminate_dead_code(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut known = KnownCells::initially_zero();
    let mut pointer = 0i128;
    let mut tape_len = INITIAL_TAPE_SIZE;
    let mut i = 0;
    while i < ops.len() {
        match ops[i] {
            Op::Add(delta) => {
                let old = known.get(pointer);
                let value = old.map(|v| v.wrapping_add(delta));
                if delta != 0 || old.is_none() {
                    out.push(ops[i]);
                }
                known.set(pointer, value);
                i += 1;
            }
            Op::Sub(delta) => {
                let old = known.get(pointer);
                let value = old.map(|v| v.wrapping_sub(delta));
                if delta != 0 || old.is_none() {
                    out.push(ops[i]);
                }
                known.set(pointer, value);
                i += 1;
            }
            Op::Zero => {
                if known.get(pointer) != Some(0) {
                    out.push(Op::Zero);
                }
                known.set(pointer, Some(0));
                i += 1;
            }
            Op::MoveRight(n) => {
                pointer += n as i128;
                out.push(ops[i]);
                if pointer >= TAPE_LIMIT {
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                tape_len = tape_len.max(pointer + 1);
                i += 1;
            }
            Op::MoveLeft(n) => {
                pointer -= n as i128;
                out.push(ops[i]);
                if pointer < 0 {
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                i += 1;
            }
            Op::Output => {
                out.push(Op::Output);
                i += 1;
            }
            Op::Input => {
                out.push(Op::Input);
                known.set(pointer, None);
                i += 1;
            }
            Op::JumpIfZero { target } => {
                let close = target as usize;
                if close <= i || close >= ops.len() {
                    out.push(ops[i]);
                    known = KnownCells::unknown();
                    i += 1;
                } else if known.get(pointer) == Some(0) {
                    i = close + 1;
                } else {
                    out.extend_from_slice(&ops[i..=close]);
                    pointer = 0;
                    tape_len = 1;
                    known.reset_at_zero();
                    i = close + 1;
                }
            }
            Op::JumpIfNonZero { .. } => {
                out.push(ops[i]);
                known = KnownCells::unknown();
                i += 1;
            }
            Op::Scan { .. } => {
                if known.get(pointer) != Some(0) {
                    out.push(ops[i]);
                    pointer = 0;
                    tape_len = 1;
                    known.reset_at_zero();
                }
                i += 1;
            }
            Op::BoundsCheck {
                min_offset,
                max_offset,
            } => {
                let min = pointer + min_offset as i128;
                let max = pointer + max_offset as i128;
                if !(0..TAPE_LIMIT).contains(&min) || max >= TAPE_LIMIT {
                    out.push(ops[i]);
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                if max >= tape_len {
                    out.push(ops[i]);
                    tape_len = tape_len.max(max + 1);
                }
                i += 1;
            }
            Op::AddAt { offset, delta } => {
                let address = pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    out.push(ops[i]);
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                let was_allocated = address < tape_len;
                let old = known.get(address);
                let value = old.map(|v| v.wrapping_add(delta));
                if !(delta == 0 && was_allocated) {
                    if old == Some(0) {
                        out.push(Op::SetAt {
                            offset,
                            value: delta,
                        });
                    } else {
                        out.push(ops[i]);
                    }
                }
                tape_len = tape_len.max(address + 1);
                known.set(address, value);
                i += 1;
            }
            Op::ZeroAt { offset } => {
                let address = pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    out.push(ops[i]);
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                if known.get(address) != Some(0) || address >= tape_len {
                    out.push(ops[i]);
                }
                tape_len = tape_len.max(address + 1);
                known.set(address, Some(0));
                i += 1;
            }
            Op::SetAt { offset, value } => {
                let address = pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    out.push(ops[i]);
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                if known.get(address) != Some(value) || address >= tape_len {
                    out.push(ops[i]);
                }
                tape_len = tape_len.max(address + 1);
                known.set(address, Some(value));
                i += 1;
            }
            Op::MulAdd { offset, factor } => {
                let source = known.get(pointer);
                if source == Some(0) {
                    i += 1;
                    continue;
                }
                let address = pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    out.push(ops[i]);
                    out.extend_from_slice(&ops[i + 1..]);
                    break;
                }
                if let Some(source) = source {
                    let delta = source.wrapping_mul(factor);
                    let was_allocated = address < tape_len;
                    let old = known.get(address);
                    let value = old.map(|v| v.wrapping_add(delta));
                    if !(delta == 0 && was_allocated) {
                        if old == Some(0) {
                            out.push(Op::SetAt {
                                offset,
                                value: delta,
                            });
                        } else {
                            out.push(Op::AddAt { offset, delta });
                        }
                    }
                    tape_len = tape_len.max(address + 1);
                    known.set(address, value);
                } else {
                    out.push(ops[i]);
                    known.set(address, None);
                }
                i += 1;
            }
        }
    }
    out
}

fn resolve_jumps(ops: Vec<Op>) -> Vec<Op> {
    let mut resolved = ops;
    let mut open_brackets: Vec<usize> = Vec::new();
    for i in 0..resolved.len() {
        match resolved[i] {
            Op::JumpIfZero { .. } => open_brackets.push(i),
            Op::JumpIfNonZero { .. } => {
                let open_index = open_brackets
                    .pop()
                    .expect("unbalanced brackets survived parsing");
                resolved[open_index] = Op::JumpIfZero { target: i as u32 };
                resolved[i] = Op::JumpIfNonZero {
                    target: open_index as u32,
                };
            }
            _ => {}
        }
    }
    resolved
}

// ---------------------------------------------------------------------------
// Phase 1 passes: pure IR-to-IR, no new instructions
// ---------------------------------------------------------------------------

/// Maximum trip count `unroll_small_loops` will unroll. Past this the body
/// copy count stops paying for itself and the loop stays a loop.
const UNROLL_MAX_TRIPS: usize = 16;

/// Maximum body length `unroll_small_loops` considers at all, so a walk
/// over an unrollable body stays bounded even in a pathological file.
const UNROLL_MAX_BODY: usize = 64;

/// Abstract state shared by the forward-walking passes: the pointer's
/// absolute position, the allocated tape length so far, and the map of
/// known cell values. `eliminate_dead_code` keeps its own copy of this walk
/// inside itself; `symbolic_execute` and `unroll_small_loops` share this
/// one so the two can never disagree about what a straight-line op does.
#[derive(Clone)]
struct ForwardState {
    pointer: i128,
    tape_len: i128,
    known: KnownCells,
}

/// What one step of forward tracking concluded about an op.
enum StepOutcome {
    /// The op executed fine on the abstract tape; state was updated.
    Continued,
    /// The op provably errors at runtime (underflow or past the 1 GiB
    /// cap): nothing after it ever runs, so callers must stop tracking and
    /// copy the rest of the program unchanged.
    Errored,
    /// A dynamic construct (a scan) whose pointer result cannot be known:
    /// callers must rebase to a fresh relative frame, exactly like
    /// `eliminate_dead_code` does.
    Dynamic,
}

impl ForwardState {
    fn new() -> Self {
        Self {
            pointer: 0,
            tape_len: INITIAL_TAPE_SIZE,
            known: KnownCells::initially_zero(),
        }
    }

    /// The conservative rebase `eliminate_dead_code` applies after a kept
    /// loop or scan: the exit cell is 0 (that is why the loop exited), but
    /// nothing else is known, and only the current cell is surely allocated.
    fn rebase(&mut self) {
        self.pointer = 0;
        self.tape_len = 1;
        self.known.reset_at_zero();
    }

    /// Applies one non-jump op to the abstract state without emitting
    /// anything. Mirrors `eliminate_dead_code`'s straight-line arms exactly:
    /// any divergence here would make the value passes disagree about the
    /// same program.
    fn step(&mut self, op: Op) -> StepOutcome {
        match op {
            Op::Add(n) => {
                let value = self.known.get(self.pointer);
                self.known
                    .set(self.pointer, value.map(|v| v.wrapping_add(n)));
                StepOutcome::Continued
            }
            Op::Sub(n) => {
                let value = self.known.get(self.pointer);
                self.known
                    .set(self.pointer, value.map(|v| v.wrapping_sub(n)));
                StepOutcome::Continued
            }
            Op::Zero => {
                self.known.set(self.pointer, Some(0));
                StepOutcome::Continued
            }
            Op::MoveRight(n) => {
                self.pointer += n as i128;
                if self.pointer >= TAPE_LIMIT {
                    return StepOutcome::Errored;
                }
                self.tape_len = self.tape_len.max(self.pointer + 1);
                StepOutcome::Continued
            }
            Op::MoveLeft(n) => {
                self.pointer -= n as i128;
                if self.pointer < 0 {
                    return StepOutcome::Errored;
                }
                StepOutcome::Continued
            }
            Op::Output => StepOutcome::Continued,
            Op::Input => {
                self.known.set(self.pointer, None);
                StepOutcome::Continued
            }
            Op::AddAt { offset, delta } => {
                let address = self.pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    return StepOutcome::Errored;
                }
                let old = self.known.get(address);
                self.known.set(address, old.map(|v| v.wrapping_add(delta)));
                self.tape_len = self.tape_len.max(address + 1);
                StepOutcome::Continued
            }
            Op::ZeroAt { offset } => {
                let address = self.pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    return StepOutcome::Errored;
                }
                self.known.set(address, Some(0));
                self.tape_len = self.tape_len.max(address + 1);
                StepOutcome::Continued
            }
            Op::SetAt { offset, value } => {
                let address = self.pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    return StepOutcome::Errored;
                }
                self.known.set(address, Some(value));
                self.tape_len = self.tape_len.max(address + 1);
                StepOutcome::Continued
            }
            Op::MulAdd { offset, factor } => {
                // The op only touches its target when the source cell is
                // nonzero, so an unknown source leaves the target unknown
                // and a zero source skips entirely — including skipping the
                // target's bounds effects.
                let Some(source) = self.known.get(self.pointer) else {
                    let address = self.pointer + offset as i128;
                    if !(0..TAPE_LIMIT).contains(&address) {
                        return StepOutcome::Errored;
                    }
                    self.known.set(address, None);
                    return StepOutcome::Continued;
                };
                if source == 0 {
                    return StepOutcome::Continued;
                }
                let address = self.pointer + offset as i128;
                if !(0..TAPE_LIMIT).contains(&address) {
                    return StepOutcome::Errored;
                }
                let old = self.known.get(address);
                self.known.set(
                    address,
                    old.map(|v| v.wrapping_add(source.wrapping_mul(factor))),
                );
                self.tape_len = self.tape_len.max(address + 1);
                StepOutcome::Continued
            }
            Op::BoundsCheck {
                min_offset,
                max_offset,
            } => {
                let min = self.pointer + min_offset as i128;
                let max = self.pointer + max_offset as i128;
                if !(0..TAPE_LIMIT).contains(&min) || max >= TAPE_LIMIT {
                    return StepOutcome::Errored;
                }
                self.tape_len = self.tape_len.max(max.max(min) + 1);
                StepOutcome::Continued
            }
            Op::Scan { .. } => StepOutcome::Dynamic,
            // Loops are handled by each caller: `symbolic_execute` tries to
            // run them, `unroll_small_loops` tries to unroll them, and
            // `eliminate_dead_code` keeps or deletes them by entry value.
            Op::JumpIfZero { .. } | Op::JumpIfNonZero { .. } => {
                unreachable!("jump ops are dispatched by the passes, not stepped")
            }
        }
    }
}

/// `sym_exec`: bounded symbolic execution. Walks the op list maintaining
/// exact abstract values and deletes loops whose entry cell is statically
/// known to be 0 (the body never runs; the header's read is always in
/// bounds, so nothing observable is lost). Loops with a known nonzero entry
/// are kept and the walk rebases, exactly like `eliminate_dead_code`, which
/// runs after this and handles the same shapes redundantly on purpose: this
/// pass sees the program before dead-store elimination has rewritten stores
/// into full overwrites, so the two together converge faster than either
/// alone.
fn symbolic_execute(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut state = ForwardState::new();
    let mut i = 0;
    while i < ops.len() {
        let close = match ops[i] {
            Op::JumpIfZero { target } => target as usize,
            _ => {
                // Straight-line op: track it for the entry values of later
                // loops; deleting redundant straight-line stores remains
                // `eliminate_dead_code`'s job.
                match state.step(ops[i]) {
                    StepOutcome::Continued => {
                        out.push(ops[i]);
                        i += 1;
                    }
                    StepOutcome::Errored => {
                        out.extend_from_slice(&ops[i..]);
                        return out;
                    }
                    StepOutcome::Dynamic => {
                        out.push(ops[i]);
                        state.rebase();
                        i += 1;
                    }
                }
                continue;
            }
        };
        if close <= i || close >= ops.len() {
            out.push(ops[i]);
            state.known = KnownCells::unknown();
            i += 1;
            continue;
        }
        match state.known.get(state.pointer) {
            // Entry cell statically zero: the body never runs. The loop is
            // dead — but only the header's read happens, and the pointer is
            // always in bounds, so nothing observable is lost by deleting it.
            Some(0) => {
                i = close + 1;
            }
            Some(_) => {
                // Entry known and nonzero: the analysis could in principle
                // run the loop to completion here, but materializing a
                // folded loop's writes back into straight-line stores has
                // subtle ordering interactions with the windowing pass
                // (the fixed point re-runs it after this pass moves the
                // pointer). Keep the loop untouched and rebase, exactly
                // like `eliminate_dead_code` does; `unroll_small_loops`
                // handles the small-trip-count cases as pure stores.
                out.extend_from_slice(&ops[i..=close]);
                state.rebase();
                i = close + 1;
            }
            None => {
                out.extend_from_slice(&ops[i..=close]);
                state.rebase();
                i = close + 1;
            }
        }
    }
    out
}

/// `loop_unroll`: turns loops with a statically known entry value and a
/// small trip count (≤ [`UNROLL_MAX_TRIPS`]) into straight-line offset
/// stores. The body must consist only of window ops (arithmetic, moves,
/// zeroing), net zero pointer movement per iteration and no I/O, so the
/// unrolled stores are exact for every runtime input: cells the caller
/// already knows become `SetAt` constants; cells it does not know become
/// one accumulated `AddAt` per offset, which is exact because addition
/// commutes and only `Add`/`Sub` can touch an unknown cell between full
/// overwrites.
///
/// Bounds safety: the per-iteration relative excursion is identical every
/// iteration (net-zero movement), so one upfront `BoundsCheck { min, max }`
/// over the union of excursions reproduces the original's underflow error
/// and tape growth exactly, before any store fires — never masking an
/// error that would have occurred, even on cells that are only written.
fn unroll_small_loops(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut state = ForwardState::new();
    let mut i = 0;
    while i < ops.len() {
        let close = match ops[i] {
            Op::JumpIfZero { target } => target as usize,
            _ => {
                match state.step(ops[i]) {
                    StepOutcome::Continued => {
                        out.push(ops[i]);
                        i += 1;
                    }
                    StepOutcome::Errored => {
                        out.extend_from_slice(&ops[i..]);
                        return out;
                    }
                    StepOutcome::Dynamic => {
                        out.push(ops[i]);
                        state.rebase();
                        i += 1;
                    }
                }
                continue;
            }
        };
        if close <= i || close >= ops.len() {
            out.push(ops[i]);
            state.known = KnownCells::unknown();
            i += 1;
            continue;
        }
        match state.known.get(state.pointer) {
            Some(0) => {
                // Dead loop: never entered, nothing to unroll.
                i = close + 1;
            }
            Some(entry) => {
                match try_unroll_loop(&ops[i..=close], entry, &state) {
                    Some((stores, tape_grew_to, final_cells)) => {
                        out.extend(stores);
                        if let Some(grew_to) = tape_grew_to {
                            state.tape_len = state.tape_len.max(grew_to + 1);
                        }
                        for (offset, cell) in final_cells {
                            let address = state.pointer + offset;
                            match cell {
                                SimCell::Known(value) => state.known.set(address, Some(value)),
                                SimCell::Unknown => state.known.set(address, None),
                            }
                        }
                    }
                    None => {
                        out.extend_from_slice(&ops[i..=close]);
                        state.rebase();
                    }
                }
                i = close + 1;
            }
            None => {
                out.extend_from_slice(&ops[i..=close]);
                state.rebase();
                i = close + 1;
            }
        }
    }
    out
}

/// One simulated cell inside an unroll candidate: either an exact constant,
/// or a cell whose pre-loop value the caller does not know. Unknown cells
/// carry their exact net delta alongside (in `Tracked`), accumulated
/// between full overwrites.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SimCell {
    Known(u8),
    Unknown,
}

/// What a successful unroll yields: replacement ops, the tape length the
/// unroll grew to (if it did), and the final value of every touched cell.
type Unrolled = (Vec<Op>, Option<i128>, Vec<(i128, SimCell)>);

/// A simulated cell plus the net `Add`/`Sub` total applied to it since its
/// last full overwrite.
#[derive(Clone, Copy)]
struct Tracked {
    cell: SimCell,
    delta: u8,
}

/// Applies one window op to the relative-frame simulation in
/// `try_unroll_loop`. Callers filter the body with `is_window_op` first.
fn simulate_window_op(
    cells: &mut BTreeMap<i128, Tracked>,
    pointer: &mut i128,
    min_off: &mut i128,
    max_off: &mut i128,
    op: Op,
) {
    match op {
        Op::Add(n) => {
            let cell = cells.get_mut(pointer).unwrap();
            cell.cell = match cell.cell {
                SimCell::Known(v) => SimCell::Known(v.wrapping_add(n)),
                SimCell::Unknown => SimCell::Unknown,
            };
            cell.delta = cell.delta.wrapping_add(n);
        }
        Op::Sub(n) => {
            let cell = cells.get_mut(pointer).unwrap();
            cell.cell = match cell.cell {
                SimCell::Known(v) => SimCell::Known(v.wrapping_sub(n)),
                SimCell::Unknown => SimCell::Unknown,
            };
            cell.delta = cell.delta.wrapping_sub(n);
        }
        Op::Zero => {
            let cell = cells.get_mut(pointer).unwrap();
            cell.cell = SimCell::Known(0);
            cell.delta = 0;
        }
        Op::MoveRight(n) => {
            *pointer += n as i128;
            *max_off = (*max_off).max(*pointer);
        }
        Op::MoveLeft(n) => {
            *pointer -= n as i128;
            *min_off = (*min_off).min(*pointer);
        }
        _ => unreachable!("body filtered to window ops above"),
    }
}

/// Simulates the loop `loop_ops[0] == JumpIfZero` … `JumpIfNonZero` with a
/// known entry value and returns `(stores, grew_to, final_cells)`: the
/// straight-line replacement, the tape index the original would have grown
/// the allocation to (if any), and the final per-offset cell states for the
/// caller's forward-state update. `state` is the caller's forward state,
/// used for the pre-loop value of every cell the body touches.
fn try_unroll_loop(loop_ops: &[Op], entry: u8, state: &ForwardState) -> Option<Unrolled> {
    let body = &loop_ops[1..loop_ops.len() - 1];
    if body.is_empty() || body.len() > UNROLL_MAX_BODY {
        return None;
    }
    if !body.iter().all(|op| is_window_op(*op)) {
        return None;
    }

    // Relative-frame simulation. `cells` maps body-relative offsets to the
    // per-offset tracked state: `Known(v)` tracks the cell's exact value,
    // `Unknown` tracks a cell whose pre-loop value the caller does not know,
    // which only `Add`/`Sub` can touch between full overwrites — so its
    // accumulated `delta` alone is exact.
    let mut cells: BTreeMap<i128, Tracked> = BTreeMap::new();
    cells.insert(
        0,
        Tracked {
            cell: SimCell::Known(entry),
            delta: 0,
        },
    );
    // Simulate iteration by iteration. An offset is seeded with the
    // caller's pre-loop knowledge the first time the body touches it, so
    // `SetAt` emission can tell a changed constant from an unchanged one.
    let mut min_off = 0i128;
    let mut max_off = 0i128;
    let mut trips = 0usize;
    loop {
        if cells[&0].cell == SimCell::Known(0) {
            break;
        }
        trips += 1;
        if trips > UNROLL_MAX_TRIPS {
            return None;
        }
        let mut pointer = 0i128;
        for &op in body {
            cells.entry(pointer).or_insert_with(|| Tracked {
                cell: state
                    .known
                    .get(state.pointer + pointer)
                    .map_or(SimCell::Unknown, SimCell::Known),
                delta: 0,
            });
            simulate_window_op(&mut cells, &mut pointer, &mut min_off, &mut max_off, op);
        }
        if pointer != 0 {
            // Net pointer movement per iteration: offsets would differ per
            // iteration and no single store list could be exact.
            return None;
        }
    }

    // Emit: one upfront bounds check covering the union of excursions —
    // only when the original could error or grow (min < 0 means the
    // original would die with an underflow mid-iteration; max past the
    // allocated end means it would grow, which is observable through the
    // growth error paths even on cells that are only written).
    let mut stores = Vec::with_capacity(cells.len() + 1);
    let grew = max_off > 0 && state.pointer + max_off >= state.tape_len;
    if min_off < 0 || grew {
        stores.push(Op::BoundsCheck {
            min_offset: min_off as isize,
            max_offset: max_off as isize,
        });
    }
    let tape_grew_to = if grew {
        Some(state.pointer + max_off)
    } else {
        None
    };
    let mut final_cells = Vec::with_capacity(cells.len());
    for (offset, tracked) in &cells {
        final_cells.push((*offset, tracked.cell));
        match tracked.cell {
            SimCell::Known(value) => {
                let initial = state.known.get(state.pointer + offset);
                if initial != Some(value) {
                    stores.push(Op::SetAt {
                        offset: *offset as isize,
                        value,
                    });
                }
            }
            SimCell::Unknown => {
                if tracked.delta != 0 {
                    stores.push(Op::AddAt {
                        offset: *offset as isize,
                        delta: tracked.delta,
                    });
                }
            }
        }
    }
    Some((stores, tape_grew_to, final_cells))
}

/// `dead_store_elim`: backward liveness over the structured loop tree.
/// A store is deleted when its target cell is provably overwritten (by a
/// full overwrite: `SetAt` / `ZeroAt` / `Zero`) before it is read — by
/// `Add` / `Sub` / `AddAt` / `MulAdd` / `.` / `,` / a loop-condition check
/// / a scan — on every control-flow path through the loop structure.
///
/// The analysis runs as global rounds: one backward walk over the flat op
/// list per round, carrying each loop's live-in estimate across its back
/// edge, until no estimate changes. Seeding every estimate at "nothing
/// live" makes the sequence of rounds monotone increasing, so it converges
/// after at most (loops × distinct cell addresses) rounds — solving each
/// loop's dataflow by nested re-iteration instead would be exponential in
/// nesting depth. Three invariants keep deletion sound:
///
/// - *Frame stability:* liveness is tracked in absolute cell addresses, so
///   it is only precise where the pointer position is statically known.
///   Loops whose body has net-zero pointer movement and no scan keep the
///   frame; every other loop is a barrier seeded "all cells live", and
///   nothing inside it is deleted (its iterations touch different
///   addresses, so a body-internal kill proves nothing).
/// - *Allocation effects:* a store to a not-yet-allocated cell grows the
///   tape, and growth is observable (`GrowFailed` / `TapeLimitExceeded`).
///   A store is only deleted when its address is provably inside the
///   allocated tape *at that point* (a forward lower-bound walk mirrors
///   `eliminate_dead_code`'s tape-length tracking), so deletion can never
///   mask a growth error — even on cells that are only ever written.
/// - *Simultaneity:* deletions in the final round are all justified
///   against the fixed point; deleting intermediate dead overwrites
///   preserves "a later full overwrite exists before any read" for every
///   other dead store, so one sweep is sound and the pipeline's fixed
///   point peels away any remaining layers.
fn eliminate_dead_stores(ops: Vec<Op>) -> Vec<Op> {
    // Bracket pairing in both directions. `resolve_jumps` guarantees
    // balance; a hand-built list that is not simply keeps every op.
    let mut open_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut close_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut stack: Vec<usize> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        match op {
            Op::JumpIfZero { .. } => stack.push(i),
            Op::JumpIfNonZero { .. } => match stack.pop() {
                Some(open) => {
                    open_of.insert(i, open);
                    close_of.insert(open, i);
                }
                None => return ops,
            },
            _ => {}
        }
    }
    if !stack.is_empty() {
        return ops;
    }

    // Frame stability per loop, bottom-up: a loop keeps the pointer frame
    // exactly when its body has no scan, no net pointer movement of its
    // own, and every inner loop is itself frame-stable (an inner loop with
    // nonzero net movement leaves the outer pointer iteration-dependent,
    // and an inner scan leaves it unknown).
    fn loop_stable(
        ops: &[Op],
        open_of: &BTreeMap<usize, usize>,
        open: usize,
        close: usize,
        cache: &mut BTreeMap<usize, bool>,
    ) -> bool {
        if let Some(&stable) = cache.get(&open) {
            return stable;
        }
        cache.insert(open, true); // guard against (impossible) recursion
        let mut i = open + 1;
        let mut delta: i128 = 0;
        let mut stable = true;
        while i < close {
            match ops[i] {
                Op::MoveRight(n) => delta += n as i128,
                Op::MoveLeft(n) => delta -= n as i128,
                Op::Scan { .. } => stable = false,
                Op::JumpIfNonZero { .. } => {
                    // A nested loop: its own stability is compositional
                    // (checked recursively; the recursion already covered
                    // its whole span, so the walk just continues past the
                    // close bracket like any other op).
                    let inner_open = open_of[&i];
                    if !loop_stable(ops, open_of, inner_open, i, cache) {
                        stable = false;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let stable = stable && delta == 0;
        cache.insert(open, stable);
        stable
    }
    let mut stability: BTreeMap<usize, bool> = BTreeMap::new();
    for (&open, &close) in &close_of {
        loop_stable(&ops, &open_of, open, close, &mut stability);
    }

    // Forward walk: absolute pointer position and an allocated-length
    // lower bound at every op, for the allocation invariant. Pointer
    // knowledge survives only frame-stable loops; unstable loops and scans
    // poison it from that point on (it never becomes known again — there
    // is no absolute anchor left to rebase from).
    let mut pointer_at: Vec<Option<i128>> = vec![None; ops.len()];
    let mut len_lb: Vec<i128> = vec![INITIAL_TAPE_SIZE; ops.len()];

    #[allow(clippy::too_many_arguments)]
    fn forward_frame(
        ops: &[Op],
        close_of: &BTreeMap<usize, usize>,
        stability: &BTreeMap<usize, bool>,
        start: usize,
        end: usize,
        pointer: Option<i128>,
        allocated: i128,
        pointer_at: &mut [Option<i128>],
        len_lb: &mut [i128],
    ) {
        let mut pointer = pointer;
        let mut allocated = allocated;
        let mut i = start;
        while i < end {
            pointer_at[i] = pointer;
            len_lb[i] = allocated;
            if let Op::JumpIfZero { .. } = ops[i] {
                let close = close_of[&i];
                // Walk the body linearly: when an op inside the body runs,
                // everything before it in the same iteration already ran,
                // so its allocation lower bound is sound. The body's growth
                // is NOT guaranteed past the close (the loop may run zero
                // times), so `allocated` resumes from its pre-loop value.
                forward_frame(
                    ops,
                    close_of,
                    stability,
                    i + 1,
                    close,
                    pointer,
                    allocated,
                    pointer_at,
                    len_lb,
                );
                // A stable loop's close bracket reads the entry cell, which
                // the stable pointer still names; an unstable loop's close
                // sits wherever the last iteration drifted.
                pointer_at[close] = if stability[&i] { pointer } else { None };
                len_lb[close] = allocated;
                pointer = if stability[&i] { pointer } else { None };
                i = close + 1;
                continue;
            }
            let p = pointer;
            match (ops[i], p) {
                (Op::MoveRight(n), Some(p)) => {
                    if p + n as i128 >= TAPE_LIMIT {
                        pointer = None;
                    } else {
                        pointer = Some(p + n as i128);
                        allocated = allocated.max(p + n as i128 + 1);
                    }
                }
                (Op::MoveLeft(n), Some(p)) => {
                    if p - (n as i128) < 0 {
                        pointer = None;
                    } else {
                        pointer = Some(p - n as i128);
                    }
                }
                (Op::Scan { .. }, _) => pointer = None,
                (
                    Op::AddAt { offset, .. } | Op::ZeroAt { offset } | Op::SetAt { offset, .. },
                    Some(p),
                ) if (0..TAPE_LIMIT).contains(&(p + offset as i128)) => {
                    allocated = allocated.max(p + offset as i128 + 1);
                }
                // Unknown pointer, an address that makes the op error (so
                // nothing after it runs), or an op with no statically
                // provable address: leave both walk values unchanged.
                _ => {}
            }
            i += 1;
        }
    }
    forward_frame(
        &ops,
        &close_of,
        &stability,
        0,
        ops.len(),
        Some(0),
        INITIAL_TAPE_SIZE,
        &mut pointer_at,
        &mut len_lb,
    );

    // Backward liveness, global rounds. Estimates start at "nothing live"
    // for frame-stable loops and at "all live" for unstable ones (which is
    // absorbing, so an unstable loop stays a full barrier), and they only
    // grow, so the round loop terminates; deletions are only recorded in a
    // final round whose live sets are the fixed point.
    let mut estimate: BTreeMap<usize, LiveCells> = close_of
        .keys()
        .map(|&open| {
            (
                open,
                if stability[&open] {
                    LiveCells::dead()
                } else {
                    LiveCells::all_live()
                },
            )
        })
        .collect();
    let mut dead = vec![false; ops.len()];
    loop {
        if !dse_round(
            &ops,
            &open_of,
            &stability,
            &mut estimate,
            &pointer_at,
            &len_lb,
            &mut dead,
            false,
        ) {
            // Nothing changed: this round's live sets are the fixed point.
            // Run it once more, recording deletions.
            dse_round(
                &ops,
                &open_of,
                &stability,
                &mut estimate,
                &pointer_at,
                &len_lb,
                &mut dead,
                true,
            );
            break;
        }
    }

    ops.into_iter()
        .zip(dead)
        .filter(|(_, dead)| !*dead)
        .map(|(op, _)| op)
        .collect()
}

/// One backward walk over the whole flat op list, threading `live` (the
/// liveness at the end) backward through every op, updating each loop's
/// live-in `estimate` at its opening bracket. Returns whether any estimate
/// changed. `record` marks deletable stores in `dead` — callers only set it
/// on the final round, after convergence.
#[allow(clippy::too_many_arguments)]
fn dse_round(
    ops: &[Op],
    open_of: &BTreeMap<usize, usize>,
    stability: &BTreeMap<usize, bool>,
    estimate: &mut BTreeMap<usize, LiveCells>,
    pointer_at: &[Option<i128>],
    len_lb: &[i128],
    dead: &mut [bool],
    record: bool,
) -> bool {
    let mut changed = false;
    let mut live = LiveCells::dead();
    // Post-loop liveness per open bracket, saved at each close so the
    // opening bracket can merge its skip edge (fall-through past the loop).
    let mut post_stack: Vec<(usize, LiveCells)> = Vec::new();
    // Depth of enclosing frame-unstable loops: inside one, recorded
    // addresses belong to iteration 1 only, so no store may be deleted.
    let mut unstable_depth = 0usize;
    let mut i = ops.len();
    while i > 0 {
        i -= 1;
        match ops[i] {
            Op::JumpIfNonZero { .. } => {
                let Some(&open) = open_of.get(&i) else {
                    // Unpaired close (cannot happen after resolve_jumps,
                    // but a hand-built list may contain one): read barrier.
                    live = LiveCells::all_live();
                    continue;
                };
                // Save the liveness arriving from just past the close (the
                // loop's exit path) for the opening bracket's skip edge.
                post_stack.push((open, live.clone()));
                // Back edge: the body start re-enters with the loop's
                // current live-in estimate. For an unstable loop that
                // estimate is "all live" (seeded, and absorbing), which is
                // exactly the sound barrier its unknown iteration-dependent
                // reads require.
                live.union(&estimate[&open]);
                if let Some(p) = pointer_at[i] {
                    live.read(p);
                } else {
                    live = LiveCells::all_live();
                }
                if !stability[&open] {
                    unstable_depth += 1;
                }
            }
            Op::JumpIfZero { .. } => {
                // Merge the saved exit-path liveness (the skip edge: the
                // loop not running jumps straight to just past the close).
                match post_stack.last() {
                    Some(&(open, _)) if open == i => {
                        let (_, post) = post_stack.pop().unwrap();
                        live.union(&post);
                        if !stability[&open] {
                            unstable_depth -= 1;
                        }
                    }
                    // Unpaired open (defensive, same as above): barrier.
                    _ => live = LiveCells::all_live(),
                }
                let record_op = record && unstable_depth == 0;
                dead_stores_op(ops[i], i, &mut live, pointer_at, len_lb, dead, record_op);
                if estimate[&i] != live {
                    estimate.insert(i, live.clone());
                    changed = true;
                }
            }
            op => {
                let record_op = record && unstable_depth == 0;
                dead_stores_op(op, i, &mut live, pointer_at, len_lb, dead, record_op);
            }
        }
    }
    changed
}

/// Liveness state: `Some(set)` = exactly these absolute cell addresses are
/// read before being fully overwritten; `None` = a read exists that cannot
/// be localized (scan, unknown pointer, unbalanced loop), so every cell
/// must be treated as live. `None` is absorbing: a barrier's reads can
/// touch any cell, and no kill below it can restore precision.
#[derive(Clone, PartialEq, Eq)]
struct LiveCells(Option<BTreeSet<i128>>);

impl LiveCells {
    fn dead() -> Self {
        LiveCells(Some(BTreeSet::new()))
    }

    fn all_live() -> Self {
        LiveCells(None)
    }

    fn read(&mut self, address: i128) {
        if let Some(set) = &mut self.0 {
            set.insert(address);
        }
    }

    fn overwritten(&mut self, address: i128) {
        if let Some(set) = &mut self.0 {
            set.remove(&address);
        }
    }

    fn union(&mut self, other: &LiveCells) {
        match (&mut self.0, &other.0) {
            (Some(a), Some(b)) => a.extend(b),
            _ => self.0 = None,
        }
    }

    fn contains(&self, address: i128) -> bool {
        match &self.0 {
            None => true,
            Some(set) => set.contains(&address),
        }
    }
}

/// Processes one op backward: first the deletion decision against the live
/// set as it stands (which is the liveness *after* this op), then the
/// transfer to the liveness before it. `record` gates deletion marking.
fn dead_stores_op(
    op: Op,
    i: usize,
    live: &mut LiveCells,
    pointer_at: &[Option<i128>],
    len_lb: &[i128],
    dead: &mut [bool],
    record: bool,
) {
    let pointer = pointer_at[i];
    let address = |offset: isize| pointer.map(|p| p + offset as i128);
    // A store to `addr` is deletable when the address is known, provably
    // allocated (growth effects preserved), and dead (no read before a full
    // overwrite on any path).
    let deletable = |addr: Option<i128>| matches!(addr, Some(a) if a >= 0 && a < len_lb[i] && !live.contains(a));
    match op {
        Op::Add(_) | Op::Sub(_) => {
            if record && deletable(pointer) {
                dead[i] = true;
            }
            if let Some(p) = pointer {
                live.read(p);
            } else {
                *live = LiveCells::all_live();
            }
        }
        Op::Zero => {
            if record && deletable(pointer) {
                dead[i] = true;
            }
            if let Some(p) = pointer {
                live.overwritten(p);
            }
        }
        Op::AddAt { offset, .. } => {
            let addr = address(offset);
            if record && deletable(addr) {
                dead[i] = true;
            }
            if let Some(a) = addr {
                live.read(a);
            } else {
                *live = LiveCells::all_live();
            }
        }
        Op::ZeroAt { offset } => {
            let addr = address(offset);
            if record && deletable(addr) {
                dead[i] = true;
            }
            if let Some(a) = addr {
                live.overwritten(a);
            }
        }
        Op::SetAt { offset, .. } => {
            let addr = address(offset);
            if record && deletable(addr) {
                dead[i] = true;
            }
            if let Some(a) = addr {
                live.overwritten(a);
            }
        }
        Op::MulAdd { offset, .. } => {
            // Reads its source and, when the source is nonzero, reads and
            // adds into its target: deletable exactly when the target is
            // dead (the source read feeds only the dead write, and the
            // target access only happens when the write does).
            let dst = address(offset);
            if record && deletable(dst) {
                dead[i] = true;
            }
            match (pointer, dst) {
                (Some(s), Some(d)) => {
                    live.read(s);
                    live.read(d);
                }
                _ => *live = LiveCells::all_live(),
            }
        }
        Op::Output | Op::Input => {
            // Output reads the current cell; input must be treated as a
            // read too, because EOF leaves the cell unchanged.
            if let Some(p) = pointer {
                live.read(p);
            } else {
                *live = LiveCells::all_live();
            }
        }
        Op::JumpIfZero { .. } | Op::JumpIfNonZero { .. } => {
            // The loop-condition check reads the current cell.
            if let Some(p) = pointer {
                live.read(p);
            } else {
                *live = LiveCells::all_live();
            }
        }
        Op::Scan { .. } => *live = LiveCells::all_live(),
        // Bounds checks and moves touch no cell values; their growth is
        // already accounted for by the allocation invariant.
        Op::MoveRight(_) | Op::MoveLeft(_) | Op::BoundsCheck { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bracketed(body: &[Op]) -> Vec<Op> {
        let mut ops = vec![Op::JumpIfZero { target: 0 }];
        ops.extend_from_slice(body);
        ops.push(Op::JumpIfNonZero { target: 0 });
        resolve_jumps(ops)
    }

    #[test]
    fn run_folding_accumulates_counts_and_splits_large_runs() {
        assert_eq!(
            fold_runs(&[
                Op::Add(4),
                Op::Add(3),
                Op::Sub(2),
                Op::MoveRight(4),
                Op::MoveRight(5)
            ]),
            vec![Op::Add(7), Op::Sub(2), Op::MoveRight(9)]
        );
        assert_eq!(
            fold_runs(&[Op::Add(255), Op::Add(1)]),
            vec![Op::Add(255), Op::Add(1)]
        );
        assert!(fold_runs(&[Op::MoveLeft(0)]).is_empty());
        assert_eq!(fold_runs(&[Op::MoveLeft(2)]), vec![Op::MoveLeft(2)]);
    }

    #[test]
    fn zero_loop_folding_requires_an_odd_step() {
        assert_eq!(fold_zero_loops(bracketed(&[Op::Sub(3)])), vec![Op::Zero]);
        assert_eq!(
            fold_zero_loops(bracketed(&[Op::Add(2)])),
            bracketed(&[Op::Add(2)])
        );
        assert_eq!(
            fold_zero_loops(vec![Op::JumpIfZero { target: 0 }]),
            vec![Op::JumpIfZero { target: 0 }]
        );
    }

    #[test]
    fn generalized_linear_loops_fold_addition_and_subtraction() {
        let add = fold_generalized_linear_loops(bracketed(&[
            Op::Sub(1),
            Op::MoveRight(1),
            Op::Add(1),
            Op::MoveLeft(1),
        ]));
        assert_eq!(
            add,
            vec![
                Op::MulAdd {
                    offset: 1,
                    factor: 1
                },
                Op::ZeroAt { offset: 0 }
            ]
        );

        let subtract = fold_generalized_linear_loops(bracketed(&[
            Op::Sub(1),
            Op::MoveRight(1),
            Op::Sub(1),
            Op::MoveLeft(1),
        ]));
        assert_eq!(
            subtract,
            vec![
                Op::MulAdd {
                    offset: 1,
                    factor: 255
                },
                Op::ZeroAt { offset: 0 }
            ]
        );
    }

    #[test]
    fn generalized_linear_loops_support_odd_counter_steps() {
        let ops = fold_generalized_linear_loops(bracketed(&[
            Op::Sub(3),
            Op::MoveRight(3),
            Op::Add(1),
            Op::MoveLeft(3),
        ]));
        assert_eq!(
            ops,
            vec![
                Op::MulAdd {
                    offset: 3,
                    factor: 171
                },
                Op::ZeroAt { offset: 0 }
            ]
        );
    }

    #[test]
    fn even_steps_and_untouched_excursions_are_not_folded() {
        let even = bracketed(&[Op::Sub(2), Op::MoveRight(2), Op::Add(1), Op::MoveLeft(2)]);
        assert_eq!(fold_generalized_linear_loops(even.clone()), even);
        let excursion = bracketed(&[Op::MoveLeft(1), Op::MoveRight(1), Op::Sub(1)]);
        assert_eq!(fold_generalized_linear_loops(excursion.clone()), excursion);
    }

    #[test]
    fn other_non_linear_loop_shapes_are_kept() {
        let unbalanced = bracketed(&[Op::Sub(1), Op::MoveRight(1), Op::Add(1)]);
        assert_eq!(
            fold_generalized_linear_loops(unbalanced.clone()),
            unbalanced
        );
        let nested = bracketed(&[
            Op::Sub(1),
            Op::JumpIfZero { target: 0 },
            Op::JumpIfNonZero { target: 0 },
        ]);
        assert_eq!(fold_generalized_linear_loops(nested.clone()), nested);
        let unterminated = vec![Op::JumpIfZero { target: 0 }, Op::Add(1)];
        assert_eq!(
            fold_generalized_linear_loops(unterminated.clone()),
            unterminated
        );
    }

    #[test]
    fn modular_inverse_is_correct_for_every_odd_byte() {
        for value in (1u8..=u8::MAX).step_by(2) {
            assert_eq!(value.wrapping_mul(inverse_mod_256(value)), 1);
        }
    }

    #[test]
    fn scan_folding_handles_both_directions_and_rejects_large_strides() {
        assert_eq!(
            fold_scan_loops(bracketed(&[Op::MoveRight(3)])),
            vec![Op::Scan { stride: 3 }]
        );
        assert_eq!(
            fold_scan_loops(bracketed(&[Op::MoveLeft(3)])),
            vec![Op::Scan { stride: -3 }]
        );
        let too_far = bracketed(&[Op::MoveRight(i32::MAX as u32 + 1)]);
        assert_eq!(fold_scan_loops(too_far.clone()), too_far);
        let too_far_left = bracketed(&[Op::MoveLeft(i32::MAX as u32 + 1)]);
        assert_eq!(fold_scan_loops(too_far_left.clone()), too_far_left);
        let with_add = bracketed(&[Op::MoveRight(1), Op::Add(1)]);
        assert_eq!(fold_scan_loops(with_add.clone()), with_add);
    }

    #[test]
    fn windows_convert_arithmetic_and_preserve_min_max_bounds() {
        let fused = window_pointer_ops(&[
            Op::MoveLeft(2),
            Op::Add(4),
            Op::MoveRight(5),
            Op::Zero,
            Op::MoveLeft(3),
        ]);
        assert_eq!(
            fused,
            vec![
                Op::BoundsCheck {
                    min_offset: -2,
                    max_offset: 3
                },
                Op::AddAt {
                    offset: -2,
                    delta: 4
                },
                Op::ZeroAt { offset: 3 }
            ]
        );
    }

    #[test]
    fn window_keeps_oversized_final_displacements_unfused() {
        let ops = [Op::MoveRight(u32::MAX), Op::MoveRight(1)];
        assert_eq!(window_pointer_ops(&ops), ops);
        assert_eq!(
            window_pointer_ops(&[Op::MoveLeft(1), Op::MoveRight(1)]),
            vec![Op::MoveLeft(1), Op::MoveRight(1)]
        );
        assert_eq!(
            window_segment(&[Op::Add(1), Op::MoveRight(1)]),
            Some(vec![
                Op::BoundsCheck {
                    min_offset: 0,
                    max_offset: 1
                },
                Op::AddAt {
                    offset: 0,
                    delta: 1
                },
                Op::MoveRight(1)
            ])
        );
        assert_eq!(
            window_segment(&[Op::Sub(2)]),
            Some(vec![Op::AddAt {
                offset: 0,
                delta: 254
            }])
        );
        assert_eq!(
            window_segment(&[Op::Add(1), Op::MoveLeft(1)]),
            Some(vec![
                Op::BoundsCheck {
                    min_offset: -1,
                    max_offset: 0
                },
                Op::AddAt {
                    offset: 0,
                    delta: 1
                },
                Op::MoveLeft(1)
            ])
        );
        assert_eq!(window_segment(&[Op::MoveRight(1)]), None);
        assert_eq!(
            window_segment(&[Op::MoveRight(u32::MAX), Op::MoveRight(1), Op::Add(1)]),
            None
        );
        for barrier in [
            Op::Input,
            Op::Output,
            Op::Scan { stride: 1 },
            Op::MulAdd {
                offset: 1,
                factor: 2,
            },
            Op::JumpIfZero { target: 0 },
        ] {
            assert_eq!(window_segment(&[barrier]), None);
        }
        assert!(window_segment(&[Op::Add(1)]).is_some());
        assert!(window_fits(0, isize::MIN as i128, isize::MAX as i128));
        assert!(!window_fits(u32::MAX as i128 + 1, 0, 0));
        assert!(!window_fits(0, isize::MIN as i128 - 1, 0));
        assert!(!window_fits(0, 0, isize::MAX as i128 + 1));
    }

    #[test]
    fn store_fusion_coalesces_zero_add_and_same_cell_updates() {
        assert_eq!(
            fold_constant_stores(vec![
                Op::ZeroAt { offset: 2 },
                Op::AddAt {
                    offset: 2,
                    delta: 9
                },
                Op::AddAt {
                    offset: 2,
                    delta: 3
                },
                Op::SetAt {
                    offset: 2,
                    value: 4
                }
            ]),
            vec![Op::SetAt {
                offset: 2,
                value: 4
            }]
        );
        assert_eq!(
            fold_constant_stores(vec![
                Op::AddAt {
                    offset: 1,
                    delta: 255
                },
                Op::AddAt {
                    offset: 1,
                    delta: 2
                }
            ]),
            vec![Op::AddAt {
                offset: 1,
                delta: 1
            }]
        );
        assert_eq!(
            fold_constant_stores(vec![Op::ZeroAt { offset: 1 }, Op::ZeroAt { offset: 2 }]),
            vec![Op::ZeroAt { offset: 1 }, Op::ZeroAt { offset: 2 }]
        );
        let cases = [
            (
                Op::ZeroAt { offset: 1 },
                Op::ZeroAt { offset: 1 },
                Some(Op::ZeroAt { offset: 1 }),
            ),
            (
                Op::ZeroAt { offset: 1 },
                Op::SetAt {
                    offset: 1,
                    value: 9,
                },
                Some(Op::SetAt {
                    offset: 1,
                    value: 9,
                }),
            ),
            (
                Op::AddAt {
                    offset: 1,
                    delta: 2,
                },
                Op::ZeroAt { offset: 1 },
                Some(Op::ZeroAt { offset: 1 }),
            ),
            (
                Op::AddAt {
                    offset: 1,
                    delta: 2,
                },
                Op::SetAt {
                    offset: 1,
                    value: 9,
                },
                Some(Op::SetAt {
                    offset: 1,
                    value: 9,
                }),
            ),
            (
                Op::SetAt {
                    offset: 1,
                    value: 2,
                },
                Op::AddAt {
                    offset: 1,
                    delta: 3,
                },
                Some(Op::SetAt {
                    offset: 1,
                    value: 5,
                }),
            ),
            (
                Op::SetAt {
                    offset: 1,
                    value: 2,
                },
                Op::ZeroAt { offset: 1 },
                Some(Op::ZeroAt { offset: 1 }),
            ),
            (
                Op::SetAt {
                    offset: 1,
                    value: 2,
                },
                Op::SetAt {
                    offset: 1,
                    value: 3,
                },
                Some(Op::SetAt {
                    offset: 1,
                    value: 3,
                }),
            ),
            (
                Op::ZeroAt { offset: 1 },
                Op::SetAt {
                    offset: 2,
                    value: 3,
                },
                None,
            ),
            (
                Op::ZeroAt { offset: 1 },
                Op::AddAt {
                    offset: 2,
                    delta: 1,
                },
                None,
            ),
            (Op::ZeroAt { offset: 1 }, Op::ZeroAt { offset: 2 }, None),
            (
                Op::AddAt {
                    offset: 1,
                    delta: 1,
                },
                Op::AddAt {
                    offset: 2,
                    delta: 1,
                },
                None,
            ),
            (
                Op::AddAt {
                    offset: 1,
                    delta: 1,
                },
                Op::ZeroAt { offset: 2 },
                None,
            ),
            (
                Op::AddAt {
                    offset: 1,
                    delta: 1,
                },
                Op::SetAt {
                    offset: 2,
                    value: 3,
                },
                None,
            ),
            (
                Op::SetAt {
                    offset: 1,
                    value: 1,
                },
                Op::AddAt {
                    offset: 2,
                    delta: 1,
                },
                None,
            ),
            (
                Op::SetAt {
                    offset: 1,
                    value: 1,
                },
                Op::ZeroAt { offset: 2 },
                None,
            ),
            (
                Op::SetAt {
                    offset: 1,
                    value: 1,
                },
                Op::SetAt {
                    offset: 2,
                    value: 3,
                },
                None,
            ),
        ];
        for (previous, next, expected) in cases {
            assert_eq!(combine_stores(previous, next), expected);
        }
    }

    #[test]
    fn dce_removes_entry_zero_loops_and_redundant_stores() {
        assert!(optimize(bracketed(&[])).is_empty());
        assert!(optimize(bracketed(&[Op::Sub(1)])).is_empty());
        assert_eq!(
            eliminate_dead_code(vec![
                Op::AddAt {
                    offset: 1,
                    delta: 7
                },
                Op::AddAt {
                    offset: 1,
                    delta: 1
                }
            ]),
            vec![
                Op::SetAt {
                    offset: 1,
                    value: 7
                },
                Op::AddAt {
                    offset: 1,
                    delta: 1
                }
            ]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::SetAt {
                    offset: 1,
                    value: 3
                },
                Op::AddAt {
                    offset: 1,
                    delta: 2
                }
            ]),
            vec![
                Op::SetAt {
                    offset: 1,
                    value: 3
                },
                Op::AddAt {
                    offset: 1,
                    delta: 2
                }
            ]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::SetAt {
                    offset: 1,
                    value: 0
                },
                Op::AddAt {
                    offset: 1,
                    delta: 0
                }
            ]),
            vec![]
        );
    }

    #[test]
    fn dce_tracks_constants_inputs_muladds_and_scans() {
        assert_eq!(
            eliminate_dead_code(vec![
                Op::SetAt {
                    offset: 1,
                    value: 0
                },
                Op::AddAt {
                    offset: 1,
                    delta: 5
                },
                Op::MulAdd {
                    offset: 2,
                    factor: 9
                }
            ]),
            vec![Op::SetAt {
                offset: 1,
                value: 5
            }]
        );
        let dynamic = eliminate_dead_code(vec![
            Op::Input,
            Op::MulAdd {
                offset: 1,
                factor: 2,
            },
            Op::Scan { stride: 1 },
            Op::SetAt {
                offset: 0,
                value: 0,
            },
        ]);
        assert_eq!(
            dynamic,
            vec![
                Op::Input,
                Op::MulAdd {
                    offset: 1,
                    factor: 2
                },
                Op::Scan { stride: 1 }
            ]
        );
    }

    #[test]
    fn dce_covers_control_flow_and_bounds_decisions() {
        assert_eq!(
            eliminate_dead_code(vec![Op::Add(0), Op::Sub(0), Op::Zero]),
            Vec::<Op>::new()
        );
        assert_eq!(
            eliminate_dead_code(vec![Op::Input, Op::Add(0), Op::Sub(0), Op::Zero]),
            vec![Op::Input, Op::Add(0), Op::Sub(0), Op::Zero]
        );
        for move_op in [Op::MoveRight(TAPE_LIMIT as u32), Op::MoveLeft(1)] {
            let input = vec![move_op, Op::Output];
            assert_eq!(eliminate_dead_code(input.clone()), input);
        }
        for target in [0, 99] {
            let input = vec![Op::JumpIfZero { target }, Op::Add(1)];
            assert_eq!(eliminate_dead_code(input.clone()), input);
        }
        assert_eq!(
            eliminate_dead_code(vec![
                Op::JumpIfZero { target: 2 },
                Op::Add(1),
                Op::JumpIfNonZero { target: 0 },
                Op::Output
            ]),
            vec![Op::Output]
        );
        let unknown_loop = vec![
            Op::Input,
            Op::JumpIfZero { target: 3 },
            Op::Add(1),
            Op::JumpIfNonZero { target: 1 },
        ];
        assert_eq!(eliminate_dead_code(unknown_loop.clone()), unknown_loop);
        assert_eq!(
            eliminate_dead_code(vec![Op::Input, Op::JumpIfNonZero { target: 0 }]),
            vec![Op::Input, Op::JumpIfNonZero { target: 0 }]
        );
        assert_eq!(
            eliminate_dead_code(vec![Op::Scan { stride: 1 }]),
            Vec::<Op>::new()
        );
        assert_eq!(
            eliminate_dead_code(vec![Op::Input, Op::Scan { stride: 1 }]),
            vec![Op::Input, Op::Scan { stride: 1 }]
        );

        for bounds in [
            Op::BoundsCheck {
                min_offset: -1,
                max_offset: 0,
            },
            Op::BoundsCheck {
                min_offset: 0,
                max_offset: TAPE_LIMIT as isize,
            },
        ] {
            let input = vec![bounds, Op::Output];
            assert_eq!(eliminate_dead_code(input.clone()), input);
        }
        assert_eq!(
            eliminate_dead_code(vec![Op::BoundsCheck {
                min_offset: 0,
                max_offset: 0,
            }]),
            Vec::<Op>::new()
        );
        assert_eq!(
            eliminate_dead_code(vec![Op::BoundsCheck {
                min_offset: 0,
                max_offset: INITIAL_TAPE_SIZE as isize,
            }]),
            vec![Op::BoundsCheck {
                min_offset: 0,
                max_offset: INITIAL_TAPE_SIZE as isize,
            }]
        );

        for offset in [-1, TAPE_LIMIT as isize] {
            let input = vec![Op::AddAt { offset, delta: 1 }, Op::Output];
            assert_eq!(eliminate_dead_code(input.clone()), input);
            let input = vec![Op::ZeroAt { offset }, Op::Output];
            assert_eq!(eliminate_dead_code(input.clone()), input);
            let input = vec![Op::SetAt { offset, value: 1 }, Op::Output];
            assert_eq!(eliminate_dead_code(input.clone()), input);
        }
        assert_eq!(
            eliminate_dead_code(vec![Op::AddAt {
                offset: 1,
                delta: 0
            }]),
            Vec::<Op>::new()
        );
        assert_eq!(
            eliminate_dead_code(vec![Op::AddAt {
                offset: 1,
                delta: 4
            }]),
            vec![Op::SetAt {
                offset: 1,
                value: 4
            }]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::Input,
                Op::MoveRight(1),
                Op::Input,
                Op::MoveLeft(1),
                Op::AddAt {
                    offset: 1,
                    delta: 4
                }
            ]),
            vec![
                Op::Input,
                Op::MoveRight(1),
                Op::Input,
                Op::MoveLeft(1),
                Op::AddAt {
                    offset: 1,
                    delta: 4
                }
            ]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::Input,
                Op::MoveRight(1),
                Op::Input,
                Op::MoveLeft(1),
                Op::ZeroAt { offset: 1 },
                Op::SetAt {
                    offset: INITIAL_TAPE_SIZE as isize,
                    value: 0
                }
            ]),
            vec![
                Op::Input,
                Op::MoveRight(1),
                Op::Input,
                Op::MoveLeft(1),
                Op::ZeroAt { offset: 1 },
                Op::SetAt {
                    offset: INITIAL_TAPE_SIZE as isize,
                    value: 0
                }
            ]
        );

        assert_eq!(
            eliminate_dead_code(vec![
                Op::Add(1),
                Op::MulAdd {
                    offset: 1,
                    factor: 2
                }
            ]),
            vec![
                Op::Add(1),
                Op::SetAt {
                    offset: 1,
                    value: 2
                }
            ]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::Add(1),
                Op::MulAdd {
                    offset: 1,
                    factor: 0
                }
            ]),
            vec![Op::Add(1)]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::Input,
                Op::MulAdd {
                    offset: 1,
                    factor: 2
                }
            ]),
            vec![
                Op::Input,
                Op::MulAdd {
                    offset: 1,
                    factor: 2
                }
            ]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::SetAt {
                    offset: 1,
                    value: 7
                },
                Op::Add(1),
                Op::MulAdd {
                    offset: 1,
                    factor: 2
                }
            ]),
            vec![
                Op::SetAt {
                    offset: 1,
                    value: 7
                },
                Op::Add(1),
                Op::AddAt {
                    offset: 1,
                    delta: 2
                }
            ]
        );
        for offset in [-1, TAPE_LIMIT as isize] {
            let input = vec![Op::Input, Op::MulAdd { offset, factor: 2 }, Op::Output];
            assert_eq!(eliminate_dead_code(input.clone()), input);
        }
    }

    #[test]
    fn known_cells_keep_negative_addresses_unknown() {
        let mut cells = KnownCells::initially_zero();
        assert_eq!(cells.get(-1), None);
        cells.set(-1, Some(7));
        assert_eq!(cells.get(-1), None);
        cells.set(2, Some(9));
        assert_eq!(cells.get(2), Some(9));
        cells.reset_at_zero();
        assert_eq!(cells.get(0), Some(0));
        assert_eq!(cells.get(2), None);
    }

    #[test]
    fn dce_preserves_bounds_effects_for_unallocated_noop_accesses() {
        assert_eq!(
            eliminate_dead_code(vec![
                Op::ZeroAt {
                    offset: INITIAL_TAPE_SIZE as isize
                },
                Op::SetAt {
                    offset: INITIAL_TAPE_SIZE as isize,
                    value: 0
                }
            ]),
            vec![Op::ZeroAt {
                offset: INITIAL_TAPE_SIZE as isize
            }]
        );
        assert_eq!(
            eliminate_dead_code(vec![Op::BoundsCheck {
                min_offset: -1,
                max_offset: 0
            }]),
            vec![Op::BoundsCheck {
                min_offset: -1,
                max_offset: 0
            }]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::SetAt {
                    offset: -(INITIAL_TAPE_SIZE as isize),
                    value: 1
                },
                Op::Add(1)
            ]),
            vec![
                Op::SetAt {
                    offset: -(INITIAL_TAPE_SIZE as isize),
                    value: 1
                },
                Op::Add(1)
            ]
        );
    }

    #[test]
    fn fixed_point_pipeline_resolves_surviving_jump_targets() {
        let ops = vec![
            Op::JumpIfZero { target: 0 },
            Op::Sub(1),
            Op::JumpIfNonZero { target: 0 },
            Op::Output,
        ];
        assert_eq!(optimize(ops), vec![Op::Output]);
        let surviving = vec![
            Op::Add(1),
            Op::JumpIfZero { target: 0 },
            Op::Output,
            Op::JumpIfNonZero { target: 0 },
        ];
        assert_eq!(
            optimize(surviving),
            vec![
                Op::SetAt {
                    offset: 0,
                    value: 1
                },
                Op::JumpIfZero { target: 3 },
                Op::Output,
                Op::JumpIfNonZero { target: 1 }
            ]
        );
    }

    #[test]
    fn resolves_jumps_after_windowing_changes_instruction_indices() {
        let ops = crate::parser::parse("><+[.]").unwrap();
        let optimized = optimize(ops);
        let open = optimized
            .iter()
            .position(|op| matches!(op, Op::JumpIfZero { .. }))
            .unwrap();
        let close = optimized
            .iter()
            .position(|op| matches!(op, Op::JumpIfNonZero { .. }))
            .unwrap();

        assert_eq!(
            optimized[open],
            Op::JumpIfZero {
                target: close as u32
            }
        );
        assert_eq!(
            optimized[close],
            Op::JumpIfNonZero {
                target: open as u32
            }
        );
    }

    #[test]
    fn dce_keeps_a_nonzero_sub_and_tracks_the_cell_it_leaves_behind() {
        assert_eq!(eliminate_dead_code(vec![Op::Sub(3)]), vec![Op::Sub(3)]);
        // 0 - 3 = 253, so the loop is live. If Sub didn't update the known
        // value the cell would still look zero and the loop would be dropped.
        let live_loop = vec![
            Op::Sub(3),
            Op::JumpIfZero { target: 3 },
            Op::Output,
            Op::JumpIfNonZero { target: 1 },
        ];
        assert_eq!(eliminate_dead_code(live_loop.clone()), live_loop);
    }

    #[test]
    fn zero_deltas_past_the_allocated_tape_still_grow_it() {
        let beyond = INITIAL_TAPE_SIZE as isize;
        // A zero delta on an allocated cell is a no-op and gets dropped. Past
        // the end it still has to grow the tape, so it becomes a SetAt.
        assert_eq!(
            eliminate_dead_code(vec![Op::AddAt {
                offset: beyond,
                delta: 0
            }]),
            vec![Op::SetAt {
                offset: beyond,
                value: 0
            }]
        );
        assert_eq!(
            eliminate_dead_code(vec![
                Op::Add(1),
                Op::MulAdd {
                    offset: beyond,
                    factor: 0
                }
            ]),
            vec![
                Op::Add(1),
                Op::SetAt {
                    offset: beyond,
                    value: 0
                }
            ]
        );
    }

    fn looped(prefix: &[Op], body: &[Op]) -> Vec<Op> {
        let mut ops = prefix.to_vec();
        ops.push(Op::JumpIfZero { target: 0 });
        ops.extend_from_slice(body);
        ops.push(Op::JumpIfNonZero { target: 0 });
        resolve_jumps(ops)
    }

    fn walk_and_decrement(moved: &[Op]) -> Vec<Op> {
        let mut body = vec![Op::Sub(1), Op::MoveRight(1)];
        body.extend_from_slice(moved);
        body.push(Op::MoveLeft(1));
        body
    }

    #[test]
    fn symbolic_execution_tracks_plain_arithmetic_into_loop_entries() {
        assert_eq!(
            symbolic_execute(looped(&[Op::Add(3), Op::Sub(3)], &[Op::Add(1)])),
            vec![Op::Add(3), Op::Sub(3)]
        );
        assert_eq!(
            symbolic_execute(looped(&[Op::Add(5), Op::Zero], &[Op::Add(1)])),
            vec![Op::Add(5), Op::Zero]
        );
        let entered = looped(&[Op::Add(3), Op::Sub(1)], &[Op::Sub(1)]);
        assert_eq!(symbolic_execute(entered.clone()), entered);
    }

    #[test]
    fn value_passes_leave_malformed_brackets_alone() {
        let dangling = vec![Op::JumpIfZero { target: 0 }, Op::Add(1)];
        let past_the_end = vec![Op::JumpIfZero { target: 9 }, Op::Add(1)];
        for ops in [dangling, past_the_end] {
            assert_eq!(symbolic_execute(ops.clone()), ops);
            assert_eq!(unroll_small_loops(ops.clone()), ops);
        }
    }

    #[test]
    fn value_passes_stop_tracking_after_an_op_that_must_fail() {
        let beyond = TAPE_LIMIT as u32;
        let failing = [
            Op::MoveRight(beyond),
            Op::AddAt {
                offset: -1,
                delta: 1,
            },
            Op::ZeroAt { offset: -1 },
            Op::SetAt {
                offset: -1,
                value: 1,
            },
        ];
        // If tracking carried on, the entry cell would look like a known 0
        // and the loop after the failing op would be deleted.
        for op in failing {
            let ops = looped(&[op], &[Op::Add(1)]);
            assert_eq!(symbolic_execute(ops.clone()), ops);
            assert_eq!(unroll_small_loops(ops.clone()), ops);
        }
        let unknown_source = vec![
            Op::Input,
            Op::MulAdd {
                offset: -1,
                factor: 1,
            },
            Op::Add(1),
        ];
        assert_eq!(symbolic_execute(unknown_source.clone()), unknown_source);
    }

    #[test]
    #[should_panic(expected = "jump ops are dispatched by the passes, not stepped")]
    fn stepping_a_jump_is_a_caller_bug() {
        ForwardState::new().step(Op::JumpIfZero { target: 0 });
    }

    #[test]
    #[should_panic(expected = "body filtered to window ops above")]
    fn simulating_a_non_window_op_is_a_caller_bug() {
        let mut cells = BTreeMap::new();
        simulate_window_op(&mut cells, &mut 0, &mut 0, &mut 0, Op::Output);
    }

    #[test]
    fn unrolling_deletes_a_loop_that_is_never_entered() {
        assert!(unroll_small_loops(looped(&[], &[Op::Add(1)])).is_empty());
    }

    #[test]
    fn unrolling_turns_a_known_trip_count_into_stores() {
        let ops = looped(&[Op::Add(3)], &walk_and_decrement(&[Op::Add(2)]));
        assert_eq!(
            unroll_small_loops(ops),
            vec![
                Op::Add(3),
                Op::SetAt {
                    offset: 0,
                    value: 0
                },
                Op::SetAt {
                    offset: 1,
                    value: 6
                },
            ]
        );
    }

    #[test]
    fn unrolling_remembers_the_cells_it_just_wrote() {
        // The second loop is dead only if the first unroll left cell 0
        // known to be 0 in the caller's state.
        let mut ops = looped(&[Op::Add(3)], &walk_and_decrement(&[Op::Add(2)]));
        ops.extend([
            Op::JumpIfZero { target: 0 },
            Op::Add(1),
            Op::JumpIfNonZero { target: 0 },
        ]);
        let unrolled = unroll_small_loops(resolve_jumps(ops));
        assert_eq!(unrolled.len(), 3);
        assert!(!unrolled.contains(&Op::JumpIfZero { target: 0 }));
    }

    #[test]
    fn unrolling_accumulates_a_delta_on_cells_it_cannot_see() {
        let unknown_next_cell = [Op::Add(2), Op::MoveRight(1), Op::Input, Op::MoveLeft(1)];
        let with_prefix = |tail: &[Op]| {
            let mut ops = unknown_next_cell.to_vec();
            ops.extend_from_slice(tail);
            ops
        };

        let net_four = looped(
            &unknown_next_cell,
            &walk_and_decrement(&[Op::Add(3), Op::Sub(1)]),
        );
        assert_eq!(
            unroll_small_loops(net_four),
            with_prefix(&[
                Op::SetAt {
                    offset: 0,
                    value: 0
                },
                Op::AddAt {
                    offset: 1,
                    delta: 4
                },
            ])
        );

        let net_zero = looped(
            &unknown_next_cell,
            &walk_and_decrement(&[Op::Add(1), Op::Sub(1)]),
        );
        assert_eq!(
            unroll_small_loops(net_zero),
            with_prefix(&[Op::SetAt {
                offset: 0,
                value: 0
            }])
        );

        let overwritten = looped(
            &unknown_next_cell,
            &walk_and_decrement(&[Op::Add(7), Op::Zero]),
        );
        assert_eq!(
            unroll_small_loops(overwritten),
            with_prefix(&[
                Op::SetAt {
                    offset: 0,
                    value: 0
                },
                Op::SetAt {
                    offset: 1,
                    value: 0
                },
            ])
        );
    }

    #[test]
    fn unrolling_skips_stores_for_cells_that_end_unchanged() {
        let ops = looped(&[Op::Add(2)], &walk_and_decrement(&[Op::Zero]));
        assert_eq!(
            unroll_small_loops(ops),
            vec![
                Op::Add(2),
                Op::SetAt {
                    offset: 0,
                    value: 0
                },
            ]
        );
    }

    #[test]
    fn unrolling_keeps_tape_growth_observable() {
        let at_the_edge = [Op::MoveRight(INITIAL_TAPE_SIZE as u32 - 1), Op::Add(1)];
        let grow_by_one = walk_and_decrement(&[Op::Add(1)]);
        let mut ops = looped(&at_the_edge, &grow_by_one);
        ops.extend([Op::Add(1)]);
        ops.extend([Op::JumpIfZero { target: 0 }]);
        ops.extend_from_slice(&grow_by_one);
        ops.extend([Op::JumpIfNonZero { target: 0 }]);
        let unrolled = unroll_small_loops(resolve_jumps(ops));

        let mut expected = at_the_edge.to_vec();
        expected.extend([
            Op::BoundsCheck {
                min_offset: 0,
                max_offset: 1,
            },
            Op::SetAt {
                offset: 0,
                value: 0,
            },
            Op::SetAt {
                offset: 1,
                value: 1,
            },
            Op::Add(1),
            // The first unroll already grew the tape and set the next cell
            // to 1, so the second needs no check and counts on from there.
            Op::SetAt {
                offset: 0,
                value: 0,
            },
            Op::SetAt {
                offset: 1,
                value: 2,
            },
        ]);
        assert_eq!(unrolled, expected);
    }

    #[test]
    fn unrolling_keeps_an_underflow_observable() {
        let prefix = [Op::MoveRight(1), Op::Add(1)];
        let body = [Op::Sub(1), Op::MoveLeft(1), Op::Add(1), Op::MoveRight(1)];
        let mut expected = prefix.to_vec();
        expected.extend([
            Op::BoundsCheck {
                min_offset: -1,
                max_offset: 0,
            },
            Op::SetAt {
                offset: -1,
                value: 1,
            },
            Op::SetAt {
                offset: 0,
                value: 0,
            },
        ]);
        assert_eq!(unroll_small_loops(looped(&prefix, &body)), expected);
    }

    #[test]
    fn dead_store_elimination_ignores_unbalanced_brackets() {
        let stray_close = vec![Op::JumpIfNonZero { target: 0 }, Op::Add(1)];
        let stray_open = vec![Op::Add(1), Op::JumpIfZero { target: 1 }];
        assert_eq!(eliminate_dead_stores(stray_close.clone()), stray_close);
        assert_eq!(eliminate_dead_stores(stray_open.clone()), stray_open);
    }

    #[test]
    fn dead_store_elimination_deletes_overwritten_plain_stores() {
        assert_eq!(
            eliminate_dead_stores(vec![Op::Add(1), Op::Zero, Op::Zero, Op::Output]),
            vec![Op::Zero, Op::Output]
        );
        assert_eq!(
            eliminate_dead_stores(vec![Op::Sub(1), Op::Zero, Op::Output]),
            vec![Op::Zero, Op::Output]
        );
        for store in [Op::Add(1), Op::Sub(1)] {
            let read_by_output = vec![store, Op::Output];
            assert_eq!(
                eliminate_dead_stores(read_by_output.clone()),
                read_by_output
            );
        }
    }

    #[test]
    fn dead_store_elimination_keeps_stores_at_unknown_addresses() {
        let beyond_the_tape = vec![Op::MoveRight(TAPE_LIMIT as u32), Op::Add(1), Op::Zero];
        let after_a_scan = vec![Op::Scan { stride: 1 }, Op::Sub(1), Op::Zero];
        for ops in [beyond_the_tape, after_a_scan] {
            assert_eq!(eliminate_dead_stores(ops.clone()), ops);
        }
    }

    #[test]
    fn dead_store_rounds_treat_unpaired_brackets_as_barriers() {
        let stray_close = [Op::JumpIfNonZero { target: 0 }];
        let mut dead = vec![false];
        let changed = dse_round(
            &stray_close,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mut BTreeMap::new(),
            &[Some(0)],
            &[1],
            &mut dead,
            true,
        );
        assert!(!changed);
        assert_eq!(dead, [false]);

        let stray_open = [Op::JumpIfZero { target: 0 }];
        let mut estimate = BTreeMap::from([(0, LiveCells::dead())]);
        let mut dead = vec![false];
        let changed = dse_round(
            &stray_open,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mut estimate,
            &[Some(0)],
            &[1],
            &mut dead,
            true,
        );
        assert!(changed);
        assert!(estimate[&0] == LiveCells::all_live());
        assert_eq!(dead, [false]);
    }

    fn continued(outcome: StepOutcome) -> bool {
        matches!(outcome, StepOutcome::Continued)
    }

    #[test]
    fn stepping_reports_failures_and_dynamic_ops() {
        assert!(matches!(
            ForwardState::new().step(Op::MoveLeft(1)),
            StepOutcome::Errored
        ));
        assert!(matches!(
            ForwardState::new().step(Op::BoundsCheck {
                min_offset: -1,
                max_offset: 0
            }),
            StepOutcome::Errored
        ));
        assert!(matches!(
            ForwardState::new().step(Op::Scan { stride: 1 }),
            StepOutcome::Dynamic
        ));
    }

    #[test]
    fn stepping_mul_add_follows_what_is_known_about_the_source() {
        let mut unknown_source = ForwardState::new();
        unknown_source.known.set(0, None);
        assert!(continued(unknown_source.step(Op::MulAdd {
            offset: 1,
            factor: 2
        })));
        assert_eq!(unknown_source.known.get(1), None);
        assert!(matches!(
            unknown_source.step(Op::MulAdd {
                offset: -1,
                factor: 2
            }),
            StepOutcome::Errored
        ));

        // A zero source never touches the target, so even an impossible
        // target address is harmless.
        let mut zero_source = ForwardState::new();
        assert!(continued(zero_source.step(Op::MulAdd {
            offset: -1,
            factor: 2
        })));

        let mut nonzero_source = ForwardState::new();
        nonzero_source.step(Op::Add(3));
        assert!(matches!(
            nonzero_source.step(Op::MulAdd {
                offset: -1,
                factor: 2
            }),
            StepOutcome::Errored
        ));
        assert!(continued(nonzero_source.step(Op::MulAdd {
            offset: 2,
            factor: 5
        })));
        assert_eq!(nonzero_source.known.get(2), Some(15));
    }

    #[test]
    fn value_passes_rebase_after_scans_and_unknown_entries() {
        let after_scan = vec![Op::Scan { stride: 1 }, Op::Add(1)];
        let unknown_entry = looped(&[Op::Input], &[Op::Sub(1)]);
        for ops in [after_scan, unknown_entry] {
            assert_eq!(symbolic_execute(ops.clone()), ops);
            assert_eq!(unroll_small_loops(ops.clone()), ops);
        }
    }

    #[test]
    fn unrolling_gives_up_on_loops_it_cannot_replay_exactly() {
        let empty_body = looped(&[Op::Add(1)], &[]);
        let io_in_body = looped(&[Op::Add(1)], &[Op::Sub(1), Op::Output]);
        let too_many_trips = looped(&[Op::Add(100)], &[Op::Sub(1)]);
        let drifting = looped(&[Op::Add(1)], &[Op::Sub(1), Op::MoveRight(1)]);
        for ops in [empty_body, io_in_body, too_many_trips, drifting] {
            assert_eq!(unroll_small_loops(ops.clone()), ops);
        }
    }

    #[test]
    fn dead_store_elimination_tracks_offset_stores() {
        assert_eq!(
            eliminate_dead_stores(vec![
                Op::AddAt {
                    offset: 1,
                    delta: 1
                },
                Op::SetAt {
                    offset: 1,
                    value: 9
                },
                Op::ZeroAt { offset: 1 },
                Op::MoveRight(1),
                Op::Output,
            ]),
            vec![Op::ZeroAt { offset: 1 }, Op::MoveRight(1), Op::Output]
        );
        for store in [
            Op::AddAt {
                offset: 1,
                delta: 1,
            },
            Op::SetAt {
                offset: 1,
                value: 4,
            },
            Op::ZeroAt { offset: 1 },
        ] {
            let read_later = vec![store, Op::MoveRight(1), Op::Output];
            assert_eq!(eliminate_dead_stores(read_later.clone()), read_later);
        }
    }

    #[test]
    fn dead_store_elimination_deletes_a_mul_add_into_a_dead_target() {
        let target_read = vec![
            Op::MulAdd {
                offset: 1,
                factor: 2,
            },
            Op::MoveRight(1),
            Op::Output,
        ];
        assert_eq!(eliminate_dead_stores(target_read.clone()), target_read);
        assert_eq!(
            eliminate_dead_stores(vec![
                Op::MulAdd {
                    offset: 1,
                    factor: 2
                },
                Op::Output
            ]),
            vec![Op::Output]
        );
    }

    #[test]
    fn dead_store_elimination_is_blind_without_a_known_pointer() {
        let ops = vec![
            Op::Scan { stride: 1 },
            Op::AddAt {
                offset: 1,
                delta: 1,
            },
            Op::ZeroAt { offset: 1 },
            Op::SetAt {
                offset: 1,
                value: 1,
            },
            Op::MulAdd {
                offset: 1,
                factor: 1,
            },
            Op::Input,
            Op::Output,
        ];
        assert_eq!(eliminate_dead_stores(ops.clone()), ops);
    }

    #[test]
    fn dead_store_elimination_follows_pointer_moves() {
        let ops = vec![
            Op::MoveRight(2),
            Op::MoveLeft(1),
            Op::SetAt {
                offset: 0,
                value: 1,
            },
            Op::SetAt {
                offset: 0,
                value: 2,
            },
            Op::Output,
        ];
        let mut expected = ops.clone();
        expected.remove(2);
        assert_eq!(eliminate_dead_stores(ops), expected);

        let underflow = vec![Op::MoveLeft(1), Op::Add(1), Op::Zero];
        assert_eq!(eliminate_dead_stores(underflow.clone()), underflow);
    }

    #[test]
    fn dead_store_elimination_treats_drifting_loops_as_barriers() {
        let mut ops = looped(&[Op::Add(1)], &[Op::Add(1), Op::MoveRight(1)]);
        ops.push(Op::Output);
        assert_eq!(eliminate_dead_stores(ops.clone()), ops);
    }

    #[test]
    fn dead_store_elimination_deletes_an_overwritten_zero_at() {
        assert_eq!(
            eliminate_dead_stores(vec![
                Op::ZeroAt { offset: 1 },
                Op::SetAt {
                    offset: 1,
                    value: 1
                },
                Op::MoveRight(1),
                Op::Output,
            ]),
            vec![
                Op::SetAt {
                    offset: 1,
                    value: 1
                },
                Op::MoveRight(1),
                Op::Output,
            ]
        );
    }

    #[test]
    fn dead_store_elimination_keeps_loops_entered_from_an_unknown_pointer() {
        let ops = looped(&[Op::Scan { stride: 1 }], &[Op::Add(1)]);
        assert_eq!(eliminate_dead_stores(ops.clone()), ops);
    }

    #[test]
    fn bounds_checks_fail_on_either_edge_of_the_tape() {
        let past_the_limit = Op::BoundsCheck {
            min_offset: 0,
            max_offset: TAPE_LIMIT as isize,
        };
        assert!(matches!(
            ForwardState::new().step(past_the_limit),
            StepOutcome::Errored
        ));
    }

    #[test]
    fn unrolling_skips_bodies_over_the_size_cap() {
        let body = vec![Op::Add(1); UNROLL_MAX_BODY + 1];
        let ops = looped(&[Op::Add(1)], &body);
        assert_eq!(unroll_small_loops(ops.clone()), ops);
    }

    #[test]
    fn dead_store_elimination_leaves_offset_ops_that_miss_the_tape_alone() {
        let ops = vec![
            Op::AddAt {
                offset: -1,
                delta: 1,
            },
            Op::ZeroAt { offset: -1 },
            Op::SetAt {
                offset: -1,
                value: 1,
            },
        ];
        assert_eq!(eliminate_dead_stores(ops.clone()), ops);
    }

    #[test]
    fn dead_store_rounds_treat_a_mismatched_open_as_a_barrier() {
        // The close claims index 1 as its opener, so the real open at
        // index 0 finds someone else's entry on top of the stack.
        let ops = [
            Op::JumpIfZero { target: 1 },
            Op::JumpIfNonZero { target: 0 },
        ];
        let open_of = BTreeMap::from([(1, 1)]);
        let stability = BTreeMap::from([(1, true)]);
        let mut estimate = BTreeMap::from([(0, LiveCells::dead()), (1, LiveCells::dead())]);
        let mut dead = vec![false; 2];
        dse_round(
            &ops,
            &open_of,
            &stability,
            &mut estimate,
            &[Some(0), Some(0)],
            &[1, 1],
            &mut dead,
            true,
        );
        assert_eq!(dead, [false, false]);
    }
}
