/// A single bytecode instruction. Repeated runs of `+`, `-`, `>`, `<` in the
/// source get folded into one op with a count, instead of one op per
/// character, so the runtime doesn't spend cycles re-dispatching on the same
/// instruction thousands of times in a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add(u8),
    Sub(u8),
    MoveRight(u32),
    MoveLeft(u32),
    Output,
    Input,
    /// Jump to `target` (index into the op list) if the current cell is 0.
    JumpIfZero {
        target: u32,
    },
    /// Jump to `target` if the current cell is nonzero.
    JumpIfNonZero {
        target: u32,
    },
    /// Set the current cell to 0. Replaces the extremely common `[-]` and
    /// `[+]` idiom, which would otherwise burn a full loop iteration per
    /// decrement just to clear one cell.
    Zero,
    /// Add the current cell's value, scaled by `factor`, into the cell at
    /// `offset` from the current position, then zero the current cell.
    /// Replaces loops like `[->+<]` or `[->++<]`, which are really just
    /// "multiply this value and dump it over there" written as a decrement
    /// loop. `offset` is signed since the target cell can be on either side
    /// of the tape head; `factor` is a u8 because the loop body can only add
    /// a wrapping amount per iteration (see optimize.rs for the exact
    /// conditions).
    MulAdd {
        offset: isize,
        factor: u8,
    },
    /// Step the tape head by `stride` cells at a time until landing on a
    /// zero cell. Replaces loops like `[>]` or `[<<]`, which walk the tape
    /// looking for a boundary and do nothing else per iteration -- there's
    /// no reason to pay for a jump-check-jump per cell when the loop body
    /// is just "move." `stride` is signed: positive scans right, negative
    /// scans left.
    Scan {
        stride: i32,
    },
    /// Add a wrapping byte delta to a fixed cell relative to the pointer.
    AddAt {
        offset: isize,
        delta: u8,
    },
    /// Set a fixed cell relative to the pointer to zero.
    ZeroAt {
        offset: isize,
    },
    /// Store a constant byte to a fixed cell relative to the pointer.
    SetAt {
        offset: isize,
        value: u8,
    },
    /// Check that all pointer positions in the inclusive offset interval
    /// are valid, growing the tape through `max_offset` when necessary.
    /// Used when a straight-line movement window is replaced by one final
    /// pointer move, so intermediate bounds effects remain observable.
    BoundsCheck {
        min_offset: isize,
        max_offset: isize,
    },
}

impl Op {
    /// Numeric tag used in the serialized bytecode. Kept separate from the
    /// enum's own discriminant so the on-disk format doesn't silently change
    /// if variants get reordered later.
    #[inline]
    pub fn tag(&self) -> u8 {
        match self {
            Op::Add(_) => 0,
            Op::Sub(_) => 1,
            Op::MoveRight(_) => 2,
            Op::MoveLeft(_) => 3,
            Op::Output => 4,
            Op::Input => 5,
            Op::JumpIfZero { .. } => 6,
            Op::JumpIfNonZero { .. } => 7,
            Op::Zero => 8,
            Op::MulAdd { .. } => 9,
            Op::Scan { .. } => 10,
            Op::AddAt { .. } => 11,
            Op::ZeroAt { .. } => 12,
            Op::SetAt { .. } => 13,
            Op::BoundsCheck { .. } => 14,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every variant must round through its tag: these are also the exact
    /// values read_op matches on, so a drift here would make files written by
    /// one version unreadable by the next.
    #[test]
    fn tags_are_stable_and_unique() {
        let ops = [
            Op::Add(0),
            Op::Sub(0),
            Op::MoveRight(0),
            Op::MoveLeft(0),
            Op::Output,
            Op::Input,
            Op::JumpIfZero { target: 0 },
            Op::JumpIfNonZero { target: 0 },
            Op::Zero,
            Op::MulAdd {
                offset: 0,
                factor: 0,
            },
            Op::Scan { stride: 0 },
            Op::AddAt {
                offset: 0,
                delta: 0,
            },
            Op::ZeroAt { offset: 0 },
            Op::SetAt {
                offset: 0,
                value: 0,
            },
            Op::BoundsCheck {
                min_offset: 0,
                max_offset: 0,
            },
        ];
        let tags: Vec<u8> = ops.iter().map(Op::tag).collect();
        assert_eq!(tags, (0..=14).collect::<Vec<u8>>());
    }
}
