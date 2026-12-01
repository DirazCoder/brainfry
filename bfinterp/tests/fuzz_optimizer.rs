//! Differential fuzz test for the shared optimizer: for a corpus of
//! pseudo-random Brainfuck programs, `bfc::optimize` must preserve the
//! semantics of the naive op list byte for byte — stdout, exit status, and
//! error kind — against a step-limited reference interpreter.
//!
//! The generator deliberately produces adversarial shapes: dead loops on
//! zero cells, loops whose trip count is statically known, empty `[]` bodies
//! (an infinite loop that must survive optimization, never hang the
//! compiler), scans, unbalanced-looking but valid nesting, heavy tape
//! movement near cell 0 (underflow), and I/O mixed with arithmetic.
//!
//! Programs that exhaust the step budget are skipped: an optimizer
//! difference between two non-terminating runs is not observable from
//! outside, and the reference interpreter cannot prove an infinite loop
//! finished. Everything else must match exactly.
//!
//! The default iteration count keeps this test fast enough for CI; set
//! `FUZZ_ITERS` to run longer locally (the seed is fixed, so a failure is
//! reproducible from the printed program text).

use bfc::optimize::optimize;
use bfc::parser;
use bfformat::Op;

/// Deterministic xoshiro-style PRNG so a failure always reproduces.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        // splitmix64 finalizer: cheap, good enough for structural fuzzing.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Outcome of one reference run.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    /// The step budget ran out: the run is (probably) infinite.
    OutOfSteps,
    Underflow,
    TapeLimit,
}

/// Step-limited reference interpreter over the *raw* op list, mirroring
/// `bfrun`'s semantics exactly: 30,000 zeroed u8 cells growing to a 1 GiB
/// cap, wrapping arithmetic, `,` at EOF leaving the cell unchanged, and
/// `ptr < 0` an immediate error.
struct Reference<'a> {
    tape: Vec<u8>,
    ptr: usize,
    ops: &'a [Op],
    input: &'a [u8],
    input_pos: usize,
    stdout: Vec<u8>,
    steps: usize,
}

const STEP_BUDGET: usize = 400_000;
const TAPE_LIMIT: usize = 1 << 30;

impl<'a> Reference<'a> {
    fn new(ops: &'a [Op], input: &'a [u8]) -> Self {
        Reference {
            tape: vec![0u8; 30_000],
            ptr: 0,
            ops,
            input,
            input_pos: 0,
            stdout: Vec::new(),
            steps: STEP_BUDGET,
        }
    }

    fn run(&mut self) -> Outcome {
        let mut pc = 0usize;
        loop {
            if pc >= self.ops.len() {
                return Outcome::Ok;
            }
            if self.steps == 0 {
                return Outcome::OutOfSteps;
            }
            self.steps -= 1;
            match self.ops[pc] {
                Op::Add(n) => self.tape[self.ptr] = self.tape[self.ptr].wrapping_add(n),
                Op::Sub(n) => self.tape[self.ptr] = self.tape[self.ptr].wrapping_sub(n),
                Op::MoveRight(n) => {
                    if n as usize >= TAPE_LIMIT - self.ptr {
                        return Outcome::TapeLimit;
                    }
                    self.ptr += n as usize;
                    if self.ptr >= self.tape.len() {
                        self.tape.resize(self.ptr + 1, 0);
                    }
                }
                Op::MoveLeft(n) => match self.ptr.checked_sub(n as usize) {
                    Some(next) => self.ptr = next,
                    None => return Outcome::Underflow,
                },
                Op::Output => self.stdout.push(self.tape[self.ptr]),
                Op::Input => {
                    if self.input_pos < self.input.len() {
                        self.tape[self.ptr] = self.input[self.input_pos];
                        self.input_pos += 1;
                    }
                }
                Op::JumpIfZero { target } => {
                    if self.tape[self.ptr] == 0 {
                        pc = target as usize;
                    }
                }
                Op::JumpIfNonZero { target } => {
                    if self.tape[self.ptr] != 0 {
                        pc = target as usize;
                    }
                }
                // The remaining ops never appear in a raw parse, but the
                // optimizer's output is interpreted through the same loop,
                // so they must all be handled with bfrun's exact semantics.
                Op::Zero => self.tape[self.ptr] = 0,
                Op::MulAdd { offset, factor } => {
                    let value = self.tape[self.ptr];
                    if value != 0 {
                        let Ok(target) = self.offset(offset) else {
                            return Outcome::Underflow;
                        };
                        self.tape[target] =
                            self.tape[target].wrapping_add(value.wrapping_mul(factor));
                    }
                }
                Op::Scan { stride } => {
                    while self.tape[self.ptr] != 0 {
                        if self.steps == 0 {
                            return Outcome::OutOfSteps;
                        }
                        self.steps -= 1;
                        let Ok(next) = self.offset(stride as isize) else {
                            return Outcome::Underflow;
                        };
                        self.ptr = next;
                        if self.ptr >= self.tape.len() {
                            self.tape.resize(self.ptr + 1, 0);
                        }
                    }
                }
                Op::AddAt { offset, delta } => {
                    let Ok(target) = self.offset(offset) else {
                        return Outcome::Underflow;
                    };
                    if target >= self.tape.len() {
                        self.tape.resize(target + 1, 0);
                    }
                    self.tape[target] = self.tape[target].wrapping_add(delta);
                }
                Op::ZeroAt { offset } => {
                    let Ok(target) = self.offset(offset) else {
                        return Outcome::Underflow;
                    };
                    if target >= self.tape.len() {
                        self.tape.resize(target + 1, 0);
                    }
                    self.tape[target] = 0;
                }
                Op::SetAt { offset, value } => {
                    let Ok(target) = self.offset(offset) else {
                        return Outcome::Underflow;
                    };
                    if target >= self.tape.len() {
                        self.tape.resize(target + 1, 0);
                    }
                    self.tape[target] = value;
                }
                Op::BoundsCheck {
                    min_offset,
                    max_offset,
                } => {
                    let Ok(min) = self.offset(min_offset) else {
                        return Outcome::Underflow;
                    };
                    let Ok(max) = self.offset(max_offset) else {
                        return Outcome::Underflow;
                    };
                    let top = min.max(max);
                    if top >= self.tape.len() {
                        self.tape.resize(top + 1, 0);
                    }
                }
            }
            pc += 1;
        }
    }

    /// Applies a signed offset to the pointer with bfrun's exact bounds
    /// semantics: left of cell 0 is an underflow error, and an address at
    /// or past the 1 GiB cap is a tape-limit error.
    fn offset(&self, offset: isize) -> Result<usize, Outcome> {
        let address = self.ptr as i128 + offset as i128;
        if address < 0 {
            Err(Outcome::Underflow)
        } else if address >= TAPE_LIMIT as i128 {
            Err(Outcome::TapeLimit)
        } else {
            Ok(address as usize)
        }
    }
}

/// Generates one random program: a random walk over the command alphabet
/// with brackets drawn from a stack so nesting is always balanced.
fn generate_program(rng: &mut Rng) -> String {
    let len = 4 + rng.below(44) as usize;
    let mut program = String::new();
    let mut open = 0usize;
    for _ in 0..len {
        let choice = rng.below(100);
        let ch = match choice {
            0..=24 => '+',
            25..=44 => '-',
            45..=64 => '>',
            65..=79 => '<',
            80..=84 => '.',
            85..=87 => ',',
            // Brackets cluster in the low-value run so nested and empty
            // loop shapes are common.
            88..=94 => {
                open += 1;
                '['
            }
            95..=99 if open > 0 => {
                open -= 1;
                ']'
            }
            _ => '+',
        };
        program.push(ch);
    }
    for _ in 0..open {
        program.push(']');
    }
    program
}

#[test]
fn optimized_programs_match_the_naive_reference() {
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2_000);
    let mut rng = Rng::new(0x5EED_1234_ABCD_0001);
    let inputs: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"A".to_vec(),
        b"AB".to_vec(),
        vec![0u8, 255, 7, 0, 1],
    ];

    let mut checked = 0usize;
    let mut skipped = 0usize;
    // FUZZ_VERBOSE=1 prints each program before checking it, so a hang or
    // a failure names its reproducer directly from the log.
    let verbose = std::env::var("FUZZ_VERBOSE").is_ok();
    for iteration in 0..iters {
        let program = generate_program(&mut rng);
        let input = &inputs[iteration % inputs.len()];
        if verbose {
            eprintln!("[{iteration}] {program:?} input={input:?}");
        }

        let Ok(naive_ops) = parser::parse(&program) else {
            continue;
        };
        let optimized_ops = optimize(naive_ops.clone());
        // Optimizing an already-optimized list must itself be a fixed
        // point: a second run may only reproduce the first (or shrink it
        // further, which is also fine — but never oscillate).
        let twice_ops = optimize(optimized_ops.clone());

        let mut naive = Reference::new(&naive_ops, input);
        let naive_outcome = naive.run();

        let mut optimized = Reference::new(&optimized_ops, input);
        let optimized_outcome = optimized.run();

        let mut twice = Reference::new(&twice_ops, input);
        let twice_outcome = twice.run();

        if naive_outcome == Outcome::OutOfSteps {
            skipped += 1;
            continue;
        }
        checked += 1;
        assert_eq!(
            naive_outcome, optimized_outcome,
            "outcome drifted for program {program:?} with input {input:?}\
             \nnaive ops:     {naive_ops:?}\
             \noptimized ops: {optimized_ops:?}"
        );
        assert_eq!(
            naive.stdout, optimized.stdout,
            "stdout drifted for program {program:?} with input {input:?}\
             \nnaive ops:     {naive_ops:?}\
             \noptimized ops: {optimized_ops:?}"
        );
        assert_eq!(
            (twice_outcome, twice.stdout.clone()),
            (optimized_outcome, optimized.stdout.clone()),
            "second optimize() run drifted for program {program:?}"
        );
    }
    // Guard against a generator change that silently stops producing
    // checkable runs.
    assert!(
        checked > iters / 4,
        "only {checked} of {iters} programs were checkable ({skipped} skipped)"
    );
}
