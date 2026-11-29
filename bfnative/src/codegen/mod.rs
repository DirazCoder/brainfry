//! Shared machinery for the two machine-code backends (x86-64, ARM64).
//!
//! The backends emit raw instruction bytes into an [`Emitter`], referencing
//! anything they can't yet know — branch targets, string addresses, GOT/IAT
//! slots — through *fixups*. The object-format writers (`crate::obj`) decide
//! where the code and data land in the final image, then run one patch pass
//! that resolves every fixup to a real virtual address. That split is what
//! lets one emitter serve three executable formats without caring which.
//!
//! Register budgets are fixed per architecture and shared by all OS runtimes:
//!
//! - x86-64: `r12` = cell pointer, `r13` = tape base, `r14` = tape end
//!   (one past the last valid cell), plus on Windows only `rbx`/`r15` hold
//!   the stdout/stdin handles. All of these are callee-saved in every ABI we
//!   target, so they survive calls into libSystem / kernel32, and kernel
//!   syscalls preserve everything except the caller-saved scratch set.
//! - ARM64: `x19` = cell pointer, `x20` = base, `x21` = end, plus on Windows
//!   only `x22`/`x23` hold the std handles. `x18` is never touched (Windows
//!   reserves it for the TEB).
//!
//! The tape starts at [`TAPE_INITIAL`] cells and grows at runtime by committing
//! more pages of a large virtual reservation — see the `grow` runtime routine
//! each backend emits, and `README.md` for the full strategy.

pub mod aarch64;
pub mod x86_64;

use bfformat::Op;

use crate::target::{Arch, Os, Target};

/// Tape capacity at program start, matching `bfrun`'s `INITIAL_TAPE_SIZE`.
/// Unlike the old assembly backend (which froze a fixed 16 MiB buffer), the
/// native tape keeps `bfrun`'s grow-on-demand behavior: moving right past the
/// current capacity commits more memory instead of faulting.
pub const TAPE_INITIAL: u64 = 30_000;

/// Total virtual address space reserved for the tape at startup: 1 GiB.
/// Runtime growth commits pages out of this reservation (mprotect on
/// Linux/macOS, VirtualAlloc(MEM_COMMIT) on Windows) and never moves the
/// tape, so the cell pointer register stays valid without rebasing. A
/// program that walks past this gets a clean runtime error (exit 1), not a
/// crash — this is the one documented divergence from `bfrun`, whose tape
/// is unbounded.
pub const TAPE_RESERVE: u64 = 1 << 30;

/// Granularity of every capacity/commit computation in the grow routine.
/// 64 KiB is a multiple of every page size an ARM64 or x86-64 kernel can use
/// (4 KiB, 16 KiB, 64 KiB), so every address we pass to mprotect /
/// VirtualAlloc is aligned without having to query the runtime page size
/// from auxv. The only cost is slightly coarser growth.
pub const TAPE_GRAN: u64 = 64 * 1024;

/// Runtime error messages. The underflow and I/O texts mirror `bfrun`'s
/// exact wording so scripts checking one implementation's stderr don't
/// diverge on the other. All of these end with a newline and go to stderr,
/// and every one exits the process with status 1.
pub const MSG_UNDERFLOW: &[u8] = b"runtime error: pointer moved left of cell 0\n";
pub const MSG_IO: &[u8] = b"runtime error: I/O error\n";
pub const MSG_CAP: &[u8] = b"runtime error: tape limit exceeded (1073741824 bytes)\n";
pub const MSG_GROW: &[u8] = b"runtime error: failed to grow tape\n";
pub const MSG_ALLOC: &[u8] = b"runtime error: failed to reserve tape memory\n";

/// GOT (macOS) / IAT (Windows) slot indices. Linux needs none of these —
/// I/O and memory go through raw syscalls. The same index works for both
/// tables because each OS uses exactly one of them.
pub const GOT_WRITE: u32 = 0;
pub const GOT_READ: u32 = 1;
pub const GOT_MMAP: u32 = 2;
pub const GOT_MPROTECT: u32 = 3;
pub const GOT_EXIT: u32 = 4;

/// The external functions each OS runtime binds, in GOT/IAT slot order.
/// Mach-O symbol names get a leading underscore added by the Mach-O writer;
/// PE import names are used verbatim.
///
/// `Os::Raw` needs none: the vtable pointer arrives in a register at entry
/// (or is null under `--freestanding`), so there is no table to fill and
/// no `Got` fixup is ever emitted for a raw module.
pub fn external_symbols(os: Os) -> &'static [&'static str] {
    match os {
        Os::Linux => &[],
        Os::Macos => &["write", "read", "mmap", "mprotect", "_exit"],
        Os::Windows => &[
            "GetStdHandle",
            "WriteFile",
            "ReadFile",
            "ExitProcess",
            "VirtualAlloc",
            "GetLastError",
        ],
        Os::Raw => &[],
    }
}

// ---------------------------------------------------------------------------
// raw .bin runtime model
// ---------------------------------------------------------------------------

/// How a flat, headerless `.bin` payload (`Os::Raw` targets) talks to the
/// world outside its own machine code. This is the `RuntimeCallBackend`
/// axis that was implicit in the three container runtimes — Linux speaks
/// `syscall`, macOS speaks `call [rip+GOT]`, Windows speaks `call [rip+IAT]`
/// — made explicit for the one target family that has no OS to ask for
/// conventions.
///
/// The two raw modes share *every* op-lowering rule with the container
/// backends (the same per-op machine code, the same label/fixup protocol);
/// only the four runtime seams differ, and each backend routes them through
/// this enum instead of its own private copies:
///
/// - entry:  set up the tape registers from the ABI arguments, save
///   callee-saved state, park the vtable where the I/O hooks reach it;
/// - hooks:  `.` / `,` lower to calls through the vtable, or to a no-op /
///   MMIO store / immediate-EOF when the vtable is absent;
/// - grow:   tape extension either calls `grow_tape` or hits a hard
///   capacity error;
/// - exits:  a shared epilogue restores state and returns the standardized
///   status code in `eax` / `w0` — never an OS `exit` syscall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeCallBackend {
    /// Linux: raw `syscall` instructions, process-terminating exits.
    OsSyscalls,
    /// macOS: libSystem through the GOT, process-terminating exits.
    OsLibcalls,
    /// Windows: kernel32 through the IAT, process-terminating exits.
    OsKernel32,
    /// Flat `.bin` with a caller-supplied `HostVTable` (Mode A). I/O and
    /// tape growth are indirect calls through it; exits `ret` a status.
    HostVTable,
    /// Flat `.bin` with no vtable at all (`--freestanding`, Mode B): no
    /// external call is ever emitted. Tape growth beyond `tape_len` is a
    /// status-2 error (or a trap with `--trap-on-error`), output is a
    /// no-op or an MMIO store, input is immediate EOF.
    Freestanding(FreestandingConfig),
}

/// Freestanding I/O behavior, per the CLI's `--mmio-out` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreestandingIo {
    /// `.` is a no-op and `,` is immediate EOF (cell untouched).
    None,
    /// `.` stores the byte at `mmio_addr` (volatile, byte-wide) and `,` is
    /// immediate EOF.
    MmioOut(u64),
}

/// The full `--freestanding` configuration surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FreestandingConfig {
    /// What `.` lowers to (no-op or MMIO store); `,` is always EOF.
    pub io: FreestandingIo,
    /// With `--trap-on-error`, every error path executes `ud2`/`brk #0`
    /// instead of returning a status code — for bare-metal payloads that
    /// prefer a fault over a soft return.
    pub trap_on_error: bool,
}

impl RuntimeCallBackend {
    /// Maps a container target's `Os` onto its runtime. `Os::Raw` is not
    /// allowed here: raw modules choose their runtime explicitly through
    /// [`RawMode`], because the CLI flags (`--freestanding` and friends)
    /// decide it, not the target name.
    pub fn for_os(os: Os) -> RuntimeCallBackend {
        match os {
            Os::Linux => RuntimeCallBackend::OsSyscalls,
            Os::Macos => RuntimeCallBackend::OsLibcalls,
            Os::Windows => RuntimeCallBackend::OsKernel32,
            Os::Raw => panic!("raw targets pick their runtime through RawMode, not Os"),
        }
    }
}

/// Which of the two raw execution sub-modes a `.bin` payload is built for.
/// This is the codegen-side view of the CLI's `--freestanding` flag; the
/// plain host-vtable mode is the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawMode {
    /// Mode A: the caller passes a `HostVTable` pointer in `rdx`/`x2`.
    HostVTable,
    /// Mode B: the caller passes null; no external calls are ever emitted.
    Freestanding(FreestandingConfig),
}

impl RawMode {
    pub fn backend(self) -> RuntimeCallBackend {
        match self {
            RawMode::HostVTable => RuntimeCallBackend::HostVTable,
            RawMode::Freestanding(cfg) => RuntimeCallBackend::Freestanding(cfg),
        }
    }
}

/// Standardized `.bin` exit status codes (returned in `eax` / `w0`). These
/// are *returns*, not process exits: the caller owns the process lifetime.
/// The numbering is shared by both raw modes and both architectures.
pub const RAW_EXIT_OK: i32 = 0;
pub const RAW_EXIT_UNDERFLOW: i32 = 1;
pub const RAW_EXIT_BOUNDS: i32 = 2;
pub const RAW_EXIT_IO: i32 = 3;

/// Byte offsets of the four fields inside `#[repr(C)] HostVTable`
/// (`ctx`, `putchar`, `getchar`, `grow_tape`) — identical on both raw
/// architectures since the struct is pointer-sized throughout.
pub const VTABLE_OFF_CTX: u32 = 0;
pub const VTABLE_OFF_PUTCHAR: u32 = 8;
pub const VTABLE_OFF_GETCHAR: u32 = 16;
pub const VTABLE_OFF_GROW: u32 = 24;
/// Total struct size; a raw entry sequence never needs it, but tests and
/// the in-memory loader both validate vtable layout against it.
pub const VTABLE_SIZE: u32 = 32;

#[cfg(test)]
impl PatchTarget {
    /// The label index this target refers to, or `None` for Str/Got —
    /// a wildcard-free way for the backends' tests to inspect only the
    /// Label fixups.
    pub(crate) fn label_index(&self) -> Option<u32> {
        match self {
            PatchTarget::Label(i) => Some(*i),
            _ => None,
        }
    }
}

/// What a fixup points at. Resolved to a virtual address by the object
/// writer once the image layout is known.
#[derive(Debug, Clone, Copy)]
pub enum PatchTarget {
    /// Label `i`. Labels `0..ops.len()` are the ops themselves (label `i`
    /// is where the code for op `i` starts), `ops.len()` is the exit
    /// sequence, and anything beyond that is a runtime-internal label.
    Label(u32),
    /// Byte offset into the read-only data blob (the error messages).
    Str(u32),
    /// GOT/IAT slot index (see [`external_symbols`]).
    Got(u32),
}

/// How to patch the bytes at the fixup position once the target address is
/// known.
#[derive(Debug, Clone, Copy)]
pub enum PatchKind {
    /// 4-byte little-endian displacement at `pos`, relative to the end of
    /// the field: `disp = target - (vaddr(pos) + 4)`. Used for every x86-64
    /// rip-relative reference and every rel32 branch (all conditional
    /// branches are emitted in the long 6-byte `0F 8x` form so their size
    /// never depends on distance).
    X86Rel32,
    /// ARM64 `B`/`BL` (26-bit signed word offset).
    ArmB,
    /// ARM64 `CBZ`/`CBNZ`/`B.cond` (19-bit signed word offset). The
    /// backends only ever use these for jumps of a few bytes (to an adjacent
    /// trampoline), so range is never a concern, but the patcher still
    /// checks.
    ArmCond,
    /// ARM64 `ADRP` at `pos` with its paired instruction at `pos + 4`. The
    /// pair is `LDR Xt, [Xt, #imm]` for GOT/IAT slots (target must be
    /// 8-byte aligned) or `ADD Xt, Xt, #imm` for string addresses (any
    /// 12-bit offset works).
    ArmAdrp { pair: ArmAdrpPair },
}

#[derive(Debug, Clone, Copy)]
pub enum ArmAdrpPair {
    Ldr,
    Add,
}

#[derive(Debug, Clone, Copy)]
pub struct Fixup {
    pub pos: u32,
    pub kind: PatchKind,
    pub target: PatchTarget,
}

/// One annotation for the `--emit-asm` listing: "starting at code offset
/// `off`, the following bytes mean `note`". Backends push these while
/// emitting so the listing can show real mnemonics without a disassembler.
#[derive(Debug)]
pub struct Span {
    pub off: u32,
    pub note: String,
}

/// Byte-accumulator shared by both backends. Owns the code, the label table,
/// the fixup list, the read-only data blob, and listing spans.
pub struct Emitter {
    pub code: Vec<u8>,
    /// `labels[i]` = code offset of label `i`, or `u32::MAX` while unbound.
    pub labels: Vec<u32>,
    pub fixups: Vec<Fixup>,
    pub rodata: Vec<u8>,
    pub spans: Vec<Span>,
}

impl Emitter {
    /// Labels `0..=op_count` are pre-allocated: one per op plus the exit.
    /// Runtime routines allocate more through [`Emitter::internal_label`].
    pub fn new(op_count: usize) -> Self {
        Emitter {
            code: Vec::new(),
            labels: vec![u32::MAX; op_count + 1],
            fixups: Vec::new(),
            rodata: Vec::new(),
            spans: Vec::new(),
        }
    }

    pub fn cur(&self) -> u32 {
        self.code.len() as u32
    }

    pub fn internal_label(&mut self) -> u32 {
        self.labels.push(u32::MAX);
        (self.labels.len() - 1) as u32
    }

    pub fn bind_here(&mut self, label: u32) {
        self.labels[label as usize] = self.cur();
    }

    // ---- raw byte emitters ----

    pub fn u8(&mut self, byte: u8) {
        self.code.push(byte);
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    pub fn u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    // ---- fixup emitters (emit placeholder bytes + record) ----

    /// x86-64: emits 4 zero bytes to be filled with a rel32/rip32
    /// displacement.
    pub fn x86_rel32(&mut self, target: PatchTarget) {
        let pos = self.cur();
        self.u32(0);
        self.fixups.push(Fixup {
            pos,
            kind: PatchKind::X86Rel32,
            target,
        });
    }

    /// ARM64: emits a B/BL placeholder word (opcode bits only) for a
    /// far unconditional jump.
    pub fn arm_b(&mut self, is_bl: bool, target: PatchTarget) {
        let pos = self.cur();
        self.u32(if is_bl { 0x9400_0000 } else { 0x1400_0000 });
        self.fixups.push(Fixup {
            pos,
            kind: PatchKind::ArmB,
            target,
        });
    }

    /// ARM64: emits a CBZ/CBNZ/B.cond placeholder word. The condition /
    /// register fields must already be in the base word; the patcher fills
    /// the immediate field.
    pub fn arm_cond(&mut self, base_word: u32, target: PatchTarget) {
        debug_assert_eq!(base_word & 0x00FF_FFE0, 0, "immediate field must be zero");
        let pos = self.cur();
        self.u32(base_word);
        self.fixups.push(Fixup {
            pos,
            kind: PatchKind::ArmCond,
            target,
        });
    }

    /// ARM64: emits `ADRP Xn, <target>` + a paired LDR/ADD placeholder word.
    /// Both words get patched from the same fixup.
    pub fn arm_adrp_pair(&mut self, reg: u32, pair: ArmAdrpPair, target: PatchTarget) {
        let pos = self.cur();
        self.u32(0x9000_0000 | reg); // ADRP with zero immediate
        let pair_word = match pair {
            ArmAdrpPair::Ldr => 0xF940_0000 | (reg << 5) | reg, // LDR Xn, [Xn, #0]
            ArmAdrpPair::Add => 0x9100_0000 | (reg << 5) | reg, // ADD Xn, Xn, #0
        };
        self.u32(pair_word);
        self.fixups.push(Fixup {
            pos,
            kind: PatchKind::ArmAdrp { pair },
            target,
        });
    }

    // ---- data / listing ----

    /// Appends `bytes` to the read-only blob (NUL-terminated) and returns
    /// the blob offset.
    pub fn string(&mut self, bytes: &[u8]) -> u32 {
        let off = self.rodata.len() as u32;
        self.rodata.extend_from_slice(bytes);
        self.rodata.push(0);
        off
    }

    pub fn span(&mut self, note: impl Into<String>) {
        let off = self.cur();
        self.spans.push(Span {
            off,
            note: note.into(),
        });
    }
}

/// The finished output of one backend: everything the object writers need.
pub struct Module {
    pub code: Vec<u8>,
    pub labels: Vec<u32>,
    pub fixups: Vec<Fixup>,
    pub rodata: Vec<u8>,
    pub spans: Vec<Span>,
}

impl Module {
    /// Overwrites 4 little-endian bytes at `pos` (patch pass).
    pub fn write32(&mut self, pos: u32, v: u32) {
        self.code[pos as usize..pos as usize + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Reads 4 little-endian bytes at `pos` (ARM64 patching is RMW).
    pub fn read32(&self, pos: u32) -> u32 {
        u32::from_le_bytes(
            self.code[pos as usize..pos as usize + 4]
                .try_into()
                .expect("fixup position in range"),
        )
    }
}

/// Compiles optimized ops to raw machine code for `target`.
///
/// Container targets have exactly one runtime each, chosen by `target.os`.
/// Raw targets have two (`HostVTable` and `--freestanding`), so callers
/// must say which one they want through `raw_mode`; passing `None` for a
/// raw target panics. Container targets ignore the argument (`Some` is
/// rejected so a future CLI mistake can't silently compile a container
/// target with raw semantics).
pub fn emit(ops: &[Op], target: Target, raw_mode: Option<RawMode>) -> Module {
    let mut emitter = Emitter::new(ops.len());
    match target.arch {
        Arch::X86_64 => x86_64::emit(&mut emitter, ops, target, raw_mode),
        Arch::Aarch64 => aarch64::emit(&mut emitter, ops, target, raw_mode),
    }

    for (i, off) in emitter.labels.iter().enumerate() {
        assert_ne!(*off, u32::MAX, "label {i} was never bound");
    }
    assert!(
        emitter.fixups.iter().all(|f| match f.target {
            PatchTarget::Got(i) => (i as usize) < external_symbols(target.os).len(),
            _ => true,
        }),
        "GOT fixup out of range"
    );

    Module {
        code: emitter.code,
        labels: emitter.labels,
        fixups: emitter.fixups,
        rodata: emitter.rodata,
        spans: emitter.spans,
    }
}

/// Convenience wrapper preserving the old two-argument signature for the
/// container callers (bfjit, the CLI's six OS targets): runtime is derived
/// from `target.os`, and a raw target panics — the same contract
/// `RuntimeCallBackend::for_os` states.
pub fn emit_container(ops: &[Op], target: Target) -> Module {
    assert!(
        !target.os.is_raw(),
        "emit_container is for OS container targets; use emit with a RawMode"
    );
    emit(ops, target, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_labels_allocate_sequentially() {
        let mut e = Emitter::new(3);
        assert_eq!(e.internal_label(), 4);
        assert_eq!(e.internal_label(), 5);
        e.bind_here(4);
        assert_eq!(e.labels[4], 0);
    }

    #[test]
    fn strings_are_nul_terminated_and_offset_correctly() {
        let mut e = Emitter::new(0);
        let a = e.string(b"hi");
        let b = e.string(b"yo");
        assert_eq!((a, b), (0, 3));
        assert_eq!(&e.rodata, b"hi\0yo\0");
    }

    #[test]
    fn fixups_record_positions_of_placeholder_bytes() {
        let mut e = Emitter::new(0);
        e.x86_rel32(PatchTarget::Label(0));
        assert_eq!(e.code, vec![0, 0, 0, 0]);
        assert_eq!(e.fixups.len(), 1);
        assert!(matches!(e.fixups[0].kind, PatchKind::X86Rel32));
    }

    #[test]
    fn external_symbols_list_each_os_exactly() {
        // Slot order is load-bearing: GOT_WRITE..GOT_EXIT index into the
        // macOS list, the IAT_* constants index into the Windows one, and
        // the JIT's host table is built in the same order.
        assert!(external_symbols(Os::Linux).is_empty());
        assert_eq!(
            external_symbols(Os::Macos),
            &["write", "read", "mmap", "mprotect", "_exit"]
        );
        assert_eq!(
            external_symbols(Os::Windows),
            &[
                "GetStdHandle",
                "WriteFile",
                "ReadFile",
                "ExitProcess",
                "VirtualAlloc",
                "GetLastError",
            ]
        );
        // Raw targets bind nothing: the vtable is a register argument, not
        // a table the image carries.
        assert!(external_symbols(Os::Raw).is_empty());
    }

    #[test]
    fn runtime_backends_map_one_to_one_onto_container_oses() {
        assert_eq!(
            RuntimeCallBackend::for_os(Os::Linux),
            RuntimeCallBackend::OsSyscalls
        );
        assert_eq!(
            RuntimeCallBackend::for_os(Os::Macos),
            RuntimeCallBackend::OsLibcalls
        );
        assert_eq!(
            RuntimeCallBackend::for_os(Os::Windows),
            RuntimeCallBackend::OsKernel32
        );
    }

    #[test]
    #[should_panic(expected = "pick their runtime through RawMode")]
    fn runtime_backend_rejects_a_raw_os() {
        let _ = RuntimeCallBackend::for_os(Os::Raw);
    }

    #[test]
    fn raw_modes_map_onto_their_backends() {
        assert_eq!(
            RawMode::HostVTable.backend(),
            RuntimeCallBackend::HostVTable
        );
        for trap in [false, true] {
            for io in [FreestandingIo::None, FreestandingIo::MmioOut(0x1000_0000)] {
                let cfg = FreestandingConfig {
                    io,
                    trap_on_error: trap,
                };
                assert_eq!(
                    RawMode::Freestanding(cfg).backend(),
                    RuntimeCallBackend::Freestanding(cfg)
                );
            }
        }
    }

    #[test]
    fn raw_exit_codes_follow_the_specified_numbering() {
        // 0 halt, 1 underflow, 2 bounds/growth cap, 3 host I/O — the
        // contract every raw-mode test asserts against.
        assert_eq!(RAW_EXIT_OK, 0);
        assert_eq!(RAW_EXIT_UNDERFLOW, 1);
        assert_eq!(RAW_EXIT_BOUNDS, 2);
        assert_eq!(RAW_EXIT_IO, 3);
    }

    #[test]
    fn vtable_field_offsets_are_the_repr_c_layout() {
        // ctx, putchar, getchar, grow_tape: one pointer stride apart.
        assert_eq!(VTABLE_OFF_CTX, 0);
        assert_eq!(VTABLE_OFF_PUTCHAR, 8);
        assert_eq!(VTABLE_OFF_GETCHAR, 16);
        assert_eq!(VTABLE_OFF_GROW, 24);
        assert_eq!(VTABLE_SIZE, 32);
    }

    #[test]
    fn movement_and_offset_boundaries_emit_for_every_target() {
        let ops = [
            Op::MoveRight(4095),
            Op::MoveRight(4096),
            Op::MoveRight(u32::MAX),
            Op::MoveLeft(4095),
            Op::MoveLeft(4096),
            Op::MoveLeft(u32::MAX),
            Op::MulAdd {
                offset: 4095,
                factor: 2,
            },
            Op::MulAdd {
                offset: -4095,
                factor: 2,
            },
            Op::MulAdd {
                offset: 4096,
                factor: 2,
            },
            Op::MulAdd {
                offset: -4096,
                factor: 2,
            },
            Op::MulAdd {
                offset: i32::MAX as isize,
                factor: 2,
            },
            Op::MulAdd {
                offset: i32::MIN as isize,
                factor: 2,
            },
            Op::Scan { stride: 4095 },
            Op::Scan { stride: -4095 },
            Op::Scan { stride: 4096 },
            Op::Scan { stride: -4096 },
            Op::Scan { stride: i32::MAX },
            Op::Scan { stride: i32::MIN },
        ];

        for target in crate::target::ALL_TARGETS {
            let raw_mode = target.os.is_raw().then_some(RawMode::HostVTable);
            let module = emit(&ops, target, raw_mode);
            assert!(
                !module.code.is_empty(),
                "{}: no code emitted",
                target.name()
            );
            assert!(
                module.labels.iter().all(|&label| label != u32::MAX),
                "{}: unbound label",
                target.name()
            );
        }
    }

    #[test]
    fn label_index_extracts_only_label_targets() {
        assert_eq!(PatchTarget::Label(7).label_index(), Some(7));
        assert_eq!(PatchTarget::Str(3).label_index(), None);
        assert_eq!(PatchTarget::Got(1).label_index(), None);
    }
}
