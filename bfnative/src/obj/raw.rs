//! Flat, headerless `.bin` writer for the raw targets (`raw-x86_64`,
//! `raw-aarch64`).
//!
//! The output is exactly what the name says: machine code first, read-only
//! data second, no container of any kind. The blob is entered at byte 0
//! through the raw ABI (SysV AMD64 or AAPCS64) with
//! `(tape_ptr, tape_len, vtable_or_null)` in the argument registers, and
//! returns an `i32` status code.
//!
//! **Position independence by construction.** Every fixup the backends
//! emit for a raw module is either a label branch (x86 `rel32`/`jmp rel32`,
//! ARM64 `b`/`b.cond`/`cbz`) or an rip-relative/PC-relative data reference
//! — never a `Got` slot (the vtable arrives in a register) and never an
//! absolute address. That has a pleasant consequence for this writer: the
//! patch pass can run against a *notional* base address of 0, because a
//! relative displacement between two offsets of the same image does not
//! depend on where the image is mapped. The bytes produced here are
//! therefore identical on every build host and every load address — the
//! byte-for-byte cross-OS determinism the raw targets promise.
//!
//! Layout (file offset == offset from the mapping base):
//!
//! ```text
//!         0    machine code (the entry stub is first; entered at offset 0)
//!      ....    read-only data (error message strings), 16-byte aligned
//! ```
//!
//! There is deliberately no alignment padding before the code, no symbol
//! table, no entry-point record: the entry point *is* offset 0 by
//! contract.

use crate::codegen::Module;
use crate::obj::{Layout, align_up, patch};
use crate::target::Arch;

/// Builds the flat image. The `Layout` returned uses base 0 for every
/// region — see the module docs for why that is both correct and the
/// source of the format's determinism.
pub fn build(module: &mut Module, arch: Arch) -> (Vec<u8>, Layout) {
    // Code starts at offset 0; rodata follows, 16-byte aligned. AArch64
    // requires no particular code alignment in a flat mapping (branches
    // are self-relative), and x86-64 has no alignment constraints at all.
    let rodata_off = align_up(module.code.len() as u64, 16);
    let layout = Layout {
        code_vaddr: 0,
        rodata_vaddr: rodata_off,
        got_vaddr: 0,
    };
    patch(module, &layout);
    let _ = arch; // the instruction set is already baked into the bytes

    let mut out = Vec::with_capacity((rodata_off + module.rodata.len() as u64) as usize);
    out.extend_from_slice(&module.code);
    out.resize(rodata_off as usize, 0);
    out.extend_from_slice(&module.rodata);
    (out, layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::{self, RawMode};
    use crate::target::Target;
    use bfformat::Op;

    fn raw_module(ops: &[Op], mode: RawMode, name: &str) -> Vec<u8> {
        let target = Target::from_name(name).unwrap();
        let mut module = codegen::emit(ops, target, Some(mode));
        build(&mut module, target.arch).0
    }

    #[test]
    fn vtable_mode_emits_the_indirect_call_marker() {
        // x86-64: Output hooks go through `call rax` (FF D0). For a single
        // `.` op there is exactly one putchar call; the grow routine (also
        // present in every module) carries one more for grow_tape.
        let bytes = raw_module(&[Op::Output], RawMode::HostVTable, "raw-x86_64");
        assert_eq!(
            bytes.windows(2).filter(|w| w == &[0xFF, 0xD0]).count(),
            2,
            "putchar + grow_tape indirect calls expected"
        );
        assert!(!bytes.windows(2).any(|w| w == [0x0F, 0x05]), "no syscalls");
    }

    #[test]
    fn freestanding_mode_emits_no_indirect_calls() {
        // No vtable, no calls at all: neither `call rax` nor `call rel32`.
        let bytes = raw_module(
            &[Op::Output, Op::Input],
            RawMode::Freestanding(codegen::FreestandingConfig {
                io: codegen::FreestandingIo::None,
                trap_on_error: false,
            }),
            "raw-x86_64",
        );
        assert!(!bytes.windows(2).any(|w| w == [0xFF, 0xD0]));
        assert!(!bytes.windows(1).any(|w| w == [0xE8]), "no call rel32");
    }

    #[test]
    fn freestanding_mmio_stores_the_cell_byte() {
        // The address register must survive the cell load. An earlier
        // version kept the address in rax and then did `movzx eax, [r12]`,
        // so the store went to the byte's value. Check the whole sequence
        // in order, not just its pieces.
        let addr = 0xDEAD_BEEF_0000u64;
        let bytes = raw_module(
            &[Op::Output],
            RawMode::Freestanding(codegen::FreestandingConfig {
                io: codegen::FreestandingIo::MmioOut(addr),
                trap_on_error: false,
            }),
            "raw-x86_64",
        );
        // movabs rcx, addr ; movzx eax, byte [r12] ; mov [rcx], al
        let mut needle = vec![0x48, 0xB9];
        needle.extend_from_slice(&addr.to_le_bytes());
        needle.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x24, 0x88, 0x01]);
        assert!(
            bytes.windows(needle.len()).any(|w| w == needle.as_slice()),
            "MMIO store sequence missing or reordered: {bytes:02x?}"
        );
    }

    #[test]
    fn trap_on_error_emits_ud2() {
        let bytes = raw_module(
            &[Op::MoveLeft(1)],
            RawMode::Freestanding(codegen::FreestandingConfig {
                io: codegen::FreestandingIo::None,
                trap_on_error: true,
            }),
            "raw-x86_64",
        );
        assert!(bytes.windows(2).any(|w| w == [0x0F, 0x0B]), "ud2 missing");
    }

    #[test]
    fn plain_freestanding_errors_return_instead_of_trapping() {
        // Without --trap-on-error the underflow path returns status 1:
        // epilogue pops + ret (C3) must be present, ud2 must not.
        let bytes = raw_module(
            &[Op::MoveLeft(1)],
            RawMode::Freestanding(codegen::FreestandingConfig {
                io: codegen::FreestandingIo::None,
                trap_on_error: false,
            }),
            "raw-x86_64",
        );
        assert!(bytes.contains(&0xC3), "ret missing");
        assert!(!bytes.windows(2).any(|w| w == [0x0F, 0x0B]), "ud2 present");
    }

    #[test]
    fn aarch64_raw_modules_stay_word_aligned_in_code() {
        for mode in [
            RawMode::HostVTable,
            RawMode::Freestanding(codegen::FreestandingConfig {
                io: codegen::FreestandingIo::None,
                trap_on_error: false,
            }),
        ] {
            let target = Target::from_name("raw-aarch64").unwrap();
            let module = codegen::emit(
                &[Op::Output, Op::Input, Op::MoveRight(3)],
                target,
                Some(mode),
            );
            // Every AArch64 code region is a whole number of instructions.
            assert!(
                module.code.len().is_multiple_of(4),
                "aarch64 code must be a whole number of instructions"
            );
        }
    }

    #[test]
    fn emission_is_deterministic_byte_for_byte() {
        // The same (ops, mode, target) must produce identical bytes every
        // time — the cross-build determinism guarantee, checked trivially
        // within one process first.
        let a = raw_module(
            &[Op::Add(3), Op::Output],
            RawMode::HostVTable,
            "raw-aarch64",
        );
        let b = raw_module(
            &[Op::Add(3), Op::Output],
            RawMode::HostVTable,
            "raw-aarch64",
        );
        assert_eq!(a, b);
    }
}
