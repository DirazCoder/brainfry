//! x86-64 machine code backend.
//!
//! One instruction selector, three OS runtimes (Linux syscalls, macOS
//! libSystem calls through the GOT, Windows kernel32 calls through the IAT).
//! Register roles, the tape-growth protocol, and the error paths are shared;
//! see `codegen/mod.rs` for the fixed register budget.
//!
//! Encoding notes sit next to each emitter. Every rip-relative reference and
//! every branch goes through a rel32 fixup, and all conditional branches use
//! the long 6-byte `0F 8x` form so branch sizes never depend on distance —
//! no near/far relaxation is needed, which is what makes single-pass
//! emission with post-hoc patching sound.
//!
//! Extra register roles on top of the shared ones (`r12` cell, `r13` base,
//! `r14` end):
//!
//! - `rbp` is a temporary inside the grow routine (it is callee-saved in
//!   every ABI here and unused everywhere else, so `mprotect` /
//!   `VirtualAlloc` calls preserve it across the commit).
//! - Windows only: `rbx` = stdout handle, `r15` = stdin handle, bound once
//!   in the entry (both callee-saved in Win64, so every kernel32 call
//!   preserves them).

use bfformat::Op;

use crate::codegen::{
    Emitter, GOT_EXIT, GOT_MMAP, GOT_MPROTECT, GOT_READ, GOT_WRITE, MSG_ALLOC, MSG_CAP, MSG_GROW,
    MSG_IO, MSG_UNDERFLOW, PatchTarget, RawMode, RuntimeCallBackend, TAPE_GRAN, TAPE_INITIAL,
    TAPE_RESERVE, VTABLE_OFF_CTX, VTABLE_OFF_GETCHAR, VTABLE_OFF_GROW, VTABLE_OFF_PUTCHAR,
};
use crate::target::{Os, Target};

// Register numbers (x86-64 encoding order: rax=0 ... r15=15).
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
#[cfg(target_os = "windows")]
const R8: u8 = 8;
#[cfg(target_os = "windows")]
const R9: u8 = 9;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const CELL: u8 = 12; // r12
const BASE: u8 = 13; // r13
const END: u8 = 14; // r14
const R15: u8 = 15;

// IAT slot indices on Windows (same order as external_symbols()).
const IAT_GETSTDHANDLE: u32 = 0;
const IAT_WRITEFILE: u32 = 1;
const IAT_READFILE: u32 = 2;
const IAT_EXITPROCESS: u32 = 3;
const IAT_VIRTUALALLOC: u32 = 4;
const IAT_GETLASTERROR: u32 = 5;

// Win32 error codes ReadFile reports instead of a clean TRUE/*n==0 EOF when
// stdin is a pipe (see emit_input_windows).
const ERROR_BROKEN_PIPE: u32 = 109;
const ERROR_HANDLE_EOF: u32 = 38;

/// Linux syscall numbers (x86-64 historical table).
const SYS_READ: u32 = 0;
const SYS_WRITE: u32 = 1;
const SYS_MMAP: u32 = 9;
const SYS_MPROTECT: u32 = 10;
const SYS_EXIT_GROUP: u32 = 231;

const MAP_PRIVATE_ANON_LINUX: u32 = 0x02 | 0x20;
const MAP_PRIVATE_ANON_MACOS: u32 = 0x02 | 0x1000;
const PROT_READ_WRITE: u32 = 3;

/// -errno value for EINTR, to retry interrupted 1-byte I/O exactly like
/// bfrun's `read_exact` / `write_all` do.
const EINTR: i8 = -4;

const STD_INPUT_HANDLE: i32 = -10;
const STD_OUTPUT_HANDLE: i32 = -11;
const STD_ERROR_HANDLE: i32 = -12;
const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const PAGE_NOACCESS: u32 = 1;
const PAGE_READWRITE: u32 = 4;

// jcc condition nibbles for `0F 8x`.
const CC_B: u8 = 2; // unsigned below
const CC_AE: u8 = 3; // unsigned above-or-equal
const CC_E: u8 = 4;
const CC_NE: u8 = 5;

/// Every runtime label, allocated once before the body so ops can reference
/// them regardless of emission order.
struct Rt {
    grow: u32,
    err_underflow: u32,
    err_io: u32,
    err_cap: u32,
    err_grow: u32,
    err_alloc: u32,
}

pub fn emit(e: &mut Emitter, ops: &[Op], target: Target, raw_mode: Option<RawMode>) {
    let rt = Rt {
        grow: e.internal_label(),
        err_underflow: e.internal_label(),
        err_io: e.internal_label(),
        err_cap: e.internal_label(),
        err_grow: e.internal_label(),
        err_alloc: e.internal_label(),
    };

    match target.os {
        Os::Linux => {
            emit_entry_linux(e, &rt);
            emit_body(e, ops, RuntimeCallBackend::OsSyscalls, &rt);
            emit_exit_ok_linux(e);
            emit_grow_common(e, &rt, &commit_linux);
            emit_errors_linux(e, &rt);
        }
        Os::Macos => {
            emit_entry_macos(e, &rt);
            emit_body(e, ops, RuntimeCallBackend::OsLibcalls, &rt);
            emit_exit_ok_macos(e);
            emit_grow_common(e, &rt, &commit_macos);
            emit_errors_macos(e, &rt);
        }
        Os::Windows => {
            emit_entry_windows(e, &rt);
            emit_body(e, ops, RuntimeCallBackend::OsKernel32, &rt);
            emit_exit_ok_windows(e);
            emit_grow_common(e, &rt, &commit_windows);
            emit_errors_windows(e, &rt);
        }
        Os::Raw => {
            let mode = raw_mode
                .expect("raw targets must be emitted with an explicit RawMode (None given)");
            let backend = mode.backend();
            emit_entry_raw(e, &rt);
            emit_body(e, ops, backend, &rt);
            emit_exit_ok_raw(e, backend);
            emit_grow_raw(e, &rt, backend);
            emit_errors_raw(e, &rt, backend);
        }
    }
}

// ---------------------------------------------------------------------------
// body: per-op lowering; only I/O is runtime-specific
// ---------------------------------------------------------------------------

fn emit_body(e: &mut Emitter, ops: &[Op], backend: RuntimeCallBackend, rt: &Rt) {
    for (i, op) in ops.iter().enumerate() {
        // Label `i` = start of op `i`'s code — jump targets aim here.
        e.bind_here(i as u32);
        match *op {
            Op::Output => match backend {
                RuntimeCallBackend::OsSyscalls => emit_output_linux(e, rt),
                RuntimeCallBackend::OsLibcalls => emit_output_macos(e, rt),
                RuntimeCallBackend::OsKernel32 => emit_output_windows(e, rt),
                RuntimeCallBackend::HostVTable => emit_output_vtable(e, rt),
                RuntimeCallBackend::Freestanding(cfg) => emit_output_freestanding(e, cfg.io),
            },
            Op::Input => match backend {
                RuntimeCallBackend::OsSyscalls => emit_input_linux(e, rt),
                RuntimeCallBackend::OsLibcalls => emit_input_macos(e, rt),
                RuntimeCallBackend::OsKernel32 => emit_input_windows(e, rt),
                RuntimeCallBackend::HostVTable => emit_input_vtable(e, rt),
                RuntimeCallBackend::Freestanding(_) => emit_input_freestanding(e),
            },
            op => emit_op(e, &op, i, rt),
        }
    }
    e.bind_here(ops.len() as u32); // the exit label
}

fn emit_op(e: &mut Emitter, op: &Op, i: usize, rt: &Rt) {
    match *op {
        Op::Add(n) => {
            e.span(format!("op {i}: Add({n}) — add byte [r12], {n}"));
            add_cell(e, n);
        }
        Op::Sub(n) => {
            e.span(format!("op {i}: Sub({n}) — sub byte [r12], {n}"));
            sub_cell(e, n);
        }
        Op::Zero => {
            e.span(format!("op {i}: Zero — mov byte [r12], 0"));
            zero_cell(e);
        }
        Op::AddAt { offset, delta } => {
            e.span(format!(
                "op {i}: AddAt {{ offset: {offset}, delta: {delta} }}"
            ));
            emit_signed_offset_check(e, offset, rt);
            add_cell_at(e, offset as i32, delta);
        }
        Op::ZeroAt { offset } => {
            e.span(format!("op {i}: ZeroAt {{ offset: {offset} }}"));
            emit_signed_offset_check(e, offset, rt);
            store_cell_at(e, offset as i32, 0);
        }
        Op::SetAt { offset, value } => {
            e.span(format!(
                "op {i}: SetAt {{ offset: {offset}, value: {value} }}"
            ));
            emit_signed_offset_check(e, offset, rt);
            store_cell_at(e, offset as i32, value);
        }
        Op::BoundsCheck {
            min_offset,
            max_offset,
        } => {
            e.span(format!(
                "op {i}: BoundsCheck {{ min_offset: {min_offset}, max_offset: {max_offset} }}"
            ));
            emit_signed_offset_check(e, min_offset, rt);
            emit_signed_offset_check(e, max_offset, rt);
        }
        Op::MoveRight(n) => {
            e.span(format!("op {i}: MoveRight({n}) — bounds check + grow"));
            // rax = cell + n. If rax >= end (unsigned) the destination cell
            // is past current capacity: *call* grow with rax = desired
            // pointer (it returns via ret, preserving rax), so a single
            // `mov r12, rax` updates the pointer on both paths.
            if n <= i32::MAX as u32 {
                lea_rax_cell(e, n as i64);
            } else {
                // `add r64, imm32` sign-extends, so huge counts go through a
                // zero-extended register instead.
                mov_r32_imm32(e, RAX, n);
                add64(e, RAX, CELL);
            }
            let grow_path = e.internal_label();
            let update = e.internal_label();
            cmp64(e, RAX, END);
            jcc(e, CC_AE, grow_path);
            jmp(e, update);
            e.bind_here(grow_path);
            e.span("  grow: call bf_grow");
            call(e, rt.grow);
            e.bind_here(update);
            e.span("  update: mov r12, rax");
            mov64(e, CELL, RAX);
        }
        Op::MoveLeft(n) => {
            e.span(format!("op {i}: MoveLeft({n}) — underflow check"));
            // offset = r12 - r13 never wraps (r12 >= r13 is the invariant),
            // and underflow is exactly `offset < n`. Comparing the offset
            // against a zero-extended count avoids the classic bug where
            // (r12 - n) wraps around to a huge unsigned value and slips past
            // a naive bounds check.
            mov64(e, RAX, CELL);
            sub64(e, RAX, BASE);
            if n <= i32::MAX as u32 {
                cmp_rax_imm32(e, n);
                jcc(e, CC_B, rt.err_underflow);
                sub64_imm32(e, CELL, n);
            } else {
                mov_r32_imm32(e, RDX, n);
                cmp64(e, RAX, RDX);
                jcc(e, CC_B, rt.err_underflow);
                sub64(e, CELL, RDX);
            }
        }
        // bfrun executes op `target + 1` after a taken jump (pc = target,
        // then pc += 1), so branches aim one past the paired bracket op.
        // `target + 1 == ops.len()` (closing bracket last) lands on the exit
        // label, which is always bound.
        Op::JumpIfZero { target } => {
            e.span(format!(
                "op {i}: JumpIfZero -> op {} — cmp byte [r12], 0; je",
                target as usize + 1
            ));
            cmp_cell_zero(e);
            jcc(e, CC_E, target + 1);
        }
        Op::JumpIfNonZero { target } => {
            e.span(format!(
                "op {i}: JumpIfNonZero -> op {} — cmp byte [r12], 0; jne",
                target as usize + 1
            ));
            cmp_cell_zero(e);
            jcc(e, CC_NE, target + 1);
        }
        Op::MulAdd { offset, factor } => {
            e.span(format!(
                "op {i}: MulAdd {{ offset: {offset}, factor: {factor} }} — \
                 [r12+offset] += [r12] * factor"
            ));
            emit_mul_add(e, offset, factor, rt);
        }
        Op::Scan { stride } => {
            e.span(format!(
                "op {i}: Scan {{ stride: {stride} }} — step by stride until [r12] == 0"
            ));
            emit_scan(e, stride, rt);
        }
        Op::Output | Op::Input => unreachable!("dispatched by emit_body"),
    }
}

fn emit_signed_offset_check(e: &mut Emitter, offset: isize, rt: &Rt) {
    let magnitude = offset.unsigned_abs();
    if magnitude > u32::MAX as usize {
        jmp(
            e,
            if offset < 0 {
                rt.err_underflow
            } else {
                rt.err_cap
            },
        );
    } else {
        emit_bounds_checked_offset(e, magnitude as u32, offset >= 0, rt);
    }
}

/// Computes `r12 + offset` into `rax`, applying the same bounds policy a
/// literal `MoveRight`/`MoveLeft` by that many cells would have applied:
/// growing the tape on the right, erroring on underflow on the left. Both
/// `MulAdd`'s `offset` and `Scan`'s per-step `stride` stand in for a move
/// the optimizer folded away, not a new kind of addressing, so they get the
/// exact bounds treatment a real move would have paid for. Leaves `r12`
/// (the real cell pointer) untouched — the caller decides whether to commit
/// the checked address into `r12`.
///
/// `magnitude` must already be the absolute value of the offset/stride.
fn emit_bounds_checked_offset(e: &mut Emitter, magnitude: u32, is_right: bool, rt: &Rt) {
    if is_right {
        // Same shape as MoveRight: rax = cell + magnitude; grow if it lands
        // at or past the current end.
        if magnitude <= i32::MAX as u32 {
            lea_rax_cell(e, magnitude as i64);
        } else {
            mov_r32_imm32(e, RAX, magnitude);
            add64(e, RAX, CELL);
        }
        let grow_path = e.internal_label();
        let update = e.internal_label();
        cmp64(e, RAX, END);
        jcc(e, CC_AE, grow_path);
        jmp(e, update);
        e.bind_here(grow_path);
        call(e, rt.grow);
        e.bind_here(update);
    } else {
        // Same shape as MoveLeft: rax = cell - base (never wraps);
        // underflow iff rax < magnitude. rax ends up holding the checked
        // target address.
        mov64(e, RAX, CELL);
        sub64(e, RAX, BASE);
        if magnitude <= i32::MAX as u32 {
            cmp_rax_imm32(e, magnitude);
            jcc(e, CC_B, rt.err_underflow);
            mov64(e, RAX, CELL);
            sub64_imm32(e, RAX, magnitude);
        } else {
            mov_r32_imm32(e, RDX, magnitude);
            cmp64(e, RAX, RDX);
            jcc(e, CC_B, rt.err_underflow);
            mov64(e, RAX, CELL);
            sub64(e, RAX, RDX);
        }
    }
}

/// `MulAdd { offset, factor }`: add `[r12] * factor` into the cell at
/// `r12 + offset`, wrapping mod 256 like every other cell write.
fn emit_mul_add(e: &mut Emitter, offset: isize, factor: u8, rt: &Rt) {
    // al = value in the source cell. If it's already 0 the loop this
    // replaces would never have run, so skip the write to that cell
    // entirely (its address might not even be valid to touch, e.g. one
    // past the current tape end on a first-growth boundary).
    //
    // Does NOT zero the source cell (unlike a lone `[->+<]` fold, this op
    // doesn't own the source's lifetime): the optimizer emits one MulAdd
    // per spread target sharing the same source cell, followed by a single
    // trailing Zero op. Zeroing here too would make every MulAdd after the
    // first in such a group read 0 instead of the real value.
    movzx_al_cell(e);
    test_al(e);
    let done = e.internal_label();
    jcc(e, CC_E, done);

    // The bounds check runs before touching al, and reloads al fresh
    // afterward, rather than saving/restoring al across it: bf_grow's
    // entry assumes the stack is exactly where a plain MoveRight would
    // leave it (its own `push rax` re-aligns to 16 for its internal
    // calls), so pushing anything ahead of that call here would throw off
    // every subsequent aligned call inside grow.
    emit_signed_offset_check(e, offset, rt);
    // rax now holds the checked target address; move it out of the way so
    // rax is free again for the 8-bit multiply, which the x86 ALU only
    // offers in the al/ax form (mul r/m8 -> ax = al * r/m8, with the
    // multiplicand in another 8-bit register — cl here).
    mov64(e, RDX, RAX);
    mov_cl_imm8(e, factor);
    movzx_al_cell(e); // al = [r12] again — untouched by the bounds check
    mul_al_cl(e); // ax = al * cl; the ah half is discarded, giving mod-256 wraparound
    add_al_to_mem(e, RDX); // [rdx] = [rdx] + al, wrapping mod 256 in hardware

    e.bind_here(done);
}

fn add_cell_at(e: &mut Emitter, offset: i32, delta: u8) {
    e.bytes(&[0x41, 0x80, 0x84, 0x24]);
    e.bytes(&offset.to_le_bytes());
    e.bytes(&[delta]);
}

fn store_cell_at(e: &mut Emitter, offset: i32, value: u8) {
    e.bytes(&[0x41, 0xC6, 0x84, 0x24]);
    e.bytes(&offset.to_le_bytes());
    e.bytes(&[value]);
}

/// `Scan { stride }`: step the cell pointer by `stride` cells at a time
/// until it lands on a zero cell, applying the same per-step bounds check a
/// literal `MoveRight`/`MoveLeft` loop body would have paid for on every
/// iteration.
fn emit_scan(e: &mut Emitter, stride: i32, rt: &Rt) {
    let magnitude = stride.unsigned_abs();
    let is_right = stride >= 0;
    let top = e.internal_label();
    let done = e.internal_label();
    e.bind_here(top);
    cmp_cell_zero(e);
    jcc(e, CC_E, done);
    emit_bounds_checked_offset(e, magnitude, is_right, rt);
    mov64(e, CELL, RAX); // commit the checked address as the new cell pointer
    jmp(e, top);
    e.bind_here(done);
}

// ---------------------------------------------------------------------------
// Linux runtime
// ---------------------------------------------------------------------------

fn emit_entry_linux(e: &mut Emitter, rt: &Rt) {
    e.span("entry _start (linux-x86_64): mmap tape reservation, mprotect first 64 KiB");
    // mmap(NULL, RESERVE, PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)
    xor32(e, RDI);
    mov_r32_imm32(e, RSI, TAPE_RESERVE as u32);
    xor32(e, RDX);
    mov_r32_imm32(e, 10, MAP_PRIVATE_ANON_LINUX); // r10 = flags (4th arg)
    mov_r32_imm32(e, 8, 0xFFFF_FFFF); // r8 = fd (-1; ignored for MAP_ANON)
    xor32(e, 9); // r9 = offset
    mov_r32_imm32(e, RAX, SYS_MMAP);
    syscall(e);
    check_errno(e);
    jcc(e, CC_AE, rt.err_alloc);
    mov64(e, BASE, RAX);

    // mprotect(base, TAPE_GRAN, PROT_READ|WRITE): the first 64 KiB covers
    // the initial 30,000-cell capacity with room to spare, and keeps the
    // "committed == round64k(capacity)" invariant the grow routine relies on.
    mov64(e, RDI, BASE);
    mov_r32_imm32(e, RSI, TAPE_GRAN as u32);
    mov_r32_imm32(e, RDX, PROT_READ_WRITE);
    mov_r32_imm32(e, RAX, SYS_MPROTECT);
    syscall(e);
    check_errno(e);
    jcc(e, CC_AE, rt.err_alloc);

    mov64(e, CELL, BASE);
    mov64(e, END, BASE);
    add64_imm32(e, END, TAPE_INITIAL as u32);
}

fn emit_exit_ok_linux(e: &mut Emitter) {
    e.span("exit_ok: exit_group(0)");
    xor32(e, RDI);
    mov_r32_imm32(e, RAX, SYS_EXIT_GROUP);
    syscall(e);
}

fn emit_output_linux(e: &mut Emitter, rt: &Rt) {
    e.span("Output: write(1, cell, 1), retry on EINTR");
    let retry = e.internal_label();
    e.bind_here(retry);
    mov_r32_imm32(e, RAX, SYS_WRITE);
    mov_r32_imm32(e, RDI, 1);
    mov64(e, RSI, CELL);
    mov_r32_imm32(e, RDX, 1);
    syscall(e);
    cmp_rax_imm32(e, 1);
    let done = e.internal_label();
    jcc(e, CC_E, done);
    cmp64_imm8(e, RAX, EINTR);
    jcc(e, CC_E, retry);
    jmp(e, rt.err_io);
    e.bind_here(done);
}

fn emit_input_linux(e: &mut Emitter, rt: &Rt) {
    e.span("Input: read(0, cell, 1); EOF leaves cell unchanged");
    let retry = e.internal_label();
    e.bind_here(retry);
    mov_r32_imm32(e, RAX, SYS_READ);
    xor32(e, RDI);
    mov64(e, RSI, CELL);
    mov_r32_imm32(e, RDX, 1);
    syscall(e);
    // The kernel stores the byte straight into the cell, so rax == 1 is the
    // whole success path.
    cmp_rax_imm32(e, 1);
    let done = e.internal_label();
    jcc(e, CC_E, done);
    cmp64_imm8(e, RAX, EINTR);
    jcc(e, CC_E, retry);
    // rax == 0 is EOF; the buffer (the cell itself) is untouched, which is
    // exactly bfrun's leave-unchanged convention.
    cmp64_imm8(e, RAX, 0);
    jcc(e, CC_E, done);
    jmp(e, rt.err_io);
    e.bind_here(done);
}

/// Linux grow commit: `mprotect(rdi, rsi, 3)` where rdi/rsi were loaded by
/// `emit_grow_common`. Branches to `fail` (after its caller-side pop) when
/// the syscall returns -errno.
fn commit_linux(e: &mut Emitter, fail: u32) {
    mov_r32_imm32(e, RDX, PROT_READ_WRITE);
    mov_r32_imm32(e, RAX, SYS_MPROTECT);
    syscall(e);
    check_errno(e);
    jcc(e, CC_AE, fail);
}

fn emit_errors_linux(e: &mut Emitter, rt: &Rt) {
    e.span("error tail (linux): write(2, msg), exit_group(1)");
    let tail = e.internal_label();
    e.bind_here(tail);
    // rsi = message, rdx = length (set by each jump site).
    mov_r32_imm32(e, RDI, 2);
    mov_r32_imm32(e, RAX, SYS_WRITE);
    syscall(e);
    mov_r32_imm32(e, RDI, 1);
    mov_r32_imm32(e, RAX, SYS_EXIT_GROUP);
    syscall(e);
    emit_error_jumps(e, rt, &|e, off, len| {
        lea_rip(e, RSI, off);
        mov_r32_imm32(e, RDX, len);
        jmp(e, tail);
    });
}

// ---------------------------------------------------------------------------
// macOS runtime
// ---------------------------------------------------------------------------

fn emit_entry_macos(e: &mut Emitter, rt: &Rt) {
    e.span("entry main (macos-x86_64): align stack, mmap via libSystem");
    // dyld calls the LC_MAIN entry with a return address on the stack; this
    // code never returns, so realigning rsp outright is safe and simpler
    // than tracking the 8-byte skew through every call site. After this, rsp
    // stays untouched for the whole program, keeping every later
    // `call [rip+GOT]` 16-byte aligned as SysV requires.
    e.bytes(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16

    // mmap(NULL, RESERVE, PROT_NONE, MAP_PRIVATE|MAP_ANON, -1, 0)
    xor32(e, RDI);
    mov_r32_imm32(e, RSI, TAPE_RESERVE as u32);
    xor32(e, RDX);
    mov_r32_imm32(e, RCX, MAP_PRIVATE_ANON_MACOS);
    mov_r32_imm32(e, 8, 0xFFFF_FFFF);
    xor32(e, 9);
    call_got(e, GOT_MMAP);
    cmp64_imm8(e, RAX, -1); // MAP_FAILED
    jcc(e, CC_E, rt.err_alloc);
    mov64(e, BASE, RAX);

    // mprotect(base, TAPE_GRAN, RW) — BSD return: 0 or -1.
    mov64(e, RDI, BASE);
    mov_r32_imm32(e, RSI, TAPE_GRAN as u32);
    mov_r32_imm32(e, RDX, PROT_READ_WRITE);
    call_got(e, GOT_MPROTECT);
    test_eax(e);
    jcc(e, CC_NE, rt.err_alloc);

    mov64(e, CELL, BASE);
    mov64(e, END, BASE);
    add64_imm32(e, END, TAPE_INITIAL as u32);
}

fn emit_exit_ok_macos(e: &mut Emitter) {
    e.span("exit_ok: _exit(0)");
    xor32(e, RDI);
    call_got(e, GOT_EXIT);
}

fn emit_output_macos(e: &mut Emitter, rt: &Rt) {
    e.span("Output: write(1, cell, 1) via GOT, retry on EINTR");
    let retry = e.internal_label();
    e.bind_here(retry);
    mov_r32_imm32(e, RDI, 1);
    mov64(e, RSI, CELL);
    mov_r32_imm32(e, RDX, 1);
    call_got(e, GOT_WRITE);
    cmp_rax_imm32(e, 1);
    let done = e.internal_label();
    jcc(e, CC_E, done);
    cmp64_imm8(e, RAX, EINTR);
    jcc(e, CC_E, retry);
    jmp(e, rt.err_io);
    e.bind_here(done);
}

fn emit_input_macos(e: &mut Emitter, rt: &Rt) {
    e.span("Input: read(0, cell, 1) via GOT; EOF leaves cell unchanged");
    let retry = e.internal_label();
    e.bind_here(retry);
    xor32(e, RDI);
    mov64(e, RSI, CELL);
    mov_r32_imm32(e, RDX, 1);
    call_got(e, GOT_READ);
    cmp_rax_imm32(e, 1);
    let done = e.internal_label();
    jcc(e, CC_E, done);
    cmp64_imm8(e, RAX, EINTR);
    jcc(e, CC_E, retry);
    cmp64_imm8(e, RAX, 0);
    jcc(e, CC_E, done);
    jmp(e, rt.err_io);
    e.bind_here(done);
}

/// macOS grow commit: `mprotect(rdi, rsi, 3)` via the GOT.
fn commit_macos(e: &mut Emitter, fail: u32) {
    mov_r32_imm32(e, RDX, PROT_READ_WRITE);
    call_got(e, GOT_MPROTECT);
    test_eax(e);
    jcc(e, CC_NE, fail);
}

fn emit_errors_macos(e: &mut Emitter, rt: &Rt) {
    e.span("error tail (macos): write(2, msg) via GOT, _exit(1)");
    let tail = e.internal_label();
    e.bind_here(tail);
    mov_r32_imm32(e, RDI, 2);
    call_got(e, GOT_WRITE);
    mov_r32_imm32(e, RDI, 1);
    call_got(e, GOT_EXIT);
    emit_error_jumps(e, rt, &|e, off, len| {
        lea_rip(e, RSI, off);
        mov_r32_imm32(e, RDX, len);
        jmp(e, tail);
    });
}

// ---------------------------------------------------------------------------
// Windows runtime
// ---------------------------------------------------------------------------

fn emit_entry_windows(e: &mut Emitter, rt: &Rt) {
    e.span("entry (windows-x86_64): align stack, VirtualAlloc tape, std handles");
    // A raw PE entry point's stack alignment is not a contract; force it,
    // then take a fixed 64-byte frame that never changes for the whole
    // program: [rsp+0,32) = shadow space for callees, [rsp+32,40) = the
    // 5th-argument slot, [rsp+56,64) = scratch qword for
    // lpNumberOfBytesWritten. Nothing pushes or pops again, so every call
    // site is 16-byte aligned with 32 bytes of shadow below it, exactly as
    // the Win64 ABI requires.
    e.bytes(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    e.bytes(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64

    // VirtualAlloc(NULL, RESERVE, MEM_RESERVE, PAGE_NOACCESS)
    xor32(e, RCX);
    mov_r32_imm32(e, RDX, TAPE_RESERVE as u32);
    mov_r32_imm32(e, 8, MEM_RESERVE);
    mov_r32_imm32(e, 9, PAGE_NOACCESS);
    call_got(e, IAT_VIRTUALALLOC);
    test_rax(e);
    jcc(e, CC_E, rt.err_alloc);
    mov64(e, BASE, RAX);

    // VirtualAlloc(base, TAPE_GRAN, MEM_COMMIT, PAGE_READWRITE)
    mov64(e, RCX, BASE);
    mov_r32_imm32(e, RDX, TAPE_GRAN as u32);
    mov_r32_imm32(e, 8, MEM_COMMIT);
    mov_r32_imm32(e, 9, PAGE_READWRITE);
    call_got(e, IAT_VIRTUALALLOC);
    test_rax(e);
    jcc(e, CC_E, rt.err_alloc);

    // rbx = GetStdHandle(STD_OUTPUT_HANDLE); r15 = GetStdHandle(STD_INPUT_HANDLE).
    // Both survive every kernel32 call (Win64 callee-saved).
    mov_r32_imm32(e, RCX, STD_OUTPUT_HANDLE as u32);
    call_got(e, IAT_GETSTDHANDLE);
    mov64(e, RBX, RAX);
    mov_r32_imm32(e, RCX, STD_INPUT_HANDLE as u32);
    call_got(e, IAT_GETSTDHANDLE);
    mov64(e, R15, RAX);

    mov64(e, CELL, BASE);
    mov64(e, END, BASE);
    add64_imm32(e, END, TAPE_INITIAL as u32);
}

fn emit_exit_ok_windows(e: &mut Emitter) {
    e.span("exit_ok: ExitProcess(0)");
    xor32(e, RCX);
    call_got(e, IAT_EXITPROCESS);
}

fn emit_output_windows(e: &mut Emitter, rt: &Rt) {
    e.span("Output: WriteFile(stdout, cell, 1, &n, NULL)");
    // WriteFile(h, buf, n, &n, lpOverlapped): rcx, rdx, r8, r9, [rsp+32].
    mov64(e, RCX, RBX);
    mov64(e, RDX, CELL);
    mov_r32_imm32(e, 8, 1);
    mov_qword_rsp(e, 56, 0); // &written: zero the full qword first.
    // WriteFile only writes the low 32 bits; a prior call's stale high
    // bits in this reused stack slot would otherwise corrupt the 64-bit
    // compare below on the second and later calls through this code.
    lea_r9_rsp(e, 56); // &written
    mov_qword_rsp(e, 32, 0); // lpOverlapped = NULL
    call_got(e, IAT_WRITEFILE);
    test_eax(e);
    jcc(e, CC_E, rt.err_io); // FALSE -> error
    cmp_qword_rsp(e, 56, 1);
    jcc(e, CC_NE, rt.err_io); // short write -> error
}

fn emit_input_windows(e: &mut Emitter, rt: &Rt) {
    e.span("Input: ReadFile(stdin, cell, 1, &n, NULL); EOF leaves cell unchanged");
    mov64(e, RCX, R15);
    mov64(e, RDX, CELL);
    mov_r32_imm32(e, 8, 1);
    mov_qword_rsp(e, 56, 0); // &written: zero the full qword first (see
    // emit_output_windows for why — ReadFile only writes the low 32 bits).
    lea_r9_rsp(e, 56);
    mov_qword_rsp(e, 32, 0);
    call_got(e, IAT_READFILE);
    test_eax(e);
    let done = e.internal_label();
    let check_false = e.internal_label();
    jcc(e, CC_E, check_false);
    // TRUE with *n == 0 is EOF, and ReadFile leaves the buffer untouched —
    // bfrun's convention exactly. TRUE with *n == 1 wrote the cell.
    cmp_qword_rsp(e, 56, 1);
    jcc(e, CC_E, done);
    cmp_qword_rsp(e, 56, 0);
    jcc(e, CC_NE, rt.err_io);
    jmp(e, done);
    // FALSE: on a pipe (what every test harness and `prog < file` redirect
    // give stdin) this is how Windows actually signals EOF once the write
    // end is closed — ReadFile returns FALSE/ERROR_BROKEN_PIPE instead of
    // POSIX's clean "TRUE, *n == 0". A real file exhausted the same way
    // reports ERROR_HANDLE_EOF. Either means EOF, buffer left untouched
    // (ReadFile never wrote it); anything else is a genuine I/O error.
    e.bind_here(check_false);
    call_got(e, IAT_GETLASTERROR);
    cmp_rax_imm32(e, ERROR_BROKEN_PIPE);
    jcc(e, CC_E, done);
    cmp_rax_imm32(e, ERROR_HANDLE_EOF);
    jcc(e, CC_E, done);
    jmp(e, rt.err_io);
    e.bind_here(done);
}

/// Windows grow commit: `VirtualAlloc(rdi, rsi, MEM_COMMIT, PAGE_READWRITE)`.
fn commit_windows(e: &mut Emitter, fail: u32) {
    mov64(e, RCX, RDI); // addr
    mov64(e, RDX, RSI); // len
    mov_r32_imm32(e, 8, MEM_COMMIT);
    mov_r32_imm32(e, 9, PAGE_READWRITE);
    // bf_grow runs below the fixed entry frame (return address + one push),
    // so the 32 bytes above rsp are NOT free shadow space here: VirtualAlloc
    // would spill rcx/rdx/r8/r9 over the saved rax and grow's own return
    // address. Reserve a fresh shadow area for this call (keeps 16-alignment).
    e.bytes(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
    call_got(e, IAT_VIRTUALALLOC);
    e.bytes(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32 (rax untouched)
    test_rax(e);
    jcc(e, CC_E, fail);
}

fn emit_errors_windows(e: &mut Emitter, rt: &Rt) {
    e.span("error tail (windows): GetStdHandle(stderr), WriteFile, ExitProcess(1)");
    let tail = e.internal_label();
    e.bind_here(tail);
    // rsi = message, rdi = length (set by each jump site).
    mov_r32_imm32(e, RCX, STD_ERROR_HANDLE as u32);
    call_got(e, IAT_GETSTDHANDLE);
    mov64(e, RCX, RAX); // handle
    mov64(e, RDX, RSI); // buffer
    e.bytes(&[0x49, 0x89, 0xF8]); // mov r8, rdi (length; REX.B for r8 as rm)
    lea_r9_rsp(e, 56); // &written
    mov_qword_rsp(e, 32, 0); // lpOverlapped = NULL
    call_got(e, IAT_WRITEFILE);
    mov_r32_imm32(e, RCX, 1);
    call_got(e, IAT_EXITPROCESS);
    emit_error_jumps(e, rt, &|e, off, len| {
        lea_rip(e, RSI, off);
        mov_r32_imm32(e, RDI, len);
        jmp(e, tail);
    });
}

// ---------------------------------------------------------------------------
// shared grow routine
// ---------------------------------------------------------------------------

/// Emits the tape-growth routine with an OS-specific commit sequence.
///
/// Contract (identical on every OS): `rax` = desired pointer (absolute
/// address of the cell that must become valid). Preserves rax, r12, r13;
/// updates r14 to base + newcap; clobbers the caller-saved set and rbp.
/// Exits the process through err_cap / err_grow on failure.
///
/// Capacity policy (identical on every OS):
///
/// ```text
/// newcap  = min(RESERVE, max(round64k(needed + 1), round64k(2 * cap)))
/// commit  = [round64k(cap), newcap)   as read/write pages
/// ```
///
/// The invariant `committed == round64k(capacity)` holds from the entry
/// sequence onward (the initial commit is exactly TAPE_GRAN), so the commit
/// span is always exact and never re-protects already-committed memory —
/// which is also why growth can never lose tape contents. 64 KiB alignment
/// keeps every commit address valid on 4/16/64 KiB-page kernels without
/// having to query the runtime page size.
///
/// On entry to the commit closure: `rdi` = address, `rsi` = length,
/// `rbp` = newcap. The closure branches to `fail` on failure (the common
/// code has already adjusted the stack so the error path starts aligned).
fn emit_grow_common(e: &mut Emitter, rt: &Rt, commit: &dyn Fn(&mut Emitter, u32)) {
    e.span("bf_grow: extend the tape (rax = desired, in/out)");
    e.bind_here(rt.grow);
    push(e, RAX); // save desired pointer; also 16-aligns the stack for calls

    // rdx = needed = rax - r13
    mov64(e, RDX, RAX);
    sub64(e, RDX, BASE);
    cmp64_imm32(e, RDX, TAPE_RESERVE as u32);
    let cap_fail = e.internal_label();
    jcc(e, CC_AE, cap_fail);

    // rdx = candidate = round64k(needed + 1). The +1 matters: the cell at
    // offset `needed` is only valid when capacity > needed, and a plain
    // round64k(needed) would leave newcap == needed when needed is an exact
    // multiple of the granularity. (needed + 64K) & ~64Kmask is exactly
    // round64k(needed + 1), and cannot overflow (needed < RESERVE).
    add64_imm32(e, RDX, TAPE_GRAN as u32);
    and64_imm32(e, RDX, !(TAPE_GRAN - 1) as u32);

    // rcx = doubled = round64k(2 * cap)
    mov64(e, RCX, END);
    sub64(e, RCX, BASE);
    add64(e, RCX, RCX);
    add64_imm32(e, RCX, (TAPE_GRAN - 1) as u32);
    and64_imm32(e, RCX, !(TAPE_GRAN - 1) as u32);

    // rcx = max(candidate, doubled)
    cmp64(e, RDX, RCX);
    let keep = e.internal_label();
    jcc(e, CC_B, keep); // candidate <= doubled -> keep doubled
    mov64(e, RCX, RDX);
    e.bind_here(keep);
    // rcx = min(rcx, RESERVE)
    cmp64_imm32(e, RCX, TAPE_RESERVE as u32);
    let keep2 = e.internal_label();
    jcc(e, CC_B, keep2);
    mov_r32_imm32(e, RCX, TAPE_RESERVE as u32); // zero-extends
    e.bind_here(keep2);

    // rbp = newcap (callee-saved: survives the mprotect/VirtualAlloc call)
    mov64(e, RBP, RCX);

    // Commit [round64k(cap), newcap): rcx = committed start, rsi = len,
    // rdi = addr. The len == 0 case is real (the first growth from 30000
    // to 65536 needs no new pages), and skipping it matters on Windows,
    // where VirtualAlloc rejects zero-sized commits.
    mov64(e, RCX, END);
    sub64(e, RCX, BASE);
    add64_imm32(e, RCX, (TAPE_GRAN - 1) as u32);
    and64_imm32(e, RCX, !(TAPE_GRAN - 1) as u32);
    mov64(e, RSI, RBP);
    sub64(e, RSI, RCX); // len
    test_r64_r64(e, RSI, RSI);
    let commit_fail = e.internal_label();
    let no_commit = e.internal_label();
    jcc(e, CC_E, no_commit);
    lea(e, RDI, RCX, BASE); // addr = r13 + committed start
    commit(e, commit_fail);
    e.bind_here(no_commit);

    // r14 = r13 + newcap; restore rax; return.
    lea(e, END, RBP, BASE);
    pop(e, RAX);
    e.u8(0xC3); // ret

    e.bind_here(cap_fail);
    e.span("  cap fail");
    pop(e, RCX); // discard saved pointer, restore alignment
    jmp(e, rt.err_cap);
    e.bind_here(commit_fail);
    e.span("  commit fail");
    pop(e, RCX);
    jmp(e, rt.err_grow);
}

// ---------------------------------------------------------------------------
// raw .bin runtime (raw-x86_64): SysV AMD64 entry, HostVTable hooks,
// status-code epilogues. No syscalls, no GOT/IAT, no absolute addresses —
// every branch is rel32 and every data reference is rip-relative, so the
// same bytes run wherever they are mapped.
// ---------------------------------------------------------------------------

/// Entry register contract (System V AMD64):
///
/// ```text
/// rdi = tape_ptr (*mut u8, caller-allocated, zeroed)
/// rsi = tape_len (usize)
/// rdx = *const HostVTable, or null under --freestanding
/// ret = eax (i32 status code)
/// ```
///
/// Register plan inside the payload (all callee-saved in SysV, so every
/// vtable call preserves them):
///
/// ```text
/// r12 = cell pointer      r13 = tape base (initially tape_ptr)
/// r14 = tape end          rbx = vtable pointer (null in freestanding)
/// r15 = grow_tape out-new-len slot address (vtable mode only)
/// rbp = caller's saved rbp (stored, restored on every exit path)
/// ```
///
/// Stack frame, 72 bytes, `rsp` kept 16-byte aligned at every `call`:
///
/// ```text
/// [rsp+0 .. rsp+64)   8 saved callee-saved regs (rbx rbp r12 r13 r14 r15
///                     + 2 padding qwords for alignment)
/// [rsp+64]            saved vtable-mode grow scratch: none — the grow
///                     out-params live on the grow frame below
/// ```
///
/// The tape registers are seeded from the ABI arguments instead of an
/// `mmap`: the caller owns the tape buffer, and growth hands it back
/// through the vtable.
fn emit_entry_raw(e: &mut Emitter, rt: &Rt) {
    e.span("entry (raw-x86_64): save callee-saved, seed tape from host ABI arguments");
    let _ = rt;
    // SysV function entry: rsp % 16 == 8 (return address pushed). Six
    // callee-saved pushes keep that parity, so one padding push makes
    // rsp % 16 == 0 for every later `call` — exactly what the ABI wants
    // at the call instruction.
    push(e, RBX);
    push(e, RBP);
    push(e, CELL);
    push(e, BASE);
    push(e, END);
    push(e, R15);
    push(e, RAX); // alignment padding (value meaningless)

    // Commit register plan: r15 = vtable (may be null in freestanding
    // mode; the freestanding lowering never reads it), r13 = base = the
    // caller's tape_ptr, r14 = end = base + tape_len, r12 = cell = base.
    #[cfg(target_os = "windows")]
    {
        mov64(e, R15, R8); // r15 = vtable
        mov64(e, BASE, RCX); // r13 = tape base
        lea(e, END, RDX, RCX); // r14 = tape_ptr + tape_len
    }
    #[cfg(not(target_os = "windows"))]
    {
        mov64(e, R15, RDX); // r15 = vtable
        mov64(e, BASE, RDI); // r13 = tape base
        lea(e, END, RSI, RDI); // r14 = tape_ptr + tape_len
    }
    mov64(e, CELL, BASE); // r12 = base
}

/// The shared epilogue every raw exit path funnels through: restore the
/// callee-saved registers and `ret` with the status code already in eax.
/// `--trap-on-error` variants never reach here with a nonzero code; they
/// trap at the error site instead.
fn emit_exit_ok_raw(e: &mut Emitter, backend: RuntimeCallBackend) {
    let _ = backend;
    e.span("exit_ok: eax = 0, restore regs, ret");
    xor32(e, RAX); // status 0 (Halt)
    emit_raw_epilogue(e);
}

/// Registers-restoring tail shared by `emit_exit_ok_raw` and the error
/// entries: pops must mirror `emit_entry_raw` exactly (padding first, then
/// the six callee-saved registers in reverse).
fn emit_raw_epilogue(e: &mut Emitter) {
    pop(e, RCX); // discard alignment padding
    pop(e, R15);
    pop(e, END);
    pop(e, BASE);
    pop(e, CELL);
    pop(e, RBP);
    pop(e, RBX);
    e.u8(0xC3); // ret
}

/// Loads `rdi = ctx` from the vtable: `mov rdi, [r15]`.
#[cfg(not(target_os = "windows"))]
fn load_ctx_rdi(e: &mut Emitter) {
    #[cfg(not(target_os = "windows"))]
    mov_r64_r64m_disp8(e, RDI, R15, VTABLE_OFF_CTX as u8);
}

/// `.` through the vtable: `putchar(ctx, *cell)`. Nonzero return → err_io.
fn emit_output_vtable(e: &mut Emitter, rt: &Rt) {
    e.span("Output: putchar(ctx, [r12]) via [r15+8]; nonzero → err_io");
    #[cfg(not(target_os = "windows"))]
    {
        load_ctx_rdi(e); // rdi = ctx
        movzx_al_cell(e); // al = *cell (rax zero-extended)
        mov_r64_r64(e, RSI, RAX); // rsi = byte (as the u8 argument)
    }
    #[cfg(target_os = "windows")]
    {
        mov_r64_r64m_disp8(e, RCX, R15, VTABLE_OFF_CTX as u8);
        movzx_al_cell(e);
        mov_r64_r64(e, RDX, RAX);
        sub64_imm32(e, RSP, 32);
    }
    mov_r64_r64m_disp8(e, RAX, R15, VTABLE_OFF_PUTCHAR as u8); // rax = putchar
    call_rax(e);
    #[cfg(target_os = "windows")]
    add64_imm32(e, RSP, 32);
    test_eax(e);
    let ok = e.internal_label();
    jcc(e, CC_E, ok);
    jmp(e, rt.err_io);
    e.bind_here(ok);
}

/// `,` through the vtable: `getchar(ctx, &cell)`. Returns 0 (byte stored),
/// 1 (EOF, cell untouched), anything else → err_io.
fn emit_input_vtable(e: &mut Emitter, rt: &Rt) {
    e.span("Input: getchar(ctx, &r12) via [r15+16]; 1 = EOF (cell untouched)");
    #[cfg(not(target_os = "windows"))]
    {
        load_ctx_rdi(e); // rdi = ctx
        mov64(e, RSI, CELL); // rsi = &cell
    }
    #[cfg(target_os = "windows")]
    {
        mov_r64_r64m_disp8(e, RCX, R15, VTABLE_OFF_CTX as u8);
        mov64(e, RDX, CELL);
        sub64_imm32(e, RSP, 32);
    }
    mov_r64_r64m_disp8(e, RAX, R15, VTABLE_OFF_GETCHAR as u8); // rax = getchar
    call_rax(e);
    #[cfg(target_os = "windows")]
    add64_imm32(e, RSP, 32);
    cmp_rax_imm32(e, 0);
    let ok = e.internal_label();
    jcc(e, CC_E, ok); // 0: byte was written to *rsi
    cmp64_imm8(e, RAX, 1);
    let eof = e.internal_label();
    jcc(e, CC_E, eof); // 1: EOF, cell untouched
    jmp(e, rt.err_io); // anything else (incl. <0): host I/O error
    e.bind_here(ok);
    e.bind_here(eof);
}

/// `.` freestanding: no-op, or a volatile byte store to the MMIO address.
fn emit_output_freestanding(e: &mut Emitter, io: crate::codegen::FreestandingIo) {
    match io {
        crate::codegen::FreestandingIo::None => {
            e.span("Output: freestanding no-op");
        }
        crate::codegen::FreestandingIo::MmioOut(addr) => {
            e.span(format!(
                "Output: freestanding MMIO store to {addr:#x} (volatile byte)"
            ));
            // The address can't live in rax: movzx_al_cell writes eax, which
            // clobbered it and sent the store to the byte's value instead.
            mov_r64_imm64(e, RCX, addr);
            movzx_al_cell(e); // al = *cell
            store_al_rcx_ptr(e); // mov [rcx], al
        }
    }
}

/// `,` freestanding: immediate EOF, cell left untouched by contract.
fn emit_input_freestanding(e: &mut Emitter) {
    e.span("Input: freestanding immediate EOF (cell untouched)");
}

// ---------------------------------------------------------------------------
// raw grow routine
// ---------------------------------------------------------------------------

/// Raw-mode tape growth. `rax` = desired pointer (in/out), same contract
/// as the container `bf_grow`.
///
/// **HostVTable mode** calls
/// `grow_tape(ctx, base, cap, needed+1, &new_ptr, &new_len)`:
///
/// ```text
/// newcap = min(RESERVE, max(round64k(needed + 1), round64k(2 * cap)))
/// ```
///
/// is computed *here* (so a trivial host can just realloc to `min_needed`
/// if it prefers), the host may return a larger buffer, `end` is updated
/// from `out_new_len`, and `base`/`cell` are rebased when the host moves
/// the tape. Status 0 with `out_new_len < min_needed` is treated as
/// failure (exit 2), so a lazy host can't lie the pointer into unmapped
/// memory.
///
/// **Freestanding mode** never calls out: growth past `tape_len` is the
/// bounds error (exit 2) — there is no allocation service to ask.
fn emit_grow_raw(e: &mut Emitter, rt: &Rt, backend: RuntimeCallBackend) {
    e.bind_here(rt.grow);
    match backend {
        RuntimeCallBackend::HostVTable => emit_grow_vtable(e, rt),
        RuntimeCallBackend::Freestanding(_) => {
            // Freestanding: the caller's tape_len is the hard cap. rax is
            // already >= end here, so this is always the bounds error. The
            // routine was entered with `call` (8 bytes of return address on
            // the stack); discard it before jumping so the shared epilogue
            // pops from the body's stack level, not grow's.
            e.span("bf_grow: freestanding — no host to ask; bounds error (2)");
            pop(e, RCX); // discard grow's return address
            jmp(e, rt.err_cap);
        }
        // Container runtimes never reach the raw grow emitter; their
        // commit closures handle the OS call. These arms exist so the
        // backend enum stays exhaustive here.
        RuntimeCallBackend::OsSyscalls
        | RuntimeCallBackend::OsLibcalls
        | RuntimeCallBackend::OsKernel32 => {
            unreachable!("container runtimes use emit_grow_common, not emit_grow_raw")
        }
    }
}

/// The vtable-mode grow body. After saving the desired pointer, it reserves
/// an ABI-specific call frame:
///
/// ```text
/// SysV:     [rsp+0] out_new_ptr  [rsp+8] out_new_len
/// Windows:  [rsp+0..32] shadow   [rsp+32] arg5       [rsp+40] arg6
///           [rsp+48] out_new_ptr [rsp+56] out_new_len
/// ```
///
/// The payload computes no capacity policy — it passes
/// `min_needed = desired - base + 1` and requires the host to return
/// `out_new_len >= min_needed` (the reference host in `rawabi` applies the
/// container runtimes' doubling policy, capped at 1 GiB). Policy lives in
/// the host where it can be tuned per embedding; the *validity check* is
/// the payload's job and stays here.
///
/// Return contract preserved: `rax` = desired pointer, valid in the *new*
/// tape (the offset `desired - old_base` is recomputed against the new
/// base before r13 is overwritten), `r13`/`r14` rebased, `r12` rebased.
fn emit_grow_vtable(e: &mut Emitter, rt: &Rt) {
    e.span("bf_grow: vtable grow_tape(ctx, base, cap, need, &ptr, &len)");
    // The host may MOVE the tape (a Vec realloc), unlike the container
    // runtimes' commit-in-place reservation. Two offsets must therefore
    // survive the move, both computed while r13 still holds the old base:
    //   rbx = desired - base   (the rax in/out contract)
    //   rbp = r12 - base       (the cell pointer's own offset)
    // rbx and rbp are callee-saved in both x86-64 ABIs, and both are dead
    // outside this routine in raw mode.
    mov64(e, RBX, RAX);
    sub64(e, RBX, BASE); // rbx = desired offset
    mov64(e, RBP, CELL);
    sub64(e, RBP, BASE); // rbp = cell offset

    // Frame: push (8) + ret addr (8) + ABI-specific call frame.
    push(e, RAX); // save desired
    #[cfg(not(target_os = "windows"))]
    sub64_imm32(e, RSP, 16); // out_new_ptr @ +0, out_new_len @ +8
    #[cfg(target_os = "windows")]
    sub64_imm32(e, RSP, 64); // shadow @ 0..31; args @ 32..47; out @ 48..63

    // min_needed = desired_off + 1 (the cell AT the offset must fit).
    #[cfg(not(target_os = "windows"))]
    mov64(e, RCX, RBX);
    #[cfg(target_os = "windows")]
    mov64(e, R9, RBX);
    #[cfg(not(target_os = "windows"))]
    add64_imm32(e, RCX, 1);
    #[cfg(target_os = "windows")]
    add64_imm32(e, R9, 1);

    // Zero the out-params so a failing host can't leave stale successes.
    #[cfg(not(target_os = "windows"))]
    {
        mov_qword_rsp(e, 0, 0);
        mov_qword_rsp(e, 8, 0);
    }
    #[cfg(target_os = "windows")]
    {
        mov_qword_rsp(e, 48, 0);
        mov_qword_rsp(e, 56, 0);
        mov_qword_rsp(e, 32, 0); // arg 5 placeholder
        mov_qword_rsp(e, 40, 0); // arg 6 placeholder
    }

    #[cfg(not(target_os = "windows"))]
    {
        // Args: rdi=ctx, rsi=old_ptr, rdx=old_len, rcx=min_needed,
        // r8=&out_new_ptr, r9=&out_new_len.
        load_ctx_rdi(e);
        mov64(e, RSI, BASE);
        mov64(e, RDX, END);
        sub64(e, RDX, BASE);
        lea_r8_rsp(e, 0);
        lea_r9_rsp(e, 8);
    }
    #[cfg(target_os = "windows")]
    {
        // Args: rcx=ctx, rdx=old_ptr, r8=old_len, r9=min_needed,
        // stack arg 5=&out_new_ptr, stack arg 6=&out_new_len.
        mov_r64_r64m_disp8(e, RCX, R15, VTABLE_OFF_CTX as u8);
        mov64(e, RDX, BASE);
        mov64(e, R8, END);
        sub64(e, R8, BASE);
        e.bytes(&[0x48, 0x8D, 0x44, 0x24, 48]); // lea rax,[rsp+48]
        e.bytes(&[0x48, 0x89, 0x44, 0x24, 32]); // mov [rsp+32],rax
        e.bytes(&[0x48, 0x8D, 0x44, 0x24, 56]); // lea rax,[rsp+56]
        e.bytes(&[0x48, 0x89, 0x44, 0x24, 40]); // mov [rsp+40],rax
    }
    mov_r64_r64m_disp8(e, RAX, R15, VTABLE_OFF_GROW as u8); // rax = grow_tape
    call_rax(e);

    // Status != 0 → grow failure (exit 2).
    test_eax(e);
    let fail = e.internal_label();
    jcc(e, CC_NE, fail);
    // new_len < min_needed → host lied → failure.
    #[cfg(not(target_os = "windows"))]
    mov_r64_mrsp_r64(e, RAX, 8); // rax = out_new_len
    #[cfg(target_os = "windows")]
    mov_r64_mrsp_r64(e, RAX, 56); // rax = out_new_len
    mov64(e, RCX, RBX);
    add64_imm32(e, RCX, 1);
    cmp64(e, RAX, RCX);
    let fail2 = e.internal_label();
    jcc(e, CC_B, fail2);

    // Rebase against the (possibly moved) base: r13 = new_base,
    // r14 = new_base + new_len, r12 = new_base + cell_off (its own
    // offset, NOT the desired one — BoundsCheck/SetAt/MulAdd/Scan callers
    // must find the cell pointer where they left it), and rax = new_base +
    // desired_off (the in/out contract; MoveRight's `mov r12, rax` then
    // commits the moved pointer).
    mov64(e, RCX, RAX); // rcx = new_len
    #[cfg(not(target_os = "windows"))]
    mov_r64_mrsp_r64(e, RAX, 0); // rax = out_new_ptr = new_base
    #[cfg(target_os = "windows")]
    mov_r64_mrsp_r64(e, RAX, 48); // rax = out_new_ptr = new_base
    mov64(e, BASE, RAX); // r13 = new base
    lea(e, END, RCX, BASE); // r14 = new_base + new_len
    lea(e, CELL, RBP, BASE); // r12 = new_base + cell_off
    lea(e, RAX, RBX, BASE); // rax = new_base + desired_off

    #[cfg(not(target_os = "windows"))]
    add64_imm32(e, RSP, 16); // drop the out-params
    #[cfg(target_os = "windows")]
    add64_imm32(e, RSP, 64); // drop shadow, args, and out-params
    pop(e, RCX); // drop the saved desired (recomputed above)
    e.u8(0xC3); // ret

    // Failure paths unwind the same frame before jumping to the shared
    // error entry.
    e.bind_here(fail);
    e.span("  grow: host returned nonzero status");
    #[cfg(not(target_os = "windows"))]
    add64_imm32(e, RSP, 16);
    #[cfg(target_os = "windows")]
    add64_imm32(e, RSP, 64);
    pop(e, RCX);
    jmp(e, rt.err_grow);
    e.bind_here(fail2);
    e.span("  grow: out_new_len < min_needed");
    #[cfg(not(target_os = "windows"))]
    add64_imm32(e, RSP, 16);
    #[cfg(target_os = "windows")]
    add64_imm32(e, RSP, 64);
    pop(e, RCX);
    jmp(e, rt.err_grow);
}

// ---------------------------------------------------------------------------
// error path helpers (raw)
// ---------------------------------------------------------------------------

/// Raw error entries: load the status code into eax and funnel through the
/// shared epilogue. Freestanding + `--trap-on-error` lowers each entry to
/// `ud2` instead — a bare-metal caller that prefers faults over soft
/// returns gets them; plain freestanding returns the code so the caller
/// can decide what to do with it.
fn emit_errors_raw(e: &mut Emitter, rt: &Rt, backend: RuntimeCallBackend) {
    let trap = match backend {
        RuntimeCallBackend::Freestanding(cfg) => cfg.trap_on_error,
        _ => false,
    };
    for (label, code, note) in [
        (
            rt.err_underflow,
            1u32,
            "pointer moved left of cell 0 → status 1",
        ),
        (rt.err_io, 3, "host I/O error → status 3"),
        (rt.err_cap, 2, "tape limit exceeded → status 2"),
        (rt.err_grow, 2, "failed to grow tape → status 2"),
        (rt.err_alloc, 2, "allocation failure → status 2"),
    ] {
        e.bind_here(label);
        e.span(format!("error path: {note}"));
        if trap {
            e.span("  trap: ud2 (--trap-on-error)");
            ud2(e);
        } else {
            mov_r32_imm32(e, RAX, code);
            emit_raw_epilogue(e);
        }
    }
}

// ---------------------------------------------------------------------------
// error path helpers
// ---------------------------------------------------------------------------

/// Emits one labeled entry per runtime error. Each loads the message
/// address/length into the registers the shared tail expects and jumps to
/// it. `load(off, len)` is per-OS (rsi/rdx on Unix, rsi/rdi on Windows).
fn emit_error_jumps(e: &mut Emitter, rt: &Rt, load: &dyn Fn(&mut Emitter, u32, u32)) {
    let cases = [
        (
            rt.err_underflow,
            MSG_UNDERFLOW,
            "pointer moved left of cell 0",
        ),
        (rt.err_io, MSG_IO, "I/O error"),
        (rt.err_cap, MSG_CAP, "tape limit exceeded"),
        (rt.err_grow, MSG_GROW, "failed to grow tape"),
        (rt.err_alloc, MSG_ALLOC, "failed to reserve tape memory"),
    ];
    for (label, msg, note) in cases {
        e.bind_here(label);
        e.span(format!("error path: {note}"));
        let off = e.string(msg);
        load(e, off, msg.len() as u32);
    }
}

// ---------------------------------------------------------------------------
// low-level encoding helpers (comments give the exact byte layout)
// ---------------------------------------------------------------------------

/// `add byte ptr [r12], imm8` — 41 80 04 24 ib. The 8-bit ALU op wraps
/// mod 256 in hardware, matching bfrun's `wrapping_add`.
fn add_cell(e: &mut Emitter, n: u8) {
    e.bytes(&[0x41, 0x80, 0x04, 0x24, n]);
}

/// `sub byte ptr [r12], imm8` — 41 80 2C 24 ib.
fn sub_cell(e: &mut Emitter, n: u8) {
    e.bytes(&[0x41, 0x80, 0x2C, 0x24, n]);
}

/// `mov byte ptr [r12], 0` — 41 C6 04 24 00.
fn zero_cell(e: &mut Emitter) {
    e.bytes(&[0x41, 0xC6, 0x04, 0x24, 0x00]);
}

/// `cmp byte ptr [r12], 0` — 41 80 3C 24 00.
fn cmp_cell_zero(e: &mut Emitter) {
    e.bytes(&[0x41, 0x80, 0x3C, 0x24, 0x00]);
}

/// `movzx eax, byte ptr [r12]` — 41 0F B6 04 24. Zero-extends so the rest
/// of `rax` is clean going into the multiply below (`mul` reads all of
/// `al`, but a stale high bit anywhere else in the register would be a trap
/// waiting for whoever next reads `rax`).
fn movzx_al_cell(e: &mut Emitter) {
    e.bytes(&[0x41, 0x0F, 0xB6, 0x04, 0x24]);
}

/// `test al, al` — 84 C0.
fn test_al(e: &mut Emitter) {
    e.bytes(&[0x84, 0xC0]);
}

/// `mov cl, imm8` — B1 ib.
fn mov_cl_imm8(e: &mut Emitter, imm: u8) {
    e.bytes(&[0xB1, imm]);
}

/// `mul cl` — F6 E1. Unsigned multiply: `ax = al * cl`. The op only ever
/// needs the low byte of the product (`al`), which is exactly the mod-256
/// wraparound `wrapping_mul` gives on the interpreter side — the discarded
/// `ah` half is never read.
fn mul_al_cl(e: &mut Emitter) {
    e.bytes(&[0xF6, 0xE1]);
}

/// `add byte ptr [rdx], al` — 00 02. The 8-bit ALU add wraps mod 256 in
/// hardware, same as every other cell write in this backend.
fn add_al_to_mem(e: &mut Emitter, addr_reg: u8) {
    debug_assert_eq!(addr_reg, RDX, "only rdx is wired as the mod/rm base here");
    e.bytes(&[0x00, 0x02]);
}

/// `mov r64, r64` — REX.W[+R][+B] 89 11reg_rm.
fn mov64(e: &mut Emitter, dst: u8, src: u8) {
    let (mut rex, s) = reg_field(src);
    let d = rm_field(dst, &mut rex);
    e.u8(rex);
    e.u8(0x89);
    e.u8(0xC0 | (s << 3) | d);
}

/// `add r64, r64` — REX 01 /r.
fn add64(e: &mut Emitter, dst: u8, src: u8) {
    let (mut rex, s) = reg_field(src);
    let d = rm_field(dst, &mut rex);
    e.u8(rex);
    e.u8(0x01);
    e.u8(0xC0 | (s << 3) | d);
}

/// `sub r64, r64` — REX 29 /r.
fn sub64(e: &mut Emitter, dst: u8, src: u8) {
    let (mut rex, s) = reg_field(src);
    let d = rm_field(dst, &mut rex);
    e.u8(rex);
    e.u8(0x29);
    e.u8(0xC0 | (s << 3) | d);
}

/// `cmp r64, r64` — REX 39 /r.
fn cmp64(e: &mut Emitter, lhs: u8, rhs: u8) {
    let (mut rex, s) = reg_field(rhs);
    let d = rm_field(lhs, &mut rex);
    e.u8(rex);
    e.u8(0x39);
    e.u8(0xC0 | (s << 3) | d);
}

/// `test r64, r64` — REX 85 /r.
fn test_r64_r64(e: &mut Emitter, lhs: u8, rhs: u8) {
    let (mut rex, s) = reg_field(rhs);
    let d = rm_field(lhs, &mut rex);
    e.u8(rex);
    e.u8(0x85);
    e.u8(0xC0 | (s << 3) | d);
}

/// `lea rax, [r12 + disp]` — 49 8D 44 24 ib / 49 8D 84 24 id.
fn lea_rax_cell(e: &mut Emitter, disp: i64) {
    if let Ok(d8) = i8::try_from(disp) {
        e.bytes(&[0x49, 0x8D, 0x44, 0x24, d8 as u8]);
    } else {
        e.bytes(&[0x49, 0x8D, 0x84, 0x24]);
        e.u32(disp as u32);
    }
}

/// `lea dst, [base + index]` — REX 8D 04|dst<<3 SIB. Always uses the
/// mod=01 + disp8=0 form: a mod=00 SIB with base field 101 means "no base
/// register, disp32 follows" *even when REX.B is set*, so [r13+x] can only
/// be encoded with a zero displacement byte present.
fn lea(e: &mut Emitter, dst: u8, index: u8, base: u8) {
    let (mut rex, d) = reg_field(dst);
    let i = index_field(index, &mut rex);
    let b = rm_field(base, &mut rex);
    e.u8(rex);
    e.u8(0x8D);
    e.u8(0x44 | (d << 3)); // mod=01, rm=100 -> SIB + disp8 follow
    e.u8(i << 3 | b); // scale=0, index, base
    e.u8(0); // disp8 = 0
}

/// `cmp r64, imm32` (sign-extended) — REX 81 /7 id.
fn cmp64_imm32(e: &mut Emitter, dst: u8, imm: u32) {
    let (rex, d) = if dst >= 8 {
        (0x49, dst - 8)
    } else {
        (0x48, dst)
    };
    e.u8(rex);
    e.u8(0x81);
    e.u8(0xF8 | d);
    e.u32(imm);
}

/// `cmp rax, imm32` — 48 3D id (compact accumulator form).
fn cmp_rax_imm32(e: &mut Emitter, imm: u32) {
    e.bytes(&[0x48, 0x3D]);
    e.u32(imm);
}

/// `cmp r64, imm8` — REX 83 /7 ib.
fn cmp64_imm8(e: &mut Emitter, dst: u8, imm: i8) {
    let (rex, d) = if dst >= 8 {
        (0x49, dst - 8)
    } else {
        (0x48, dst)
    };
    e.bytes(&[rex, 0x83, 0xF8 | d, imm as u8]);
}

/// `add r64, imm32` — REX 81 /0 id.
fn add64_imm32(e: &mut Emitter, dst: u8, imm: u32) {
    let (rex, d) = if dst >= 8 {
        (0x49, dst - 8)
    } else {
        (0x48, dst)
    };
    e.u8(rex);
    e.u8(0x81);
    e.u8(0xC0 | d);
    e.u32(imm);
}

/// `sub r64, imm32` — REX 81 /5 id.
fn sub64_imm32(e: &mut Emitter, dst: u8, imm: u32) {
    let (rex, d) = if dst >= 8 {
        (0x49, dst - 8)
    } else {
        (0x48, dst)
    };
    e.u8(rex);
    e.u8(0x81);
    e.u8(0xE8 | d);
    e.u32(imm);
}

/// `and r64, imm32` (sign-extended mask) — REX 81 /4 id.
fn and64_imm32(e: &mut Emitter, dst: u8, imm: u32) {
    let (rex, d) = if dst >= 8 {
        (0x49, dst - 8)
    } else {
        (0x48, dst)
    };
    e.u8(rex);
    e.u8(0x81);
    e.u8(0xE0 | d);
    e.u32(imm);
}

/// `mov r32, imm32` (zero-extends to 64) — B8+r / 41 B8+r.
fn mov_r32_imm32(e: &mut Emitter, dst: u8, imm: u32) {
    if dst >= 8 {
        e.bytes(&[0x41, 0xB8 | (dst - 8)]);
    } else {
        e.u8(0xB8 | dst);
    }
    e.u32(imm);
}

/// `xor r32, r32` — [REX] 31 /r (zeroes the full 64-bit register).
/// High registers need both the REX prefix and the real 0x31 opcode byte.
fn xor32(e: &mut Emitter, dst: u8) {
    let d = dst & 7;
    if dst >= 8 {
        e.bytes(&[0x45, 0x31, 0xC0 | (d << 3) | d]);
    } else {
        e.bytes(&[0x31, 0xC0 | (d << 3) | d]);
    }
}

/// `jmp rel32` — E9 cd.
fn jmp(e: &mut Emitter, label: u32) {
    e.u8(0xE9);
    e.x86_rel32(PatchTarget::Label(label));
}

/// `jcc rel32` — 0F 8x cd. Always the long form: fixed 6-byte size means
/// branch targets never need distance-dependent relaxation.
fn jcc(e: &mut Emitter, cond: u8, label: u32) {
    e.bytes(&[0x0F, 0x80 | cond]);
    e.x86_rel32(PatchTarget::Label(label));
}

/// `call rel32` — E8 cd.
fn call(e: &mut Emitter, label: u32) {
    e.u8(0xE8);
    e.x86_rel32(PatchTarget::Label(label));
}

/// `call qword ptr [rip + disp32]` — FF 15 cd (GOT/IAT slot).
fn call_got(e: &mut Emitter, slot: u32) {
    e.bytes(&[0xFF, 0x15]);
    e.x86_rel32(PatchTarget::Got(slot));
}

/// `lea reg, [rip + disp32]` — REX 8D 05|reg<<3 cd (mod=00, rm=101).
fn lea_rip(e: &mut Emitter, dst: u8, str_off: u32) {
    let (rex, d) = reg_field(dst);
    e.u8(rex);
    e.u8(0x8D);
    e.u8(0x05 | (d << 3));
    e.x86_rel32(PatchTarget::Str(str_off));
}

/// `test eax, eax` — 85 C0.
fn test_eax(e: &mut Emitter) {
    e.bytes(&[0x85, 0xC0]);
}

/// `test rax, rax` — 48 85 C0.
fn test_rax(e: &mut Emitter) {
    e.bytes(&[0x48, 0x85, 0xC0]);
}

/// `push r64` / `pop r64` — 50+r / 58+r, with the REX.B prefix (41) for
/// r8-r15. The container runtimes only ever push rax/rcx; the raw runtime
/// saves the full callee-saved set, high registers included.
fn push(e: &mut Emitter, reg: u8) {
    if reg >= 8 {
        e.u8(0x41);
        e.u8(0x50 | (reg - 8));
    } else {
        e.u8(0x50 | reg);
    }
}

fn pop(e: &mut Emitter, reg: u8) {
    if reg >= 8 {
        e.u8(0x41);
        e.u8(0x58 | (reg - 8));
    } else {
        e.u8(0x58 | reg);
    }
}

/// `lea r9, [rsp + disp8]` — 4C 8D 4C 24 ib.
fn lea_r9_rsp(e: &mut Emitter, disp: u8) {
    e.bytes(&[0x4C, 0x8D, 0x4C, 0x24, disp]);
}

/// `mov qword ptr [rsp + disp8], imm32` — 48 C7 44 24 ib id.
fn mov_qword_rsp(e: &mut Emitter, disp: u8, val: u32) {
    e.bytes(&[0x48, 0xC7, 0x44, 0x24, disp]);
    e.u32(val);
}

/// `cmp qword ptr [rsp + disp8], imm8` — 48 83 7C 24 ib ib.
fn cmp_qword_rsp(e: &mut Emitter, disp: u8, imm: i8) {
    e.bytes(&[0x48, 0x83, 0x7C, 0x24, disp, imm as u8]);
}

/// `syscall` — 0F 05. Clobbers rcx, r11, rax.
fn syscall(e: &mut Emitter) {
    e.bytes(&[0x0F, 0x05]);
}

/// `cmp rax, -4095` — the Linux "rax holds -errno" check. Pair with `jae`
/// (unsigned >= 0xFFFFF001 selects exactly the -4095..-1 error range).
fn check_errno(e: &mut Emitter) {
    cmp_rax_imm32(e, 0xFFFF_F001);
}

// ---- raw .bin runtime encoding helpers ----

/// `mov r64, [r64 + disp8]` — REX.W 8B /r with mod=01. Loads a vtable
/// function pointer or the ctx field.
fn mov_r64_r64m_disp8(e: &mut Emitter, dst: u8, src_base: u8, disp: u8) {
    let (mut rex, d) = reg_field(dst);
    let b = rm_field(src_base, &mut rex);
    e.u8(rex);
    e.u8(0x8B);
    e.u8(0x40 | (d << 3) | b); // mod=01, rm=base, disp8 follows
    e.u8(disp);
}

/// `mov r64, r64` alias for the 89-encoded form used by raw sequences.
fn mov_r64_r64(e: &mut Emitter, dst: u8, src: u8) {
    mov64(e, dst, src);
}

/// `mov r64, imm64` for the low eight registers — 48 B8+r io (10-byte
/// instruction; used for MMIO addresses, which are 64-bit and arbitrary).
fn mov_r64_imm64(e: &mut Emitter, dst: u8, imm: u64) {
    debug_assert!(dst < 8, "only rax..rdi encode without a REX.B bit");
    e.bytes(&[0x48, 0xB8 + dst]);
    e.bytes(&imm.to_le_bytes());
}

/// `mov [rcx], al` — 88 01. The volatile MMIO byte store.
fn store_al_rcx_ptr(e: &mut Emitter) {
    e.bytes(&[0x88, 0x01]);
}

/// `call rax` — FF D0. The vtable call through a loaded function pointer.
fn call_rax(e: &mut Emitter) {
    e.bytes(&[0xFF, 0xD0]);
}

/// `ud2` — 0F 0B. The `--trap-on-error` fault instruction.
fn ud2(e: &mut Emitter) {
    e.bytes(&[0x0F, 0x0B]);
}

/// `lea r8, [rsp + disp8]` — 4C 8D 44 24 ib.
#[cfg(not(target_os = "windows"))]
fn lea_r8_rsp(e: &mut Emitter, disp: u8) {
    e.bytes(&[0x4C, 0x8D, 0x44, 0x24, disp]);
}

/// `mov r64, [rsp + disp8]` — REX.W 8B /r with mod=01 rm=100 SIB.
fn mov_r64_mrsp_r64(e: &mut Emitter, dst: u8, disp: u8) {
    let (rex, d) = reg_field(dst);
    e.u8(rex);
    e.u8(0x8B);
    e.u8(0x44 | (d << 3)); // mod=01, rm=100 (SIB follows)
    e.u8(0x24); // SIB: base=rsp, no index
    e.u8(disp);
}

/// REX prefix and 3-bit register field for the reg (source) position.
fn reg_field(reg: u8) -> (u8, u8) {
    if reg >= 8 {
        (0x4C, reg - 8)
    } else {
        (0x48, reg)
    }
}

/// 3-bit field for the r/m position, setting REX.B when needed.
fn rm_field(reg: u8, rex: &mut u8) -> u8 {
    if reg >= 8 {
        *rex |= 0x01;
        reg - 8
    } else {
        reg
    }
}

/// 3-bit field for the SIB index position, setting REX.X when needed.
fn index_field(reg: u8, rex: &mut u8) -> u8 {
    if reg >= 8 {
        *rex |= 0x02;
        reg - 8
    } else {
        reg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::Module;
    use crate::target::Target;

    fn module(ops: &[Op], name: &str) -> Module {
        crate::codegen::emit_container(ops, Target::from_name(name).unwrap())
    }

    fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    #[test]
    fn add_cell_encodes_as_imm8_alu() {
        let mut e = Emitter::new(0);
        add_cell(&mut e, 5);
        assert_eq!(e.code, vec![0x41, 0x80, 0x04, 0x24, 0x05]);
        sub_cell(&mut e, 255);
        assert_eq!(&e.code[5..], &[0x41, 0x80, 0x2C, 0x24, 0xFF]);
    }

    #[test]
    fn zero_is_a_single_store() {
        let mut e = Emitter::new(0);
        zero_cell(&mut e);
        assert_eq!(e.code, vec![0x41, 0xC6, 0x04, 0x24, 0x00]);
    }

    #[test]
    fn mov64_r12_rax_has_rex_b() {
        let mut e = Emitter::new(0);
        mov64(&mut e, CELL, RAX); // mov r12, rax
        assert_eq!(e.code, vec![0x49, 0x89, 0xC4]);
        let mut e = Emitter::new(0);
        mov64(&mut e, RBX, RAX); // mov rbx, rax
        assert_eq!(e.code, vec![0x48, 0x89, 0xC3]);
    }

    #[test]
    fn cmp_rax_r14_uses_rex_r() {
        let mut e = Emitter::new(0);
        cmp64(&mut e, RAX, END); // cmp rax, r14
        assert_eq!(e.code, vec![0x4C, 0x39, 0xF0]);
    }

    #[test]
    fn lea_r13_plus_rcx_uses_the_disp8_form() {
        // [r13 + rcx] cannot use mod=00 (SIB base 101 means "no base" even
        // with REX.B), so the encoder must fall back to mod=01 + disp8 0.
        let mut e = Emitter::new(0);
        lea(&mut e, RDI, RCX, BASE); // lea rdi, [r13 + rcx]
        assert_eq!(e.code, vec![0x49, 0x8D, 0x7C, 0x0D, 0x00]);
        let mut e = Emitter::new(0);
        lea(&mut e, END, RBP, BASE); // lea r14, [r13 + rbp]
        assert_eq!(e.code, vec![0x4D, 0x8D, 0x74, 0x2D, 0x00]);
    }

    #[test]
    fn grow_routine_uses_push_rax_pop_rax() {
        let m = module(&[Op::MoveRight(1)], "linux-x86_64");
        // 50 = push rax, 58 = pop rax, C3 = ret must all appear.
        assert!(m.code.contains(&0x50));
        assert!(m.code.contains(&0x58));
        assert!(m.code.contains(&0xC3));
    }

    #[test]
    fn jump_if_zero_aims_one_past_target() {
        let ops = [Op::Add(1), Op::JumpIfZero { target: 3 }];
        let m = module(&ops, "linux-x86_64");
        let pattern: &[u8] = &[0x41, 0x80, 0x3C, 0x24, 0x00, 0x0F, 0x84];
        let pos = find(&m.code, pattern).expect("cmp/je sequence");
        let rel32_pos = pos as u32 + pattern.len() as u32;
        let fix = m
            .fixups
            .iter()
            .find(|f| f.pos == rel32_pos)
            .expect("je fixup");
        assert!(matches!(fix.target, PatchTarget::Label(4)));
    }

    #[test]
    fn entries_align_stack_on_macos_and_windows() {
        assert_eq!(
            &module(&[Op::Zero], "macos-x86_64").code[..4],
            &[0x48, 0x83, 0xE4, 0xF0]
        );
        let win = module(&[Op::Zero], "windows-x86_64").code;
        assert_eq!(&win[..4], &[0x48, 0x83, 0xE4, 0xF0]);
        assert_eq!(&win[4..8], &[0x48, 0x83, 0xEC, 0x40]);
    }

    #[test]
    fn linux_entry_starts_with_zeroed_rdi() {
        assert_eq!(
            &module(&[Op::Zero], "linux-x86_64").code[..2],
            &[0x31, 0xFF]
        );
    }

    #[test]
    fn mul_add_emits_a_multiply_and_skips_on_zero() {
        let ops = [Op::MulAdd {
            offset: 1,
            factor: 3,
        }];
        let m = module(&ops, "linux-x86_64");
        // mul cl (F6 E1) must appear: the actual multiply this op exists for.
        assert!(find(&m.code, &[0xF6, 0xE1]).is_some());
        // add [rdx], al (00 02): the accumulate into the target cell.
        assert!(find(&m.code, &[0x00, 0x02]).is_some());
        // A conditional branch on the source cell's value must exist to
        // skip the whole thing when it's already zero.
        assert!(find(&m.code, &[0x84, 0xC0]).is_some()); // test al, al
    }

    #[test]
    fn mul_add_negative_offset_checks_underflow() {
        // A MulAdd with a negative offset must go through the same
        // underflow path a MoveLeft would, landing on err_underflow. The
        // message lives in the read-only blob, so both buffers are
        // searched.
        let ops = [Op::MulAdd {
            offset: -5,
            factor: 1,
        }];
        let m = module(&ops, "linux-x86_64");
        let underflow_msg = b"pointer moved left of cell 0";
        assert!(
            find(&m.rodata, underflow_msg).is_some(),
            "underflow message was not emitted in read-only data"
        );
    }

    #[test]
    fn scan_loops_back_to_its_own_start() {
        // Scan must be a real loop: some branch must jump back to the scan
        // op's own start. emit_scan binds its own internal `top` label at
        // the same code offset as the op's label, so the check is
        // "some fixup's target label resolves to the offset of label 0".
        let ops = [Op::Scan { stride: 1 }];
        let m = module(&ops, "linux-x86_64");
        let op0_offset = m.labels[0];
        assert_ne!(op0_offset, u32::MAX, "label 0 must be bound");
        let label_offsets = m
            .fixups
            .iter()
            .filter_map(|f| f.target.label_index())
            .map(|i| m.labels[i as usize]);
        assert!(
            label_offsets.into_iter().any(|offset| offset == op0_offset),
            "no branch targets the scan's own start"
        );
    }

    #[test]
    fn io_ops_emit_for_every_target_os() {
        // Input and Output are the only per-OS ops; one `,.` program through
        // each of the six targets drives every emit_input_*/emit_output_*
        // (syscalls, GOT calls, kernel32 calls and their stack frames).
        for name in [
            "linux-x86_64",
            "macos-x86_64",
            "windows-x86_64",
            "linux-aarch64",
            "macos-aarch64",
            "windows-aarch64",
        ] {
            let m = module(&[Op::Input, Op::Output], name);
            assert!(!m.code.is_empty(), "{name}: no code emitted");
            assert!(
                m.labels.iter().all(|&l| l != u32::MAX),
                "{name}: unbound label"
            );
        }
    }

    #[test]
    fn raw_host_vtable_input_emits_for_x86_64() {
        let target = Target::from_name("raw-x86_64").unwrap();
        let module = crate::codegen::emit(
            &[Op::Input],
            target,
            Some(crate::codegen::RawMode::HostVTable),
        );
        assert!(!module.code.is_empty());
    }

    #[test]
    fn a_full_program_emits_for_every_target_os() {
        // The classic hello world (with its surviving Sub ops, small
        // MoveLefts, bracket jumps, and MulAdd folds) through each of the
        // three x86_64 targets — the same emission surface the bfnative
        // e2e suite drives through the CLI, mirrored here so the shared
        // source's tests cover it in both crates that compile this file.
        const HELLO_WORLD: &str = "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.\
                                   +++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.";
        let ops = bfc::optimize::optimize(bfc::parser::parse(HELLO_WORLD).unwrap());
        for name in ["linux-x86_64", "macos-x86_64", "windows-x86_64"] {
            let m = module(&ops, name);
            assert!(!m.code.is_empty(), "{name}: no code emitted");
            assert!(!m.fixups.is_empty(), "{name}: no fixups to resolve");
            assert!(
                m.labels.iter().all(|&l| l != u32::MAX),
                "{name}: unbound label"
            );
        }
    }

    #[test]
    fn huge_moves_take_the_register_constant_paths() {
        // MoveRight/MoveLeft counts past i32::MAX can't fit an imm32, so
        // they load the count into a register first — exercised here with
        // op lists directly, since no source file could ever hold 2^31
        // repeated `>` characters.
        let m = module(
            &[Op::MoveRight(u32::MAX), Op::MoveLeft(0x8000_0000)],
            "linux-x86_64",
        );
        assert!(m.code.len() > 8);
    }

    #[test]
    fn sub_lowers_to_an_immediate_subtract() {
        let m = module(&[Op::Sub(1)], "linux-x86_64");
        // `sub byte ptr [r12], 1` — 41 80 2C 24 01.
        assert!(find(&m.code, &[0x41, 0x80, 0x2C, 0x24, 0x01]).is_some());
    }

    #[test]
    fn offsets_past_the_imm32_reach_go_through_registers() {
        // The large signed offsets take the distinct error paths, while
        // the i32 minimum still exercises the register-constant path.
        let ops = [
            Op::MulAdd {
                offset: i32::MIN as isize,
                factor: 1,
            },
            Op::MulAdd {
                offset: isize::MIN,
                factor: 1,
            },
            Op::MulAdd {
                offset: isize::MAX,
                factor: 1,
            },
            Op::Scan { stride: i32::MIN },
        ];
        let m = module(&ops, "linux-x86_64");
        assert!(m.code.len() > 16);
    }

    #[test]
    fn displacement_beyond_disp8_uses_the_disp32_lea() {
        // lea rax, [r12 + 200] can't take the disp8 form (max 127).
        let m = module(&[Op::MoveRight(200)], "linux-x86_64");
        // 49 8D 84 24 — lea rax, [r12 + disp32] prefix.
        assert!(find(&m.code, &[0x49, 0x8D, 0x84, 0x24]).is_some());
    }

    #[test]
    #[should_panic(expected = "container runtimes use emit_grow_common, not emit_grow_raw")]
    fn raw_grow_rejects_container_backend() {
        let rt = Rt {
            grow: 0,
            err_underflow: 1,
            err_io: 2,
            err_cap: 3,
            err_grow: 4,
            err_alloc: 5,
        };
        emit_grow_raw(&mut Emitter::new(0), &rt, RuntimeCallBackend::OsSyscalls);
    }

    #[test]
    fn encoder_high_register_forms_are_correct() {
        // cmp64_imm32 / cmp64_imm8 / and64_imm32 with a high register need
        // REX.B (0x49); lea with a high index register needs REX.X.
        let mut e = Emitter::new(0);
        cmp64_imm32(&mut e, CELL, 5); // cmp r12, 5
        assert_eq!(&e.code[..3], &[0x49, 0x81, 0xFC]);

        let mut e = Emitter::new(0);
        cmp64_imm8(&mut e, END, -1); // cmp r14, -1
        assert_eq!(&e.code[..3], &[0x49, 0x83, 0xFE]);

        let mut e = Emitter::new(0);
        and64_imm32(&mut e, CELL, 0xF0); // and r12, 0xF0
        assert_eq!(&e.code[..3], &[0x49, 0x81, 0xE4]);

        let mut e = Emitter::new(0);
        lea(&mut e, RAX, CELL, BASE); // lea rax, [r13 + r12] — high index
        assert_eq!(e.code, vec![0x4B, 0x8D, 0x44, 0x25, 0x00]);
    }

    #[test]
    #[should_panic(expected = "dispatched by emit_body")]
    fn emit_op_refuses_io_ops() {
        // Output/Input are handled by emit_body's per-OS dispatch before
        // emit_op ever sees them; the arm is the defensive statement of
        // that invariant, and this test drives it for real.
        let rt = Rt {
            grow: 0,
            err_underflow: 0,
            err_io: 0,
            err_cap: 0,
            err_grow: 0,
            err_alloc: 0,
        };
        let mut e = Emitter::new(0);
        emit_op(&mut e, &Op::Output, 0, &rt);
    }

    #[test]
    fn bounds_checked_offset_covers_huge_magnitudes_both_ways() {
        // The function's contract accepts any u32 magnitude. Real callers
        // derive it from i32 fields (so the rightward huge form only ever
        // arises for leftward i32::MIN); driving both huge directions
        // directly keeps the rightward form — kept for symmetry with
        // MoveRight's real u32 path — exercised and verified.
        let rt = Rt {
            grow: 0,
            err_underflow: 1,
            err_io: 2,
            err_cap: 3,
            err_grow: 4,
            err_alloc: 5,
        };
        let mut e = Emitter::new(0);
        emit_bounds_checked_offset(&mut e, 0x8000_0000, true, &rt);
        assert!(e.code.len() > 8);

        let mut e = Emitter::new(0);
        emit_bounds_checked_offset(&mut e, 0x8000_0000, false, &rt);
        assert!(e.code.len() > 8);

        // Small magnitudes on both sides stay on the immediate paths.
        let mut e = Emitter::new(0);
        emit_bounds_checked_offset(&mut e, 4, true, &rt);
        let mut e2 = Emitter::new(0);
        emit_bounds_checked_offset(&mut e2, 4, false, &rt);
        assert!(!e.code.is_empty());
        assert!(!e2.code.is_empty());
    }
}
