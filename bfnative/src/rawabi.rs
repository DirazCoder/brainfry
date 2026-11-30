//! The raw-`.bin` ABI: the `HostVTable` a caller passes to a flat payload,
//! a reference host implementation for it, and the cross-platform
//! in-memory loader/runner used by tests and the differential harness.
//!
//! Layout of this module, in dependency order:
//!
//! 1. [`HostVTable`] — `#[repr(C)]`, pointer-sized fields, identical on
//!    both raw architectures. The field offsets are pinned by tests
//!    against [`crate::codegen::VTABLE_OFF_*`].
//! 2. [`HostCallbacks`] — the reference host: captured stdout, a byte
//!    queue for stdin, a `Vec<u8>` tape that grows to 1 GiB with the same
//!    doubling policy as the container runtimes.
//! 3. [`run_with_host`] — map writable memory, copy the `.bin` bytes, flip
//!    it to executable, invoke the entry, and return the status code. Since
//!    flat payloads have no architecture header, callers must know the
//!    payload target and check [`can_execute_in_memory`] before invoking it.
//!
//! Executable memory follows the same W^X discipline as `bfjit's
//! `exec.rs`: payload memory is never writable and executable at once.

use core::ffi::c_void;

/// The host interface a raw `.bin` payload calls through (Mode A). The
/// payload receives `*const HostVTable` in `rdx` (x86-64) / `x2` (aarch64).
/// Hooks use the raw payload's ABI: the platform C ABI on Windows x86-64
/// and AArch64, and SysV64 on other x86-64 hosts.
///
/// All hooks return `i32`: `0` on success, and for `getchar` exactly `1`
/// for EOF (with `*out_byte` untouched). Any other value is a host I/O
/// error, which the payload reports as status 3.
#[repr(C)]
pub struct HostVTable {
    /// Opaque context passed as the first argument to every hook.
    pub ctx: *mut c_void,
    /// `putchar(ctx, byte)` — write one byte; 0 on success.
    pub putchar: PutcharHook,
    /// `getchar(ctx, out_byte)` — read one byte; 0 on byte, 1 on EOF
    /// (cell untouched), anything else on error.
    pub getchar: GetcharHook,
    /// `grow_tape(ctx, old_ptr, old_len, min_needed_len, out_new_ptr,
    /// out_new_len)` — extend (possibly move) the tape; 0 on success.
    pub grow_tape: GrowTapeHook,
}

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
pub type PutcharHook = unsafe extern "sysv64" fn(*mut c_void, u8) -> i32;
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
pub type PutcharHook = unsafe extern "C" fn(*mut c_void, u8) -> i32;
#[cfg(not(any(target_arch = "x86_64", target_os = "windows")))]
pub type PutcharHook = unsafe extern "C" fn(*mut c_void, u8) -> i32;

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
pub type GetcharHook = unsafe extern "sysv64" fn(*mut c_void, *mut u8) -> i32;
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
pub type GetcharHook = unsafe extern "C" fn(*mut c_void, *mut u8) -> i32;
#[cfg(not(any(target_arch = "x86_64", target_os = "windows")))]
pub type GetcharHook = unsafe extern "C" fn(*mut c_void, *mut u8) -> i32;

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
pub type GrowTapeHook =
    unsafe extern "sysv64" fn(*mut c_void, *mut u8, usize, usize, *mut *mut u8, *mut usize) -> i32;
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
pub type GrowTapeHook =
    unsafe extern "C" fn(*mut c_void, *mut u8, usize, usize, *mut *mut u8, *mut usize) -> i32;
#[cfg(not(any(target_arch = "x86_64", target_os = "windows")))]
pub type GrowTapeHook =
    unsafe extern "C" fn(*mut c_void, *mut u8, usize, usize, *mut *mut u8, *mut usize) -> i32;

// ---------------------------------------------------------------------------
// reference host
// ---------------------------------------------------------------------------

/// Reference [`HostVTable`] implementation: captures output bytes, feeds a
/// queued stdin, and owns a growable tape.
///
/// The grow policy mirrors the container runtimes exactly —
/// `min(1 GiB, max(round64k(needed), round64k(2 * cap)))` — so a `.bin`
/// payload run through this host exhibits the same growth behavior as a
/// native executable, which is what the differential harness compares.
pub struct HostCallbacks {
    /// Everything the program printed, in order.
    pub stdout: Vec<u8>,
    /// Pending input bytes, consumed left to right; exhaustion is EOF.
    pub stdin: std::collections::VecDeque<u8>,
    /// The tape. Grown by `grow_tape`; the payload's copy of `tape_ptr`
    /// may be rebased when the Vec reallocates.
    pub tape: Vec<u8>,
    /// Host-injected failure mode for testing: when set, the next
    /// `putchar` call returns this nonzero value (and output stops).
    pub fail_putchar: Option<i32>,
    /// Host-injected failure mode for testing: when set, the next
    /// `getchar` call returns this nonzero value.
    pub fail_getchar: Option<i32>,
    /// Host-injected failure mode for testing: when set, `grow_tape`
    /// returns this nonzero value.
    pub fail_grow: Option<i32>,
}

/// 1 GiB, matching `codegen::TAPE_RESERVE`.
pub const HOST_TAPE_LIMIT: usize = 1 << 30;

/// 64 KiB, matching `codegen::TAPE_GRAN`.
pub const HOST_TAPE_GRAN: usize = 64 * 1024;

impl HostCallbacks {
    /// A host with a `tape_len`-byte zeroed tape and the given stdin.
    pub fn new(tape_len: usize, stdin: &[u8]) -> Box<Self> {
        Box::new(Self {
            stdout: Vec::new(),
            stdin: stdin.iter().copied().collect(),
            tape: vec![0; tape_len],
            fail_putchar: None,
            fail_getchar: None,
            fail_grow: None,
        })
    }

    /// Wraps `self` (already boxed, so its address is stable) in a
    /// `HostVTable` whose `ctx` points back at it.
    pub fn vtable(self: &mut Box<Self>) -> HostVTable {
        HostVTable {
            ctx: self.as_mut() as *mut HostCallbacks as *mut c_void,
            putchar: putchar_impl,
            getchar: getchar_impl,
            grow_tape: grow_impl,
        }
    }
}

/// Rounds up to a multiple of the 64 KiB growth granularity.
fn round_gran(value: usize) -> usize {
    (value + HOST_TAPE_GRAN - 1) & !(HOST_TAPE_GRAN - 1)
}

macro_rules! define_raw_hook {
    ($name:ident($($arg:ident: $arg_type:ty),*) -> $return_type:ty $body:block) => {
        #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
        unsafe extern "sysv64" fn $name($($arg: $arg_type),*) -> $return_type $body

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        unsafe extern "C" fn $name($($arg: $arg_type),*) -> $return_type $body

        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "C" fn $name($($arg: $arg_type),*) -> $return_type $body
    };
}

define_raw_hook!(putchar_impl(ctx: *mut c_void, byte: u8) -> i32 {
    let host = unsafe { &mut *(ctx as *mut HostCallbacks) };
    if let Some(code) = host.fail_putchar.take() {
        return code;
    }
    host.stdout.push(byte);
    0
});

define_raw_hook!(getchar_impl(ctx: *mut c_void, out_byte: *mut u8) -> i32 {
    let host = unsafe { &mut *(ctx as *mut HostCallbacks) };
    if let Some(code) = host.fail_getchar.take() {
        return code;
    }
    match host.stdin.pop_front() {
        Some(byte) => {
            unsafe { *out_byte = byte };
            0
        }
        None => 1,
    }
});

define_raw_hook!(
    grow_impl(
        ctx: *mut c_void,
        old_ptr: *mut u8,
        old_len: usize,
        min_needed_len: usize,
        out_new_ptr: *mut *mut u8,
        out_new_len: *mut usize
    ) -> i32 {
        let host = unsafe { &mut *(ctx as *mut HostCallbacks) };
        if let Some(code) = host.fail_grow.take() {
            return code;
        }
        let target = round_gran(min_needed_len)
            .max(round_gran(2 * old_len))
            .min(HOST_TAPE_LIMIT);
        if target < min_needed_len {
            return 2;
        }
        debug_assert_eq!(
            old_ptr as *const u8,
            host.tape.as_ptr(),
            "payload tape pointer drifted"
        );
        if host.tape.len() >= target {
            unsafe {
                *out_new_ptr = host.tape.as_mut_ptr();
                *out_new_len = host.tape.len();
            }
            return 0;
        }
        host.tape.resize(target, 0);
        unsafe {
            *out_new_ptr = host.tape.as_mut_ptr();
            *out_new_len = host.tape.len();
        }
        0
    }
);

// ---------------------------------------------------------------------------
// in-memory loader & runner
// ---------------------------------------------------------------------------

/// What can go wrong loading a `.bin` for in-memory execution.
#[derive(Debug, PartialEq, Eq)]
pub enum LoadError {
    /// A caller with external target metadata found that the payload's
    /// architecture doesn't match the host CPU. Flat payloads do not carry
    /// metadata, so this module cannot produce this variant itself.
    ArchMismatch { expected: &'static str },
    /// The OS refused the executable mapping (size, policy, or OOM).
    Mapping(String),
}

/// The outcome of a successful run.
#[derive(Debug, PartialEq, Eq)]
pub struct RawRunOutcome {
    /// The payload's return value (`eax` / `w0`).
    pub status: i32,
    /// Bytes captured by the reference host's `putchar`.
    pub stdout: Vec<u8>,
    /// The host's tape after the run (the payload's view of it).
    pub tape: Vec<u8>,
}

/// Loads and runs a compiled `.bin` payload with a reference host.
///
/// `bin` is the exact file content `bfnative --target raw-*` produced.
/// The tape starts at `tape_len` zeroed cells (30_000 matches the other
/// backends), and `stdin` feeds `getchar` until it's exhausted (then EOF).
///
/// Because a flat payload has no architecture header, callers that know its
/// target should check [`can_execute_in_memory`] before invoking it.
pub fn run_with_host(
    bin: &[u8],
    tape_len: usize,
    stdin: &[u8],
) -> Result<RawRunOutcome, LoadError> {
    let mut host = HostCallbacks::new(tape_len, stdin);
    let vtable = host.vtable();
    let status = unsafe {
        invoke_entry(
            bin,
            host.tape.as_mut_ptr(),
            host.tape.len(),
            &vtable as *const HostVTable,
        )?
    };
    Ok(RawRunOutcome {
        status,
        stdout: std::mem::take(&mut host.stdout),
        tape: std::mem::take(&mut host.tape),
    })
}

/// Convenience wrapper: run with the standard 30,000-cell initial tape.
pub fn run(bin: &[u8], stdin: &[u8]) -> Result<RawRunOutcome, LoadError> {
    run_with_host(bin, 30_000, stdin)
}

// The entry pointer type is selected for the host architecture. The flat
// payload itself has no metadata that could identify a mismatched target.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", target_os = "macos"),))]
type RawEntry =
    unsafe extern "sysv64" fn(tape_ptr: *mut u8, tape_len: usize, vtable: *const HostVTable) -> i32;

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
type RawEntry =
    unsafe extern "C" fn(tape_ptr: *mut u8, tape_len: usize, vtable: *const HostVTable) -> i32;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
type RawEntry =
    unsafe extern "C" fn(tape_ptr: *mut u8, tape_len: usize, vtable: *const HostVTable) -> i32;

/// Maps the payload RWX, copies it, and calls it through the raw ABI with
/// a caller-supplied vtable and tape — the public entry `binrun` uses to
/// stream real stdin/stdout through a raw payload.
///
/// # Safety
///
/// `bin` must be machine code for the host architecture produced by
/// `bfnative --target raw-<host arch>`, and the vtable must stay alive for
/// the whole run.
pub unsafe fn invoke(
    bin: &[u8],
    tape_ptr: *mut u8,
    tape_len: usize,
    vtable: *const HostVTable,
) -> Result<i32, LoadError> {
    unsafe { invoke_entry(bin, tape_ptr, tape_len, vtable) }
}

/// Maps writable memory, copies the payload, switches it to read/execute,
/// and calls it through the raw ABI.
///
/// # Safety
///
/// `bin` must be machine code for the host architecture produced by
/// `bfnative --target raw-<host arch>`.
#[cfg(all(
    any(target_os = "linux", target_os = "macos", target_os = "windows"),
    target_arch = "x86_64"
))]
unsafe fn invoke_entry(
    bin: &[u8],
    tape_ptr: *mut u8,
    tape_len: usize,
    vtable: *const HostVTable,
) -> Result<i32, LoadError> {
    unsafe { invoke_entry_with(bin, tape_ptr, tape_len, vtable, make_executable) }
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", target_os = "windows"),
    target_arch = "x86_64"
))]
unsafe fn invoke_entry_with(
    bin: &[u8],
    tape_ptr: *mut u8,
    tape_len: usize,
    vtable: *const HostVTable,
    make_executable: unsafe fn(*mut u8, usize) -> Result<(), String>,
) -> Result<i32, LoadError> {
    let region = unsafe { map_writable(bin.len()).map_err(LoadError::Mapping)? };
    unsafe {
        core::ptr::copy_nonoverlapping(bin.as_ptr(), region, bin.len());
        make_executable(region, bin.len()).map_err(LoadError::Mapping)?;
        let entry: RawEntry = core::mem::transmute(region);
        Ok(entry(tape_ptr, tape_len, vtable))
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", target_os = "windows"),
    target_arch = "aarch64"
))]
unsafe fn invoke_entry(
    bin: &[u8],
    tape_ptr: *mut u8,
    tape_len: usize,
    vtable: *const HostVTable,
) -> Result<i32, LoadError> {
    unsafe {
        invoke_entry_with(
            bin,
            tape_ptr,
            tape_len,
            vtable,
            make_executable,
            clear_icache,
        )
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", target_os = "windows"),
    target_arch = "aarch64"
))]
unsafe fn invoke_entry_with(
    bin: &[u8],
    tape_ptr: *mut u8,
    tape_len: usize,
    vtable: *const HostVTable,
    make_executable: unsafe fn(*mut u8, usize) -> Result<(), String>,
    clear_icache: unsafe fn(*mut u8, usize) -> Result<(), String>,
) -> Result<i32, LoadError> {
    let region = unsafe { map_writable(bin.len()).map_err(LoadError::Mapping)? };
    unsafe {
        core::ptr::copy_nonoverlapping(bin.as_ptr(), region, bin.len());
        make_executable(region, bin.len()).map_err(LoadError::Mapping)?;
        let entry: RawEntry = core::mem::transmute(region);
        // Freshly written instructions are invisible to the AArch64 I-cache
        // until cleaned and invalidated.
        clear_icache(region, bin.len()).map_err(LoadError::Mapping)?;
        Ok(entry(tape_ptr, tape_len, vtable))
    }
}

/// Non-Unix/non-Windows hosts (e.g. wasm32) can't map executable memory.
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
unsafe fn invoke_entry(
    _bin: &[u8],
    _tape_ptr: *mut u8,
    _tape_len: usize,
    _vtable: *const HostVTable,
) -> Result<i32, LoadError> {
    Err(LoadError::Mapping(
        "this platform cannot map executable memory".to_string(),
    ))
}

// ---- per-OS writable mappings and W^X transitions ----

#[cfg(target_os = "linux")]
unsafe fn map_writable(len: usize) -> Result<*mut u8, String> {
    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
    }
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    unsafe {
        let p = mmap(
            core::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if p as isize == -1 {
            return Err(format!(
                "mmap RW failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(p as *mut u8)
    }
}

#[cfg(target_os = "linux")]
unsafe fn make_executable(base: *mut u8, len: usize) -> Result<(), String> {
    unsafe extern "C" {
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    }
    const PROT_READ: i32 = 1;
    const PROT_EXEC: i32 = 4;
    unsafe {
        if mprotect(base as *mut c_void, len, PROT_READ | PROT_EXEC) != 0 {
            return Err(format!(
                "mprotect RX failed: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
unsafe fn map_writable(len: usize) -> Result<*mut u8, String> {
    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
    }
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x1000;
    unsafe {
        let p = mmap(
            core::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if p as isize == -1 {
            return Err(format!(
                "mmap RW failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(p as *mut u8)
    }
}

#[cfg(target_os = "macos")]
unsafe fn make_executable(base: *mut u8, len: usize) -> Result<(), String> {
    unsafe extern "C" {
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    }
    const PROT_READ: i32 = 1;
    const PROT_EXEC: i32 = 4;
    unsafe {
        if mprotect(base as *mut c_void, len, PROT_READ | PROT_EXEC) != 0 {
            return Err(format!(
                "mprotect RX failed: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

#[cfg(target_os = "windows")]
unsafe fn map_writable(len: usize) -> Result<*mut u8, String> {
    unsafe extern "system" {
        fn VirtualAlloc(
            addr: *mut c_void,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut c_void;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    unsafe {
        let p = VirtualAlloc(
            core::ptr::null_mut(),
            len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        );
        if p.is_null() {
            return Err(format!(
                "VirtualAlloc RW failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(p as *mut u8)
    }
}

#[cfg(target_os = "windows")]
unsafe fn make_executable(base: *mut u8, len: usize) -> Result<(), String> {
    unsafe extern "system" {
        fn VirtualProtect(
            addr: *const c_void,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
    }
    const PAGE_EXECUTE_READ: u32 = 0x20;
    unsafe {
        let mut old_protect = 0;
        if VirtualProtect(
            base as *const c_void,
            len,
            PAGE_EXECUTE_READ,
            &mut old_protect,
        ) == 0
        {
            return Err(format!(
                "VirtualProtect RX failed: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

/// The canonical aarch64 cache-maintenance sequence (DC CVAU / IC IVAU /
/// DSB / ISB), same as bfjit's.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe fn clear_icache(base: *mut u8, len: usize) -> Result<(), String> {
    unsafe {
        let start = base as usize;
        let end = start + len;
        core::arch::asm!(
            "mrs  x9, ctr_el0",
            "ubfx x10, x9, #0, #4",
            "mov  w11, #4",
            "lsl  w11, w11, w10",
            "ubfx x10, x9, #16, #4",
            "mov  w12, #4",
            "lsl  w12, w12, w10",
            "mov  x8, x0",
            "1: dc cvau, x8",
            "add  x8, x8, x11",
            "cmp  x8, x1",
            "b.lo 1b",
            "dsb  ish",
            "mov  x8, x0",
            "2: ic ivau, x8",
            "add  x8, x8, x12",
            "cmp  x8, x1",
            "b.lo 2b",
            "dsb  ish",
            "isb",
            in("x0") start,
            in("x1") end,
            out("x8") _,
            out("x9") _,
            out("x10") _,
            out("x11") _,
            out("x12") _,
        );
    }
    Ok(())
}

/// macOS aarch64: sys_icache_invalidate through libSystem.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe fn clear_icache(base: *mut u8, len: usize) -> Result<(), String> {
    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }
    unsafe { sys_icache_invalidate(base as *mut c_void, len) };
    Ok(())
}

#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
unsafe fn clear_icache(base: *mut u8, len: usize) -> Result<(), String> {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }
    unsafe { flush_instruction_cache(GetCurrentProcess(), base as *const c_void, len) }
}

#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
unsafe fn flush_instruction_cache(
    process: *mut c_void,
    base: *const c_void,
    len: usize,
) -> Result<(), String> {
    unsafe extern "system" {
        fn FlushInstructionCache(process: *mut c_void, base: *const c_void, size: usize) -> i32;
    }
    unsafe {
        if FlushInstructionCache(process, base, len) == 0 {
            return Err(format!(
                "FlushInstructionCache failed: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// arch gate helper for callers that know the compiled target name
// ---------------------------------------------------------------------------

/// Whether an in-memory run of `target_name` (e.g. `raw-aarch64`) is
/// possible on this host. Executing foreign code requires a matching CPU.
pub fn can_execute_in_memory(target_name: &str) -> bool {
    match target_name {
        "raw-x86_64" => cfg!(target_arch = "x86_64"),
        "raw-aarch64" => cfg!(target_arch = "aarch64"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_hooks_cover_success_failure_and_growth_paths() {
        let mut host = HostCallbacks::new(131_072, b"Z");
        let vtable = host.vtable();
        let ctx = vtable.ctx;

        assert_eq!(unsafe { (vtable.putchar)(ctx, b'A') }, 0);
        host.fail_putchar = Some(-7);
        assert_eq!(unsafe { (vtable.putchar)(ctx, b'B') }, -7);
        assert_eq!(host.stdout, b"A");

        let mut byte = 0;
        host.fail_getchar = Some(-8);
        assert_eq!(unsafe { (vtable.getchar)(ctx, &mut byte) }, -8);
        assert_eq!(byte, 0);
        assert_eq!(unsafe { (vtable.getchar)(ctx, &mut byte) }, 0);
        assert_eq!(byte, b'Z');
        assert_eq!(unsafe { (vtable.getchar)(ctx, &mut byte) }, 1);
        assert_eq!(byte, b'Z');

        let mut new_ptr = core::ptr::null_mut();
        let mut new_len = 0;
        let old_ptr = host.tape.as_mut_ptr();
        assert_eq!(
            unsafe { (vtable.grow_tape)(ctx, old_ptr, 65_536, 1, &mut new_ptr, &mut new_len,) },
            0
        );
        assert_eq!(new_ptr, old_ptr);
        assert_eq!(new_len, host.tape.len());

        host.fail_grow = Some(-9);
        assert_eq!(
            unsafe {
                (vtable.grow_tape)(ctx, old_ptr, host.tape.len(), 1, &mut new_ptr, &mut new_len)
            },
            -9
        );
        assert_eq!(
            unsafe {
                (vtable.grow_tape)(
                    ctx,
                    old_ptr,
                    host.tape.len(),
                    HOST_TAPE_LIMIT + 1,
                    &mut new_ptr,
                    &mut new_len,
                )
            },
            2
        );
    }

    #[test]
    fn vtable_layout_matches_the_codegen_constants() {
        // The payload addresses hooks at [vtable+8/16/24]; any drift between
        // this struct and codegen::VTABLE_OFF_* is an instant segfault, so
        // the layout is pinned here.
        assert_eq!(
            core::mem::offset_of!(HostVTable, ctx) as u32,
            crate::codegen::VTABLE_OFF_CTX
        );
        assert_eq!(
            core::mem::offset_of!(HostVTable, putchar) as u32,
            crate::codegen::VTABLE_OFF_PUTCHAR
        );
        assert_eq!(
            core::mem::offset_of!(HostVTable, getchar) as u32,
            crate::codegen::VTABLE_OFF_GETCHAR
        );
        assert_eq!(
            core::mem::offset_of!(HostVTable, grow_tape) as u32,
            crate::codegen::VTABLE_OFF_GROW
        );
        assert_eq!(
            core::mem::size_of::<HostVTable>() as u32,
            crate::codegen::VTABLE_SIZE
        );
    }

    #[test]
    fn round_gran_rounds_up_to_64k() {
        assert_eq!(round_gran(1), 65536);
        assert_eq!(round_gran(65536), 65536);
        assert_eq!(round_gran(65537), 131072);
    }

    #[test]
    fn can_execute_matches_the_host_arch() {
        // Exactly one of the two raw targets is runnable in memory on any
        // supported host, and it's the one matching the build arch.
        let x86 = can_execute_in_memory("raw-x86_64");
        let arm = can_execute_in_memory("raw-aarch64");
        assert_ne!(x86, arm, "exactly one arch matches");
        assert_eq!(x86, cfg!(target_arch = "x86_64"));
        assert!(!can_execute_in_memory("raw-mips"), "unknown target");
        assert!(!can_execute_in_memory("linux-x86_64"), "not a raw target");
    }

    #[test]
    fn compile_and_run_skips_a_foreign_arch() {
        let foreign_target = raw_target_for_arch(!cfg!(target_arch = "x86_64"));
        assert!(
            compile_and_run("", foreign_target, crate::codegen::RawMode::HostVTable, b"",)
                .is_none()
        );
    }

    /// Compiles `source` for `target_name` and runs it in memory if the
    /// host arch matches; a helper shared by the tests below.
    fn compile_and_run(
        source: &str,
        target_name: &str,
        mode: crate::codegen::RawMode,
        stdin: &[u8],
    ) -> Option<RawRunOutcome> {
        if !can_execute_in_memory(target_name) {
            return None;
        }
        let target = crate::target::Target::from_name(target_name).unwrap();
        let ops = bfc::optimize::optimize(bfc::parser::parse(source).unwrap());
        let mut module = crate::codegen::emit(&ops, target, Some(mode));
        let (bin, _) = crate::obj::raw::build(&mut module, target.arch);
        Some(run(&bin, stdin).expect("in-memory run"))
    }

    fn raw_target_for_arch(is_x86_64: bool) -> &'static str {
        if is_x86_64 {
            "raw-x86_64"
        } else {
            "raw-aarch64"
        }
    }

    fn host_arch_target() -> &'static str {
        raw_target_for_arch(cfg!(target_arch = "x86_64"))
    }

    #[test]
    fn raw_target_name_selects_both_architectures() {
        for (is_x86_64, expected) in [(true, "raw-x86_64"), (false, "raw-aarch64")] {
            let is_x86_64 = std::hint::black_box(is_x86_64);
            assert_eq!(raw_target_for_arch(is_x86_64), expected);
        }
    }

    #[test]
    fn hello_world_runs_in_memory_and_prints() {
        const HELLO: &str = "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.\
                             +++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.";
        let outcome = compile_and_run(
            HELLO,
            host_arch_target(),
            crate::codegen::RawMode::HostVTable,
            b"",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 0);
        assert_eq!(outcome.stdout, b"Hello World!\n");
    }

    #[test]
    fn echo_runs_byte_for_byte() {
        let outcome = compile_and_run(
            ",[.[-],]",
            host_arch_target(),
            crate::codegen::RawMode::HostVTable,
            b"echo, echo, echo\n",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 0);
        assert_eq!(outcome.stdout, b"echo, echo, echo\n");
    }

    #[test]
    fn eof_leaves_the_cell_unchanged() {
        // Empty stdin: EOF on the first `,`; the cell stays 0, `+` makes 1.
        let outcome = compile_and_run(
            ",+.",
            host_arch_target(),
            crate::codegen::RawMode::HostVTable,
            b"",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 0);
        assert_eq!(outcome.stdout, &[1]);
    }

    #[test]
    fn underflow_returns_status_1() {
        let outcome = compile_and_run(
            "<",
            host_arch_target(),
            crate::codegen::RawMode::HostVTable,
            b"",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 1);
        assert_eq!(outcome.stdout, b"");
    }

    #[test]
    fn tape_growth_past_the_initial_30k_works() {
        // 40,000 cells out forces one grow_tape call (30_000 -> 131072 by
        // the doubling policy: max(round64k(40001), round64k(60000))).
        let source = format!("{}+.", ">".repeat(40_000));
        let outcome = compile_and_run(
            &source,
            host_arch_target(),
            crate::codegen::RawMode::HostVTable,
            b"",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 0);
        assert_eq!(outcome.stdout, &[1]);
        assert!(outcome.tape.len() >= 40_001, "tape must have grown");
    }

    #[test]
    fn host_io_failure_returns_status_3() {
        let target = crate::target::Target::from_name(host_arch_target()).unwrap();
        let ops = bfc::optimize::optimize(bfc::parser::parse("+.+.+.").unwrap());
        let mut module =
            crate::codegen::emit(&ops, target, Some(crate::codegen::RawMode::HostVTable));
        let (bin, _) = crate::obj::raw::build(&mut module, target.arch);

        let mut host = HostCallbacks::new(30_000, b"");
        host.fail_putchar = Some(-1); // first putchar fails
        let vtable = host.vtable();
        let status = unsafe {
            invoke_entry(
                &bin,
                host.tape.as_mut_ptr(),
                host.tape.len(),
                &vtable as *const HostVTable,
            )
        }
        .expect("run");
        assert_eq!(status, 3, "host I/O failure must map to status 3");
        assert_eq!(host.stdout, b"", "failed output must not be recorded");
    }

    #[test]
    fn invoke_runs_payload_and_propagates_load_errors() {
        let target = crate::target::Target::from_name(host_arch_target()).unwrap();
        let ops = bfc::optimize::optimize(bfc::parser::parse("+.").unwrap());
        let mut module =
            crate::codegen::emit(&ops, target, Some(crate::codegen::RawMode::HostVTable));
        let (bin, _) = crate::obj::raw::build(&mut module, target.arch);
        let mut host = HostCallbacks::new(30_000, b"");
        let vtable = host.vtable();

        assert_eq!(
            unsafe { invoke(&bin, host.tape.as_mut_ptr(), host.tape.len(), &vtable) },
            Ok(0)
        );
        assert_eq!(host.stdout, &[1]);
        assert!(unsafe { invoke(&[], host.tape.as_mut_ptr(), host.tape.len(), &vtable) }.is_err());
        assert!(run_with_host(&[], 30_000, b"").is_err());
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    #[test]
    fn executable_mapping_errors_are_returned() {
        assert!(unsafe { map_writable(0) }.is_err());
        assert!(unsafe { make_executable(core::ptr::dangling_mut::<u8>(), 1) }.is_err());
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn executable_transition_errors_are_returned_by_invoke_entry() {
        unsafe fn fail_transition(_base: *mut u8, _len: usize) -> Result<(), String> {
            Err("injected executable transition failure".to_string())
        }

        #[cfg(target_arch = "x86_64")]
        let result = unsafe {
            invoke_entry_with(
                &[0xC3],
                core::ptr::null_mut(),
                0,
                core::ptr::null(),
                fail_transition,
            )
        };
        #[cfg(target_arch = "aarch64")]
        let result = unsafe {
            invoke_entry_with(
                &[0xC3],
                core::ptr::null_mut(),
                0,
                core::ptr::null(),
                fail_transition,
                clear_icache,
            )
        };
        assert_eq!(
            result,
            Err(LoadError::Mapping(
                "injected executable transition failure".to_string()
            ))
        );
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos", target_os = "windows"),
        target_arch = "aarch64"
    ))]
    #[test]
    fn instruction_cache_errors_are_returned_by_invoke_entry() {
        unsafe fn fail_cache_clear(_base: *mut u8, _len: usize) -> Result<(), String> {
            Err("injected instruction cache failure".to_string())
        }

        let result = unsafe {
            invoke_entry_with(
                &[0xC3],
                core::ptr::null_mut(),
                0,
                core::ptr::null(),
                make_executable,
                fail_cache_clear,
            )
        };
        assert_eq!(
            result,
            Err(LoadError::Mapping(
                "injected instruction cache failure".to_string()
            ))
        );
    }

    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    #[test]
    fn instruction_cache_flush_errors_are_returned() {
        let error = unsafe { flush_instruction_cache(core::ptr::null_mut(), core::ptr::null(), 0) }
            .unwrap_err();
        assert!(error.contains("FlushInstructionCache failed"));
    }

    #[test]
    fn freestanding_input_is_immediate_eof() {
        // `,` is immediate EOF in freestanding mode (cell stays 0), `+`
        // makes it 1, and `.` is a no-op — nothing is printed; the tape
        // carries the observable state.
        let outcome = compile_and_run(
            ",+.",
            host_arch_target(),
            crate::codegen::RawMode::Freestanding(crate::codegen::FreestandingConfig {
                io: crate::codegen::FreestandingIo::None,
                trap_on_error: false,
            }),
            b"ignored",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 0);
        assert_eq!(outcome.stdout, b"", "no-op output must not print");
        assert_eq!(outcome.tape[0], 1, "EOF then +: cell 0 holds 1");
    }

    #[test]
    fn freestanding_bounds_error_returns_status_2() {
        // Walking past tape_len with no host to grow: status 2.
        let source = format!("{}+", ">".repeat(40_000));
        let outcome = compile_and_run(
            &source,
            host_arch_target(),
            crate::codegen::RawMode::Freestanding(crate::codegen::FreestandingConfig {
                io: crate::codegen::FreestandingIo::None,
                trap_on_error: false,
            }),
            b"",
        )
        .expect("host arch must run");
        assert_eq!(outcome.status, 2);
    }
}
