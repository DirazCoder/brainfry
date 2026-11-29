//! `binrun` — load and execute a raw `.bin` payload from `bfnative
//! --target raw-*` in memory, with a `HostVTable` wired to this process's
//! real stdin/stdout.
//!
//! Exit-status mapping (the payload contract turned into process exits):
//!
//! ```text
//! payload status   binrun exit   stderr
//!       0               0          —
//!       1               1          runtime error: pointer moved left of cell 0
//!       2               1          runtime error: tape limit exceeded (1073741824 bytes)
//!       3               1          runtime error: I/O error
//! ```
//!
//! Statuses 1/2/3 become bfrun's exact stderr wording and exit 1 so the
//! differential harness can compare `.bin` runs against bfrun
//! byte-for-byte; `--print-status` bypasses the mapping and prints the raw
//! status code for ABI-focused testing.
//!
//! The host owns the tape `Vec` for the whole run (the payload only ever
//! sees raw pointers), so growth is a plain `resize` — no ownership
//! transfer, no `from_raw_parts` games.

use bfnative::rawabi::{self, HostVTable};
use core::ffi::c_void;
use std::io::{Read, Write};
use std::process::ExitCode;

const USAGE: &str = "usage: binrun [--print-status] <program.bin>

Loads a raw bfnative .bin payload and runs it in memory:
  stdin is fed to getchar (EOF leaves the cell untouched), stdout receives
  every putchar, and the tape grows from 30,000 cells to at most 1 GiB
  with the same doubling policy as the native executables.
  Payload statuses map to bfrun-compatible exits: 0 -> 0; 1/2/3 -> exit 1
  with bfrun's stderr wording. --print-status prints the raw status code
  instead, for ABI-focused testing.";

/// Everything the streaming host owns: the tape (a plain Vec the payload
/// borrows as raw pointers) and the process streams.
struct StreamHost {
    tape: Vec<u8>,
}

impl StreamHost {
    fn vtable(self: &mut Box<Self>) -> HostVTable {
        HostVTable {
            ctx: self.as_mut() as *mut StreamHost as *mut c_void,
            putchar: stream_putchar,
            getchar: stream_getchar,
            grow_tape: stream_grow,
        }
    }
}

macro_rules! define_raw_hook {
    ($name:ident($($arg:ident: $arg_type:ty),*) -> $return_type:ty $body:block) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "sysv64" fn $name($($arg: $arg_type),*) -> $return_type $body

        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "C" fn $name($($arg: $arg_type),*) -> $return_type $body
    };
}

define_raw_hook!(stream_putchar(_ctx: *mut c_void, byte: u8) -> i32 {
    let mut out = std::io::stdout().lock();
    if out.write_all(&[byte]).is_err() || out.flush().is_err() {
        return -1;
    }
    0
});

define_raw_hook!(stream_getchar(_ctx: *mut c_void, out_byte: *mut u8) -> i32 {
    let mut buf = [0u8; 1];
    match std::io::stdin().lock().read(&mut buf) {
        Ok(0) => 1,
        Ok(_) => {
            unsafe { *out_byte = buf[0] };
            0
        }
        Err(_) => -1,
    }
});

define_raw_hook!(
    stream_grow(
        ctx: *mut c_void,
        old_ptr: *mut u8,
        old_len: usize,
        min_needed_len: usize,
        out_new_ptr: *mut *mut u8,
        out_new_len: *mut usize
    ) -> i32 {
        let host = unsafe { &mut *(ctx as *mut StreamHost) };
        debug_assert_eq!(
            old_ptr as *const u8,
            host.tape.as_ptr(),
            "tape pointer drifted"
        );
        let gran = rawabi::HOST_TAPE_GRAN;
        let limit = rawabi::HOST_TAPE_LIMIT;
        let round = |v: usize| (v + gran - 1) & !(gran - 1);
        let target = round(min_needed_len).max(round(2 * old_len)).min(limit);
        if target < min_needed_len {
            return 2;
        }
        if host.tape.len() < target {
            host.tape.resize(target, 0);
        }
        unsafe {
            *out_new_ptr = host.tape.as_mut_ptr();
            *out_new_len = host.tape.len();
        }
        0
    }
);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let print_status = args.iter().any(|a| a == "--print-status");
    let Some(input) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("no input file given\n\n{USAGE}");
        return ExitCode::FAILURE;
    };
    let bin = match std::fs::read(input) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("couldn't read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut host: Box<StreamHost> = Box::new(StreamHost {
        tape: vec![0; 30_000],
    });
    let vtable = host.vtable();
    let status = unsafe { rawabi::invoke(&bin, host.tape.as_mut_ptr(), host.tape.len(), &vtable) };

    if print_status {
        println!("{status}");
        return ExitCode::SUCCESS;
    }
    match status {
        0 => ExitCode::SUCCESS,
        1 => {
            eprintln!("runtime error: pointer moved left of cell 0");
            ExitCode::FAILURE
        }
        2 => {
            eprintln!("runtime error: tape limit exceeded (1073741824 bytes)");
            ExitCode::FAILURE
        }
        3 => {
            eprintln!("runtime error: I/O error");
            ExitCode::FAILURE
        }
        other => {
            eprintln!("runtime error: unexpected payload status {other}");
            ExitCode::FAILURE
        }
    }
}
