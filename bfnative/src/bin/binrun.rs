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
    input: Box<dyn Read>,
    output: Box<dyn Write>,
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
        #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
        unsafe extern "sysv64" fn $name($($arg: $arg_type),*) -> $return_type $body

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        unsafe extern "C" fn $name($($arg: $arg_type),*) -> $return_type $body

        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "C" fn $name($($arg: $arg_type),*) -> $return_type $body
    };
}

define_raw_hook!(stream_putchar(ctx: *mut c_void, byte: u8) -> i32 {
    let host = unsafe { &mut *(ctx as *mut StreamHost) };
    if host.output.write_all(&[byte]).is_err() || host.output.flush().is_err() {
        return -1;
    }
    0
});

define_raw_hook!(stream_getchar(ctx: *mut c_void, out_byte: *mut u8) -> i32 {
    let host = unsafe { &mut *(ctx as *mut StreamHost) };
    let mut buf = [0u8; 1];
    match host.input.read(&mut buf) {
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
        input: Box::new(std::io::stdin()),
        output: Box::new(std::io::stdout()),
    });
    let vtable = host.vtable();
    let status =
        match unsafe { rawabi::invoke(&bin, host.tape.as_mut_ptr(), host.tape.len(), &vtable) } {
            Ok(status) => status,
            Err(error) => {
                eprintln!("couldn't execute payload: {error:?}");
                return ExitCode::FAILURE;
            }
        };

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::io;
    use std::rc::Rc;

    struct SharedWriter {
        bytes: Rc<RefCell<Vec<u8>>>,
        flush_count: Rc<Cell<usize>>,
    }

    impl Write for SharedWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.bytes.borrow_mut().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        #[inline(never)]
        fn flush(&mut self) -> io::Result<()> {
            self.flush_count.set(self.flush_count.get() + 1);
            Ok(())
        }
    }

    struct FailingWriter {
        fail_write: bool,
        fail_flush: bool,
    }

    impl Write for FailingWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.fail_write {
                Err(io::Error::other("write failed"))
            } else {
                Ok(bytes.len())
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.fail_flush {
                Err(io::Error::other("flush failed"))
            } else {
                Ok(())
            }
        }
    }

    struct FailingReader;

    impl Read for FailingReader {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("read failed"))
        }
    }

    fn host(input: impl Read + 'static, output: impl Write + 'static) -> Box<StreamHost> {
        Box::new(StreamHost {
            tape: vec![0; 30_000],
            input: Box::new(input),
            output: Box::new(output),
        })
    }

    #[test]
    fn stream_callbacks_handle_bytes_eof_and_io_errors() {
        let captured = Rc::new(RefCell::new(Vec::new()));
        let flush_count = Rc::new(Cell::new(0));
        let mut output_host = host(
            io::Cursor::new(Vec::<u8>::new()),
            SharedWriter {
                bytes: captured.clone(),
                flush_count: flush_count.clone(),
            },
        );
        let output_table = output_host.vtable();
        assert_eq!(unsafe { (output_table.putchar)(output_table.ctx, b'A') }, 0);
        assert_eq!(*captured.borrow(), b"A");
        assert_eq!(flush_count.get(), 1);

        let mut failed_write = host(
            io::Cursor::new(Vec::<u8>::new()),
            FailingWriter {
                fail_write: true,
                fail_flush: false,
            },
        );
        let table = failed_write.vtable();
        assert_eq!(unsafe { (table.putchar)(table.ctx, b'B') }, -1);

        let mut failed_flush = host(
            io::Cursor::new(Vec::<u8>::new()),
            FailingWriter {
                fail_write: false,
                fail_flush: true,
            },
        );
        let table = failed_flush.vtable();
        assert_eq!(unsafe { (table.putchar)(table.ctx, b'C') }, -1);

        let mut successful_flush = host(
            io::Cursor::new(Vec::<u8>::new()),
            FailingWriter {
                fail_write: false,
                fail_flush: false,
            },
        );
        let table = successful_flush.vtable();
        assert_eq!(unsafe { (table.putchar)(table.ctx, b'D') }, 0);

        let mut input_host = host(io::Cursor::new(b"Z".to_vec()), io::sink());
        let table = input_host.vtable();
        let mut byte = 0;
        assert_eq!(unsafe { (table.getchar)(table.ctx, &mut byte) }, 0);
        assert_eq!(byte, b'Z');
        assert_eq!(unsafe { (table.getchar)(table.ctx, &mut byte) }, 1);
        assert_eq!(byte, b'Z');

        let mut failed_read = host(FailingReader, io::sink());
        let table = failed_read.vtable();
        assert_eq!(unsafe { (table.getchar)(table.ctx, &mut byte) }, -1);
    }

    #[test]
    fn stream_growth_handles_resize_reuse_and_limit() {
        let mut host = host(io::empty(), io::sink());
        let table = host.vtable();
        let old_ptr = host.tape.as_mut_ptr();
        let mut new_ptr = core::ptr::null_mut();
        let mut new_len = 0;

        assert_eq!(
            unsafe {
                (table.grow_tape)(
                    table.ctx,
                    old_ptr,
                    host.tape.len(),
                    40_001,
                    &mut new_ptr,
                    &mut new_len,
                )
            },
            0
        );
        assert!(new_len >= 40_001);
        assert_eq!(new_ptr, host.tape.as_mut_ptr());

        host.tape.resize(131_072, 0);
        let old_ptr = host.tape.as_mut_ptr();
        assert_eq!(
            unsafe { (table.grow_tape)(table.ctx, old_ptr, 65_536, 1, &mut new_ptr, &mut new_len) },
            0
        );
        assert_eq!(new_len, 131_072);

        assert_eq!(
            unsafe {
                (table.grow_tape)(
                    table.ctx,
                    old_ptr,
                    65_536,
                    rawabi::HOST_TAPE_LIMIT + 1,
                    &mut new_ptr,
                    &mut new_len,
                )
            },
            2
        );
    }
}
