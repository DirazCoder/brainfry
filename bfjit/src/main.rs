//! `bfjit` — just-in-time Brainfuck compiler.
//!
//! Pipeline: shared parser → shared optimizer → the same per-architecture
//! machine-code emitter `bfnative` uses (`x86_64` / `aarch64`, included
//! directly from `bfnative`'s source so the two can never drift) → fixups
//! resolved against an in-memory layout → bytes copied into an anonymous
//! W^X mapping → jump into the entry stub. No file is ever written, and
//! none of `bfnative`'s container writers (ELF/Mach-O/PE) are involved —
//! the executable *is* the mapping.
//!
//! The generated module is exactly what `bfnative` would put in a binary
//! for this host: entry stub (tape reservation, first commit), program
//! body, exit path, grow routine, error paths. Entering it at code byte 0
//! and letting it terminate the process is the same execution model a
//! loaded `bfnative` executable has — which is why `bfjit`'s output is
//! byte-for-byte identical to `bfnative`'s by construction.
//!
//! Only the *host* can be JIT-compiled: the codegen backend is selected by
//! the detected host OS/arch pair, and asking for anything else is an
//! error (cross-target compilation is `bfnative`'s job, since its output
//! is a file that can be carried to another machine — a JIT's output
//! cannot).

// coverage(off) is used by exec and host only for coverage runs.
#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

mod exec;
mod host;
mod patch;

use bfc::{optimize, parser};
use bfnative::{codegen, target};
use std::env;
use std::fs;
use std::process::ExitCode;

use target::Target;

// LLVM profiling runtime entry point, present only in coverage builds
// (`cargo-llvm-cov` sets `cfg(coverage)`; plain `cargo build`/`cargo test`
// compile this away to nothing).
//
// The JIT-generated entry stub terminates the process with a raw
// `exit_group` syscall (Linux) or `_exit`/`ExitProcess` (macOS/Windows) —
// none of which run the atexit hooks the profiling runtime relies on to
// flush its counters. Without an explicit dump, every *successful* JIT run
// would be recorded as if none of bfjit's own code had executed. Calling
// this right before the jump preserves coverage data through the one exit
// path that otherwise loses it, and is a no-op in normal builds.
#[cfg(coverage)]
unsafe extern "C" {
    fn __llvm_profile_write_file() -> i32;
}

const USAGE: &str = "usage: bfjit <input.bf>

Compiles the program to machine code in memory (the host platform's
architecture, detected at runtime — no cross-target JIT) and runs it
immediately: stdin in, stdout out, no output file. The generated code
handles its own tape growth, I/O, and exit, exactly like a bfnative-built
executable.";

fn main() -> ExitCode {
    run(env::args().collect())
}

fn run(args: Vec<String>) -> ExitCode {
    if has_help_flag(&args) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let input = match parse_args(args) {
        Ok(input) => input,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let source = match fs::read_to_string(&input) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("couldn't read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Same front end as bfc/bfnative: parse, then optimize. The JIT is
    // supposed to be fast — this is the one place where running the
    // optimizer is the whole point.
    let raw_ops = match parse_source(&input, &source) {
        Ok(ops) => ops,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    let ops = optimize::optimize(raw_ops);

    // Host-only JIT: the codegen backend must match the machine this
    // process is running on, or the generated code would be for the wrong
    // CPU. Target::host() derives from the same cfg!s the binary was
    // compiled for, so this can't mismatch in practice — it's the explicit
    // statement of "the host, detected at runtime".
    let target = Target::host();

    // One module: entry + body + exits + runtime routines, with fixups
    // for everything whose address wasn't known during emission.
    let module = codegen::emit_container(&ops, target);

    let got_slots = host::got_slots(target.os);
    launch(prepare_image(
        module,
        &got_slots,
        exec::JitRegion::alloc,
        exec::JitRegion::make_executable,
    ))
}

// coverage(off): coverage is counted per binary, and no single one can take
// both arms. `Ok` ends the process, and `Err` needs the OS to refuse memory,
// which the real binary can't be made to hit reliably.
#[cfg_attr(coverage_nightly, coverage(off))]
fn launch(prepared: Result<ReadyRegion, ExitCode>) -> ExitCode {
    match prepared {
        Ok(ready) => unsafe { jump(ready) },
        Err(status) => status,
    }
}

type AllocFn = unsafe fn(usize) -> Result<exec::JitRegion, String>;
type ProtectFn = unsafe fn(&exec::JitRegion) -> Result<(), String>;

/// Everything `run` does after codegen and before the final, irreversible
/// jump into generated code: map the image, resolve fixups against the
/// real address, copy the bytes in, and flip the region to read+execute.
///
/// Split out of `run`, with the OS calls passed in, so the three fallible
/// steps (`alloc`, `patch`, `make_executable`) can be driven into their
/// `Err` arms from a test:
/// `run` itself can't be, because its only path past them ends in
/// `JitRegion::enter`, which never returns and terminates the process via
/// a raw exit syscall — a test that reached that line would kill the test
/// binary, not record a pass. `tests/e2e.rs` covers the happy path end to
/// end in its own process for that reason; this function covers the error
/// arms, which happy-path runs never take.
fn prepare_image(
    mut module: codegen::Module,
    got_slots: &[usize],
    alloc: AllocFn,
    make_executable: ProtectFn,
) -> Result<ReadyRegion, ExitCode> {
    // ---- layout the JIT image inside one region ----
    // code at offset 0 (entry stub first), rodata 16-aligned after it,
    // GOT/IAT (macOS/Windows only) 16-aligned after that. 16-alignment
    // satisfies every constraint in the patcher (ARM64 ADRP+LDR wants
    // 8-byte-aligned slots; 16 covers it).
    let got_count = got_slots.len();
    let image_layout = image_layout(module.code.len(), module.rodata.len(), got_count);

    // Map first (writable, non-executable), then resolve fixups against
    // the region's real address, then copy.
    let region = unsafe { alloc(image_layout.total) }.map_err(alloc_failure)?;

    let layout = patch::Layout {
        code_vaddr: region.base as u64,
        rodata_vaddr: region.base as u64 + image_layout.rodata_off as u64,
        got_vaddr: image_layout
            .got_off
            .map_or(0, |off| region.base as u64 + off as u64),
    };

    patch::patch(&mut module, &layout).map_err(patch_failure)?;

    unsafe {
        // Writable phase: code, read-only data, and the "dynamic link"
        // table all go in before the W^X flip.
        region.write_bytes(0, &module.code);
        region.write_bytes(image_layout.rodata_off, &module.rodata);
        for (offset, function) in got_writes(image_layout.got_off, got_slots) {
            region.write_u64(offset, function);
        }

        executable_status(make_executable(&region))?;
    }

    Ok(ReadyRegion { region })
}

/// A region that has passed through [`prepare_image`] and is in its final,
/// read+execute state: the only thing left to do with it is jump in, which
/// is exactly what [`jump`] does and the only thing its private field lets
/// a caller outside this module do.
struct ReadyRegion {
    region: exec::JitRegion,
}

/// The one-line irreversible tail of `run`'s happy path: flush coverage
/// counters (the generated entry never returns through normal control
/// flow, so nothing after this would otherwise get the chance) and jump.
/// Kept separate from `prepare_image` so that function can return
/// normally — and be tested — right up until this point.
unsafe fn jump(ready: ReadyRegion) -> ! {
    // Flush coverage counters (see the extern block above) before the
    // jump: the generated entry never returns and exits the process via
    // a path that skips the profile writer.
    #[cfg(coverage)]
    {
        // Safety: this FFI function is only linked in coverage builds
        // (where the profiling runtime that defines it is linked too)
        // and takes no arguments and touches no Rust state.
        unsafe {
            __llvm_profile_write_file();
        }
    }

    // Jump. The generated entry never returns — it runs the program and
    // exits the process with the program's own exit status and I/O, so
    // nothing after this line executes.
    unsafe { ready.region.enter() }
}

fn parse_source(input: &str, source: &str) -> Result<Vec<bfformat::Op>, String> {
    parser::parse(source).map_err(|err| format!("{input}:{}: {}", err.line, err.message))
}

fn got_writes<'a>(
    got_off: Option<usize>,
    got_slots: &'a [usize],
) -> impl Iterator<Item = (usize, u64)> + 'a {
    got_off.into_iter().flat_map(move |got_off| {
        got_slots
            .iter()
            .enumerate()
            .map(move |(i, function)| (got_off + 8 * i, *function as u64))
    })
}

fn executable_status(result: Result<(), String>) -> Result<(), ExitCode> {
    result.map_err(|message| {
        eprintln!("bfjit: {message}");
        ExitCode::FAILURE
    })
}

/// Reports a `JitRegion::alloc` failure (out-of-memory, or any other OS
/// refusal to map the image) and turns it into the CLI's exit status.
/// Pulled out of `run()`'s match arm so the message-formatting and
/// `FAILURE` mapping can be driven directly from a test, the same way
/// `executable_status` already is for the W^X flip.
fn alloc_failure(message: String) -> ExitCode {
    eprintln!("bfjit: {message}");
    ExitCode::FAILURE
}

/// Reports a `patch::patch` failure (an unbound label or an out-of-range
/// fixup — always a codegen bug, never user input) the same way.
fn patch_failure(message: String) -> ExitCode {
    eprintln!("bfjit: {message}");
    ExitCode::FAILURE
}

#[derive(Debug, PartialEq, Eq)]
struct ImageLayout {
    rodata_off: usize,
    got_off: Option<usize>,
    total: usize,
}

fn image_layout(code_len: usize, rodata_len: usize, got_count: usize) -> ImageLayout {
    let rodata_off = align_up(code_len, 16);
    let rodata_end = rodata_off + rodata_len;
    let got_off = (got_count > 0).then(|| align_up(rodata_end, 16));
    let total = got_off.map_or(rodata_end, |off| off + 8 * got_count);

    ImageLayout {
        rodata_off,
        got_off,
        total,
    }
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter()
        .skip(1)
        .any(|arg| arg == "-h" || arg == "--help")
}

/// Accepts exactly one input path. `--target` (and anything else that
/// looks like a flag) is rejected with a message that says plainly that
/// the JIT is host-only, so nobody reaches for cross-target JIT by
/// accident.
fn parse_args(args: Vec<String>) -> Result<String, String> {
    let mut input: Option<String> = None;

    for arg in args.into_iter().skip(1) {
        match arg.as_str() {
            "--target" | "-t" => {
                return Err(format!(
                    "bfjit JIT-compiles only for the host it runs on \
                     (detected at runtime: {}); cross-target compilation is \
                     bfnative's job",
                    Target::host()
                ));
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            other => {
                if input.is_some() {
                    return Err("more than one input file given".to_string());
                }
                input = Some(other.to_string());
            }
        }
    }

    input.ok_or_else(|| "no input file given".to_string())
}

fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_reports_a_directory_as_an_unreadable_input() {
        let directory = env::current_dir().unwrap();
        let status = run(vec![
            "bfjit".to_string(),
            directory.to_string_lossy().into_owned(),
        ]);
        assert_eq!(status, ExitCode::FAILURE);
    }

    #[test]
    fn parse_source_reports_the_input_and_location_for_invalid_programs() {
        let err = parse_source("broken.bf", "]").unwrap_err();
        assert!(err.starts_with("broken.bf:1:"), "{err}");
    }

    #[test]
    fn got_writes_only_produces_slots_when_the_image_has_a_got() {
        let functions = [0x1234, 0x5678];
        assert_eq!(got_writes(None, &functions).collect::<Vec<_>>(), []);
        assert_eq!(
            got_writes(Some(0x1000), &functions).collect::<Vec<_>>(),
            [(0x1000, 0x1234), (0x1008, 0x5678)]
        );
    }

    #[test]
    fn prepare_image_reports_a_patch_failure_as_a_cli_failure() {
        // Same recipe patch.rs's own unbound_label_is_reported uses: a
        // fixup pointing at label 0, left unbound (u32::MAX). codegen::emit
        // never produces one of these itself — it's how patch::patch's own
        // error arm is reached in a unit test — so building the Module by
        // hand here is the right thing, not a shortcut around it.
        let mut e = codegen::Emitter::new(1);
        e.x86_rel32(codegen::PatchTarget::Label(0));
        let module = codegen::Module {
            code: e.code,
            labels: e.labels, // label 0 left unbound (u32::MAX)
            fixups: e.fixups,
            rodata: e.rodata,
            spans: e.spans,
        };
        let status = prepare_image(
            module,
            &[],
            exec::JitRegion::alloc,
            exec::JitRegion::make_executable,
        );
        assert_eq!(status.err(), Some(ExitCode::FAILURE));
    }

    unsafe fn refuse_alloc(_: usize) -> Result<exec::JitRegion, String> {
        Err("out of memory".to_string())
    }

    unsafe fn refuse_protect(_: &exec::JitRegion) -> Result<(), String> {
        Err("protection denied".to_string())
    }

    #[test]
    fn prepare_image_handles_each_os_call_outcome() {
        fn prepare(alloc: AllocFn, protect: ProtectFn) -> Option<ExitCode> {
            let target = Target::host();
            // Fake slot values are fine because the image is never executed.
            // At least one slot exercises the table writes on Linux too.
            let slot_count = codegen::external_symbols(target.os).len().max(1);
            let module = codegen::emit_container(&[], target);
            prepare_image(module, &vec![1; slot_count], alloc, protect).err()
        }
        let alloc: AllocFn = exec::JitRegion::alloc;
        let protect: ProtectFn = exec::JitRegion::make_executable;

        assert_eq!(prepare(alloc, protect), None);
        assert_eq!(prepare(refuse_alloc, protect), Some(ExitCode::FAILURE));
        assert_eq!(prepare(alloc, refuse_protect), Some(ExitCode::FAILURE));
    }

    #[test]
    fn executable_protection_errors_become_cli_failures() {
        assert_eq!(
            executable_status(Err("protection denied".to_string())),
            Err(ExitCode::FAILURE)
        );
        assert_eq!(executable_status(Ok(())), Ok(()));
    }

    #[test]
    fn alloc_failure_is_reported_as_a_cli_failure() {
        assert_eq!(
            alloc_failure("out of memory".to_string()),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn patch_failure_is_reported_as_a_cli_failure() {
        assert_eq!(
            patch_failure("fixup references unbound label 3".to_string()),
            ExitCode::FAILURE
        );
    }

    /// Runs parse_args over a synthetic argv (program name first).
    fn parsed(args: &[&str]) -> Result<String, String> {
        parse_args(args.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn parse_args_accepts_exactly_one_input() {
        assert_eq!(parsed(&["bfjit", "prog.bf"]).as_deref(), Ok("prog.bf"));
    }

    #[test]
    fn parse_args_rejects_missing_input() {
        let err = parsed(&["bfjit"]).unwrap_err();
        assert!(err.contains("no input file given"), "{err}");
    }

    #[test]
    fn parse_args_rejects_a_second_input() {
        let err = parsed(&["bfjit", "a.bf", "b.bf"]).unwrap_err();
        assert!(err.contains("more than one input file"), "{err}");
    }

    #[test]
    fn parse_args_rejects_unknown_options() {
        let err = parsed(&["bfjit", "--wat", "a.bf"]).unwrap_err();
        assert!(err.contains("unknown option: --wat"), "{err}");
    }

    #[test]
    fn parse_args_names_the_host_when_target_is_requested() {
        // The whole point of this message: steer cross-target requests at
        // bfnative instead of failing cryptically inside the JIT.
        let err = parsed(&["bfjit", "--target"]).unwrap_err();
        assert!(err.contains("host"), "{err}");
        assert!(err.contains("bfnative"), "{err}");
        // The short form is rejected the same way.
        let err = parsed(&["bfjit", "-t", "a.bf"]).unwrap_err();
        assert!(err.contains("host"), "{err}");
    }

    #[test]
    fn align_up_rounds_up_and_passes_exact_values_through() {
        assert_eq!(align_up(0, 16), 0);
        assert_eq!(align_up(1, 16), 16);
        assert_eq!(align_up(16, 16), 16);
        assert_eq!(align_up(17, 16), 32);
        assert_eq!(align_up(33, 16), 48);
    }

    #[test]
    fn help_flag_is_recognized_after_the_program_name() {
        assert!(has_help_flag(&["bfjit".to_string(), "--help".to_string()]));
        assert!(has_help_flag(&["bfjit".to_string(), "-h".to_string()]));
        assert!(!has_help_flag(&["--help".to_string()]));
        assert!(!has_help_flag(&[
            "bfjit".to_string(),
            "program.bf".to_string()
        ]));
    }

    #[test]
    fn image_layout_handles_images_with_and_without_got_slots() {
        assert_eq!(
            image_layout(101, 3, 0),
            ImageLayout {
                rodata_off: 112,
                got_off: None,
                total: 115,
            }
        );
        assert_eq!(
            image_layout(101, 3, 2),
            ImageLayout {
                rodata_off: 112,
                got_off: Some(128),
                total: 144,
            }
        );
    }
}
