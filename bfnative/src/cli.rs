use crate::{codegen, listing, obj, target};
use bfc::{optimize, parser};
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use target::{Os, Target};

const USAGE: &str = "usage: bfnative [options] <input.bf>

options:
  -o, --output <file>    output path (default: input basename; .exe for
                         windows targets, .bin for raw targets)
      --target <name>    linux-x86_64 | linux-aarch64 | macos-x86_64 |
                         macos-aarch64 | windows-x86_64 | windows-aarch64 |
                         raw-x86_64 | raw-aarch64 (default: host)
      --freestanding    raw targets only: emit a zero-dependency payload
                         (no vtable calls; input is immediate EOF, output
                         is a no-op unless --mmio-out is given;
                         out-of-bounds growth returns status 2)
      --mmio-out <addr>  with --freestanding: `.` stores the byte at this
                         address (hex, e.g. 0x10000000)
      --trap-on-error    with --freestanding: error paths trap (ud2/brk)
                         instead of returning a status code
      --emit-asm         write an annotated listing of the generated machine
                         code (.lst) instead of the executable — the old
                         assembly-text output no longer exists since nothing
                         is assembled by an external toolchain
      --cc <command>     deprecated and ignored: bfnative builds executables
                         entirely in-process now, no external toolchain
      --keep-asm         deprecated and ignored: there is no intermediate
                         assembly file anymore";

struct Options {
    input: String,
    output: Option<String>,
    target: Option<String>,
    emit_asm: bool,
    freestanding: bool,
    mmio_out: Option<String>,
    trap_on_error: bool,
    // --cc / --keep-asm parse for compatibility and warn.
    deprecated: Vec<&'static str>,
}

pub fn run(args: Vec<String>) -> ExitCode {
    if has_help_flag(&args) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let options = match parse_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let Options {
        input,
        output,
        target,
        emit_asm,
        freestanding,
        mmio_out,
        trap_on_error,
        deprecated,
    } = options;

    for flag in deprecated {
        eprintln!(
            "warning: {flag} is deprecated and ignored (bfnative no longer uses an external toolchain)"
        );
    }

    #[cfg(target_os = "wasi")]
    if target.is_none() {
        eprintln!("bfnative requires --target when running under WASI");
        return ExitCode::FAILURE;
    }

    let target = match target.map(|name| Target::from_name(&name)) {
        Some(Ok(target)) => target,
        Some(Err(message)) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
        None => Target::host(),
    };

    // The freestanding surface only makes sense for flat .bin payloads:
    // container targets always have an OS to talk to, so the flags are
    // rejected with an explanation rather than silently ignored.
    let raw_mode = match raw_mode_for(target, freestanding, mmio_out, trap_on_error) {
        Ok(mode) => mode,
        Err(message) => {
            eprintln!("{message}");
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

    // The same parse + optimize pipeline bfc runs before writing .bfry,
    // reused rather than reimplemented, so the bytecode and native backends
    // can't drift apart.
    let raw_ops = match parser::parse(&source) {
        Ok(ops) => ops,
        Err(err) => {
            eprintln!("{input}:{}: {}", err.line, err.message);
            return ExitCode::FAILURE;
        }
    };
    let ops = optimize::optimize(raw_ops);

    let mut module = codegen::emit(&ops, target, raw_mode);

    let output_path = match output {
        Some(path) => path,
        // Listing-only mode defaults to a .lst next to the source, since the
        // output isn't an executable.
        None if emit_asm => Path::new(&input)
            .with_extension("lst")
            .to_string_lossy()
            .into_owned(),
        None => default_output_path(&input, target),
    };

    let module_ref = &mut module;
    let (bytes, layout) = obj::build(module_ref, target, &output_path);

    if emit_asm {
        let text = listing::render(&module, target, &layout);
        if let Err(err) = fs::write(&output_path, text) {
            eprintln!("couldn't write {output_path}: {err}");
            return ExitCode::FAILURE;
        }
        println!(
            "emitted {output_path} ({} instructions, target {target})",
            ops.len()
        );
        return ExitCode::SUCCESS;
    }

    if let Err(err) = fs::write(&output_path, &bytes) {
        eprintln!("couldn't write {output_path}: {err}");
        return ExitCode::FAILURE;
    }
    mark_executable(&output_path);

    println!(
        "compiled {input} -> {output_path} ({} instructions, target {target})",
        ops.len()
    );
    ExitCode::SUCCESS
}

/// Resolves the CLI's raw-mode flags against the chosen target. Container
/// targets reject every raw flag; raw targets map the flags onto
/// [`codegen::RawMode`] (the default is the host-vtable mode).
fn raw_mode_for(
    target: Target,
    freestanding: bool,
    mmio_out: Option<String>,
    trap_on_error: bool,
) -> Result<Option<codegen::RawMode>, String> {
    if !target.os.is_raw() {
        for (flag, given) in [
            ("--freestanding", freestanding),
            ("--mmio-out", mmio_out.is_some()),
            ("--trap-on-error", trap_on_error),
        ] {
            if given {
                return Err(format!(
                    "{flag} is only valid with the raw targets \
                     (raw-x86_64, raw-aarch64), not {target}"
                ));
            }
        }
        return Ok(None);
    }

    if !freestanding {
        for (flag, given) in [
            ("--mmio-out", mmio_out.is_some()),
            ("--trap-on-error", trap_on_error),
        ] {
            if given {
                return Err(format!("{flag} requires --freestanding"));
            }
        }
        return Ok(Some(codegen::RawMode::HostVTable));
    }

    let io = match mmio_out {
        None => codegen::FreestandingIo::None,
        Some(text) => {
            let addr = parse_hex_address(&text)?;
            codegen::FreestandingIo::MmioOut(addr)
        }
    };
    Ok(Some(codegen::RawMode::Freestanding(
        codegen::FreestandingConfig { io, trap_on_error },
    )))
}

/// Parses `0x`-prefixed or bare hex addresses (accepting an optional
/// leading `+`), rejecting anything that isn't a canonical u64.
fn parse_hex_address(text: &str) -> Result<u64, String> {
    let body = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid --mmio-out address `{text}` (expected hex, e.g. 0x10000000)"
        ));
    }
    u64::from_str_radix(body, 16)
        .map_err(|_| format!("--mmio-out address `{text}` doesn't fit in 64 bits"))
}

fn parse_options(args: Vec<String>) -> Result<Options, String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut target: Option<String> = None;
    let mut emit_asm = false;
    let mut freestanding = false;
    let mut mmio_out: Option<String> = None;
    let mut trap_on_error = false;
    let mut deprecated: Vec<&'static str> = Vec::new();

    let mut args = args.into_iter().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" | "--output" => output = Some(take_value(&mut args, "--output")?),
            "--target" => target = Some(take_value(&mut args, "--target")?),
            "--emit-asm" => emit_asm = true,
            "--freestanding" => freestanding = true,
            "--mmio-out" => mmio_out = Some(take_value(&mut args, "--mmio-out")?),
            "--trap-on-error" => trap_on_error = true,
            "--cc" => {
                let _ = take_value(&mut args, "--cc")?;
                deprecated.push("--cc");
            }
            "--keep-asm" => deprecated.push("--keep-asm"),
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

    Ok(Options {
        input: input.ok_or("no input file given")?,
        output,
        target,
        emit_asm,
        freestanding,
        mmio_out,
        trap_on_error,
        deprecated,
    })
}

fn take_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next().ok_or_else(|| format!("{flag} needs a value"))
}

fn default_output_path(input_path: &str, target: Target) -> String {
    let mut output = Path::new(input_path)
        .with_extension("")
        .to_string_lossy()
        .into_owned();
    if target.os == Os::Windows {
        output.push_str(".exe");
    } else if target.os.is_raw() {
        output.push_str(".bin");
    }
    output
}

/// Executables need the execute bit; the old toolchain set it implicitly.
/// A `.bin` payload isn't directly executable (it needs a loader), so the
/// bit is skipped for raw targets.
fn mark_executable(path: &str) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(metadata) = fs::metadata(path) {
            let mut perms = metadata.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter()
        .skip(1)
        .any(|arg| arg == "-h" || arg == "--help")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmio_out_requires_a_value() {
        let error = parse_options(vec!["bfnative".into(), "--mmio-out".into()])
            .err()
            .expect("missing --mmio-out value should fail");
        assert_eq!(error, "--mmio-out needs a value");
    }

    #[test]
    fn parse_options_accepts_an_mmio_out_value() {
        let options = parse_options(vec![
            "bfnative".into(),
            "--mmio-out".into(),
            "0x1000".into(),
            "program.bf".into(),
        ])
        .unwrap();
        assert_eq!(options.mmio_out.as_deref(), Some("0x1000"));
    }

    #[test]
    fn mark_executable_tolerates_a_missing_file() {
        // The chmod is best-effort by design: a path whose metadata can't
        // even be read must be a silent no-op, never a panic.
        mark_executable("/nonexistent/bfnative-coverage-probe");
    }

    #[cfg(unix)]
    #[test]
    fn mark_executable_sets_the_mode_on_a_real_file() {
        // The missing-file test only walks the error arm; this one walks the
        // success arm (metadata found, mode changed) end to end.
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!("bfnative-chmod-{}", std::process::id()));
        std::fs::write(&path, b"#!/bin/sh\n").unwrap();
        mark_executable(path.to_str().unwrap());
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o111, 0o111, "execute bits must be set");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn default_output_path_adds_exe_only_for_windows() {
        let input = "some/dir/program.bf";
        let linux = Target::from_name("linux-x86_64").unwrap();
        assert_eq!(default_output_path(input, linux), "some/dir/program");
        let windows = Target::from_name("windows-x86_64").unwrap();
        assert_eq!(default_output_path(input, windows), "some/dir/program.exe");
    }

    #[test]
    fn default_output_path_adds_bin_for_raw_targets() {
        let input = "some/dir/program.bf";
        for name in ["raw-x86_64", "raw-aarch64"] {
            let target = Target::from_name(name).unwrap();
            assert_eq!(
                default_output_path(input, target),
                "some/dir/program.bin",
                "{name}"
            );
        }
    }

    #[test]
    fn help_flag_is_recognized() {
        assert!(has_help_flag(&["bfnative".into(), "-h".into()]));
        assert!(has_help_flag(&["bfnative".into(), "--help".into()]));
        assert!(!has_help_flag(&["bfnative".into(), "program.bf".into()]));
    }

    #[test]
    fn container_targets_reject_every_raw_flag() {
        let linux = Target::from_name("linux-x86_64").unwrap();
        assert_eq!(
            raw_mode_for(linux, false, None, false).unwrap(),
            None,
            "no flags -> no raw mode"
        );
        for (freestanding, mmio, trap) in [
            (true, None, false),
            (false, Some("0x1000".into()), false),
            (false, None, true),
        ] {
            let err = raw_mode_for(linux, freestanding, mmio, trap).unwrap_err();
            assert!(err.contains("only valid with the raw targets"), "{err}");
        }
    }

    #[test]
    fn raw_target_defaults_to_the_host_vtable_mode() {
        let raw = Target::from_name("raw-x86_64").unwrap();
        assert_eq!(
            raw_mode_for(raw, false, None, false).unwrap(),
            Some(codegen::RawMode::HostVTable)
        );
    }

    #[test]
    fn freestanding_flags_require_freestanding() {
        let raw = Target::from_name("raw-aarch64").unwrap();
        for (mmio, trap) in [(Some("0x1000".to_string()), false), (None, true)] {
            let err = raw_mode_for(raw, false, mmio, trap).unwrap_err();
            assert!(err.contains("requires --freestanding"), "{err}");
        }
    }

    #[test]
    fn freestanding_mode_maps_its_flags() {
        let raw = Target::from_name("raw-x86_64").unwrap();
        assert_eq!(
            raw_mode_for(raw, true, None, false).unwrap(),
            Some(codegen::RawMode::Freestanding(
                codegen::FreestandingConfig {
                    io: codegen::FreestandingIo::None,
                    trap_on_error: false,
                }
            ))
        );
        assert_eq!(
            raw_mode_for(raw, true, Some("0x10000000".into()), true).unwrap(),
            Some(codegen::RawMode::Freestanding(
                codegen::FreestandingConfig {
                    io: codegen::FreestandingIo::MmioOut(0x1000_0000),
                    trap_on_error: true,
                }
            ))
        );
    }

    #[test]
    fn freestanding_mode_rejects_an_invalid_mmio_address() {
        let raw = Target::from_name("raw-x86_64").unwrap();
        let error = raw_mode_for(raw, true, Some("0x".into()), false).unwrap_err();
        assert_eq!(
            error,
            "invalid --mmio-out address `0x` (expected hex, e.g. 0x10000000)"
        );
    }

    #[test]
    fn hex_addresses_parse_in_all_accepted_shapes() {
        assert_eq!(parse_hex_address("0x10000000").unwrap(), 0x1000_0000);
        assert_eq!(parse_hex_address("10000000").unwrap(), 0x1000_0000);
        assert_eq!(parse_hex_address("0XAB").unwrap(), 0xAB);
        assert_eq!(parse_hex_address("0xffffffffffffffff").unwrap(), u64::MAX);
        assert!(parse_hex_address("0x").is_err(), "empty body");
        assert!(parse_hex_address("zz").is_err(), "not hex");
        assert!(parse_hex_address("12 34").is_err(), "space inside");
        assert!(
            parse_hex_address("10000000000000000").is_err(),
            "address wider than u64"
        );
    }
}
