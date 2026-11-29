// Debug helper: emit a raw-x86_64 module for a trivial program and dump
// the entry + first ops as hex + spans, so the runtime sequences can be
// hand-checked against the intended instruction stream.
use bfnative::codegen::{self, RawMode};
use bfnative::target::Target;

fn main() {
    let target = Target::from_name("raw-x86_64").unwrap();
    let source = "+.";
    let ops = bfc::optimize::optimize(bfc::parser::parse(source).unwrap());
    let module = codegen::emit(&ops, target, Some(RawMode::HostVTable));

    println!("== spans ==");
    for span in &module.spans {
        println!("{:06x}  {}", span.off, span.note);
    }
    println!("== code ({} bytes) ==", module.code.len());
    for (i, chunk) in module.code.chunks(16).enumerate() {
        let hex: Vec<String> = chunk.iter().map(|b| format!("{b:02x}")).collect();
        println!("{:06x}  {}", i * 16, hex.join(" "));
    }
    println!("== labels ==");
    for (i, off) in module.labels.iter().enumerate() {
        println!("label {i}: {off:#x}");
    }
}
