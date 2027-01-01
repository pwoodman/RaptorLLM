//! Invalid template input may fail to render. Panics, process termination,
//! runaway evaluation and loss of subsequent valid requests are failures.
use raptor_tok::{template::JinjaTemplate, ChatMessage};
use std::{
    process::Command,
    time::{Duration, Instant},
};

fn apply(source: &str) -> Result<String, String> {
    let chat = [ChatMessage {
        content: "healthy".to_owned(),
        role: "user".to_owned(),
        ..ChatMessage::default()
    }];
    JinjaTemplate::new(source, "BEGIN", "END")?.render(&chat, true, false)
}

fn check(source: &str) {
    let _outcome = apply(source);
    assert_eq!(apply("{{ messages[0].content }}").as_deref(), Ok("\u{e000}healthy\u{e001}"));
}

fn expressions() {
    for (prefix, suffix) in [("[", "]"), ("(", ")"), ("not ", ""), ("-", ""), ("", "+2"), ("", "|trim")] {
        let expr = format!("{}42{}", prefix.repeat(100_000), suffix.repeat(100_000));
        check(&format!("{{{{ {expr} }}}}"));
    }
    let branch = "{% if 1 %}".repeat(100_000) + "x" + &"{% endif %}".repeat(100_000);
    check(&branch);
}

fn evaluation() {
    for source in [
        "{{ messages[0].role * 99999999999 }}",
        "{{ messages[0] | tojson(indent=99999999999) }}",
        "{% macro repeat() %}{{ repeat() }}{% endmacro %}{{ repeat() }}",
        "{% macro rows() %}{% for row in messages %}{% if row %}{{ rows() | trim }}{% endif %}{% endfor %}{% endmacro %}{{ rows() }}",
        "{% for msg in messages recursive %}{{ loop(messages) }}{% endfor %}",
        "{{ strftime_now('%Q') }}{{ strftime_now('%') }}",
    ] {
        check(source);
    }
    let nested = "{% for item in range(100000) %}".repeat(3) + "!" + &"{% endfor %}".repeat(3);
    check(&nested);
}

fn containers() {
    let setup = "{% set bag = namespace(items=messages) %}{% for k in range(90000) %}{% set bag.items = [bag.items] %}{% endfor %}";
    for output in ["", "{{ bag.items }}", "{{ bag.items | tojson }}"] {
        check(&format!("{setup}{output}"));
    }
}

#[test]
fn hostile_templates_do_not_crash() {
    const MODE: &str = "RAPTOR_TEMPLATE_TEST_PHASE";
    let phases: [(&str, fn()); 3] = [("parse", expressions), ("render", evaluation), ("drop", containers)];
    if let Ok(selected) = std::env::var(MODE) {
        let (_, run) = phases.into_iter().find(|(name, _)| *name == selected).expect("unknown phase");
        return run();
    }
    for (phase, _) in phases {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hostile_templates_do_not_crash", "--nocapture"])
            .env(MODE, phase)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "{phase} failed with {status}");
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("template {phase} exceeded the time budget");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
