//! Synthetic templates exercise each prompt contract without embedding a model's tokenizer configuration.
use raptor_tok::template::{render_resolved, resolve_template};
use raptor_tok::{ChatMessage, TemplateFamily};

fn conv(system: bool) -> Vec<ChatMessage> {
    let mut v = Vec::new();
    if system {
        v.push(ChatMessage {
            role: "system".into(),
            content: "SYSMSG".into(),
            ..Default::default()
        });
    }
    for (r, c) in [("user", "FIRSTQ"), ("assistant", "FIRSTA"), ("user", "SECONDQ")] {
        v.push(ChatMessage {
            role: r.into(),
            content: c.into(),
            ..Default::default()
        });
    }
    v
}

const STRICT_TURNS: &str = r#"
    {%- if messages[0].role == 'system' %}{{ raise_exception('expected a conversation') }}{% endif -%}
    {{ bos_token }}
    {%- for item in messages -%}
        <start_of_turn>{{ 'model' if item.role == 'assistant' else item.role }}{{ '\n' }}{{ item.content }}<end_of_turn>
    {%- endfor -%}
    {%- if add_generation_prompt %}<start_of_turn>model{{ '\n' }}{% endif -%}
"#;

const PREFIX_TURNS: &str = r#"
    {{- bos_token -}}
    {%- set preface = namespace(text='') -%}
    {%- for part in messages -%}
        {%- if part.role == 'system' -%}
            {%- set preface.text = part.content ~ '\n\n' -%}
        {%- else -%}
            <start_of_turn>{{ 'user' if part.role == 'user' else 'model' }}{{ '\n' }}{{ preface.text }}{{ part.content }}<end_of_turn>
            {%- set preface.text = '' -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if add_generation_prompt %}<start_of_turn>model{{ '\n' }}{% endif -%}
"#;

const ROLE_LINES: &str = r#"
    {%- set marker = {'user':'<|user|>', 'system':'<|system|>', 'assistant':'<|assistant|>'} -%}
    {%- for row in messages %}{{ marker[row.role] ~ '\n' ~ row.content ~ '<|end|>\n' }}{% endfor -%}
    {%- if add_generation_prompt %}{{ marker.assistant ~ '\n' }}{% endif -%}
"#;

const LAST_QUESTION: &str = r#"
    {{- bos_token -}}
    {%- for entry in messages -%}
        {%- if entry.role == 'user' -%}
            [INST]
            {%- if loop.last and messages[0].role == 'system' %}{{ messages[0].content ~ '\n\n' }}{% endif -%}
            {{ entry.content }}[/INST]
        {%- elif entry.role == 'assistant' -%}
            {{ entry.content }}{{ eos_token }}
        {%- endif -%}
    {%- endfor -%}
"#;

const ROLE_TAGS: &str = r#"
    {%- macro tag(identity) -%}<|{{ identity }}|>{%- endmacro -%}
    {%- for entry in messages -%}{{ tag(entry.role) }}{{ entry.content }}{%- endfor -%}
    {%- if add_generation_prompt %}{{ tag('assistant') }}{% endif -%}
"#;

const THINKING: &str = r#"
    {{- bos_token -}}
    {%- for item in messages -%}
        <｜{{ item.role | capitalize }}｜>{{ item.content }}
        {%- if item.role == 'assistant' %}{{ eos_token }}{% endif -%}
    {%- endfor -%}
    {%- if add_generation_prompt -%}
        <｜Assistant｜>{% if enable_thinking %}{{ '<think>\n' }}{% endif %}
    {%- endif -%}
"#;

fn render(src: &str, bos: &str, eos: &str, add_bos: bool) -> (TemplateFamily, String) {
    let (fam, j) = resolve_template(Some(src), bos, eos, add_bos);
    let out = render_resolved(fam, j.as_deref(), &conv(true), true, true);
    (fam, out.replace(['\u{E000}', '\u{E001}'], ""))
}

fn in_order(out: &str) {
    let pos: Vec<_> = ["SYSMSG", "FIRSTQ", "FIRSTA", "SECONDQ"]
        .iter()
        .map(|k| out.find(k).unwrap_or_else(|| panic!("{k} missing in {out}")))
        .collect();
    assert!(pos.windows(2).all(|w| w[0] < w[1]), "{out}");
}

#[test]
fn gemma2_folds_system() {
    let (fam, out) = render(STRICT_TURNS, "<bos>", "<eos>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.starts_with("<start_of_turn>user\nSYSMSG"), "{out}");
    assert!(out.contains("SYSMSG\n\nFIRSTQ<end_of_turn>"), "{out}");
    assert!(out.ends_with("<start_of_turn>model\n"), "{out}");
}

#[test]
fn gemma3() {
    let (fam, out) = render(PREFIX_TURNS, "<bos>", "<eos>", false);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.starts_with("<bos><start_of_turn>user\nSYSMSG"), "{out}");
    assert_eq!(out.matches("SYSMSG").count(), 1);
}

#[test]
fn phi3() {
    let (fam, out) = render(ROLE_LINES, "<s>", "<|endoftext|>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.ends_with("<|assistant|>\n"), "{out}");
}

#[test]
fn mistral_v03() {
    let (fam, out) = render(LAST_QUESTION, "<s>", "</s>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    // Mistral v0.3 puts the system message in front of the last user turn, not first.
    assert!(
        out.find("FIRSTQ") < out.find("FIRSTA") && out.find("FIRSTA") < out.find("SYSMSG") && out.find("SYSMSG") < out.find("SECONDQ"),
        "{out}"
    );
    assert!(out.contains("[INST]") && out.contains("[/INST]"), "{out}");
    assert!(out.contains("FIRSTA</s>[INST]SYSMSG\n\nSECONDQ[/INST]"), "{out}");
}

#[test]
fn glm4() {
    let (fam, out) = render(ROLE_TAGS, "", "<|endoftext|>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.ends_with("<|assistant|>"), "{out}");
}

#[test]
fn deepseek_r1_distill() {
    let (fam, out) = render(THINKING, "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.contains("<｜User｜>") && out.ends_with("<｜Assistant｜><think>\n"), "{out}");
}

#[test]
fn llama3_stays_builtin() {
    let (fam, prompt) = render("<|start_header_id|>{{ messages[0].role }}", "<|begin_of_text|>", "<|eot_id|>", true);
    assert_eq!(fam, TemplateFamily::Llama3);
    in_order(&prompt);
}

#[test]
fn jinja_without_system_or_generation_prompt() {
    for src in [STRICT_TURNS, PREFIX_TURNS, ROLE_LINES, LAST_QUESTION, ROLE_TAGS, THINKING] {
        let (family, template) = resolve_template(Some(src), "BOS", "EOS", false);
        assert_eq!(family, TemplateFamily::Jinja);
        let template = template.unwrap();
        let history = template.render(&conv(false), false, false).unwrap();
        assert!(!history.contains("SYSMSG"));
        for marker in ["FIRSTQ", "FIRSTA", "SECONDQ"] {
            assert_eq!(history.matches(marker).count(), 1, "{history}");
        }
        let with_prompt = template.render(&conv(false), true, false).unwrap();
        assert!(!with_prompt.contains("<think>"), "{with_prompt}");
        assert!(with_prompt.starts_with(&history), "{with_prompt}");
    }
}
