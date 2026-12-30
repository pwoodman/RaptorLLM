//! OpenCode Read excerpts for the opt-in verified lookup trial.
use serde_json::Value;
use std::sync::Arc;

const MESSAGE_WINDOW: usize = 128;
const MAX_SOURCES: usize = 4;
const MAX_SOURCE_BYTES: usize = 64 * 1024;

fn excerpt(content: &str) -> Option<Arc<str>> {
    if content.len() > MAX_SOURCE_BYTES {
        return None;
    }
    let (header, body) = content.split_once('\n')?;
    let (file, range) = header.trim_end_matches('\r').strip_prefix("Read file ")?.rsplit_once(", lines ")?;
    let (first, last) = range.split_once('-')?;
    let first = first.parse::<usize>().ok()?;
    let last = last.parse::<usize>().ok()?;
    if file.is_empty() || first == 0 || last < first {
        return None;
    }
    let mut numbered = body.lines();
    let mut source = String::with_capacity(body.len());
    for expected in first..=last {
        let (number, text) = numbered.next()?.trim_end_matches('\r').split_once(':')?;
        if number.parse::<usize>().ok()? != expected {
            return None;
        }
        if !text.is_empty() {
            source.push_str(text.strip_prefix(' ')?);
        }
        source.push('\n');
    }
    numbered.next().is_none().then(|| Arc::from(source))
}

pub(super) fn sources(messages: &[Value]) -> Vec<Arc<str>> {
    let messages = &messages[messages.len().saturating_sub(MESSAGE_WINDOW)..];
    let mut sources = Vec::new();
    for (index, message) in messages.iter().enumerate().rev() {
        if message["role"] != "tool" {
            continue;
        }
        let Some(id) = message["tool_call_id"].as_str().filter(|id| !id.is_empty()) else {
            continue;
        };
        let call = messages[..index].iter().rev().find_map(|earlier| {
            (earlier["role"] == "assistant")
                .then(|| earlier["tool_calls"].as_array())
                .flatten()?
                .iter()
                .find(|call| call["id"].as_str() == Some(id))
        });
        if !call.is_some_and(|call| {
            call["function"]["name"]
                .as_str()
                .is_some_and(|name| name.eq_ignore_ascii_case("read"))
        }) {
            continue;
        }
        if let Some(text) = message["content"].as_str().and_then(excerpt) {
            sources.push(text);
            if sources.len() == MAX_SOURCES {
                break;
            }
        }
    }
    sources
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn keeps_file_indentation_and_literal_numbers() {
        let messages = [
            json!({"role":"assistant","tool_calls":[{"id":"one","function":{"name":"read"}}]}),
            json!({"role":"tool","tool_call_id":"one","content":"Read file prices.py, lines 19-21\r\n19: def price():\r\n20:     return \"1: source\"\r\n21: \r\n"}),
        ];
        assert_eq!(sources(&messages)[0].as_ref(), "def price():\n    return \"1: source\"\n\n");
        assert_eq!(messages[1]["content"].as_str().unwrap().lines().count(), 4);
        assert_eq!(
            excerpt("Read file fixture.txt, lines 1-1\n1: ROBIN-483\r").unwrap().as_ref(),
            "ROBIN-483\n"
        );
    }

    #[test]
    fn ignores_other_roles_tools_and_noncontiguous_ranges() {
        let body = "Read file prices.py, lines 1-2\n1: one\n2: two";
        let messages = [
            json!({"role":"user","content":body}),
            json!({"role":"assistant","tool_calls":[{"id":"wrong","function":{"name":"search"}},{"id":"one","function":{"name":"read"}}]}),
            json!({"role":"tool","tool_call_id":"wrong","content":body}),
            json!({"role":"tool","tool_call_id":"two","content":body}),
            json!({"role":"tool","tool_call_id":"one","content":"Read file prices.py, lines 1-2\n1: one\n3: three"}),
        ];
        assert!(sources(&messages).is_empty());
        assert!(excerpt("Read file x, lines 1-1\n1: line\nextra footer").is_none());
    }
}
