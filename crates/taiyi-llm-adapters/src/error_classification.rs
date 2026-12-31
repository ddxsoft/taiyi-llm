use taiyi_llm_core::LlmFailureKind;

pub fn parse_retry_after_ms(value: Option<&str>) -> Option<u64> {
    let value = value?.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(seconds.saturating_mul(1_000));
    }

    let retry_at = httpdate::parse_http_date(value).ok()?;
    let duration = retry_at.duration_since(std::time::SystemTime::now()).ok()?;
    Some(duration.as_millis().try_into().unwrap_or(u64::MAX))
}

pub fn classify_provider_error(
    status: u16,
    retry_after: Option<&str>,
    body: &str,
) -> LlmFailureKind {
    let body = body.to_ascii_lowercase();

    match status {
        401 | 403 => LlmFailureKind::AuthRejected,
        429 => {
            if is_quota_exceeded(&body) {
                LlmFailureKind::QuotaExceeded
            } else {
                LlmFailureKind::RateLimited {
                    retry_after_ms: parse_retry_after_ms(retry_after),
                }
            }
        }
        408 | 500 | 502 | 504 => LlmFailureKind::Transient,
        503 | 529 => LlmFailureKind::ProviderOverloaded,
        400..=499 => {
            if is_context_overflow(&body) {
                LlmFailureKind::ContextOverflow
            } else if is_quota_exceeded(&body) {
                LlmFailureKind::QuotaExceeded
            } else if is_schema_mismatch(&body) {
                LlmFailureKind::SchemaMismatch
            } else {
                LlmFailureKind::InvalidRequest
            }
        }
        _ => LlmFailureKind::NonRetryable,
    }
}

fn is_context_overflow(body: &str) -> bool {
    contains_any(
        body,
        &[
            "context length",
            "context_length",
            "maximum context",
            "too many tokens",
        ],
    )
}

fn is_quota_exceeded(body: &str) -> bool {
    contains_any(
        body,
        &["quota exceeded", "insufficient quota", "billing hard limit"],
    )
}

fn is_schema_mismatch(body: &str) -> bool {
    contains_any(
        body,
        &[
            "schema",
            "input_schema",
            "does not match schema",
            "invalid tool",
            "tool_use input",
        ],
    )
}

pub fn bounded_body_excerpt(body: &str, max_chars: usize) -> String {
    redact_secrets(body).chars().take(max_chars).collect()
}

fn contains_any(value: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| value.contains(needle))
}

fn redact_secrets(value: &str) -> String {
    let mut redacted = value.to_string();
    for prefix in ["sk-", "gsk_", "xai-", "AIza", "hf_"] {
        redacted = redact_prefixed_token(&redacted, prefix);
    }
    redacted = redact_bearer_tokens(&redacted);

    if let Ok(mut json) = serde_json::from_str::<serde_json::Value>(&redacted) {
        redact_json_secrets(&mut json);
        return json.to_string();
    }

    redacted
}

fn redact_prefixed_token(value: &str, prefix: &str) -> String {
    let mut output = String::with_capacity(value.len());
    let mut index = 0;

    while index < value.len() {
        if value[index..].starts_with(prefix) {
            output.push_str("[REDACTED]");
            index += prefix.len();

            while index < value.len() {
                let ch = value[index..]
                    .chars()
                    .next()
                    .expect("index is within string bounds");
                if is_secret_delimiter(ch) {
                    break;
                }
                index += ch.len_utf8();
            }
        } else {
            let ch = value[index..]
                .chars()
                .next()
                .expect("index is within string bounds");
            output.push(ch);
            index += ch.len_utf8();
        }
    }

    output
}

fn is_secret_delimiter(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | '}' | ']' | ')' | '\\')
}

fn redact_bearer_tokens(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    let mut index = 0;

    while index < value.len() {
        let at_word_boundary = index == 0
            || value[..index]
                .chars()
                .next_back()
                .is_some_and(|ch| is_secret_delimiter(ch) || matches!(ch, ':' | '='));

        let rest = &value[index..];
        if at_word_boundary
            && rest.len() > 6
            && rest.is_char_boundary(6)
            && rest[..6].eq_ignore_ascii_case("bearer")
        {
            let after_bearer = &rest[6..];
            let ws_len = after_bearer
                .bytes()
                .take_while(|b| b.is_ascii_whitespace())
                .count();
            if ws_len > 0 {
                output.push_str("Bearer [REDACTED]");
                index += 6 + ws_len;
                while index < value.len() {
                    let ch = value[index..]
                        .chars()
                        .next()
                        .expect("index is within string bounds");
                    if is_secret_delimiter(ch) {
                        break;
                    }
                    index += ch.len_utf8();
                }
                continue;
            }
        }

        let ch = rest.chars().next().expect("index is within string bounds");
        output.push(ch);
        index += ch.len_utf8();
    }

    output
}

fn redact_json_secrets(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            let original = std::mem::take(object);
            let mut redacted = serde_json::Map::new();
            let mut redacted_count = 0usize;

            for (key, mut value) in original {
                if matches_secret_key(&key) {
                    redacted_count += 1;
                    redacted.insert(
                        format!("redacted_{redacted_count}"),
                        serde_json::Value::String("[REDACTED]".to_string()),
                    );
                } else {
                    redact_json_secrets(&mut value);
                    redacted.insert(key, value);
                }
            }

            *object = redacted;
        }
        serde_json::Value::Array(values) => {
            for value in values {
                redact_json_secrets(value);
            }
        }
        serde_json::Value::String(value) => {
            if value.starts_with("sk-") || value.to_ascii_lowercase().starts_with("bearer ") {
                *value = "[REDACTED]".to_string();
            }
        }
        _ => {}
    }
}

fn matches_secret_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    matches!(
        key.as_str(),
        "api_key" | "authorization" | "x-api-key" | "raw_chunk" | "access_token" | "secret"
    )
}
