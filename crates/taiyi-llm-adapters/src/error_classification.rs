use std::borrow::Cow;

use taiyi_llm_core::LlmFailureKind;

const REDACTED_MARKER: &str = "[REDACTED]";

const SECRET_PREFIXES: &[&str] = &["sk-", "gsk_", "xai-", "aiza", "hf_", "ghp_", "gho_", "akia"];

const KV_SECRET_KEYS: &[&str] = &[
    "x-goog-api-key",
    "x_goog_api_key",
    "x-api-key",
    "x_api_key",
    "access_token",
    "refresh_token",
    "client_secret",
    "api_key",
    "api-key",
    "apikey",
    "raw_chunk",
    "secret",
    "password",
    "passwd",
];

const QUERY_ASSIGN_ONLY_KEYS: &[&str] = &["key", "token"];

const AUTH_SCHEMES: &[&str] = &["bearer", "basic", "token", "apikey"];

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
            "context_length_exceeded",
            "maximum context",
            "too many tokens",
            "token count exceeds",
            "exceeds the maximum number of tokens",
            "input token count",
            "max_tokens_exceeded",
        ],
    )
}

fn is_quota_exceeded(body: &str) -> bool {
    contains_any(
        body,
        &[
            "quota exceeded",
            "quota_exceeded",
            "insufficient quota",
            "insufficient_quota",
            "billing hard limit",
            "billing_hard_limit",
            "daily limit",
        ],
    )
}

fn is_schema_mismatch(body: &str) -> bool {
    contains_any(
        body,
        &[
            "schema",
            "input_schema",
            "invalid_json_schema",
            "response_schema",
            "response_json_schema",
            "function_declarations",
            "malformed_function_call",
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
    if let Ok(mut json) = serde_json::from_str::<serde_json::Value>(value) {
        redact_json_secrets(&mut json);
        return json.to_string();
    }

    redact_secrets_text(value)
}

/// Redacts credential prefixes (`sk-`, `gsk_`, `xai-`, `AIza`, `hf_`, `ghp_`, `gho_`, `AKIA`),
/// `Bearer <token>` patterns, and HTTP header / URL query / key-value secrets (`Authorization`,
/// `x-api-key`, `x-goog-api-key`, `api_key`, `access_token`, `refresh_token`, `client_secret`,
/// `secret`, `raw_chunk`, `?key=`, `?token=`). Guaranteed UTF-8 safe and idempotent.
pub(crate) fn redact_secrets_text(value: &str) -> String {
    let step1 = redact_headers_and_kv(value);
    let step2 = redact_prefixed_tokens_single_pass(&step1);
    let step3 = redact_bearer_tokens(&step2);
    step3.into_owned()
}

fn is_secret_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '"' | '\'' | ',' | '}' | ']' | ')' | '\\' | ';' | '?' | '&' | '#' | '<' | '>' | '`'
        )
}

fn is_prefix_boundary(prev: Option<char>) -> bool {
    match prev {
        None => true,
        Some(ch) => is_secret_delimiter(ch) || matches!(ch, ':' | '=' | '(' | '[' | '{' | '/'),
    }
}

fn skip_whitespace_len(s: &str) -> usize {
    s.chars()
        .take_while(|ch| ch.is_whitespace())
        .map(char::len_utf8)
        .sum()
}

fn optional_quote_len(s: &str) -> usize {
    if s.starts_with("\\\"") {
        2
    } else if s.starts_with('"') || s.starts_with('\'') {
        1
    } else {
        0
    }
}

fn starts_with_redacted_marker(s: &str) -> bool {
    if !s.starts_with(REDACTED_MARKER) {
        return false;
    }
    match s[REDACTED_MARKER.len()..].chars().next() {
        None => true,
        Some(ch) => is_secret_delimiter(ch),
    }
}

fn consume_secret_value_len(s: &str) -> usize {
    if starts_with_redacted_marker(s) {
        return REDACTED_MARKER.len();
    }
    let mut len = 0;
    for ch in s.chars() {
        if is_secret_delimiter(ch) {
            break;
        }
        len += ch.len_utf8();
    }
    len
}

fn match_ascii_ci_prefix(s: &str, needle_lower: &str) -> bool {
    let n = needle_lower.len();
    s.len() >= n && s.is_char_boundary(n) && s[..n].eq_ignore_ascii_case(needle_lower)
}

fn redact_headers_and_kv(value: &str) -> Cow<'_, str> {
    let mut output: Option<String> = None;
    let mut index = 0;

    while index < value.len() {
        let prev = value[..index].chars().next_back();
        let rest = &value[index..];

        if is_prefix_boundary(prev) {
            if let Some((consumed, replacement)) = try_match_authorization(rest) {
                let buf = output.get_or_insert_with(|| {
                    let mut s = String::with_capacity(value.len());
                    s.push_str(&value[..index]);
                    s
                });
                buf.push_str(&replacement);
                index += consumed;
                continue;
            }
            if let Some((consumed, replacement)) = try_match_kv_secret(rest) {
                let buf = output.get_or_insert_with(|| {
                    let mut s = String::with_capacity(value.len());
                    s.push_str(&value[..index]);
                    s
                });
                buf.push_str(&replacement);
                index += consumed;
                continue;
            }
        }

        let ch = rest.chars().next().expect("index is within string bounds");
        if let Some(buf) = output.as_mut() {
            buf.push(ch);
        }
        index += ch.len_utf8();
    }

    match output {
        Some(buf) => Cow::Owned(buf),
        None => Cow::Borrowed(value),
    }
}

fn try_match_authorization(rest: &str) -> Option<(usize, String)> {
    const KEY: &str = "authorization";
    if !match_ascii_ci_prefix(rest, KEY) {
        return None;
    }
    let mut pos = KEY.len();
    pos += optional_quote_len(&rest[pos..]);
    pos += skip_whitespace_len(&rest[pos..]);
    let sep = rest[pos..].chars().next()?;
    if sep != ':' && sep != '=' {
        return None;
    }
    pos += sep.len_utf8();
    pos += skip_whitespace_len(&rest[pos..]);
    pos += optional_quote_len(&rest[pos..]);

    let val_start = pos;
    let val_rest = &rest[val_start..];
    if val_rest.is_empty() {
        return None;
    }

    for scheme in AUTH_SCHEMES {
        if match_ascii_ci_prefix(val_rest, scheme) {
            let after_scheme = &val_rest[scheme.len()..];
            let ws_len = skip_whitespace_len(after_scheme);
            if ws_len > 0 {
                let tok_start = val_start + scheme.len() + ws_len;
                let tok_len = consume_secret_value_len(&rest[tok_start..]);
                if tok_len > 0 {
                    let mut out = String::with_capacity(tok_start + REDACTED_MARKER.len());
                    out.push_str(&rest[..tok_start]);
                    out.push_str(REDACTED_MARKER);
                    return Some((tok_start + tok_len, out));
                }
            }
        }
    }

    let tok_len = consume_secret_value_len(val_rest);
    if tok_len == 0 {
        return None;
    }
    let mut out = String::with_capacity(val_start + REDACTED_MARKER.len());
    out.push_str(&rest[..val_start]);
    out.push_str(REDACTED_MARKER);
    Some((val_start + tok_len, out))
}

fn try_match_kv_secret(rest: &str) -> Option<(usize, String)> {
    for key in KV_SECRET_KEYS {
        if match_ascii_ci_prefix(rest, key) {
            let mut pos = key.len();
            pos += optional_quote_len(&rest[pos..]);
            pos += skip_whitespace_len(&rest[pos..]);
            let Some(sep) = rest[pos..].chars().next() else {
                continue;
            };
            if sep != ':' && sep != '=' {
                continue;
            }
            pos += sep.len_utf8();
            pos += skip_whitespace_len(&rest[pos..]);
            pos += optional_quote_len(&rest[pos..]);

            let tok_len = consume_secret_value_len(&rest[pos..]);
            if tok_len == 0 {
                continue;
            }
            let mut out = String::with_capacity(pos + REDACTED_MARKER.len());
            out.push_str(&rest[..pos]);
            out.push_str(REDACTED_MARKER);
            return Some((pos + tok_len, out));
        }
    }

    for key in QUERY_ASSIGN_ONLY_KEYS {
        if match_ascii_ci_prefix(rest, key) {
            let mut pos = key.len();
            if !rest[pos..].starts_with('=') {
                continue;
            }
            pos += 1;
            pos += optional_quote_len(&rest[pos..]);
            let tok_len = consume_secret_value_len(&rest[pos..]);
            if tok_len == 0 {
                continue;
            }
            let mut out = String::with_capacity(pos + REDACTED_MARKER.len());
            out.push_str(&rest[..pos]);
            out.push_str(REDACTED_MARKER);
            return Some((pos + tok_len, out));
        }
    }

    None
}

fn redact_prefixed_tokens_single_pass(value: &str) -> Cow<'_, str> {
    let mut output: Option<String> = None;
    let mut index = 0;

    while index < value.len() {
        let prev = value[..index].chars().next_back();
        let rest = &value[index..];

        if is_prefix_boundary(prev) {
            if let Some(matched_prefix) = SECRET_PREFIXES
                .iter()
                .find(|prefix| match_ascii_ci_prefix(rest, prefix))
            {
                let prefix_len = matched_prefix.len();
                let next_after = rest[prefix_len..].chars().next();
                if next_after.is_some_and(|ch| !is_secret_delimiter(ch)) {
                    let buf = output.get_or_insert_with(|| {
                        let mut s = String::with_capacity(value.len());
                        s.push_str(&value[..index]);
                        s
                    });
                    buf.push_str(REDACTED_MARKER);
                    index += prefix_len;
                    index += consume_secret_value_len(&value[index..]);
                    continue;
                }
            }
        }

        let ch = rest.chars().next().expect("index is within string bounds");
        if let Some(buf) = output.as_mut() {
            buf.push(ch);
        }
        index += ch.len_utf8();
    }

    match output {
        Some(buf) => Cow::Owned(buf),
        None => Cow::Borrowed(value),
    }
}

fn redact_bearer_tokens(value: &str) -> Cow<'_, str> {
    let mut output: Option<String> = None;
    let mut index = 0;

    while index < value.len() {
        let prev = value[..index].chars().next_back();
        let rest = &value[index..];

        if is_prefix_boundary(prev) && match_ascii_ci_prefix(rest, "bearer") {
            let after_bearer = &rest[6..];
            let ws_len = skip_whitespace_len(after_bearer);
            if ws_len > 0 {
                let token_start = index + 6 + ws_len;
                let token_rest = &value[token_start..];
                let token_len = consume_secret_value_len(token_rest);
                if token_len > 0 {
                    let buf = output.get_or_insert_with(|| {
                        let mut s = String::with_capacity(value.len());
                        s.push_str(&value[..index]);
                        s
                    });
                    buf.push_str("Bearer ");
                    buf.push_str(REDACTED_MARKER);
                    index = token_start + token_len;
                    continue;
                }
            }
        }

        let ch = rest.chars().next().expect("index is within string bounds");
        if let Some(buf) = output.as_mut() {
            buf.push(ch);
        }
        index += ch.len_utf8();
    }

    match output {
        Some(buf) => Cow::Owned(buf),
        None => Cow::Borrowed(value),
    }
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
                        serde_json::Value::String(REDACTED_MARKER.to_string()),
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
            *value = redact_secrets_text(value);
        }
        _ => {}
    }
}

fn matches_secret_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    matches!(
        key.as_str(),
        "api_key"
            | "api-key"
            | "apikey"
            | "authorization"
            | "x-api-key"
            | "x_api_key"
            | "x-goog-api-key"
            | "x_goog_api_key"
            | "raw_chunk"
            | "access_token"
            | "refresh_token"
            | "client_secret"
            | "secret"
            | "password"
            | "passwd"
    )
}
