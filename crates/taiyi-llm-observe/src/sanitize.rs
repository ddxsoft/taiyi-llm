use std::{borrow::Cow, collections::BTreeMap};

use taiyi_llm_core::LlmFinishReason;

use crate::{
    AdvisoryCostSummary, ExecutionEvent, ExecutionEventKind, ExecutionPolicyMetadata,
    EXECUTION_EVENT_SCHEMA_VERSION,
};

pub const MAX_EVENT_TAGS: usize = 16;
pub const MAX_TAG_KEY_CHARS: usize = 64;
pub const MAX_TAG_VALUE_CHARS: usize = 64;
pub const MAX_ID_CHARS: usize = 128;
pub const MAX_DIAGNOSTIC_CODE_CHARS: usize = 64;
pub const MAX_REASON_CHARS: usize = 128;
pub const MAX_POLICY_FIELD_CHARS: usize = 128;
pub const MAX_ROUTE_FIELD_CHARS: usize = 128;
pub const MAX_CURRENCY_CHARS: usize = 16;

const REDACTED_MARKER: &str = "[REDACTED]";

const FORBIDDEN_TAG_KEYS: &[&str] = &[
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "bearer",
    "secret",
    "token",
    "access_token",
    "refresh_token",
    "credential",
    "credentials",
    "password",
    "passwd",
    "x_api_key",
    "x_goog_api_key",
    "prompt",
    "messages",
    "response",
    "completion",
    "content",
    "body",
    "raw_chunk",
    "user_id",
    "tenant_id",
    "account_id",
    "billing_account",
    "trust",
    "readiness",
    "tui",
];

const FORBIDDEN_TAG_KEY_SUBSTRINGS: &[&str] = &[
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "private_key",
    "access_key",
    "cookie",
    "auth_header",
    "credential",
    "authorization",
    "bearer",
    "prompt",
    "billing",
    "user_id",
    "tenant_id",
    "account_id",
];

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
];

const QUERY_ASSIGN_ONLY_KEYS: &[&str] = &["key", "token"];

const AUTH_SCHEMES: &[&str] = &["bearer", "basic", "token", "apikey"];

/// Enforces all bounding, charset, and secret-redaction invariants on an [`ExecutionEvent`].
pub fn sanitize_event(mut event: ExecutionEvent) -> ExecutionEvent {
    if event.schema_version == 0 {
        event.schema_version = EXECUTION_EVENT_SCHEMA_VERSION;
    }
    event.execution_id = sanitize_free_text(&event.execution_id, MAX_ID_CHARS);
    event.parent_execution_id = event
        .parent_execution_id
        .map(|v| sanitize_free_text(&v, MAX_ID_CHARS))
        .filter(|v| !v.is_empty());
    event.request_id = event
        .request_id
        .map(|v| sanitize_free_text(&v, MAX_ID_CHARS))
        .filter(|v| !v.is_empty());
    event.policy = event.policy.map(sanitize_policy);
    event.tags = sanitize_tags(event.tags);
    event.kind = sanitize_kind(event.kind);
    event
}

fn sanitize_policy(policy: ExecutionPolicyMetadata) -> ExecutionPolicyMetadata {
    ExecutionPolicyMetadata {
        policy_id: sanitize_free_text(&policy.policy_id, MAX_POLICY_FIELD_CHARS),
        policy_version: sanitize_free_text(&policy.policy_version, MAX_POLICY_FIELD_CHARS),
        decision_digest: policy
            .decision_digest
            .map(|v| sanitize_free_text(&v, MAX_POLICY_FIELD_CHARS))
            .filter(|v| !v.is_empty()),
    }
}

fn sanitize_cost(cost: AdvisoryCostSummary) -> AdvisoryCostSummary {
    AdvisoryCostSummary {
        input_cost_microunits: cost.input_cost_microunits,
        cached_input_cost_microunits: cost.cached_input_cost_microunits,
        cache_creation_input_cost_microunits: cost.cache_creation_input_cost_microunits,
        output_cost_microunits: cost.output_cost_microunits,
        reasoning_cost_microunits: cost.reasoning_cost_microunits,
        total_cost_microunits: cost.total_cost_microunits,
        currency: sanitize_free_text(&cost.currency, MAX_CURRENCY_CHARS),
        effective_date: sanitize_free_text(&cost.effective_date, MAX_TAG_VALUE_CHARS),
        source_label: cost
            .source_label
            .map(|v| sanitize_free_text(&v, MAX_TAG_VALUE_CHARS))
            .filter(|v| !v.is_empty()),
    }
}

fn sanitize_finish_reason(reason: Option<LlmFinishReason>) -> Option<LlmFinishReason> {
    reason.map(|reason| match reason {
        LlmFinishReason::Other(other) => {
            LlmFinishReason::Other(sanitize_free_text(&other, MAX_DIAGNOSTIC_CODE_CHARS))
        }
        other => other,
    })
}

fn sanitize_kind(kind: ExecutionEventKind) -> ExecutionEventKind {
    match kind {
        ExecutionEventKind::ExecutionStarted {
            streaming,
            route_count,
            max_attempts_per_route,
        } => ExecutionEventKind::ExecutionStarted {
            streaming,
            route_count,
            max_attempts_per_route,
        },
        ExecutionEventKind::RouteSelected {
            route_id,
            provider_id,
            model,
            selection_reason,
        } => ExecutionEventKind::RouteSelected {
            route_id: sanitize_free_text(&route_id, MAX_ROUTE_FIELD_CHARS),
            provider_id: sanitize_free_text(&provider_id, MAX_ROUTE_FIELD_CHARS),
            model: sanitize_free_text(&model, MAX_ROUTE_FIELD_CHARS),
            selection_reason,
        },
        ExecutionEventKind::AttemptStarted {
            route_id,
            provider_id,
            model,
            attempt,
            credential_rotated,
        } => ExecutionEventKind::AttemptStarted {
            route_id: sanitize_free_text(&route_id, MAX_ROUTE_FIELD_CHARS),
            provider_id: sanitize_free_text(&provider_id, MAX_ROUTE_FIELD_CHARS),
            model: sanitize_free_text(&model, MAX_ROUTE_FIELD_CHARS),
            attempt,
            credential_rotated,
        },
        ExecutionEventKind::FirstToken {
            route_id,
            provider_id,
            model,
            attempt,
            ttft_ms,
        } => ExecutionEventKind::FirstToken {
            route_id: sanitize_free_text(&route_id, MAX_ROUTE_FIELD_CHARS),
            provider_id: sanitize_free_text(&provider_id, MAX_ROUTE_FIELD_CHARS),
            model: sanitize_free_text(&model, MAX_ROUTE_FIELD_CHARS),
            attempt,
            ttft_ms,
        },
        ExecutionEventKind::AttemptCompleted {
            route_id,
            provider_id,
            model,
            attempt,
            latency_ms,
            finish_reason,
            usage,
            advisory_cost,
        } => ExecutionEventKind::AttemptCompleted {
            route_id: sanitize_free_text(&route_id, MAX_ROUTE_FIELD_CHARS),
            provider_id: sanitize_free_text(&provider_id, MAX_ROUTE_FIELD_CHARS),
            model: sanitize_free_text(&model, MAX_ROUTE_FIELD_CHARS),
            attempt,
            latency_ms,
            finish_reason: sanitize_finish_reason(finish_reason),
            usage,
            advisory_cost: advisory_cost.map(sanitize_cost),
        },
        ExecutionEventKind::AttemptFailed {
            route_id,
            provider_id,
            model,
            attempt,
            latency_ms,
            failure_kind,
            status,
            retry_after_ms,
            diagnostic_code,
            stream_phase,
            credential_rotated,
        } => ExecutionEventKind::AttemptFailed {
            route_id: sanitize_free_text(&route_id, MAX_ROUTE_FIELD_CHARS),
            provider_id: sanitize_free_text(&provider_id, MAX_ROUTE_FIELD_CHARS),
            model: sanitize_free_text(&model, MAX_ROUTE_FIELD_CHARS),
            attempt,
            latency_ms,
            failure_kind,
            status,
            retry_after_ms,
            diagnostic_code: sanitize_diagnostic_code(diagnostic_code.as_deref()),
            stream_phase: stream_phase
                .map(|v| sanitize_free_text(&v, MAX_DIAGNOSTIC_CODE_CHARS))
                .filter(|v| !v.is_empty()),
            credential_rotated,
        },
        ExecutionEventKind::AttemptCancelled {
            route_id,
            provider_id,
            model,
            attempt,
            latency_ms,
            reason,
        } => ExecutionEventKind::AttemptCancelled {
            route_id: route_id
                .map(|v| sanitize_free_text(&v, MAX_ROUTE_FIELD_CHARS))
                .filter(|v| !v.is_empty()),
            provider_id: provider_id
                .map(|v| sanitize_free_text(&v, MAX_ROUTE_FIELD_CHARS))
                .filter(|v| !v.is_empty()),
            model: model
                .map(|v| sanitize_free_text(&v, MAX_ROUTE_FIELD_CHARS))
                .filter(|v| !v.is_empty()),
            attempt,
            latency_ms,
            reason: reason
                .map(|v| sanitize_free_text(&v, MAX_REASON_CHARS))
                .filter(|v| !v.is_empty()),
        },
        ExecutionEventKind::CredentialCooled {
            route_id,
            provider_id,
            cooldown_ms,
            failure_kind,
        } => ExecutionEventKind::CredentialCooled {
            route_id: sanitize_free_text(&route_id, MAX_ROUTE_FIELD_CHARS),
            provider_id: sanitize_free_text(&provider_id, MAX_ROUTE_FIELD_CHARS),
            cooldown_ms,
            failure_kind,
        },
        ExecutionEventKind::AdmissionRejected {
            max_concurrent_requests,
        } => ExecutionEventKind::AdmissionRejected {
            max_concurrent_requests,
        },
        ExecutionEventKind::DeadlineExceeded {
            timeout_ms,
            elapsed_ms,
            stream_phase,
        } => ExecutionEventKind::DeadlineExceeded {
            timeout_ms,
            elapsed_ms,
            stream_phase: stream_phase
                .map(|v| sanitize_free_text(&v, MAX_DIAGNOSTIC_CODE_CHARS))
                .filter(|v| !v.is_empty()),
        },
        ExecutionEventKind::ExecutionCompleted {
            outcome,
            total_latency_ms,
            ttft_ms,
            total_attempts,
            final_route_id,
            final_provider_id,
            final_model,
            finish_reason,
            usage,
            advisory_cost,
            failure_kind,
        } => ExecutionEventKind::ExecutionCompleted {
            outcome,
            total_latency_ms,
            ttft_ms,
            total_attempts,
            final_route_id: final_route_id
                .map(|v| sanitize_free_text(&v, MAX_ROUTE_FIELD_CHARS))
                .filter(|v| !v.is_empty()),
            final_provider_id: final_provider_id
                .map(|v| sanitize_free_text(&v, MAX_ROUTE_FIELD_CHARS))
                .filter(|v| !v.is_empty()),
            final_model: final_model
                .map(|v| sanitize_free_text(&v, MAX_ROUTE_FIELD_CHARS))
                .filter(|v| !v.is_empty()),
            finish_reason: sanitize_finish_reason(finish_reason),
            usage,
            advisory_cost: advisory_cost.map(sanitize_cost),
            failure_kind,
        },
    }
}

fn sanitize_tags(tags: BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut cleaned = BTreeMap::new();
    for (key, value) in tags {
        if cleaned.len() >= MAX_EVENT_TAGS {
            break;
        }
        if !is_allowed_tag_key(&key) {
            continue;
        }
        let redacted = redact_secrets_text(&value);
        let bounded = truncate_chars(redacted.trim(), MAX_TAG_VALUE_CHARS);
        cleaned.insert(key, bounded);
    }
    cleaned
}

fn is_allowed_tag_key(key: &str) -> bool {
    if key.is_empty() || key.len() > MAX_TAG_KEY_CHARS {
        return false;
    }
    if !key
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-'))
    {
        return false;
    }
    let normalized = key.replace(['-', '.'], "_");
    if FORBIDDEN_TAG_KEYS.contains(&normalized.as_str()) {
        return false;
    }
    !FORBIDDEN_TAG_KEY_SUBSTRINGS
        .iter()
        .any(|needle| normalized.contains(needle))
}

pub(crate) fn sanitize_free_text(value: &str, max_chars: usize) -> String {
    let redacted = redact_secrets_text(value);
    truncate_chars(redacted.trim(), max_chars)
}

/// Sanitizes an optional diagnostic code, allowing only safe bounded identifier characters
/// and dropping values that contain redacted secrets.
pub fn sanitize_diagnostic_code(code: Option<&str>) -> Option<String> {
    let raw = code?.trim();
    if raw.is_empty() {
        return None;
    }
    let redacted = redact_secrets_text(raw);
    if redacted.contains(REDACTED_MARKER) {
        return None;
    }
    if !redacted
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | ':'))
    {
        return None;
    }
    Some(truncate_chars(&redacted, MAX_DIAGNOSTIC_CODE_CHARS))
}

/// Redacts credential prefixes (`sk-`, `gsk_`, `xai-`, `AIza`, `hf_`, `ghp_`, `gho_`, `AKIA`),
/// `Bearer <token>` patterns, and HTTP header / URL query / key-value secrets (`Authorization`,
/// `x-api-key`, `x-goog-api-key`, `api_key`, `access_token`, `refresh_token`, `client_secret`,
/// `?key=`, `?token=`). Guaranteed UTF-8 safe and idempotent.
pub fn redact_secrets_text(value: &str) -> String {
    let step1 = redact_headers_and_kv(value);
    let step2 = redact_prefixed_tokens_single_pass(&step1);
    let step3 = redact_bearer_tokens(&step2);
    step3.into_owned()
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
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

/// Consumes an optional closing/opening quote (`"`, `'`, or JSON-escaped `\"`).
fn optional_quote_len(s: &str) -> usize {
    if s.starts_with("\\\"") {
        2
    } else if s.starts_with('"') || s.starts_with('\'') {
        1
    } else {
        0
    }
}

/// Checks if `s` begins with `[REDACTED]` terminated by end-of-string or a delimiter.
fn starts_with_redacted_marker(s: &str) -> bool {
    if !s.starts_with(REDACTED_MARKER) {
        return false;
    }
    match s[REDACTED_MARKER.len()..].chars().next() {
        None => true,
        Some(ch) => is_secret_delimiter(ch),
    }
}

/// Advances across a single secret token (or an existing `[REDACTED]` marker) until a delimiter.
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

    // Check if value begins with a known auth scheme (e.g. "Basic ", "Bearer ", "Token ", "ApiKey ")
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

    // Otherwise redact raw credential value after authorization: / authorization=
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
    // 1. Named secret keys allow either `:` or `=` (headers, JSON, query params).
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

    // 2. Short query/assignment keys (`key=`, `token=`) require immediate `=` to avoid false positives.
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
