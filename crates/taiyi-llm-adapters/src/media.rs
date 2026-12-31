//! Shared image input validation and wire encoding for HTTP adapters.

use base64::Engine as _;
use taiyi_llm_core::{LlmContentBlock, LlmError, LlmImageSource};

const ALLOWED_IMAGE_MIME_TYPES: &[&str] = &["image/png", "image/jpeg", "image/webp", "image/gif"];

/// Bounds for raw image payloads encoded by HTTP adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInputPolicy {
    /// Maximum raw byte length of a single image block (default: 20 MiB).
    pub max_image_bytes: usize,
    /// Maximum cumulative raw byte length across all image blocks in one request (default: 50 MiB).
    pub max_total_image_bytes: usize,
}

impl Default for ImageInputPolicy {
    fn default() -> Self {
        Self {
            max_image_bytes: 20 * 1024 * 1024,
            max_total_image_bytes: 50 * 1024 * 1024,
        }
    }
}

pub(crate) fn validate_no_images(
    blocks: &[LlmContentBlock],
    location: &str,
) -> Result<(), LlmError> {
    if blocks
        .iter()
        .any(|block| matches!(block, LlmContentBlock::Image { .. }))
    {
        return Err(LlmError::unsupported(format!(
            "image input is not supported in {location}"
        )));
    }
    Ok(())
}

pub(crate) fn has_images(blocks: &[LlmContentBlock]) -> bool {
    blocks
        .iter()
        .any(|block| matches!(block, LlmContentBlock::Image { .. }))
}

fn normalize_media_type(media_type: &str) -> Result<String, LlmError> {
    let normalized = media_type.trim().to_ascii_lowercase();
    if ALLOWED_IMAGE_MIME_TYPES.contains(&normalized.as_str()) {
        Ok(normalized)
    } else {
        Err(LlmError::unsupported(
            "unsupported image media_type; allowed: image/png, image/jpeg, image/webp, image/gif",
        ))
    }
}

fn validate_byte_budget(
    byte_len: usize,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<(), LlmError> {
    if byte_len == 0 {
        return Err(LlmError::unsupported("image bytes must not be empty"));
    }
    if byte_len > policy.max_image_bytes {
        return Err(LlmError::unsupported(
            "image payload exceeds configured max_image_bytes",
        ));
    }
    let next_total = total_bytes.saturating_add(byte_len);
    if next_total > policy.max_total_image_bytes {
        return Err(LlmError::unsupported(
            "cumulative image payload exceeds configured max_total_image_bytes",
        ));
    }
    *total_bytes = next_total;
    Ok(())
}

fn validate_data_image_uri<'a>(
    uri: &'a str,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<&'a str, LlmError> {
    let Some(rest) = uri
        .get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .map(|_| &uri[5..])
    else {
        return Err(LlmError::unsupported("invalid image data URI"));
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(LlmError::unsupported(
            "image data URI must use data:<mime>;base64,<payload> format",
        ));
    };
    let Some((mime_raw, encoding)) = meta.split_once(';') else {
        return Err(LlmError::unsupported(
            "image data URI must use base64 encoding",
        ));
    };
    if !encoding.trim().eq_ignore_ascii_case("base64") {
        return Err(LlmError::unsupported(
            "image data URI must use base64 encoding",
        ));
    }
    let _ = normalize_media_type(mime_raw)?;

    let payload = payload.trim();
    if payload.is_empty() {
        return Err(LlmError::unsupported(
            "image data URI payload must not be empty",
        ));
    }
    // Fast pre-check before decoding to avoid allocating memory for huge payloads.
    let max_b64_len = policy
        .max_image_bytes
        .saturating_add(2)
        .saturating_div(3)
        .saturating_mul(4)
        .saturating_add(4);
    if payload.len() > max_b64_len {
        return Err(LlmError::unsupported(
            "image payload exceeds configured max_image_bytes",
        ));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|_| LlmError::unsupported("invalid base64 payload in image data URI"))?;
    validate_byte_budget(decoded.len(), policy, total_bytes)?;
    Ok(uri)
}

fn validate_url<'a>(
    url: &'a str,
    allow_data_uri: bool,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<&'a str, LlmError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(LlmError::unsupported("image url must not be empty"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("https://") || lower.starts_with("http://") {
        return Ok(trimmed);
    }
    if allow_data_uri && lower.starts_with("data:") {
        return validate_data_image_uri(trimmed, policy, total_bytes);
    }
    Err(LlmError::unsupported(
        "image url scheme is not supported; use http:// or https://",
    ))
}

fn encode_image_bytes(
    bytes: &[u8],
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<String, LlmError> {
    validate_byte_budget(bytes.len(), policy, total_bytes)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

pub(crate) fn encode_openai_image(
    media_type: &str,
    source: &LlmImageSource,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<serde_json::Value, LlmError> {
    let mime = normalize_media_type(media_type)?;
    let url = match source {
        LlmImageSource::Url(url) => validate_url(url, true, policy, total_bytes)?.to_string(),
        LlmImageSource::Bytes(bytes) => {
            let encoded = encode_image_bytes(bytes, policy, total_bytes)?;
            format!("data:{mime};base64,{encoded}")
        }
    };
    Ok(serde_json::json!({
        "type": "image_url",
        "image_url": {
            "url": url,
        },
    }))
}

pub(crate) fn encode_anthropic_image(
    media_type: &str,
    source: &LlmImageSource,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<serde_json::Value, LlmError> {
    let mime = normalize_media_type(media_type)?;
    match source {
        LlmImageSource::Url(url) => {
            let validated = validate_url(url, false, policy, total_bytes)?;
            Ok(serde_json::json!({
                "type": "image",
                "source": {
                    "type": "url",
                    "url": validated,
                },
            }))
        }
        LlmImageSource::Bytes(bytes) => {
            let encoded = encode_image_bytes(bytes, policy, total_bytes)?;
            Ok(serde_json::json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": encoded,
                },
            }))
        }
    }
}
