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

struct ValidatedDataImageUri<'a> {
    uri: &'a str,
    media_type: String,
    base64_payload: &'a str,
}

fn max_base64_len(max_raw_bytes: usize) -> usize {
    max_raw_bytes
        .saturating_add(2)
        .saturating_div(3)
        .saturating_mul(4)
        .saturating_add(4)
}

fn validate_data_image_uri<'a>(
    uri: &'a str,
    expected_media_type: &str,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<ValidatedDataImageUri<'a>, LlmError> {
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
    let media_type = normalize_media_type(mime_raw)?;
    if media_type != expected_media_type {
        return Err(LlmError::unsupported(
            "image data URI media_type does not match block media_type",
        ));
    }

    let payload = payload.trim();
    if payload.is_empty() {
        return Err(LlmError::unsupported(
            "image data URI payload must not be empty",
        ));
    }
    // Fast pre-check before decoding to avoid allocating memory for huge payloads.
    if payload.len() > max_base64_len(policy.max_image_bytes) {
        return Err(LlmError::unsupported(
            "image payload exceeds configured max_image_bytes",
        ));
    }
    let remaining_budget = policy.max_total_image_bytes.saturating_sub(*total_bytes);
    if remaining_budget == 0 || payload.len() > max_base64_len(remaining_budget) {
        return Err(LlmError::unsupported(
            "cumulative image payload exceeds configured max_total_image_bytes",
        ));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|_| LlmError::unsupported("invalid base64 payload in image data URI"))?;
    validate_byte_budget(decoded.len(), policy, total_bytes)?;
    Ok(ValidatedDataImageUri {
        uri,
        media_type,
        base64_payload: payload,
    })
}

fn validate_url<'a>(
    url: &'a str,
    expected_media_type: &str,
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
        return Ok(validate_data_image_uri(trimmed, expected_media_type, policy, total_bytes)?.uri);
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
        LlmImageSource::Url(url) => {
            validate_url(url, &mime, true, policy, total_bytes)?.to_string()
        }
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
            let validated = validate_url(url, &mime, false, policy, total_bytes)?;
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

pub(crate) fn encode_openai_responses_image(
    media_type: &str,
    source: &LlmImageSource,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<serde_json::Value, LlmError> {
    let mime = normalize_media_type(media_type)?;
    let url = match source {
        LlmImageSource::Url(url) => {
            validate_url(url, &mime, true, policy, total_bytes)?.to_string()
        }
        LlmImageSource::Bytes(bytes) => {
            let encoded = encode_image_bytes(bytes, policy, total_bytes)?;
            format!("data:{mime};base64,{encoded}")
        }
    };
    Ok(serde_json::json!({
        "type": "input_image",
        "image_url": url,
    }))
}

pub(crate) fn encode_gemini_image(
    media_type: &str,
    source: &LlmImageSource,
    policy: ImageInputPolicy,
    total_bytes: &mut usize,
) -> Result<serde_json::Value, LlmError> {
    let mime = normalize_media_type(media_type)?;
    match source {
        LlmImageSource::Bytes(bytes) => {
            let encoded = encode_image_bytes(bytes, policy, total_bytes)?;
            Ok(serde_json::json!({
                "inlineData": {
                    "mimeType": mime,
                    "data": encoded,
                },
            }))
        }
        LlmImageSource::Url(url) => {
            let trimmed = url.trim();
            if trimmed.is_empty() {
                return Err(LlmError::unsupported("image url must not be empty"));
            }
            if trimmed
                .get(..5)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
            {
                let validated = validate_data_image_uri(trimmed, &mime, policy, total_bytes)?;
                return Ok(serde_json::json!({
                    "inlineData": {
                        "mimeType": validated.media_type,
                        "data": validated.base64_payload,
                    },
                }));
            }
            Err(LlmError::unsupported(
                "gemini adapter requires inline image bytes or data: URI; remote image URLs are not supported",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    #[test]
    fn openai_responses_encodes_bytes_https_and_data_uri() {
        let policy = ImageInputPolicy::default();
        let mut total = 0usize;

        let bytes_val = encode_openai_responses_image(
            "IMAGE/PNG",
            &LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3])),
            policy,
            &mut total,
        )
        .unwrap();
        assert_eq!(
            bytes_val,
            serde_json::json!({
                "type": "input_image",
                "image_url": "data:image/png;base64,AQID",
            })
        );
        assert_eq!(total, 3);

        let url_val = encode_openai_responses_image(
            "image/jpeg",
            &LlmImageSource::Url("https://example.test/img.jpg".into()),
            policy,
            &mut total,
        )
        .unwrap();
        assert_eq!(
            url_val,
            serde_json::json!({
                "type": "input_image",
                "image_url": "https://example.test/img.jpg",
            })
        );

        let data_val = encode_openai_responses_image(
            "image/png",
            &LlmImageSource::Url("data:image/png;base64,AQID".into()),
            policy,
            &mut total,
        )
        .unwrap();
        assert_eq!(
            data_val,
            serde_json::json!({
                "type": "input_image",
                "image_url": "data:image/png;base64,AQID",
            })
        );
        assert_eq!(total, 6);

        let file_err = encode_openai_responses_image(
            "image/png",
            &LlmImageSource::Url("file:///etc/passwd".into()),
            policy,
            &mut total,
        )
        .unwrap_err();
        assert!(matches!(file_err, LlmError::Unsupported { .. }));
    }

    #[test]
    fn rejects_mismatched_data_uri_and_block_media_type() {
        let policy = ImageInputPolicy::default();
        let src = LlmImageSource::Url("data:image/jpeg;base64,AQID".into());

        let mut total = 0usize;
        assert!(matches!(
            encode_openai_image("image/png", &src, policy, &mut total),
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            encode_openai_responses_image("image/png", &src, policy, &mut total),
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            encode_gemini_image("image/png", &src, policy, &mut total),
            Err(LlmError::Unsupported { .. })
        ));
    }

    #[test]
    fn gemini_encodes_bytes_and_data_uri_and_rejects_remote_urls() {
        let policy = ImageInputPolicy {
            max_image_bytes: 8,
            max_total_image_bytes: 10,
        };
        let mut total = 0usize;

        let bytes_val = encode_gemini_image(
            "IMAGE/WEBP",
            &LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3])),
            policy,
            &mut total,
        )
        .unwrap();
        assert_eq!(
            bytes_val,
            serde_json::json!({
                "inlineData": {
                    "mimeType": "image/webp",
                    "data": "AQID",
                }
            })
        );
        assert_eq!(total, 3);

        let data_val = encode_gemini_image(
            "image/png",
            &LlmImageSource::Url("DATA:IMAGE/PNG;base64,AQIDBA==".into()),
            policy,
            &mut total,
        )
        .unwrap();
        assert_eq!(
            data_val,
            serde_json::json!({
                "inlineData": {
                    "mimeType": "image/png",
                    "data": "AQIDBA==",
                }
            })
        );
        assert_eq!(total, 7);

        // Remote HTTP/HTTPS/file URLs (including uppercase & padded whitespace) must fail-fast
        for remote in [
            "https://example.test/a.png",
            "HTTPS://example.test/a.png",
            "  https://example.test/padded.png  ",
            "http://example.test/b.jpg",
            "file:///etc/passwd",
        ] {
            let err = encode_gemini_image(
                "image/png",
                &LlmImageSource::Url(remote.into()),
                policy,
                &mut total,
            )
            .unwrap_err();
            assert!(matches!(err, LlmError::Unsupported { .. }));
        }

        // Malformed base64 (embedded newline / invalid chars) must fail-fast
        for bad_data in [
            "data:image/png;base64,AQ\nID",
            "data:image/png;base64,!!!invalid!!!",
        ] {
            let err = encode_gemini_image(
                "image/png",
                &LlmImageSource::Url(bad_data.into()),
                policy,
                &mut total,
            )
            .unwrap_err();
            assert!(matches!(err, LlmError::Unsupported { .. }));
        }

        // Cumulative budget exceeded on bytes (7 + 4 = 11 > 10)
        let budget_err = encode_gemini_image(
            "image/png",
            &LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3, 4])),
            policy,
            &mut total,
        )
        .unwrap_err();
        assert!(matches!(budget_err, LlmError::Unsupported { .. }));

        // Pre-decode cumulative budget pre-check rejects oversized data URI without decoding
        let big_policy = ImageInputPolicy {
            max_image_bytes: 1024,
            max_total_image_bytes: 7,
        };
        let mut full_total = 7usize;
        let precheck_err = encode_gemini_image(
            "image/png",
            &LlmImageSource::Url("data:image/png;base64,NOT_EVEN_DECODED_WHEN_FULL".into()),
            big_policy,
            &mut full_total,
        )
        .unwrap_err();
        assert!(
            matches!(&precheck_err, LlmError::Unsupported { message } if message.contains("max_total_image_bytes")),
            "unexpected error: {precheck_err:?}"
        );
    }
}
