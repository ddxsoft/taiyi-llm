use std::collections::BTreeMap;

use taiyi_llm_core::{
    LlmContentBlock, LlmImageSource, LlmMessage, LlmRequest, LlmRequestMetadata, LlmResponseFormat,
    LlmToolChoice,
};

#[test]
fn v044_metadata_preserves_old_json_and_roundtrips_total_timeout() {
    let old = serde_json::json!({
        "request_id": null, "route_id": null,
        "timeout_override_ms": null, "cancellation": null, "tags": {}
    });
    let mut metadata: LlmRequestMetadata = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(metadata.total_timeout_ms, None);
    assert_eq!(serde_json::to_value(&metadata).unwrap(), old);
    metadata.timeout_override_ms = Some(30_000);
    metadata.total_timeout_ms = Some(60_000);
    let json = serde_json::to_value(&metadata).unwrap();
    let restored: LlmRequestMetadata = serde_json::from_value(json).unwrap();
    assert_eq!(restored, metadata);
}

#[test]
fn request_uses_top_level_system_prompt_only() {
    let req = LlmRequest {
        system: Some(vec![LlmContentBlock::Text("You are careful.".to_string())]),
        messages: vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hello".to_string())],
        }],
        tools: Vec::new(),
        response_format: None,
        temperature: Some(0.2),
        max_tokens: Some(1024),
        metadata: LlmRequestMetadata::default(),
        ..Default::default()
    };

    assert!(req.system.is_some());
    assert_eq!(req.messages.len(), 1);
}

#[test]
fn assistant_message_can_have_null_content_for_tool_calls() {
    let message = LlmMessage::Assistant {
        content: None,
        tool_calls: Vec::new(),
    };

    match message {
        LlmMessage::Assistant { content, .. } => assert!(content.is_none()),
        _ => panic!("expected assistant message"),
    }
}

#[test]
fn request_metadata_supports_timeout_and_tags() {
    let mut tags = BTreeMap::new();
    tags.insert("host".to_string(), "bridge-fixture".to_string());

    let metadata = LlmRequestMetadata {
        request_id: Some("req-1".to_string()),
        route_id: Some("primary".to_string()),
        timeout_override_ms: Some(45_000),
        total_timeout_ms: None,
        cancellation: None,
        tags,
        ..Default::default()
    };

    assert_eq!(metadata.timeout_override_ms, Some(45_000));
    assert_eq!(metadata.tags["host"], "bridge-fixture");
}

#[test]
fn image_content_supports_bytes_and_url_sources() {
    let bytes = LlmContentBlock::Image {
        media_type: "image/png".to_string(),
        source: LlmImageSource::Bytes(bytes::Bytes::from_static(b"png")),
    };
    let url = LlmContentBlock::Image {
        media_type: "image/png".to_string(),
        source: LlmImageSource::Url("https://example.invalid/image.png".to_string()),
    };

    assert!(matches!(
        bytes,
        LlmContentBlock::Image {
            source: LlmImageSource::Bytes(_),
            ..
        }
    ));
    assert!(matches!(
        url,
        LlmContentBlock::Image {
            source: LlmImageSource::Url(_),
            ..
        }
    ));
}

#[test]
fn v050_request_and_metadata_preserve_v048_json_and_roundtrip_new_fields() {
    let old_req = serde_json::json!({
        "messages": [],
        "system": null,
        "tools": [],
        "response_format": null,
        "temperature": null,
        "max_tokens": null,
        "metadata": {
            "request_id": null,
            "route_id": null,
            "timeout_override_ms": null,
            "cancellation": null,
            "tags": {}
        }
    });
    let restored: LlmRequest = serde_json::from_value(old_req.clone()).unwrap();
    assert_eq!(restored.tool_choice, None);
    assert_eq!(restored.top_p, None);
    assert_eq!(restored.stop_sequences, None);
    assert_eq!(restored.seed, None);
    assert_eq!(restored.metadata.execution_id, None);
    assert_eq!(restored.metadata.parent_execution_id, None);
    assert_eq!(serde_json::to_value(&restored).unwrap(), old_req);

    let built = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("decide".to_string())],
    }])
    .with_tool_choice(LlmToolChoice::Tool {
        name: "emit_decision".to_string(),
    })
    .with_response_format(LlmResponseFormat::JsonSchema {
        name: "decision_v1".to_string(),
        schema: serde_json::json!({
            "type": "object",
            "properties": { "action": { "type": "string" } },
            "required": ["action"]
        }),
        strict: true,
    })
    .with_temperature(0.1)
    .with_top_p(0.9)
    .with_max_tokens(256)
    .with_stop_sequences(vec!["</decision>".to_string()])
    .with_seed(42)
    .with_metadata(LlmRequestMetadata {
        request_id: Some("req-42".to_string()),
        execution_id: Some("exec-1".to_string()),
        parent_execution_id: Some("exec-0".to_string()),
        ..Default::default()
    });

    let serialized = serde_json::to_value(&built).unwrap();
    let roundtripped: LlmRequest = serde_json::from_value(serialized).unwrap();
    assert_eq!(roundtripped, built);

    // JsonSchema defaults `strict` to false when omitted in JSON.
    let schema_without_strict: LlmResponseFormat = serde_json::from_value(serde_json::json!({
        "JsonSchema": {
            "name": "plan_v1",
            "schema": { "type": "object" }
        }
    }))
    .unwrap();
    assert_eq!(
        schema_without_strict,
        LlmResponseFormat::JsonSchema {
            name: "plan_v1".to_string(),
            schema: serde_json::json!({ "type": "object" }),
            strict: false,
        }
    );

    // Exact snake_case JSON representation for all LlmToolChoice variants.
    assert_eq!(serde_json::to_value(LlmToolChoice::Auto).unwrap(), "auto");
    assert_eq!(serde_json::to_value(LlmToolChoice::None).unwrap(), "none");
    assert_eq!(
        serde_json::to_value(LlmToolChoice::Required).unwrap(),
        "required"
    );
    assert_eq!(
        serde_json::to_value(LlmToolChoice::Tool {
            name: "search".to_string(),
        })
        .unwrap(),
        serde_json::json!({ "tool": { "name": "search" } })
    );
}
