use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason,
    LlmMessage, LlmProviderError, LlmRequest, LlmRequestMetadata, LlmResponse, LlmResponseFormat,
    LlmStreamEvent, LlmTool, LlmToolCall, LlmToolChoice, LlmToolParameterSchema, LlmUsage,
    LlmUsageSource, RawProviderResponse,
};

#[test]
fn public_api_exports_core_contract_types() {
    let _request = LlmRequest {
        messages: vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hello".to_string())],
        }],
        system: None,
        tools: vec![LlmTool {
            name: "noop".to_string(),
            description: None,
            parameters: LlmToolParameterSchema {
                schema: serde_json::json!({"type": "object"}),
            },
        }],
        tool_choice: Some(LlmToolChoice::Auto),
        response_format: Some(LlmResponseFormat::Text),
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
        ..Default::default()
    };

    let _response = LlmResponse {
        message: LlmAssistantMessage {
            content: Vec::new(),
            tool_calls: vec![LlmToolCall {
                id: "call-1".to_string(),
                name: "noop".to_string(),
                arguments_json: serde_json::json!({}),
            }],
        },
        usage: Some(LlmUsage {
            input_tokens: Some(1),
            output_tokens: Some(1),
            total_tokens: Some(2),
            source: Some(LlmUsageSource::ProviderReported),
            ..Default::default()
        }),
        finish_reason: Some(LlmFinishReason::Stop),
        raw_provider_response: Some(RawProviderResponse {
            provider_id: "static".to_string(),
            body_excerpt: "{}".to_string(),
            json: None,
        }),
    };

    let _event = LlmStreamEvent::TextDelta("delta".to_string());
    let _kind = LlmFailureKind::Transient;
    let _err = LlmError::unsupported("no stream");
    let _provider_err = LlmProviderError {
        kind: LlmFailureKind::Transient,
        provider_id: None,
        model: None,
        status: None,
        body_excerpt: None,
        retry_after_ms: None,
        source: None,
    };

    fn accepts_driver_trait<T: LlmDriver + ?Sized>(_driver: &T) {}
    let _ = accepts_driver_trait::<dyn LlmDriver>;
}
