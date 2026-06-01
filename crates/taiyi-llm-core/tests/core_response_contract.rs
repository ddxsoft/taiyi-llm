use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmFinishReason, LlmResponse, LlmToolCall,
    LlmToolParameterSchema, LlmUsage, RawProviderResponse,
};

#[test]
fn response_can_carry_text_tool_calls_usage_and_finish_reason() {
    let response = LlmResponse {
        message: LlmAssistantMessage {
            content: vec![LlmContentBlock::Text("done".to_string())],
            tool_calls: vec![LlmToolCall {
                id: "call-1".to_string(),
                name: "read_file".to_string(),
                arguments_json: serde_json::json!({"path": "Cargo.toml"}),
            }],
        },
        usage: Some(LlmUsage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            total_tokens: Some(15),
        }),
        finish_reason: Some(LlmFinishReason::ToolCalls),
        raw_provider_response: None,
    };

    assert_eq!(response.message.tool_calls[0].name, "read_file");
    assert_eq!(response.usage.unwrap().total_tokens, Some(15));
}

#[test]
fn assistant_response_can_represent_empty_content_with_or_without_tool_calls() {
    let tool_only = LlmAssistantMessage {
        content: Vec::new(),
        tool_calls: vec![LlmToolCall {
            id: "call-1".to_string(),
            name: "lookup_project_status".to_string(),
            arguments_json: serde_json::json!({"project_id": "taiyi-llm"}),
        }],
    };
    let empty_text = LlmAssistantMessage {
        content: Vec::new(),
        tool_calls: Vec::new(),
    };

    assert!(tool_only.content.is_empty());
    assert_eq!(tool_only.tool_calls.len(), 1);
    assert!(empty_text.content.is_empty());
    assert!(empty_text.tool_calls.is_empty());
}

#[test]
fn raw_provider_response_is_excerpt_first() {
    let raw = RawProviderResponse {
        provider_id: "openai-compatible".to_string(),
        body_excerpt: "{\"id\":\"redacted\"}".to_string(),
        json: None,
    };

    assert!(raw.body_excerpt.contains("redacted"));
    assert!(raw.json.is_none());
}

#[test]
fn tool_parameter_schema_wraps_json_schema_value() {
    let schema = LlmToolParameterSchema {
        schema: serde_json::json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
            "required": ["path"]
        }),
    };

    assert_eq!(schema.schema["type"], "object");
}
