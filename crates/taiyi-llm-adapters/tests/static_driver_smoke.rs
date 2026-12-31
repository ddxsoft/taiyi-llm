use taiyi_llm_adapters::{StaticDriver, StaticDriverFixture};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmRequest, LlmRequestMetadata,
};

fn empty_request() -> LlmRequest {
    LlmRequest {
        messages: Vec::new(),
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
        ..Default::default()
    }
}

#[tokio::test]
async fn returns_deterministic_final_text() {
    let driver = StaticDriver::from_text("static answer");
    let response = driver.complete(empty_request()).await.unwrap();

    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("static answer".to_string())]
    );
    assert!(response.message.tool_calls.is_empty());
}

#[tokio::test]
async fn returns_deterministic_tool_call() {
    let driver = StaticDriver::from_tool_call(
        "call-1",
        "read_file",
        serde_json::json!({"path": "Cargo.toml"}),
    );
    let response = driver.complete(empty_request()).await.unwrap();

    assert_eq!(response.message.tool_calls[0].name, "read_file");
    assert_eq!(
        response.message.tool_calls[0].arguments_json["path"],
        "Cargo.toml"
    );
}

#[tokio::test]
async fn returns_deterministic_error_fixture() {
    let driver = StaticDriver::from_error(LlmFailureKind::ProviderOverloaded);
    let err = driver.complete(empty_request()).await.unwrap_err();

    assert!(matches!(
        err,
        LlmError::Provider(provider) if provider.kind == LlmFailureKind::ProviderOverloaded
    ));
}

#[test]
fn fixture_type_is_public() {
    let _ = std::mem::size_of::<StaticDriverFixture>();
}
