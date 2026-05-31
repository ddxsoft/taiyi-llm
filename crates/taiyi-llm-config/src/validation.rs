#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RuntimeConfigError {}

pub fn validate_runtime_config(
    _config: &crate::provider::LlmRuntimeConfig,
) -> Result<(), RuntimeConfigError> {
    Ok(())
}
