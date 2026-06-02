#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("failed to parse catalog json")]
    Json(#[from] serde_json::Error),
    #[error("failed to read catalog file {path}")]
    ReadFile {
        path: String,
        #[source]
        source: std::io::Error,
    },
}
