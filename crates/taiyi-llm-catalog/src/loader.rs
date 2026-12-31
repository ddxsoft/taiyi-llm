use std::{fs, path::Path};

use crate::{validate_model_catalog, CatalogError, ModelCatalog};

pub fn parse_model_catalog_json(input: &str) -> Result<ModelCatalog, CatalogError> {
    Ok(serde_json::from_str(input)?)
}

pub fn load_model_catalog_json_file(path: impl AsRef<Path>) -> Result<ModelCatalog, CatalogError> {
    let path = path.as_ref();
    let input = fs::read_to_string(path).map_err(|source| CatalogError::ReadFile {
        path: path.display().to_string(),
        source,
    })?;
    parse_model_catalog_json(&input)
}

pub fn load_and_validate_model_catalog_json_file(
    path: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    let catalog = load_model_catalog_json_file(path)?;
    validate_model_catalog(&catalog)?;
    Ok(catalog)
}
