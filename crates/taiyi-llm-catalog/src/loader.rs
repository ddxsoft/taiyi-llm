use crate::{CatalogError, ModelCatalog};

pub fn parse_model_catalog_json(_input: &str) -> Result<ModelCatalog, CatalogError> {
    Ok(ModelCatalog::default())
}

pub fn load_model_catalog_json_file(
    _path: impl AsRef<std::path::Path>,
) -> Result<ModelCatalog, CatalogError> {
    Ok(ModelCatalog::default())
}
