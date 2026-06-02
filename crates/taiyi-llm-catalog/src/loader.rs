use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::{CatalogError, ModelCatalog};

pub fn parse_model_catalog_json(input: &str) -> Result<ModelCatalog, CatalogError> {
    Ok(serde_json::from_str(input)?)
}

pub fn load_model_catalog_json_file(
    path: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    let path = path.as_ref();
    let input = read_catalog_file(path)?;
    parse_model_catalog_json(&input)
}

fn read_catalog_file(path: &Path) -> Result<String, CatalogError> {
    match fs::read_to_string(path) {
        Ok(input) => Ok(input),
        Err(source) if path.is_relative() => {
            let workspace_path = workspace_relative_path(path);
            fs::read_to_string(&workspace_path).map_err(|_| CatalogError::ReadFile {
                path: path.display().to_string(),
                source,
            })
        }
        Err(source) => Err(CatalogError::ReadFile {
            path: path.display().to_string(),
            source,
        }),
    }
}

fn workspace_relative_path(path: &Path) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(path)
}
