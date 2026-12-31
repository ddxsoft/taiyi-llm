//! Provider-neutral model catalog contracts for the Taiyi shared LLM provider layer.

pub mod capability;
pub mod cost;
pub mod error;
pub mod loader;
pub mod model;
pub mod provider;
pub mod route_selection;
pub mod source;
pub mod validation;

pub use capability::{
    validate_model_capabilities, CapabilityRequirement, CapabilityValidation,
    UnsupportedCapabilityReason,
};
pub use cost::{
    estimate_model_cost, CatalogCostEstimationError, CatalogCostEstimator, CostEstimate,
    CostEstimationError, ModelCost, TokenPrice, TokenPriceUnit,
};
pub use error::CatalogError;
pub use loader::{
    load_and_validate_model_catalog_json_file, load_model_catalog_json_file,
    parse_model_catalog_json,
};
pub use model::{ModelCapabilities, ModelCatalogEntry, ModelModality};
pub use provider::{ModelCatalog, ProviderCatalogEntry, ProviderKind};
pub use route_selection::{
    select_catalog_routes, RouteSelection, RouteSelectionCandidate, RouteSelectionError,
    RouteSelectionRejectedRoute, RouteSelectionRejectionReason, RouteSelectionRequest,
};
pub use source::CatalogSource;
pub use validation::validate_model_catalog;
