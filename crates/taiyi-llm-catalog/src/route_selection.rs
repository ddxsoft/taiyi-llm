use taiyi_llm_core::LlmUsage;
use taiyi_llm_reliable::LlmRoute;

use crate::{CapabilityRequirement, CostEstimate};

#[derive(Clone, Debug)]
pub struct RouteSelectionRequest {
    pub routes: Vec<LlmRoute>,
    pub requirement: CapabilityRequirement,
    pub usage: Option<LlmUsage>,
    pub order_by_estimated_cost: bool,
}

#[derive(Clone, Debug)]
pub struct RouteSelectionCandidate {
    pub route: LlmRoute,
    pub estimated_cost: Option<CostEstimate>,
}

#[derive(Debug)]
pub struct RouteSelection {
    pub supported: Vec<RouteSelectionCandidate>,
    pub rejected: Vec<RouteSelectionRejectedRoute>,
}

#[derive(Debug)]
pub struct RouteSelectionRejectedRoute {
    pub route_id: String,
    pub provider_id: String,
    pub model: String,
    pub reason: RouteSelectionRejectionReason,
}

#[derive(Debug)]
pub enum RouteSelectionRejectionReason {
    Catalog(crate::CatalogError),
    UnsupportedCapabilities(crate::CapabilityValidation),
}

#[derive(Debug, thiserror::Error)]
pub enum RouteSelectionError {
    #[error(transparent)]
    Catalog(#[from] crate::CatalogError),
}

pub fn select_catalog_routes(
    catalog: &crate::ModelCatalog,
    request: RouteSelectionRequest,
) -> Result<RouteSelection, RouteSelectionError> {
    let mut supported = Vec::new();
    let mut rejected = Vec::new();

    for route in request.routes {
        let validation = match catalog.validate_model_capabilities(
            &route.provider_id,
            &route.model,
            &request.requirement,
        ) {
            Ok(validation) => validation,
            Err(error) => {
                rejected.push(RouteSelectionRejectedRoute {
                    route_id: route.route_id,
                    provider_id: route.provider_id,
                    model: route.model,
                    reason: RouteSelectionRejectionReason::Catalog(error),
                });
                continue;
            }
        };

        match validation {
            crate::CapabilityValidation::Supported => supported.push(RouteSelectionCandidate {
                route,
                estimated_cost: None,
            }),
            unsupported @ crate::CapabilityValidation::Unsupported { .. } => {
                rejected.push(RouteSelectionRejectedRoute {
                    route_id: route.route_id,
                    provider_id: route.provider_id,
                    model: route.model,
                    reason: RouteSelectionRejectionReason::UnsupportedCapabilities(unsupported),
                });
            }
        }
    }

    Ok(RouteSelection {
        supported,
        rejected,
    })
}
