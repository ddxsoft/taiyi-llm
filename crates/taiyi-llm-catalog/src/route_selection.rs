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
    #[error(transparent)]
    Cost(#[from] crate::CostEstimationError),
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
            crate::CapabilityValidation::Supported => {
                let estimated_cost = match request.usage.as_ref() {
                    Some(usage) => match catalog.estimate_model_cost(
                        &route.provider_id,
                        &route.model,
                        Some(usage),
                    ) {
                        Ok(cost) => Some(cost),
                        Err(crate::CatalogCostEstimationError::Cost(
                            crate::CostEstimationError::MissingPriceMetadata { .. },
                        )) => None,
                        Err(crate::CatalogCostEstimationError::Cost(error)) => {
                            return Err(RouteSelectionError::Cost(error));
                        }
                        Err(crate::CatalogCostEstimationError::Catalog(error)) => {
                            return Err(RouteSelectionError::Catalog(error));
                        }
                    },
                    None => None,
                };
                supported.push(RouteSelectionCandidate {
                    route,
                    estimated_cost,
                });
            }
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

    if request.order_by_estimated_cost {
        let mut currency: Option<&str> = None;
        for cost in supported
            .iter()
            .filter_map(|candidate| candidate.estimated_cost.as_ref())
        {
            if let Some(first) = currency {
                if first != cost.currency {
                    return Err(crate::CostEstimationError::MixedCurrency {
                        input_currency: first.to_string(),
                        output_currency: cost.currency.clone(),
                    }
                    .into());
                }
            } else {
                currency = Some(&cost.currency);
            }
        }
        supported.sort_by(
            |left, right| match (&left.estimated_cost, &right.estimated_cost) {
                (Some(left_cost), Some(right_cost)) => left_cost
                    .total_cost_microunits
                    .cmp(&right_cost.total_cost_microunits)
                    .then_with(|| left.route.route_id.cmp(&right.route.route_id)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => left.route.route_id.cmp(&right.route.route_id),
            },
        );
    }

    Ok(RouteSelection {
        supported,
        rejected,
    })
}
