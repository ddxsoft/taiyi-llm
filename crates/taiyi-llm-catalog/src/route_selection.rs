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
