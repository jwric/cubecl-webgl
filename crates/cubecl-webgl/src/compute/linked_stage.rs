//! The passes of a launch with their linked programs.

use std::sync::Arc;

use super::kernel_linker::LinkedShader;
use crate::launch::{CountPass, LaunchPlan};

/// Programs of a [`LogPass`](crate::launch::LogPass).
#[derive(Debug, Clone)]
pub struct LogShaders {
    /// Runs the units and logs their stores.
    pub log: Arc<LinkedShader>,
    /// Writes the logged stores to their addresses.
    pub scatter: Arc<LinkedShader>,
    /// Programs that pack the log, if it is packed.
    pub packing: Option<PackShaders>,
}

/// Programs that pack a log.
#[derive(Debug, Clone)]
pub struct PackShaders {
    /// Sums one level of a tally into the next.
    pub rise: Arc<LinkedShader>,
    /// Assigns a unit and its records to each fragment of the log.
    pub assign: Arc<LinkedShader>,
    /// Removes the gaps between records.
    pub pack: Arc<LinkedShader>,
}

/// Programs of a [`CountPass`].
#[derive(Debug, Clone)]
pub struct CountShaders {
    /// Runs the units and counts their stores.
    pub count: Arc<LinkedShader>,
    /// Sums one level of the tally into the next.
    pub rise: Arc<LinkedShader>,
}

/// A launch plan with its programs.
#[derive(Debug)]
pub struct LinkedPlan {
    /// The passes.
    pub plan: LaunchPlan,
    /// Program of each direct pass, in order.
    pub direct: Vec<Arc<LinkedShader>>,
    /// Programs of the log pass, if the plan has one.
    pub log: Option<LogShaders>,
}

/// The next stage of a launch, with its programs.
#[derive(Debug)]
pub enum LinkedStage {
    /// Counts records first, because the host needs their number to plan the launch.
    Count(CountPass, CountShaders),
    /// Runs the rest of the launch.
    Run(LinkedPlan),
}
