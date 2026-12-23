//! Preserves the order of a unit's own loads and stores.
//!
//! A store isn't visible until its pass ends. A unit that loads what it stored earlier has to get
//! the value from a variable that holds it, or from memory in a later pass, after the kernel is
//! split between the store and the load.

use std::collections::BTreeSet;

/// Identifies an access of a kernel, independent of how the kernel is compiled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SiteId {
    /// Number of the operation in the kernel.
    pub operation: u32,
    /// Index among the accesses of the operation.
    pub part: u32,
}

/// A store whose last value is kept in a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeldStore {
    /// The store.
    pub site: SiteId,
    /// Number of words stored.
    pub word_count: u32,
    /// Whether the first word is a multiple of `word_count` on every unit.
    pub is_aligned: bool,
}

/// A load that checks a held store before it reads memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Forward {
    /// The load.
    pub load: SiteId,
    /// The store it checks.
    pub store: HeldStore,
}

/// A point where a kernel is split, so that later accesses see earlier ones in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OrderCut {
    /// Between two operations, inside only those loops that contain both.
    Between {
        /// Number of the operation before the split.
        earlier: u32,
        /// Number of the operation after the split.
        later: u32,
    },
    /// Between the iterations of the loop with this operation number.
    Iterations(u32),
}

/// Changes to a kernel that let its units see their own stores. They depend on where the launch's
/// bindings are, and most kernels need none.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct KeptOrder {
    /// Loads that may take their value from a variable.
    pub forwards: BTreeSet<Forward>,
    /// Points where the kernel is split.
    pub cuts: BTreeSet<OrderCut>,
}

impl KeptOrder {
    /// Returns whether the kernel runs unchanged.
    pub fn is_empty(&self) -> bool {
        self.forwards.is_empty() && self.cuts.is_empty()
    }

    /// Returns the stores that `load` checks.
    pub fn held_for(&self, load: SiteId) -> impl Iterator<Item = HeldStore> {
        let forwards = self.forwards.iter();
        let forwards = forwards.filter(move |forward| forward.load == load);
        forwards.map(|forward| forward.store)
    }

    /// Returns the held store at `site`, if any load checks it.
    pub fn held(&self, site: SiteId) -> Option<HeldStore> {
        let mut stores = self.forwards.iter().map(|forward| forward.store);
        stores.find(|store| store.site == site)
    }

    /// Returns the other stores checked by the loads that check the store at `site`.
    pub fn held_beside(&self, site: SiteId) -> BTreeSet<HeldStore> {
        let loads = self.forwards.iter();
        let loads = loads.filter(|forward| forward.store.site == site);
        let beside = loads.flat_map(|forward| self.held_for(forward.load));
        beside.filter(|store| store.site != site).collect()
    }

    /// Returns whether `load` checks the store at `site`.
    pub fn forwards(&self, site: SiteId, load: SiteId) -> bool {
        self.held_for(load).any(|store| store.site == site)
    }

    /// Returns the union of both sets of changes.
    pub fn joined(&self, other: &Self) -> Self {
        Self {
            forwards: self.forwards.union(&other.forwards).copied().collect(),
            cuts: self.cuts.union(&other.cuts).copied().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(operation: u32) -> SiteId {
        SiteId { operation, part: 0 }
    }

    fn forward(store: u32, load: u32) -> Forward {
        Forward {
            load: site(load),
            store: HeldStore {
                site: site(store),
                word_count: 1,
                is_aligned: true,
            },
        }
    }

    #[test]
    fn stores_one_load_looks_at_are_beside_each_other() {
        let order = KeptOrder {
            forwards: BTreeSet::from([forward(1, 9), forward(2, 9), forward(3, 8)]),
            cuts: BTreeSet::new(),
        };
        let beside = |store| {
            let stores = order.held_beside(site(store)).into_iter();
            stores.map(|store| store.site.operation).collect::<Vec<_>>()
        };
        assert_eq!(beside(1), [2]);
        assert_eq!(beside(3), [0; 0]);
    }
}
