//! Searches for an order of the atomic operations on one word that explains what they returned.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use itertools::Itertools;

use super::program::AtomicOp;

/// Maximum number of steps when searching for one order.
const MAX_TRIES: usize = 200_000;
/// Maximum number of states to visit when searching all orders.
const MAX_STATES: usize = 100_000;

/// An atomic operation that a unit performed on a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    /// The unit. Its operations keep their order.
    pub unit: u32,
    pub cube: u32,
    /// The epoch of its cube, which increases at each barrier. The cube's operations of earlier
    /// epochs come first.
    pub epoch: u32,
    pub op: AtomicOp,
    pub value: u32,
    /// The expected value of a compare-exchange.
    pub compare: u32,
    /// The value that it returned, if known.
    pub returned: Option<u32>,
}

/// The value of a word after its operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ending {
    /// The same value for every order that explains what the operations returned.
    Exactly(u32),
    /// One of these values, depending on the order.
    OneOf(Vec<u32>),
    /// No order explains what the operations returned.
    Never,
    /// The search gave up.
    Unknown,
}

impl Ending {
    /// Returns whether the word may contain `value`.
    pub fn allows(&self, value: u32) -> bool {
        match self {
            Self::Exactly(end) => *end == value,
            Self::OneOf(ends) => ends.contains(&value),
            Self::Never => false,
            Self::Unknown => true,
        }
    }
}

/// Finds the final value of a word from the operations on it.
#[derive(Debug)]
pub struct OrderFinder<'a> {
    /// The operations. Those of the same unit are in order.
    events: &'a [Event],
    /// The value of the word before them.
    start: u32,
}

/// An operation that has a position in the order.
#[derive(Debug)]
struct Placed {
    /// Index of its unit in [`Pending::queues`].
    queue: usize,
    /// The value of the word before it.
    before: u32,
    /// The other units whose next operation would have fit here.
    others: Vec<usize>,
}

/// The operations of a word and how many of them have a position in the order.
#[derive(Debug)]
struct Pending<'a> {
    /// The operations of each unit.
    queues: Vec<Vec<&'a Event>>,
    /// How many operations of each unit are placed.
    placed_counts: Vec<usize>,
    /// How many operations are left, by cube and epoch.
    left: HashMap<u32, BTreeMap<u32, usize>>,
}

impl<'a> OrderFinder<'a> {
    pub fn new(events: &'a [Event], start: u32) -> Self {
        Self { events, start }
    }

    /// Returns the value of the word after the operations.
    pub fn find(&self) -> Ending {
        let is_lone = self.events.iter().map(|event| event.unit).all_equal();
        let is_stored = self.events.iter().all(|event| event.op == AtomicOp::Store);
        let is_noted = self.events.iter().all(|event| event.returned.is_some());
        let mut families = self.events.iter().map(|event| event.op.family());
        let family = families.all_equal_value().ok().flatten();
        match (is_lone, is_stored, is_noted, family) {
            (true, ..) => self.replayed(),
            (_, true, ..) => self.stored(),
            (_, _, true, _) => self.searched(),
            // This doesn't check the returned values that are known. Every order has the same
            // result.
            (_, _, _, Some(_)) => Ending::Exactly(self.folded()),
            _ => self.explored(),
        }
    }
}

impl OrderFinder<'_> {
    /// Replays the operations of a single unit, which have only one order.
    fn replayed(&self) -> Ending {
        let end = self.events.iter().try_fold(self.start, |held, event| {
            let is_explained = event.returned.is_none_or(|returned| returned == held);
            is_explained.then(|| event.op.apply(held, event.value, event.compare))
        });
        end.map_or(Ending::Never, Ending::Exactly)
    }

    /// Finds the result of plain stores. Each unit's last store may be the last one of all, unless
    /// its cube stored again after a barrier.
    fn stored(&self) -> Ending {
        let last_epochs = self.events.iter().map(|event| (event.cube, event.epoch));
        let last_epochs: HashMap<u32, u32> = last_epochs.into_grouping_map().max();
        let last = self
            .events
            .iter()
            .filter(|event| last_epochs[&event.cube] == event.epoch);
        let by_unit: BTreeMap<u32, u32> = last.map(|event| (event.unit, event.value)).collect();
        let ends = by_unit.into_values().unique().collect_vec();
        match ends[..] {
            [end] => Ending::Exactly(end),
            _ => Ending::OneOf(ends),
        }
    }

    fn folded(&self) -> u32 {
        let events = self.events.iter();
        events.fold(self.start, |held, event| {
            event.op.apply(held, event.value, event.compare)
        })
    }

    /// Searches all orders. Each combination of placed operations and current value is only visited
    /// once.
    fn explored(&self) -> Ending {
        let mut pending = Pending::new(self.events);
        let mut open = vec![(pending.placed_counts.clone(), self.start)];
        let mut seen: HashSet<(Vec<usize>, u32)> = open.iter().cloned().collect();
        let mut ends = BTreeSet::new();
        while let Some((placed_counts, held)) = open.pop() {
            if seen.len() > MAX_STATES {
                return Ending::Unknown;
            }
            pending.placed_counts = placed_counts;
            if pending.is_done() {
                ends.insert(held);
            }
            for (placed_counts, held) in pending.following(held) {
                let is_new = seen.insert((placed_counts.clone(), held));
                open.extend(is_new.then_some((placed_counts, held)));
            }
        }
        let ends = ends.into_iter().collect_vec();
        match ends[..] {
            [] => Ending::Never,
            [end] => Ending::Exactly(end),
            _ => Ending::OneOf(ends),
        }
    }

    /// Places one operation after another, each where the word contains the value that it returned.
    fn searched(&self) -> Ending {
        let mut pending = Pending::new(self.events);
        let mut order: Vec<Placed> = Vec::new();
        let mut held = self.start;
        for _ in 0..MAX_TRIES {
            if order.len() == self.events.len() {
                return Ending::Exactly(held);
            }
            let mut fitting = pending.fitting(held);
            let next = fitting.pop().map(|queue| (queue, fitting));
            let next = next.or_else(|| {
                // Nothing fits, so go back to the last operation that had an alternative.
                core::iter::from_fn(|| order.pop()).find_map(|mut last| {
                    pending.take_back(last.queue);
                    held = last.before;
                    last.others.pop().map(|queue| (queue, last.others))
                })
            });
            let Some((queue, others)) = next else {
                return Ending::Never;
            };
            let event = pending.place(queue);
            order.push(Placed {
                queue,
                before: held,
                others,
            });
            held = event.op.apply(held, event.value, event.compare);
        }
        Ending::Unknown
    }
}

impl<'a> Pending<'a> {
    fn new(events: &'a [Event]) -> Self {
        let by_unit = events.iter().map(|event| (event.unit, event));
        let by_unit = by_unit.into_group_map();
        let queues = by_unit.into_iter().sorted_by_key(|(unit, _)| *unit);
        let queues = queues.map(|(_, queue)| queue).collect_vec();
        let mut left: HashMap<u32, BTreeMap<u32, usize>> = HashMap::new();
        for event in events {
            let epochs = left.entry(event.cube).or_default();
            *epochs.entry(event.epoch).or_default() += 1;
        }
        Self {
            placed_counts: vec![0; queues.len()],
            queues,
            left,
        }
    }

    /// Returns the units whose next operation may follow when the word contains `held`. If one of
    /// these operations leaves the word unchanged, only its unit is returned, since it can't come
    /// too early.
    fn fitting(&self, held: u32) -> Vec<usize> {
        let next = |queue: usize| self.queues[queue].get(self.placed_counts[queue]);
        let fits = |event: &Event| {
            let mut epochs = self.left[&event.cube].iter();
            let first_left = epochs.find(|(_, count)| **count > 0);
            let is_ready = first_left.is_some_and(|(epoch, _)| *epoch == event.epoch);
            is_ready && event.returned == Some(held)
        };
        let fitting =
            (0..self.queues.len()).filter(|queue| next(*queue).is_some_and(|it| fits(it)));
        let fitting = fitting.collect_vec();
        let is_neutral = |queue: &&usize| {
            let event = next(**queue);
            event.is_some_and(|event| event.op.apply(held, event.value, event.compare) == held)
        };
        let neutral = fitting.iter().find(is_neutral).copied();
        neutral.map_or(fitting, |queue| vec![queue])
    }

    fn is_done(&self) -> bool {
        let mut queues = self.queues.iter().zip(&self.placed_counts);
        queues.all(|(queue, count)| queue.len() == *count)
    }

    /// Returns the states that may follow when the word contains `held`, each with the number of
    /// placed operations per unit and the new value.
    fn following(&self, held: u32) -> Vec<(Vec<usize>, u32)> {
        let next = |queue: usize| self.queues[queue].get(self.placed_counts[queue]);
        let nexts = (0..self.queues.len()).filter_map(|queue| Some((queue, *next(queue)?)));
        let nexts = nexts.collect_vec();
        let is_ready = |event: &Event| {
            let mut others = nexts.iter().filter(|(_, other)| other.cube == event.cube);
            others.all(|(_, other)| event.epoch <= other.epoch)
        };
        let fits = |event: &Event| event.returned.is_none_or(|returned| returned == held);
        let placed = nexts
            .iter()
            .filter(|(_, event)| is_ready(event) && fits(event));
        let placed = placed.map(|(queue, event)| {
            let mut placed_counts = self.placed_counts.clone();
            placed_counts[*queue] += 1;
            let held = event.op.apply(held, event.value, event.compare);
            (placed_counts, held)
        });
        placed.collect()
    }

    fn place(&mut self, queue: usize) -> &'a Event {
        let event = self.queues[queue][self.placed_counts[queue]];
        self.placed_counts[queue] += 1;
        *self.left_in(event) -= 1;
        event
    }

    fn take_back(&mut self, queue: usize) {
        self.placed_counts[queue] -= 1;
        let event = self.queues[queue][self.placed_counts[queue]];
        *self.left_in(event) += 1;
    }

    fn left_in(&mut self, event: &Event) -> &mut usize {
        let epochs = self.left.get_mut(&event.cube);
        let count = epochs.and_then(|epochs| epochs.get_mut(&event.epoch));
        count.expect("every operation should have been counted")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(unit: u32, op: AtomicOp, value: u32, returned: Option<u32>) -> Event {
        Event {
            unit,
            cube: 0,
            epoch: 0,
            op,
            value,
            compare: 0,
            returned,
        }
    }

    #[test]
    fn sums_that_follow_from_each_other_have_an_order() {
        let sums = [(5, 7), (0, 5), (12, 1)].into_iter().zip(0..);
        let events =
            sums.map(|((returned, value), unit)| event(unit, AtomicOp::Add, value, Some(returned)));
        let events = events.collect_vec();
        assert_eq!(OrderFinder::new(&events, 0).find(), Ending::Exactly(13));
        assert_eq!(OrderFinder::new(&events, 1).find(), Ending::Never);
    }

    #[test]
    fn a_way_that_ends_early_is_taken_back() {
        // Three exchanges returned 1. The one that stores 9 has to come last, since none returned
        // 9.
        let events = [
            event(0, AtomicOp::Exchange, 1, Some(1)),
            event(1, AtomicOp::Exchange, 2, Some(1)),
            event(2, AtomicOp::Exchange, 1, Some(2)),
            event(3, AtomicOp::Exchange, 9, Some(1)),
        ];
        assert_eq!(OrderFinder::new(&events, 1).find(), Ending::Exactly(9));
    }

    #[test]
    fn an_operation_waits_for_those_before_its_units_met() {
        let late = |event: Event| Event { epoch: 1, ..event };
        let events = [
            event(0, AtomicOp::Add, 1, Some(0)),
            late(event(1, AtomicOp::Load, 0, Some(0))),
        ];
        assert_eq!(OrderFinder::new(&events, 0).find(), Ending::Never);
    }

    #[test]
    fn any_units_last_store_may_be_the_last() {
        let events = [
            event(0, AtomicOp::Store, 1, None),
            event(0, AtomicOp::Store, 2, None),
            event(1, AtomicOp::Store, 3, None),
        ];
        let ending = OrderFinder::new(&events, 0).find();
        assert_eq!([1, 2, 3].map(|end| ending.allows(end)), [false, true, true]);
    }

    #[test]
    fn unlike_operations_nobody_noted_end_as_some_order_does() {
        let events = [
            event(0, AtomicOp::Add, 1, None),
            event(0, AtomicOp::Max, 9, None),
            event(1, AtomicOp::Add, 2, None),
        ];
        let ending = OrderFinder::new(&events, 5).find();
        let allowed = [8, 9, 11, 12].map(|end| ending.allows(end));
        assert_eq!(allowed, [false, true, true, false]);
    }

    #[test]
    fn what_one_unit_noted_leaves_fewer_orders_of_the_others() {
        let events = [
            event(0, AtomicOp::Add, 1, None),
            event(1, AtomicOp::Max, 9, Some(6)),
        ];
        assert_eq!(OrderFinder::new(&events, 5).find(), Ending::Exactly(9));
        assert_eq!(OrderFinder::new(&events, 6).find(), Ending::Exactly(10));
        assert_eq!(OrderFinder::new(&events, 7).find(), Ending::Never);
    }

    #[test]
    fn too_many_orders_are_not_judged() {
        let events = (0..40).map(|unit| {
            let op = [AtomicOp::Add, AtomicOp::Max][unit as usize % 2];
            event(unit, op, unit * 37, None)
        });
        let events = events.collect_vec();
        assert_eq!(OrderFinder::new(&events, 0).find(), Ending::Unknown);
    }
}
