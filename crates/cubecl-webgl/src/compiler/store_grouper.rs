//! Merges stores of single words to adjacent addresses.

use core::ops::Range;

use itertools::Itertools;

use crate::host::{NodeId, SiteId};

/// Upper bound on the size of a group, which is the number of words in a texel.
const MAX_GROUP_STORES: usize = 4;

/// A store of one word that is already written to the code of a piece.
#[derive(Debug, Clone)]
pub struct WrittenStore {
    /// Identifies the access.
    pub site: SiteId,
    /// Binding that is written.
    pub buffer: usize,
    /// Name of the variable that holds the word index.
    pub word: String,
    /// Host expression for the word index.
    pub node: NodeId,
    /// Expression for the stored value, only valid at the position of the store.
    pub value: String,
    /// Range of the statement in the code.
    pub text: Range<usize>,
}

/// Groups adjacent stores in a block that have no other side effect between them.
///
/// # Guarantees
///
/// - The merged store is at the position of the last store of the group. It writes the values that
///   the original stores had at their own positions.
#[derive(Debug, Default)]
pub struct StoreGrouper {
    /// Consecutive stores to adjacent words.
    run: Vec<WrittenStore>,
}

impl StoreGrouper {
    /// Returns the last store, or `None` if there is none or the group is full.
    pub fn last(&self) -> Option<&WrittenStore> {
        let last = self.run.last();
        last.filter(|_| self.run.len() < MAX_GROUP_STORES)
    }

    /// Adds `store` to the current run.
    pub fn push(&mut self, store: WrittenStore) {
        self.run.push(store);
    }

    /// Merges the current run into one store in `text` and clears it. Returns the first word and
    /// the members of the group. In a run of three, only the first two are merged. A single store
    /// stays as it is, and the result is `None`.
    pub fn group(&mut self, text: &mut String) -> Option<(NodeId, Vec<SiteId>)> {
        let count = match self.run.len() {
            0 | 1 => 0,
            MAX_GROUP_STORES => MAX_GROUP_STORES,
            _ => 2,
        };
        let members = &self.run[..count];
        let group = members.first().map(|first| {
            write_group(members, text);
            let sites = members.iter().map(|store| store.site);
            (first.node, sites.collect())
        });
        self.run.clear();
        group
    }
}

/// Replaces the stores `members` in `text` with one store at the position of the last.
fn write_group(members: &[WrittenStore], text: &mut String) {
    let (count, first) = (members.len(), &members[0]);
    let values = members.iter().map(value_name).join(", ");
    let (buffer, word) = (first.buffer, &first.word);
    let mut store_all = format!("sg{count}_{buffer}({word}, uvec{count}({values}));\n");
    // Work backwards, so that the ranges of the earlier stores stay valid.
    for store in members.iter().rev() {
        let held = format!("uint {} = {};\n", value_name(store), store.value);
        let call = core::mem::take(&mut store_all);
        text.replace_range(store.text.clone(), &format!("{held}{call}"));
    }
}

/// Returns the name of the variable that holds the value of `store`.
fn value_name(store: &WrittenStore) -> String {
    format!("{}_v", store.word)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the code and the group after merging `count` stores in a row, with a line after
    /// each.
    fn grouped(count: u32) -> (String, Option<(NodeId, Vec<SiteId>)>) {
        let mut text = String::new();
        let mut grouper = StoreGrouper::default();
        for part in 0..count {
            let start = text.len();
            text.push_str(&format!("st_3(w{part}, a{part});\n"));
            grouper.push(WrittenStore {
                site: SiteId { operation: 0, part },
                buffer: 3,
                word: format!("w{part}"),
                node: 10 + part as usize,
                value: format!("a{part}"),
                text: start..text.len(),
            });
            text.push_str(&format!("a{part} = 0u;\n"));
        }
        let group = grouper.group(&mut text);
        (text, group)
    }

    #[test]
    fn a_group_stores_what_its_stores_did_where_the_last_stood() {
        let (text, _) = grouped(2);
        let expected = "\
uint w0_v = a0;
a0 = 0u;
uint w1_v = a1;
sg2_3(w0, uvec2(w0_v, w1_v));
a1 = 0u;
";
        assert_eq!(text, expected);
    }

    #[test]
    fn a_store_on_its_own_stays_as_it_is() {
        assert_eq!(grouped(1), ("st_3(w0, a0);\na0 = 0u;\n".into(), None));
    }

    #[test]
    fn the_third_store_of_a_run_is_on_its_own() {
        let (text, group) = grouped(3);
        assert!(text.contains("sg2_3(w0, ") && text.contains("st_3(w2, a2);"));
        let sites = [0, 1].map(|part| SiteId { operation: 0, part });
        assert_eq!(group, Some((10, sites.to_vec())));
    }

    #[test]
    fn a_run_as_long_as_a_group_takes_no_more() {
        let mut grouper = StoreGrouper::default();
        for part in 0..MAX_GROUP_STORES as u32 {
            assert!(part == 0 || grouper.last().is_some());
            grouper.push(WrittenStore {
                site: SiteId { operation: 0, part },
                buffer: 0,
                word: String::new(),
                node: 0,
                value: String::new(),
                text: 0..0,
            });
        }
        assert!(grouper.last().is_none());
    }
}
