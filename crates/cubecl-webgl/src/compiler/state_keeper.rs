//! Saves the state of units at the end of a piece and restores it in later ones.

use std::collections::{BTreeMap, BTreeSet};

use itertools::Itertools;

use super::{
    glsl_type::{GlslLeaf, GlslType},
    host_recorder::{AccessSpan, HostRecorder},
    phased_kernel::StateLayout,
    piece_splitter::{ItemId, StateItem},
};
use crate::host::{AccessKind, HostNode, IntRange, NodeId, SiteId};

const TEXEL_WORDS: u32 = 4;
const LANES: [&str; 4] = ["x", "y", "z", "w"];

/// The items a piece uses.
#[derive(Debug, Clone, Default)]
pub struct PieceItems {
    /// Items the piece declares.
    pub named: BTreeSet<ItemId>,
    /// Items whose saved value the piece needs.
    pub loaded: BTreeSet<ItemId>,
    /// Items the piece sets.
    pub stored: BTreeSet<ItemId>,
}

/// The GLSL that restores and saves items around the body of a piece.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeptText {
    /// Declares the items.
    pub declared: String,
    /// Restores the items the piece needs and sets the others to zero.
    pub before: String,
    /// Saves the items that later pieces need.
    pub after: String,
}

/// Assigns saved items to words and generates the code that saves and restores them.
#[derive(Debug)]
pub struct StateKeeper<'a> {
    items: &'a [StateItem],
    pieces: &'a [PieceItems],
    /// First and last piece of each loop, inner loops first.
    loops: &'a [(usize, usize)],
    /// Lifetime of each item, by position.
    held: Vec<Lifetime>,
    /// First word of each item, by position.
    starts: Vec<u32>,
    layout: StateLayout,
}

impl<'a> StateKeeper<'a> {
    /// Allocates words for `items`. The `pieces` run in order, except that `loops` repeat.
    pub fn new(
        items: &'a [StateItem],
        pieces: &'a [PieceItems],
        loops: &'a [(usize, usize)],
    ) -> Self {
        let held = (0..items.len()).map(|item| {
            let named = pieces.iter().positions(|piece| piece.named.contains(&item));
            Lifetime::new(named, loops)
        });
        let held: Vec<Option<Lifetime>> = held.collect();
        let sizes = items.iter().zip(&held).map(|(item, held)| match held {
            Some(_) => kept_word_count(item),
            None => 0,
        });
        let sizes = sizes.collect_vec();
        let held = held
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect_vec();
        let (starts, layout) = allocate(&held.iter().copied().zip(sizes).collect_vec());
        Self {
            items,
            pieces,
            loops,
            held,
            starts,
            layout,
        }
    }

    /// Returns the layout of the saved words.
    pub fn layout(&self) -> StateLayout {
        self.layout
    }

    /// Returns the first word of each item.
    pub fn first_words(&self) -> &[u32] {
        &self.starts
    }

    /// Returns the code that goes around the piece at `position`, and records its loads and stores
    /// in `recorder`. The saved words are in the bindings from `first_binding` on.
    pub fn keep_items(
        &self,
        position: usize,
        first_binding: usize,
        recorder: &mut HostRecorder,
        type_name: impl Fn(&GlslType) -> String,
    ) -> KeptText {
        let items = &self.pieces[position];
        let mut text = KeptText::default();
        let mut texels = BTreeSet::new();
        for item in &items.loaded {
            texels.extend(self.words(*item).map(|(_, word)| word / TEXEL_WORDS));
        }
        for texel in &texels {
            let (binding, word) =
                self.record_texel(*texel, first_binding, recorder, AccessKind::Load);
            text.before
                .push_str(&format!("uvec4 q{texel} = ld4_{binding}({word});\n"));
        }
        for item in &items.named {
            let StateItem { ty, name, followed } = &self.items[*item];
            let type_name = type_name(ty);
            text.declared.push_str(&format!("{type_name} {name};\n"));
            let zero = ty.scalar().filter(|_| followed.is_none());
            let zero = zero.map(|scalar| scalar.as_zero());
            let zero = zero.map(|zero| format!("{name} = {type_name}({zero});\n"));
            text.before.push_str(&zero.unwrap_or_default());
            if let Some(word) = followed {
                let index = word.index;
                text.before
                    .push_str(&format!("{name} = {type_name}(phase_word({index}));\n"));
            }
            for (leaf, word) in self.words(*item).filter(|_| items.loaded.contains(item)) {
                let words = format!("q{}.{}", word / TEXEL_WORDS, lanes(&leaf, word));
                let value = leaf.scalar.to_value(leaf.lane_count, &words);
                text.before
                    .push_str(&format!("{name}{} = {value};\n", leaf.path));
            }
        }
        let mut stores: BTreeMap<u32, [Option<String>; 4]> = BTreeMap::new();
        for item in items
            .stored
            .iter()
            .filter(|item| self.is_needed_after(**item, position))
        {
            for (leaf, word) in self.words(*item) {
                let value = format!("{}{}", self.items[*item].name, leaf.path);
                let texel = stores.entry(word / TEXEL_WORDS).or_default();
                for lane in 0..leaf.lane_count {
                    let part = match leaf.lane_count {
                        1 => value.clone(),
                        _ => format!("{value}[{lane}]"),
                    };
                    texel[(word % TEXEL_WORDS) as usize + lane] =
                        Some(leaf.scalar.to_words(1, &part));
                }
            }
        }
        for (texel, words) in stores {
            let store = self.store_texel(texel, &words, position, first_binding, recorder);
            text.after.push_str(&store);
        }
        text
    }
}

impl StateKeeper<'_> {
    /// Returns each leaf of `item` with its first word, or nothing if the host tracks the item.
    fn words(&self, item: ItemId) -> impl Iterator<Item = (GlslLeaf, u32)> {
        let start = self.starts[item];
        let kept = core::iter::once(&self.items[item]);
        let kept = kept.filter(|item| item.followed.is_none());
        kept.flat_map(|item| kept_leaves(&item.ty).0)
            .map(move |(leaf, word)| (leaf, start + word as u32))
    }

    /// Returns whether a piece that may run after the one at `position` needs the value it leaves
    /// in `item`.
    fn is_needed_after(&self, item: ItemId, position: usize) -> bool {
        let mut readers = self
            .pieces
            .iter()
            .positions(|piece| piece.loaded.contains(&item));
        readers.any(|reader| {
            let holds = |(first, last): &(usize, usize)| {
                (*first..=*last).contains(&reader) && (*first..=*last).contains(&position)
            };
            reader > position || self.loops.iter().any(holds)
        })
    }

    /// Returns whether `word` belongs to an item that is live in the piece at `position`.
    fn is_held(&self, word: u32, position: usize) -> bool {
        let mut items = 0..self.items.len();
        items.any(|item| {
            let held = self.held[item];
            let start = self.starts[item];
            let end = start + kept_word_count(&self.items[item]) as u32;
            (held.first..=held.last).contains(&position) && (start..end).contains(&word)
        })
    }

    fn store_texel(
        &self,
        texel: u32,
        words: &[Option<String>; 4],
        position: usize,
        first_binding: usize,
        recorder: &mut HostRecorder,
    ) -> String {
        let numbered = (texel * TEXEL_WORDS..).zip(words);
        let is_whole = numbered
            .clone()
            .all(|(word, value)| value.is_some() || !self.is_held(word, position));
        if is_whole {
            let (binding, word) =
                self.record_texel(texel, first_binding, recorder, AccessKind::Store);
            let values = words.iter().map(|value| value.as_deref().unwrap_or("0u"));
            return format!("st4_{binding}({word}, uvec4({}));\n", values.format(", "));
        }
        let stores = numbered.filter_map(|(word, value)| {
            let value = value.as_ref()?;
            let (binding, at) =
                self.record_words(word, 1, first_binding, recorder, AccessKind::Store);
            Some(format!("st_{binding}({at}, {value});\n"))
        });
        stores.collect()
    }

    fn record_texel(
        &self,
        texel: u32,
        first_binding: usize,
        recorder: &mut HostRecorder,
        kind: AccessKind,
    ) -> (usize, String) {
        self.record_words(
            texel * TEXEL_WORDS,
            TEXEL_WORDS,
            first_binding,
            recorder,
            kind,
        )
    }

    /// Records an access to `word_count` words of the unit's state from `word` on. Returns their
    /// binding and the GLSL expression for the first word.
    fn record_words(
        &self,
        word: u32,
        word_count: u32,
        first_binding: usize,
        recorder: &mut HostRecorder,
        kind: AccessKind,
    ) -> (usize, String) {
        let place = self.layout.place(word);
        let buffer = first_binding + place.plane as usize;
        let (stride, offset) = (self.layout.stride_words(), place.texel_word + place.lane);
        let span = AccessSpan {
            buffer,
            word: unit_word(recorder, stride, offset),
            word_count,
            is_aligned: true,
        };
        // A piece loads its state before it stores any, so a unit never loads its own stores here.
        recorder.record_access(SiteId::default(), kind, span);
        (buffer, format!("unit_index * {stride}u + {offset}u"))
    }
}

/// Records the address of a word, `offset` words into the unit's own range of `stride` words.
pub fn unit_word(recorder: &mut HostRecorder, stride: u32, offset: u32) -> NodeId {
    let unit = recorder.record_expr(HostNode::UnitIndex, IntRange::U32);
    let stride = recorder.record_constant(stride.into());
    let start = recorder.record_expr(HostNode::Mul(unit, stride), IntRange::U32);
    let offset = recorder.record_constant(offset.into());
    recorder.record_expr(HostNode::Add(start, offset), IntRange::U32)
}

/// Returns the number of saved words `item` takes.
fn kept_word_count(item: &StateItem) -> usize {
    match item.followed {
        Some(_) => 0,
        None => kept_leaves(&item.ty).1,
    }
}

/// Returns the swizzle that selects `leaf` in its texel, where `word` is its first word.
fn lanes(leaf: &GlslLeaf, word: u32) -> String {
    let first = (word % TEXEL_WORDS) as usize;
    LANES[first..first + leaf.lane_count].concat()
}

/// Returns the leaves of `ty` with the first word of each, and the total number of words. No leaf
/// crosses a texel boundary if the value starts at one or fits in the rest of its texel.
fn kept_leaves(ty: &GlslType) -> (Vec<(GlslLeaf, usize)>, usize) {
    let mut end = 0;
    let leaves = ty.leaves().into_iter().map(|leaf| {
        let room = TEXEL_WORDS as usize - end % TEXEL_WORDS as usize;
        let start = match leaf.lane_count > room {
            true => end + room,
            false => end,
        };
        end = start + leaf.lane_count;
        (leaf, start)
    });
    let leaves = leaves.collect();
    (leaves, end)
}

/// The range of pieces in which an item is live.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Lifetime {
    /// First piece.
    first: usize,
    /// Last piece.
    last: usize,
}

impl Lifetime {
    /// Returns the range that covers `pieces`, or `None` if there are none. It is extended to cover
    /// every loop that it only partly overlaps. `loops` lists inner loops first.
    fn new(pieces: impl IntoIterator<Item = usize>, loops: &[(usize, usize)]) -> Option<Self> {
        let (first, last) = pieces.into_iter().minmax().into_option()?;
        let start = Self { first, last };
        Some(loops.iter().fold(start, |held, (first, last)| {
            let meets = held.first <= *last && held.last >= *first;
            let is_inside = held.first >= *first && held.last <= *last;
            match meets && !is_inside {
                true => Self {
                    first: held.first.min(*first),
                    last: held.last.max(*last),
                },
                false => held,
            }
        }))
    }

    /// Returns whether the two have a piece in common.
    fn meets(&self, other: &Self) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

/// Returns the first word of each item and the layout of them all. Items share words if their
/// lifetimes don't overlap.
fn allocate(items: &[(Lifetime, usize)]) -> (Vec<u32>, StateLayout) {
    let mut placed: Vec<(Lifetime, u32, u32)> = Vec::new();
    for (lifetime, word_count) in items {
        let word_count = *word_count as u32;
        let alignment = word_count.next_power_of_two().min(TEXEL_WORDS);
        let is_free = |start: &u32| {
            placed.iter().all(|(held, held_start, held_count)| {
                !held.meets(lifetime)
                    || start + word_count <= *held_start
                    || held_start + held_count <= *start
            })
        };
        let start = (0..).step_by(alignment as usize).find(is_free);
        let start = start.expect("some word should be free");
        placed.push((*lifetime, start, word_count));
    }
    let ends = placed.iter().map(|(_, start, count)| start + count);
    let word_count = ends.max().unwrap_or(0);
    let starts = placed.iter().map(|(_, start, _)| *start).collect();
    (starts, StateLayout { word_count })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{glsl_type::GlslScalar, piece_splitter::FollowedWord};

    #[test]
    fn an_item_used_on_both_sides_of_a_loop_is_held_all_through_it() {
        let loops = [(2, 3), (1, 5)];
        let life = |pieces: &[usize]| {
            let life = Lifetime::new(pieces.iter().copied(), &loops).expect("it is used");
            (life.first, life.last)
        };
        assert_eq!(life(&[0, 2]), (0, 5));
        assert_eq!(life(&[1, 2]), (1, 3));
        assert_eq!(life(&[2, 3]), (2, 3));
        assert_eq!(life(&[3, 4]), (2, 4));
        assert_eq!(life(&[0]), (0, 0));
    }

    #[test]
    fn items_never_held_at_once_share_words() {
        let life = |first, last| Lifetime { first, last };
        let (starts, layout) = allocate(&[(life(0, 1), 3), (life(1, 2), 1), (life(2, 3), 4)]);
        assert_eq!(starts, [0, 3, 4]);
        assert_eq!(layout.word_count, 8);
        let (starts, layout) = allocate(&[(life(0, 1), 4), (life(2, 3), 4)]);
        assert_eq!((starts.as_slice(), layout.word_count), (&[0, 0][..], 4));
    }

    #[test]
    fn no_part_of_a_value_is_in_two_texels() {
        let vector = GlslType::Vector(GlslScalar::Float, 3);
        let ty = GlslType::Array {
            element: Box::new(vector),
            length: 3,
            stride_words: 3,
        };
        let (leaves, word_count) = kept_leaves(&ty);
        let starts: Vec<usize> = leaves.iter().map(|(_, start)| *start).collect();
        assert_eq!((starts.as_slice(), word_count), (&[0, 4, 8][..], 11));
    }

    #[test]
    fn a_piece_stores_only_what_a_later_one_loads() {
        let item = |name: &str| StateItem {
            ty: GlslType::Scalar(GlslScalar::Uint),
            name: name.into(),
            followed: None,
        };
        let set = |items: &[ItemId]| items.iter().copied().collect::<BTreeSet<_>>();
        let items = [item("a"), item("b")];
        let pieces = [
            PieceItems {
                named: set(&[0, 1]),
                loaded: set(&[]),
                stored: set(&[0, 1]),
            },
            PieceItems {
                named: set(&[0, 1]),
                loaded: set(&[0]),
                stored: set(&[0, 1]),
            },
        ];
        let once = StateKeeper::new(&items, &pieces, &[]);
        let after = |keeper: &StateKeeper, position| {
            let mut recorder = HostRecorder::default();
            keeper
                .keep_items(position, 7, &mut recorder, |_| "uint".into())
                .after
        };
        assert_eq!(after(&once, 0), "st_7(unit_index * 4u + 0u, a);\n");
        assert_eq!(after(&once, 1), "");
        let repeated = StateKeeper::new(&items, &pieces, &[(1, 1)]);
        assert!(after(&repeated, 1).contains(", a"));
    }

    #[test]
    fn an_item_the_host_keeps_takes_no_words() {
        let followed = FollowedWord {
            index: 3,
            range: IntRange::U32,
        };
        let items = [StateItem {
            ty: GlslType::Scalar(GlslScalar::Uint),
            name: "a".into(),
            followed: Some(followed),
        }];
        let all = BTreeSet::from([0]);
        let pieces = [PieceItems {
            named: all.clone(),
            loaded: all.clone(),
            stored: all,
        }];
        let keeper = StateKeeper::new(&items, &pieces, &[(0, 0)]);
        let mut recorder = HostRecorder::default();
        let text = keeper.keep_items(0, 7, &mut recorder, |_| "uint".into());
        assert_eq!(keeper.layout().word_count, 0);
        assert_eq!(text.before, "a = uint(phase_word(3));\n");
        assert_eq!((text.after.as_str(), recorder.has_stores()), ("", false));
    }
}
