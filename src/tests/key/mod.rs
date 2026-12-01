mod packed;
mod parity;
mod piece;

use super::{key_from_parts, Cfg};
use crate::{
    u1, DefaultKey, DefaultMapConfig, DenseGenMap, DenseGenMapConfig, DenseMapSlot, GenMap,
    GenMapConfig, InsertError, KeepLen, Key, MapConfig, MapKey, MapSlot, NewerWins, NonMax, Odd,
    PairVec, SecondaryMap, SecondaryMapConfig, SecondaryMapSlot, SplitKey,
};
use core::fmt::Debug;
use core::mem::size_of;
use std::vec::Vec;

#[test]
fn default_key_matches_default_config() {
    let mut map = GenMap::new();
    let key: DefaultKey = map.insert(1);
    let split: SplitKey = key;
    assert_eq!(map[key], 1);
    assert_eq!(map[split], 1);
}

#[test]
fn maps_whose_configs_share_a_key_type_hand_out_the_same_type_of_key() {
    struct Wrapping;

    impl MapConfig for Wrapping {
        type Key = DefaultKey;
    }

    impl<T> GenMapConfig<T> for Wrapping {
        const WRAP_ON_OVERFLOW: bool = true;
        type Len = KeepLen;
        type Storage = Vec<MapSlot<T, Self>>;
    }

    let mut retiring = GenMap::new();
    let mut wrapping = GenMap::<i32, Wrapping>::new_with_config();
    let a: DefaultKey = retiring.insert(1);
    let b: DefaultKey = wrapping.insert(2);
    assert_eq!(retiring[a], 1);
    assert_eq!(wrapping[b], 2);
}

#[test]
fn key_sizes_follow_the_config() {
    assert_eq!(size_of::<SplitKey<u8, u8>>(), 2);
    assert_eq!(size_of::<SplitKey<u16, u16>>(), 4);
    assert_eq!(size_of::<SplitKey<u32, u32>>(), 8);
    assert_eq!(size_of::<SplitKey<u32, u16>>(), 8);
    assert_eq!(size_of::<SplitKey<u64, u64>>(), 16);
    assert_eq!(size_of::<DefaultKey>(), 8);
    assert_eq!(size_of::<SplitKey<u8, u1>>(), 1);
    assert_eq!(size_of::<SplitKey<u32, u1>>(), 4);
}

#[test]
fn option_of_key_costs_nothing_extra() {
    assert_eq!(size_of::<Option<SplitKey<u8, u8>>>(), 2);
    assert_eq!(size_of::<Option<SplitKey<u16, u16>>>(), 4);
    assert_eq!(size_of::<Option<SplitKey<u32, u32>>>(), 8);
    assert_eq!(size_of::<Option<SplitKey<u64, u64>>>(), 16);
}

#[test]
fn keys_are_ordered_by_index_then_generation() {
    let a = key_from_parts::<DefaultKey>(1, 3);
    let b = key_from_parts::<DefaultKey>(1, 5);
    let c = key_from_parts::<DefaultKey>(2, 1);
    assert!(a < b);
    assert!(b < c);
    let mut sorted = [c, b, a];
    sorted.sort();
    assert_eq!(sorted, [a, b, c]);
}

/// Checks that keys of type `K` compare the way the pairs of parts they are
/// built from do, which is by index first and then by generation.
pub(crate) fn assert_ordered_by_parts<K: Key + Ord + Debug>(parts: &[(K::Idx, K::Gen)]) {
    for &(idx_a, generation_a) in parts {
        for &(idx_b, generation_b) in parts {
            let a = key_from_parts::<K>(idx_a, generation_a);
            let b = key_from_parts::<K>(idx_b, generation_b);
            let expected = (idx_a, generation_a).cmp(&(idx_b, generation_b));
            assert_eq!(a.cmp(&b), expected, "{a:?} and {b:?}");
            assert_eq!(a.partial_cmp(&b), Some(expected), "{a:?} and {b:?}");
        }
    }
}

#[test]
fn split_keys_of_every_shape_are_ordered_by_index_then_generation() {
    let indices = [0, 1, 2, 127, 128, 253, 254];
    let generations = [1, 3, 127, 129, 253, 255];
    let parts: Vec<(u8, u8)> = indices
        .into_iter()
        .flat_map(|idx| {
            generations
                .into_iter()
                .map(move |generation| (idx, generation))
        })
        .collect();
    assert_ordered_by_parts::<SplitKey<u8, u8>>(&parts);

    assert_ordered_by_parts::<SplitKey<u32, u16>>(&[
        (0, 1),
        (0, u16::MAX),
        (1, 1),
        (u32::MAX - 1, 1),
        (u32::MAX - 1, u16::MAX),
    ]);
    // A `u1` generation is always one, and a `u1` index is always zero.
    assert_ordered_by_parts::<SplitKey<u64, u1>>(&[
        (0, u1::MAX),
        (1, u1::MAX),
        (u64::MAX - 1, u1::MAX),
    ]);
    assert_ordered_by_parts::<SplitKey<u1, u8>>(&[(u1::MIN, 1), (u1::MIN, 3), (u1::MIN, 255)]);
}

#[test]
fn key_debug_prints_both_parts() {
    let k = key_from_parts::<DefaultKey>(4, 7);
    let text = std::format!("{k:?}");
    assert!(text.contains("idx: 4"));
    assert!(text.contains("generation: 7"));
}

#[test]
fn key_debug_prints_a_u1_generation_as_a_number() {
    let k = key_from_parts::<SplitKey<u32, u1>>(4, u1::MAX);
    assert_eq!(std::format!("{k:?}"), "SplitKey { idx: 4, generation: 1 }");
}

#[test]
fn a_u1_index_gives_a_map_a_single_slot() {
    // No slot gets the largest index, which is one here, so the only slot is
    // at index zero.
    let mut map = GenMap::<i32, Cfg<u1, u8>>::new_with_config();
    let a = map.insert(1);
    assert_eq!(a.idx().get(), u1::MIN);
    assert!(matches!(
        map.try_insert(2),
        Err(InsertError::IndexExhausted(2))
    ));

    map.remove(a);
    let b = map.insert(3);
    assert_eq!(b.idx().get(), u1::MIN);
    assert_eq!(b.generation().get().get(), 3);
    assert!(map.get(a).is_none());
    assert_eq!(map[b], 3);
    assert_eq!(map.len(), 1);
}

#[test]
fn every_integer_type_works_as_a_config() {
    type Mixed = Cfg<u64, u8>;

    type Wide = Cfg<u128, usize>;

    let mut mixed = GenMap::<i32, Mixed>::new_with_config();
    let k = mixed.insert(1);
    assert_eq!(mixed[k], 1);

    let mut wide = GenMap::<i32, Wide>::default();
    let k = wide.insert(2);
    assert_eq!(wide[k], 2);
    assert_eq!(k.idx().get(), 0u128);
    assert_eq!(k.generation().get().get(), 1usize);
}

#[test]
fn map_is_send_and_sync_when_its_values_are() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GenMap<i32>>();
    assert_send_sync::<DefaultKey>();
    assert_send_sync::<crate::Iter<'static, i32, DefaultMapConfig>>();
}

#[test]
fn an_index_that_does_not_fit_in_usize_matches_nothing() {
    type Wide = Cfg<u128, u32>;

    let mut map = GenMap::<i32, Wide>::new_with_config();
    let k = map.insert(1);
    // `too_wide` has the same low 64 bits as `k`'s index, so a conversion to
    // `usize` that truncated it would land on `k`'s slot.
    let too_wide = (1u128 << 64) | k.idx().get();
    let bogus = key_from_parts::<MapKey<Wide>>(too_wide, k.generation().get().get());

    assert!(map.get(bogus).is_none());
    assert!(map.get_mut(bogus).is_none());
    assert!(!map.contains_key(bogus));
    assert!(map.remove(bogus).is_none());
    assert_eq!(map.len(), 1);
    assert_eq!(map[k], 1);
}

#[test]
fn idx_and_generation_read_the_parts_of_a_key() {
    let mut map = GenMap::new();
    let a = map.insert("a");
    let b = map.insert("b");
    assert_eq!(a.idx().get(), 0);
    assert_eq!(b.idx().get(), 1);
    assert_eq!(a.generation().get().get(), 1);
    assert_eq!(b.generation().get().get(), 1);

    map.remove(a);
    let c = map.insert("c");
    assert_eq!(c.idx().get(), 0);
    assert_eq!(c.generation().get().get(), 3);
}

#[test]
fn pack_rebuilds_a_key() {
    let mut map = GenMap::new();
    let key = map.insert(42);

    let rebuilt = SplitKey::pack(key.idx(), key.generation()).unwrap();
    assert_eq!(rebuilt, key);
    assert_eq!(map.get(rebuilt), Some(&42));
}

#[test]
fn a_rebuilt_key_from_the_past_matches_nothing() {
    let mut map = GenMap::new();
    let old = map.insert(1);
    map.remove(old);
    let new = map.insert(2);
    assert_eq!(new.idx(), old.idx());

    let rebuilt = key_from_parts::<DefaultKey>(old.idx().get(), old.generation().get().get());
    assert!(map.get(rebuilt).is_none());
    assert!(map.get_mut(rebuilt).is_none());
    assert!(map.remove(rebuilt).is_none());
    assert!(!map.contains_key(rebuilt));
    assert_eq!(map[new], 2);
}

/// `PlayerKey` is a key type that is neither a `SplitKey` nor a `PackedKey`.
/// It keeps its index and generation in a private `SplitKey`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PlayerKey(SplitKey<u16, u16>);

// SAFETY: every method forwards to the `SplitKey` inside, which behaves as the
// trait describes.
unsafe impl Key for PlayerKey {
    type Idx = u16;
    type Gen = u16;

    fn max_idx() -> NonMax<u16> {
        SplitKey::<u16, u16>::max_idx()
    }

    fn max_generation() -> Odd<u16> {
        SplitKey::<u16, u16>::max_generation()
    }

    unsafe fn pack_unchecked(idx: NonMax<u16>, generation: Odd<u16>) -> Self {
        Self(unsafe { SplitKey::pack_unchecked(idx, generation) })
    }

    fn idx(self) -> NonMax<u16> {
        self.0.idx()
    }

    fn generation(self) -> Odd<u16> {
        self.0.generation()
    }
}

/// Maps with this config work with [`PlayerKey`]s.
struct Players;

impl MapConfig for Players {
    type Key = PlayerKey;
}

impl<T> GenMapConfig<T> for Players {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

impl<T> SecondaryMapConfig<T> for Players {
    type ReplaceStrategy = NewerWins;
    type Len = KeepLen;
    type Storage = Vec<SecondaryMapSlot<T, Self>>;
}

#[test]
fn maps_work_with_a_key_type_that_is_not_built_in() {
    let mut players = GenMap::<&str, Players>::new_with_config();
    let mut scores = SecondaryMap::<u32, Players>::new_with_config();

    let alice: PlayerKey = players.insert("Alice");
    let bob: PlayerKey = players.insert("Bob");
    scores.insert(alice, 30);
    assert_eq!(players[alice], "Alice");
    assert_eq!(scores[alice], 30);
    assert_eq!(scores.get(bob), None);
    assert!(alice < bob);
    assert_eq!(
        PlayerKey::pack(alice.idx(), alice.generation()),
        Some(alice)
    );

    // The slot of a removed value goes to the next value under a newer key.
    assert_eq!(players.remove(alice), Some("Alice"));
    let carol = players.insert("Carol");
    assert_eq!(carol.idx(), alice.idx());
    assert_ne!(carol, alice);
    assert!(players.get(alice).is_none());
    assert_eq!(players[carol], "Carol");
    assert_eq!(players.keys().collect::<Vec<_>>(), [carol, bob]);
    assert_eq!(
        std::format!("{players:?}"),
        "{PlayerKey(SplitKey { idx: 0, generation: 3 }): \"Carol\", \
         PlayerKey(SplitKey { idx: 1, generation: 1 }): \"Bob\"}"
    );
}

/// `CopyOnlyKey` is a key type that only implements `Copy` and `Clone`, so
/// it has no `Debug`, `PartialEq`, `Ord` or `Hash`.
#[derive(Clone, Copy)]
struct CopyOnlyKey(SplitKey<u8, u8>);

// SAFETY: every method forwards to the `SplitKey` inside, which behaves as the
// trait describes.
unsafe impl Key for CopyOnlyKey {
    type Idx = u8;
    type Gen = u8;

    fn max_idx() -> NonMax<u8> {
        SplitKey::<u8, u8>::max_idx()
    }

    fn max_generation() -> Odd<u8> {
        SplitKey::<u8, u8>::max_generation()
    }

    unsafe fn pack_unchecked(idx: NonMax<u8>, generation: Odd<u8>) -> Self {
        Self(unsafe { SplitKey::pack_unchecked(idx, generation) })
    }

    fn idx(self) -> NonMax<u8> {
        self.0.idx()
    }

    fn generation(self) -> Odd<u8> {
        self.0.generation()
    }
}

/// Maps with this config work with [`CopyOnlyKey`]s.
struct CopyOnly;

impl MapConfig for CopyOnly {
    type Key = CopyOnlyKey;
}

impl<T> GenMapConfig<T> for CopyOnly {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

impl<T> SecondaryMapConfig<T> for CopyOnly {
    type ReplaceStrategy = NewerWins;
    type Len = KeepLen;
    type Storage = Vec<SecondaryMapSlot<T, Self>>;
}

impl<T> DenseGenMapConfig<T> for CopyOnly {
    type SlotStorage = Vec<DenseMapSlot<Self>>;
    type PairStorage = PairVec<MapKey<Self>, T>;
}

#[test]
fn maps_work_with_a_key_type_that_only_implements_copy() {
    let mut map = GenMap::<&str, CopyOnly>::new_with_config();
    let mut dense = DenseGenMap::<&str, CopyOnly>::new_with_config();
    let mut ages = SecondaryMap::<u32, CopyOnly>::new_with_config();

    let a = map.insert("a");
    let b = map.insert("b");
    let d = dense.insert("d");
    ages.insert(a, 30);
    assert_eq!(map[a], "a");
    assert_eq!(dense[d], "d");
    assert_eq!(ages[a], 30);
    assert_eq!(ages.get(b), None);

    assert_eq!(map.remove(a), Some("a"));
    let c = map.insert("c");
    assert_eq!(c.idx(), a.idx());
    assert!(map.get(a).is_none());
    assert_eq!(map[c], "c");
    // `c` is a newer key for the slot of `a`, so its value replaces the age of
    // `a`.
    assert_eq!(ages.insert(c, 31), Some(30));
    assert_eq!(ages[c], 31);
    assert!(ages.get(a).is_none());
}
