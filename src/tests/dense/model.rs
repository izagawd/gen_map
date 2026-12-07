//! Runs the same random operations on a dense map and on the map it mirrors,
//! a `GenMap` for a `DenseGenMap` and a `SecondaryMap` for a
//! `DenseSecondaryMap`, and checks after every step that both give the same
//! results and hold the same keys and values.

use crate::tests::model::Rng;
use crate::tests::{key_from_parts, Cfg, TestKeys};
use crate::{
    u1, DenseGenMap, DenseGenMapConfig, DenseMapSlot, DenseSecondaryMap, DenseSecondaryMapConfig,
    DenseSecondaryMapSlot, ExistingWins, FullError, GenMap, GenMapConfig, InsertError,
    InsertWithError, KeepLen, KeyPiece, MapConfig, MapIdx, MapKey, MapSlot, PackedKey, PairVec,
    SecondaryInsertError, SecondaryMap, SecondaryMapConfig, SecondaryMapSlot, SingleVec, SplitKey,
    SplitPair,
};
use std::vec::Vec;

/// Packed keys with a 4 bit generation, in a map that wraps generations.
struct Wrap4;

impl MapConfig for Wrap4 {
    type Key = PackedKey<u16, 4>;
}

impl<T> GenMapConfig<T> for Wrap4 {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// The dense form of [`Wrap4`].
struct DenseWrap4;

impl MapConfig for DenseWrap4 {
    type Key = PackedKey<u16, 4>;
}

impl<T> DenseGenMapConfig<T> for DenseWrap4 {
    const WRAP_ON_OVERFLOW: bool = true;
    type SlotStorage = Vec<DenseMapSlot<Self>>;
    type PairStorage = PairVec<MapKey<Self>, T>;
}

/// `u8` keys whose secondary maps keep the existing value. Its dense
/// secondary map keeps the keys in one `Vec` and the values in another.
struct Keep;

impl MapConfig for Keep {
    type Key = SplitKey<u8, u8>;
}

impl<T> SecondaryMapConfig<T> for Keep {
    type ReplaceStrategy = ExistingWins;
    type Len = KeepLen;
    type Storage = Vec<SecondaryMapSlot<T, Self>>;
}

impl<T> DenseSecondaryMapConfig<T> for Keep {
    type ReplaceStrategy = ExistingWins;
    type SlotStorage = Vec<DenseSecondaryMapSlot<Self>>;
    type PairStorage = SplitPair<Vec<MapKey<Self>>, Vec<T>>;
}

/// Packed keys with four index bits and four generation bits. The keys run
/// out of indices once a map has 16 slots, and a slot retires once its eighth
/// value is removed.
struct Tiny;

impl MapConfig for Tiny {
    type Key = PackedKey<u8, 4>;
}

impl<T> GenMapConfig<T> for Tiny {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

impl<T> DenseGenMapConfig<T> for Tiny {
    type SlotStorage = Vec<DenseMapSlot<Self>>;
    type PairStorage = PairVec<MapKey<Self>, T>;
}

/// Maps with this config hand out keys with a `u1` generation and wrap
/// generations, so they use a slot again as soon as its value is removed.
struct U1Wrap;

impl MapConfig for U1Wrap {
    type Key = SplitKey<u8, u1>;
}

impl<T> GenMapConfig<T> for U1Wrap {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

impl<T> DenseGenMapConfig<T> for U1Wrap {
    const WRAP_ON_OVERFLOW: bool = true;
    type SlotStorage = Vec<DenseMapSlot<Self>>;
    type PairStorage = PairVec<MapKey<Self>, T>;
}

/// Maps with this config have a `u1` index, a `u1` generation and
/// storages with a `u1` length, so they hold at most one value. They wrap a
/// slot's generation once its value is removed.
struct U1Everything;

impl MapConfig for U1Everything {
    type Key = SplitKey<u1, u1>;
}

impl<T> GenMapConfig<T> for U1Everything {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = SingleVec<MapSlot<T, Self>, u1>;
}

impl<T> DenseGenMapConfig<T> for U1Everything {
    const WRAP_ON_OVERFLOW: bool = true;
    type SlotStorage = SingleVec<DenseMapSlot<Self>, u1>;
    type PairStorage = PairVec<MapKey<Self>, T, u1>;
}

/// Four inline slots, values and keys, so the storages move to the heap as
/// the map grows.
#[cfg(feature = "smallvec")]
struct Spill;

#[cfg(feature = "smallvec")]
impl MapConfig for Spill {
    type Key = SplitKey<u8, u8>;
}

#[cfg(feature = "smallvec")]
impl<T> GenMapConfig<T> for Spill {
    type Len = KeepLen;
    type Storage = smallvec::SmallVec<MapSlot<T, Self>, 4>;
}

#[cfg(feature = "smallvec")]
impl<T> SecondaryMapConfig<T> for Spill {
    type ReplaceStrategy = crate::NewerWins;
    type Len = KeepLen;
    type Storage = smallvec::SmallVec<SecondaryMapSlot<T, Self>, 4>;
}

#[cfg(feature = "smallvec")]
impl<T> DenseGenMapConfig<T> for Spill {
    type SlotStorage = smallvec::SmallVec<DenseMapSlot<Self>, 4>;
    type PairStorage = SplitPair<smallvec::SmallVec<MapKey<Self>, 4>, smallvec::SmallVec<T, 4>>;
}

#[cfg(feature = "smallvec")]
impl<T> DenseSecondaryMapConfig<T> for Spill {
    type ReplaceStrategy = crate::NewerWins;
    type SlotStorage = smallvec::SmallVec<DenseSecondaryMapSlot<Self>, 4>;
    type PairStorage = SplitPair<smallvec::SmallVec<MapKey<Self>, 4>, smallvec::SmallVec<T, 4>>;
}

/// Twelve inline slots, keys and values, so an insert fails once it needs a
/// thirteenth of any of them.
#[cfg(feature = "arrayvec")]
struct Inline;

#[cfg(feature = "arrayvec")]
impl MapConfig for Inline {
    type Key = SplitKey<u8, u8>;
}

#[cfg(feature = "arrayvec")]
impl<T> GenMapConfig<T> for Inline {
    type Len = KeepLen;
    type Storage = arrayvec::ArrayVec<MapSlot<T, Self>, 12>;
}

#[cfg(feature = "arrayvec")]
impl<T> SecondaryMapConfig<T> for Inline {
    type ReplaceStrategy = crate::NewerWins;
    type Len = KeepLen;
    type Storage = arrayvec::ArrayVec<SecondaryMapSlot<T, Self>, 12>;
}

#[cfg(feature = "arrayvec")]
impl<T> DenseGenMapConfig<T> for Inline {
    type SlotStorage = arrayvec::ArrayVec<DenseMapSlot<Self>, 12>;
    type PairStorage = SplitPair<arrayvec::ArrayVec<MapKey<Self>, 12>, arrayvec::ArrayVec<T, 12>>;
}

#[cfg(feature = "arrayvec")]
impl<T> DenseSecondaryMapConfig<T> for Inline {
    type ReplaceStrategy = crate::NewerWins;
    type SlotStorage = arrayvec::ArrayVec<DenseSecondaryMapSlot<Self>, 12>;
    type PairStorage = SplitPair<arrayvec::ArrayVec<MapKey<Self>, 12>, arrayvec::ArrayVec<T, 12>>;
}

/// How many seeds to run and how many steps each one takes. Miri gets fewer
/// and shorter runs.
fn seeds() -> (u64, usize) {
    if cfg!(miri) {
        (2, 200)
    } else {
        (24, 1500)
    }
}

#[test]
fn a_dense_gen_map_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<Cfg<u8, u8>, Cfg<u8, u8>>(seed, steps);
    }
}

#[test]
fn a_dense_gen_map_that_wraps_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<Wrap4, DenseWrap4>(seed, steps);
    }
}

#[test]
fn a_dense_gen_map_whose_keys_run_out_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<Tiny, Tiny>(seed, steps);
    }
}

#[test]
fn a_dense_gen_map_with_a_u1_generation_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<Cfg<u8, u1>, Cfg<u8, u1>>(seed, steps);
    }
}

#[test]
fn a_dense_gen_map_with_a_u1_generation_that_wraps_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<U1Wrap, U1Wrap>(seed, steps);
    }
}

#[test]
fn a_dense_gen_map_with_a_u1_index_generation_and_length_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<U1Everything, U1Everything>(seed, steps);
    }
}

#[cfg(feature = "smallvec")]
#[test]
fn a_dense_gen_map_in_small_vecs_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<Spill, Spill>(seed, steps);
    }
}

#[cfg(feature = "arrayvec")]
#[test]
fn a_dense_gen_map_that_fills_up_agrees_with_a_gen_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_gen::<Inline, Inline>(seed, steps);
    }
}

#[test]
fn a_dense_secondary_map_agrees_with_a_secondary_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_secondary::<Cfg<u8, u8>, Cfg<u8, u8>>(seed, steps);
    }
}

#[test]
fn a_dense_secondary_map_that_keeps_values_agrees_with_a_secondary_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_secondary::<Keep, Keep>(seed, steps);
    }
}

#[cfg(feature = "smallvec")]
#[test]
fn a_dense_secondary_map_in_small_vecs_agrees_with_a_secondary_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_secondary::<Spill, Spill>(seed, steps);
    }
}

#[cfg(feature = "arrayvec")]
#[test]
fn a_dense_secondary_map_that_fills_up_agrees_with_a_secondary_map() {
    let (seeds, steps) = seeds();
    for seed in 0..seeds {
        run_secondary::<Inline, Inline>(seed, steps);
    }
}

/// Picks one of the keys seen so far, or `None` if there are none.
fn pick<K: Copy>(known: &[K], rng: &mut Rng) -> Option<K> {
    (!known.is_empty()).then(|| known[rng.below(known.len())])
}

/// Picks the index of a slot, or the index just past the last slot.
fn pick_idx<C: MapConfig>(slots_len: usize, rng: &mut Rng) -> MapIdx<C> {
    MapIdx::<C>::from_usize(rng.below(slots_len + 1)).unwrap()
}

/// Whether `retain` keeps a value. It only looks at the value, so both maps
/// keep the same values whatever order they visit them in.
fn keeps(value: u32) -> bool {
    !value.is_multiple_of(3)
}

fn run_gen<G, D>(seed: u64, steps: usize)
where
    G: GenMapConfig<u32, Len = KeepLen> + TestKeys,
    D: DenseGenMapConfig<u32, Key = G::Key>,
    GenMap<u32, G>: Default,
    DenseGenMap<u32, D>: Default,
{
    assert_eq!(G::WRAP_ON_OVERFLOW, D::WRAP_ON_OVERFLOW);
    let mut rng = Rng(seed);
    let mut gen_map = GenMap::<u32, G>::default();
    let mut dense = DenseGenMap::<u32, D>::default();
    // Every key either map has handed out, valid or not.
    let mut known: Vec<MapKey<G>> = Vec::new();
    for (step, value) in (0..steps).zip(1u32..) {
        let context = (seed, step);
        match rng.below(100) {
            0..=29 => match (gen_map.try_insert(value), dense.try_insert(value)) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b, "{context:?}");
                    if !known.contains(&a) {
                        known.push(a);
                    }
                }
                (Err(InsertError::IndexExhausted(a)), Err(InsertError::IndexExhausted(b)))
                | (Err(InsertError::StorageFull(a, _)), Err(InsertError::StorageFull(b, _))) => {
                    assert_eq!((a, b), (value, value), "{context:?}");
                }
                _ => panic!("the maps disagree on an insert at {context:?}"),
            },
            30..=34 => match (
                gen_map.try_insert_with_key(|_| Ok::<_, ()>(value)),
                dense.try_insert_with_key(|_| Ok::<_, ()>(value)),
            ) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b, "{context:?}");
                    if !known.contains(&a) {
                        known.push(a);
                    }
                }
                (
                    Err(InsertWithError::Full(FullError::IndexExhausted)),
                    Err(InsertWithError::Full(FullError::IndexExhausted)),
                )
                | (
                    Err(InsertWithError::Full(FullError::StorageFull(_))),
                    Err(InsertWithError::Full(FullError::StorageFull(_))),
                ) => {}
                _ => panic!("the maps disagree on an insert at {context:?}"),
            },
            35..=49 => {
                if let Some(key) = pick(&known, &mut rng) {
                    assert_eq!(gen_map.remove(key), dense.remove(key), "{context:?}");
                }
            }
            50..=53 => {
                if let Some(key) = pick(&known, &mut rng) {
                    assert_eq!(gen_map.retire(key), dense.retire(key), "{context:?}");
                }
            }
            54..=58 => {
                if let Some(key) = pick(&known, &mut rng) {
                    assert_eq!(gen_map.detach(key), dense.detach(key), "{context:?}");
                }
            }
            59..=62 => match (gen_map.try_reserve_key(), dense.try_reserve_key()) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b, "{context:?}");
                    if !known.contains(&a) {
                        known.push(a);
                    }
                }
                (Err(FullError::IndexExhausted), Err(FullError::IndexExhausted))
                | (Err(FullError::StorageFull(_)), Err(FullError::StorageFull(_))) => {}
                _ => panic!("the maps disagree on a reserved key at {context:?}"),
            },
            63..=70 => {
                if let Some(key) = pick(&known, &mut rng) {
                    assert_eq!(
                        gen_map.attach(key, value),
                        dense.attach(key, value),
                        "{context:?}"
                    );
                }
            }
            71..=74 => {
                if let Some(key) = pick(&known, &mut rng) {
                    assert_eq!(gen_map.release(key), dense.release(key), "{context:?}");
                }
            }
            75..=82 => match rng.below(5) {
                0 => {
                    if let Some(key) = pick(&known, &mut rng) {
                        if let Some(old) = gen_map.get_mut(key) {
                            *old = value;
                        }
                        if let Some(old) = dense.get_mut(key) {
                            *old = value;
                        }
                    }
                }
                1 => {
                    if let Some(key) =
                        pick(&known, &mut rng).filter(|key| gen_map.contains_key(*key))
                    {
                        gen_map[key] = value;
                        dense[key] = value;
                    }
                }
                2 => {
                    if let Some(key) = pick(&known, &mut rng) {
                        if let Some(old) = gen_map.get_mut(key) {
                            *old = value;
                            // SAFETY: the `GenMap` has a value for `key`, and
                            // `check_gen` confirmed after the last step that
                            // both maps hold the same keys.
                            *unsafe { dense.get_unchecked_mut(key) } = value;
                        }
                    }
                }
                3 => {
                    let idx = pick_idx::<G>(gen_map.slots_len(), &mut rng);
                    let set = |(key, old): (_, &mut u32)| {
                        *old = value;
                        key
                    };
                    assert_eq!(
                        gen_map.get_at_mut(idx).map(set),
                        dense.get_at_mut(idx).map(set),
                        "{context:?}"
                    );
                }
                _ => {
                    let idx = pick_idx::<G>(gen_map.slots_len(), &mut rng);
                    if let Some((key, old)) = gen_map.get_at_mut(idx) {
                        *old = value;
                        // SAFETY: the `GenMap` has a value at `idx`, and
                        // `check_gen` confirmed after the last step that
                        // both maps hold the same keys.
                        let (dense_key, dense_old) = unsafe { dense.get_at_unchecked_mut(idx) };
                        assert_eq!(key, dense_key, "{context:?}");
                        *dense_old = value;
                    }
                }
            },
            83..=87 => match rng.below(4) {
                0 => {
                    if let (Some(a), Some(b)) = (pick(&known, &mut rng), pick(&known, &mut rng)) {
                        match (
                            gen_map.get_disjoint_mut([a, b]),
                            dense.get_disjoint_mut([a, b]),
                        ) {
                            (Ok([x, y]), Ok([p, q])) => {
                                core::mem::swap(x, y);
                                core::mem::swap(p, q);
                            }
                            (Err(e), Err(f)) => assert_eq!(e, f, "{context:?}"),
                            _ => panic!("the maps disagree on get_disjoint_mut at {context:?}"),
                        }
                    }
                }
                1 => {
                    if let (Some(a), Some(b)) = (pick(&known, &mut rng), pick(&known, &mut rng)) {
                        if let Ok([x, y]) = gen_map.get_disjoint_mut([a, b]) {
                            core::mem::swap(x, y);
                            // SAFETY: the `GenMap` has a value for both keys
                            // in different slots, and `check_gen` confirmed
                            // after the last step that both maps hold the same
                            // keys.
                            let [p, q] = unsafe { dense.get_disjoint_mut_unchecked([a, b]) };
                            core::mem::swap(p, q);
                        }
                    }
                }
                2 => {
                    let len = gen_map.slots_len();
                    let indices = [pick_idx::<G>(len, &mut rng), pick_idx::<G>(len, &mut rng)];
                    match (
                        gen_map.get_disjoint_mut_at(indices),
                        dense.get_disjoint_mut_at(indices),
                    ) {
                        (Ok([(a, x), (b, y)]), Ok([(c, p), (d, q)])) => {
                            assert_eq!((a, b), (c, d), "{context:?}");
                            core::mem::swap(x, y);
                            core::mem::swap(p, q);
                        }
                        (Err(e), Err(f)) => assert_eq!(e, f, "{context:?}"),
                        _ => panic!("the maps disagree on get_disjoint_mut_at at {context:?}"),
                    }
                }
                _ => {
                    let len = gen_map.slots_len();
                    let indices = [pick_idx::<G>(len, &mut rng), pick_idx::<G>(len, &mut rng)];
                    if let Ok([(a, x), (b, y)]) = gen_map.get_disjoint_mut_at(indices) {
                        core::mem::swap(x, y);
                        // SAFETY: the `GenMap` has a value at both indices,
                        // which differ, and `check_gen` confirmed after the
                        // last step that both maps hold the same keys.
                        let [(c, p), (d, q)] =
                            unsafe { dense.get_disjoint_mut_at_unchecked(indices) };
                        assert_eq!((a, b), (c, d), "{context:?}");
                        core::mem::swap(p, q);
                    }
                }
            },
            88..=91 => {
                // The dense map visits its values in another order, so it frees
                // their slots in another order too. The `GenMap` removes the
                // same keys in the same order, which keeps the free lists of
                // both maps alike.
                let mut rejected = Vec::new();
                dense.retain(|key, value| {
                    *value = value.wrapping_mul(7);
                    let keep = keeps(*value);
                    if !keep {
                        rejected.push(key);
                    }
                    keep
                });
                for (_, value) in gen_map.iter_mut() {
                    *value = value.wrapping_mul(7);
                }
                for key in rejected {
                    assert!(gen_map.remove(key).is_some(), "{context:?}");
                }
            }
            92..=94 => {
                // For the same reason, the `GenMap` removes the drained keys in
                // the order the dense map yields them.
                for (key, value) in dense.drain() {
                    assert_eq!(gen_map.remove(key), Some(value), "{context:?}");
                }
                assert!(gen_map.is_empty(), "{context:?}");
            }
            95..=97 => {
                gen_map.clear();
                dense.clear();
            }
            _ => {
                gen_map.reset();
                dense.reset();
                // Old keys can match new values after a reset, in both maps
                // alike, so they stay in `known`.
            }
        }
        check_gen(&gen_map, &dense, &known, context);
    }
}

fn check_gen<G, D>(
    gen_map: &GenMap<u32, G>,
    dense: &DenseGenMap<u32, D>,
    known: &[MapKey<G>],
    context: (u64, usize),
) where
    G: GenMapConfig<u32, Len = KeepLen> + TestKeys,
    D: DenseGenMapConfig<u32, Key = G::Key>,
{
    assert_eq!(gen_map.len(), dense.len(), "{context:?}");
    assert_eq!(gen_map.slots_len(), dense.slots_len(), "{context:?}");
    for position in 0..=gen_map.slots_len() {
        let idx = MapIdx::<G>::from_usize(position).unwrap();
        let generation = gen_map.generation_at(idx);
        assert_eq!(generation, dense.generation_at(idx), "{context:?}");
        let key = gen_map.key_at(idx);
        assert_eq!(key, dense.key_at(idx), "{context:?}");
        let found = gen_map.get_at(idx);
        assert_eq!(found, dense.get_at(idx), "{context:?}");
        if let Some(generation) = generation {
            // SAFETY: the dense map was just found to have a slot at `idx`.
            let dense_generation = unsafe { dense.generation_at_unchecked(idx) };
            assert_eq!(dense_generation, generation, "{context:?}");
        }
        if let (Some(key), Some(found)) = (key, found) {
            // SAFETY: the dense map was just found to have a value for `key`
            // in the slot at `idx`.
            unsafe {
                assert_eq!(dense.key_at_unchecked(idx), key, "{context:?}");
                assert_eq!(dense.get_at_unchecked(idx), found, "{context:?}");
                assert_eq!(dense.get_unchecked(key), found.1, "{context:?}");
            }
        }
    }
    for key in known {
        assert_eq!(gen_map.get(*key), dense.get(*key), "{context:?}");
    }
    let mut expected: Vec<_> = gen_map.iter().map(|(key, value)| (key, *value)).collect();
    let pairs: Vec<_> = dense.iter().map(|(key, value)| (key, *value)).collect();
    let values: Vec<_> = dense.values().copied().collect();
    let keys: Vec<_> = dense.keys().collect();
    assert_eq!(values, pairs.iter().map(|pair| pair.1).collect::<Vec<_>>());
    assert_eq!(keys, pairs.iter().map(|pair| pair.0).collect::<Vec<_>>());
    let mut actual = pairs;
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, expected, "{context:?}");
}

/// What an insert into a secondary map returned, without the storage error,
/// so that the results of both maps can be compared.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Stored(Option<u32>),
    Refused(u32),
    StorageFull(u32),
}

impl<S> From<Result<Option<u32>, SecondaryInsertError<u32, S>>> for Outcome {
    fn from(result: Result<Option<u32>, SecondaryInsertError<u32, S>>) -> Self {
        match result {
            Ok(old) => Self::Stored(old),
            Err(SecondaryInsertError::Refused(value)) => Self::Refused(value),
            Err(SecondaryInsertError::StorageFull(value, _)) => Self::StorageFull(value),
        }
    }
}

fn run_secondary<S, D>(seed: u64, steps: usize)
where
    S: SecondaryMapConfig<u32, Key = SplitKey<u8, u8>, Len = KeepLen>,
    D: DenseSecondaryMapConfig<u32, Key = SplitKey<u8, u8>>,
    SecondaryMap<u32, S>: Default,
    DenseSecondaryMap<u32, D>: Default,
{
    let mut rng = Rng(seed);
    let mut secondary = SecondaryMap::<u32, S>::default();
    let mut dense = DenseSecondaryMap::<u32, D>::default();
    let mut known: Vec<SplitKey<u8, u8>> = Vec::new();
    for (step, value) in (0..steps).zip(1u32..) {
        let context = (seed, step);
        match rng.below(100) {
            0..=44 => {
                // The keys mostly have small indices and generations, so they
                // often meet a value under another generation. Now and then the
                // index is the largest one a key can hold.
                let idx = if rng.chance(2) {
                    u8::MAX - 1
                } else {
                    rng.below(20) as u8
                };
                let generation = 1 + 2 * rng.below(5) as u8;
                let key = key_from_parts::<SplitKey<u8, u8>>(idx, generation);
                if !known.contains(&key) {
                    known.push(key);
                }
                assert_eq!(
                    Outcome::from(secondary.try_insert(key, value)),
                    Outcome::from(dense.try_insert(key, value)),
                    "{context:?}"
                );
            }
            45..=64 => {
                if let Some(key) = pick(&known, &mut rng) {
                    assert_eq!(secondary.remove(key), dense.remove(key), "{context:?}");
                }
            }
            65..=79 => match rng.below(6) {
                0 => {
                    if let Some(key) = pick(&known, &mut rng) {
                        if let Some(old) = secondary.get_mut(key) {
                            *old = value;
                        }
                        if let Some(old) = dense.get_mut(key) {
                            *old = value;
                        }
                    }
                }
                1 => {
                    if let Some(key) =
                        pick(&known, &mut rng).filter(|key| secondary.contains_key(*key))
                    {
                        secondary[key] = value;
                        dense[key] = value;
                    }
                }
                2 => {
                    if let Some(key) = pick(&known, &mut rng) {
                        if let Some(old) = secondary.get_mut(key) {
                            *old = value;
                            // SAFETY: the `SecondaryMap` has a value for `key`,
                            // and `check_secondary` confirmed after the last
                            // step that both maps hold the same keys.
                            *unsafe { dense.get_unchecked_mut(key) } = value;
                        }
                    }
                }
                3 => {
                    let idx = pick_idx::<S>(secondary.slots_len(), &mut rng);
                    let set = |(key, old): (_, &mut u32)| {
                        *old = value;
                        key
                    };
                    assert_eq!(
                        secondary.get_at_mut(idx).map(set),
                        dense.get_at_mut(idx).map(set),
                        "{context:?}"
                    );
                }
                4 => {
                    let idx = pick_idx::<S>(secondary.slots_len(), &mut rng);
                    if let Some((key, old)) = secondary.get_at_mut(idx) {
                        *old = value;
                        // SAFETY: the `SecondaryMap` has a value at `idx`, and
                        // `check_secondary` confirmed after the last step that
                        // both maps hold the same keys.
                        let (dense_key, dense_old) = unsafe { dense.get_at_unchecked_mut(idx) };
                        assert_eq!(key, dense_key, "{context:?}");
                        *dense_old = value;
                    }
                }
                _ => {
                    for old in secondary.values_mut() {
                        *old = old.wrapping_add(value);
                    }
                    for old in dense.values_mut() {
                        *old = old.wrapping_add(value);
                    }
                }
            },
            80..=86 => match rng.below(4) {
                0 => {
                    if let (Some(a), Some(b)) = (pick(&known, &mut rng), pick(&known, &mut rng)) {
                        match (
                            secondary.get_disjoint_mut([a, b]),
                            dense.get_disjoint_mut([a, b]),
                        ) {
                            (Ok([x, y]), Ok([p, q])) => {
                                core::mem::swap(x, y);
                                core::mem::swap(p, q);
                            }
                            (Err(e), Err(f)) => assert_eq!(e, f, "{context:?}"),
                            _ => panic!("the maps disagree on get_disjoint_mut at {context:?}"),
                        }
                    }
                }
                1 => {
                    if let (Some(a), Some(b)) = (pick(&known, &mut rng), pick(&known, &mut rng)) {
                        if let Ok([x, y]) = secondary.get_disjoint_mut([a, b]) {
                            core::mem::swap(x, y);
                            // SAFETY: the `SecondaryMap` has a value for both
                            // keys in different slots, and `check_secondary`
                            // confirmed after the last step that both maps hold
                            // the same keys.
                            let [p, q] = unsafe { dense.get_disjoint_mut_unchecked([a, b]) };
                            core::mem::swap(p, q);
                        }
                    }
                }
                2 => {
                    let len = secondary.slots_len();
                    let indices = [pick_idx::<S>(len, &mut rng), pick_idx::<S>(len, &mut rng)];
                    match (
                        secondary.get_disjoint_mut_at(indices),
                        dense.get_disjoint_mut_at(indices),
                    ) {
                        (Ok([(a, x), (b, y)]), Ok([(c, p), (d, q)])) => {
                            assert_eq!((a, b), (c, d), "{context:?}");
                            core::mem::swap(x, y);
                            core::mem::swap(p, q);
                        }
                        (Err(e), Err(f)) => assert_eq!(e, f, "{context:?}"),
                        _ => panic!("the maps disagree on get_disjoint_mut_at at {context:?}"),
                    }
                }
                _ => {
                    let len = secondary.slots_len();
                    let indices = [pick_idx::<S>(len, &mut rng), pick_idx::<S>(len, &mut rng)];
                    if let Ok([(a, x), (b, y)]) = secondary.get_disjoint_mut_at(indices) {
                        core::mem::swap(x, y);
                        // SAFETY: the `SecondaryMap` has a value at both
                        // indices, which differ, and `check_secondary`
                        // confirmed after the last step that both maps hold the
                        // same keys.
                        let [(c, p), (d, q)] =
                            unsafe { dense.get_disjoint_mut_at_unchecked(indices) };
                        assert_eq!((a, b), (c, d), "{context:?}");
                        core::mem::swap(p, q);
                    }
                }
            },
            87..=92 => {
                secondary.retain(|_, value| {
                    *value = value.wrapping_mul(7);
                    keeps(*value)
                });
                dense.retain(|_, value| {
                    *value = value.wrapping_mul(7);
                    keeps(*value)
                });
            }
            93..=95 => {
                let mut a: Vec<_> = secondary.drain().collect();
                let mut b: Vec<_> = dense.drain().collect();
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "{context:?}");
            }
            _ => {
                secondary.clear();
                dense.clear();
            }
        }
        check_secondary(&secondary, &dense, &known, context);
    }
}

fn check_secondary<S, D>(
    secondary: &SecondaryMap<u32, S>,
    dense: &DenseSecondaryMap<u32, D>,
    known: &[SplitKey<u8, u8>],
    context: (u64, usize),
) where
    S: SecondaryMapConfig<u32, Key = SplitKey<u8, u8>, Len = KeepLen>,
    D: DenseSecondaryMapConfig<u32, Key = SplitKey<u8, u8>>,
{
    assert_eq!(secondary.len(), dense.len(), "{context:?}");
    assert_eq!(secondary.slots_len(), dense.slots_len(), "{context:?}");
    for position in 0..=secondary.slots_len() {
        let idx = position as u8;
        let generation = secondary.generation_at(idx);
        assert_eq!(generation, dense.generation_at(idx), "{context:?}");
        let key = secondary.key_at(idx);
        assert_eq!(key, dense.key_at(idx), "{context:?}");
        let found = secondary.get_at(idx);
        assert_eq!(found, dense.get_at(idx), "{context:?}");
        if let Some(generation) = generation {
            // SAFETY: the dense map was just found to have a slot at `idx`.
            let dense_generation = unsafe { dense.generation_at_unchecked(idx) };
            assert_eq!(dense_generation, generation, "{context:?}");
        }
        if let (Some(key), Some(found)) = (key, found) {
            // SAFETY: the dense map was just found to have a value for `key`
            // in the slot at `idx`.
            unsafe {
                assert_eq!(dense.key_at_unchecked(idx), key, "{context:?}");
                assert_eq!(dense.get_at_unchecked(idx), found, "{context:?}");
                assert_eq!(dense.get_unchecked(key), found.1, "{context:?}");
            }
        }
    }
    for key in known {
        assert_eq!(secondary.get(*key), dense.get(*key), "{context:?}");
    }
    let mut expected: Vec<_> = secondary.iter().map(|(key, value)| (key, *value)).collect();
    let mut actual: Vec<_> = dense.iter().map(|(key, value)| (key, *value)).collect();
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, expected, "{context:?}");
}
