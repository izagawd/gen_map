//! Runs long random sequences of operations on a map and checks it against
//! a simple model after every step. The model tracks which keys are valid,
//! what they hold and how many slots were retired with `retire`. It knows
//! nothing else about slots, and nothing about the free list. Each config
//! gets its own test so they run in parallel.

use crate::key::PlainIdx;
use crate::map::{Gen, Idx};
use crate::tests::{LenCheck, TestKeys};
use crate::{
    u1, DefaultMapConfig, FullError, GenMap, GenMapConfig, GetDisjointMutAtError,
    GetDisjointMutError, InsertWithError, KeepLen, Key, KeyPiece, MapConfig, MapKey, MapSlot,
    NoLen, PackedKey, SingleVec, SplitKey,
};
use core::mem::DropGuard;
use std::vec::Vec;

/// 4096 slots that each retire after eight uses, so slots retire often but
/// the map never runs out of them.
struct Retiring;

impl MapConfig for Retiring {
    type Key = PackedKey<u16, 4>;
}

impl<T> GenMapConfig<T> for Retiring {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// Sixteen slots that each retire after eight uses, so the index and the
/// generations both run out often.
struct Small;

impl MapConfig for Small {
    type Key = PackedKey<u8, 4>;
}

impl<T> GenMapConfig<T> for Small {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// The same as [`Small`], but a slot wraps instead of retiring.
struct SmallWrap;

impl MapConfig for SmallWrap {
    type Key = PackedKey<u8, 4>;
}

impl<T> GenMapConfig<T> for SmallWrap {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// The same keys as [`Small`], but with the slots in an `ArrayVec` of
/// twelve, so the storage runs out before the index does.
#[cfg(feature = "arrayvec")]
struct InlineRetiring;

#[cfg(feature = "arrayvec")]
impl MapConfig for InlineRetiring {
    type Key = PackedKey<u8, 4>;
}

#[cfg(feature = "arrayvec")]
impl<T> GenMapConfig<T> for InlineRetiring {
    type Len = KeepLen;
    type Storage = arrayvec::ArrayVec<MapSlot<T, Self>, 12>;
}

/// The same keys as [`SmallWrap`], but with the slots in an `ArrayVec` of
/// sixteen, so the storage and the index run out together.
#[cfg(feature = "arrayvec")]
struct InlineWrap;

#[cfg(feature = "arrayvec")]
impl MapConfig for InlineWrap {
    type Key = PackedKey<u8, 4>;
}

#[cfg(feature = "arrayvec")]
impl<T> GenMapConfig<T> for InlineWrap {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = arrayvec::ArrayVec<MapSlot<T, Self>, 16>;
}

/// The same keys as [`Retiring`], but with the slots in a `SmallVec` that
/// holds four of them inline, so the storage moves to the heap once the map
/// grows past four slots.
#[cfg(feature = "smallvec")]
struct Spilling;

#[cfg(feature = "smallvec")]
impl MapConfig for Spilling {
    type Key = PackedKey<u16, 4>;
}

#[cfg(feature = "smallvec")]
impl<T> GenMapConfig<T> for Spilling {
    type Len = KeepLen;
    type Storage = smallvec::SmallVec<MapSlot<T, Self>, 4>;
}

/// Maps with this config use the keys of the default config and keep no count
/// of their values.
struct Uncounted;

impl MapConfig for Uncounted {
    type Key = SplitKey<u32, u32>;
}

impl<T> GenMapConfig<T> for Uncounted {
    type Len = NoLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// Maps with this config have 255 slots and a `u1` generation, so they
/// retire each slot once its value is removed, and the index runs out often.
struct U1Retiring;

impl MapConfig for U1Retiring {
    type Key = SplitKey<u8, u1>;
}

impl<T> GenMapConfig<T> for U1Retiring {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// Maps with this config work like those with [`U1Retiring`], but they wrap
/// a slot's generation once its value is removed, so the key of the removed
/// value matches the next value in the slot.
struct U1Wrap;

impl MapConfig for U1Wrap {
    type Key = SplitKey<u8, u1>;
}

impl<T> GenMapConfig<T> for U1Wrap {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// Maps with this config have a `u1` index, a `u1` generation and a
/// `SingleVec` with a `u1` length, so they hold at most one value. They wrap
/// a slot's generation once its value is removed.
struct U1Everything;

impl MapConfig for U1Everything {
    type Key = SplitKey<u1, u1>;
}

impl<T> GenMapConfig<T> for U1Everything {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = SingleVec<MapSlot<T, Self>, u1>;
}

/// Maps with this config work like those with [`SmallWrap`], but keep no
/// count of their values.
struct SmallWrapUncounted;

impl MapConfig for SmallWrapUncounted {
    type Key = PackedKey<u8, 4>;
}

impl<T> GenMapConfig<T> for SmallWrapUncounted {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = NoLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

#[test]
fn the_default_config_agrees_with_the_model() {
    run_seeds::<DefaultMapConfig>();
}

#[test]
fn a_packed_config_that_retires_agrees_with_the_model() {
    run_seeds::<Retiring>();
}

#[test]
fn a_small_packed_config_agrees_with_the_model() {
    run_seeds::<Small>();
}

#[test]
fn a_small_packed_config_that_wraps_agrees_with_the_model() {
    run_seeds::<SmallWrap>();
}

#[test]
fn a_u1_generation_that_retires_agrees_with_the_model() {
    run_seeds::<U1Retiring>();
}

#[test]
fn a_u1_generation_that_wraps_agrees_with_the_model() {
    run_seeds::<U1Wrap>();
}

#[test]
fn a_u1_index_generation_and_length_agree_with_the_model() {
    run_seeds::<U1Everything>();
}

#[test]
fn a_config_without_a_count_agrees_with_the_model() {
    run_seeds::<Uncounted>();
}

#[test]
fn a_small_config_that_wraps_without_a_count_agrees_with_the_model() {
    run_seeds::<SmallWrapUncounted>();
}

#[cfg(feature = "arrayvec")]
#[test]
fn an_array_vec_that_fills_up_agrees_with_the_model() {
    run_seeds::<InlineRetiring>();
}

#[cfg(feature = "arrayvec")]
#[test]
fn an_array_vec_as_large_as_the_index_agrees_with_the_model() {
    run_seeds::<InlineWrap>();
}

#[cfg(feature = "smallvec")]
#[test]
fn a_small_vec_agrees_with_the_model() {
    run_seeds::<Spilling>();
}

/// Runs every seed for `C`. Miri is far slower than a normal run, so it gets
/// fewer and shorter runs.
fn run_seeds<C: GenMapConfig<u32> + TestKeys>()
where
    GenMap<u32, C>: Clone + Default,
    C::Len: LenCheck,
{
    let (seeds, steps) = if cfg!(miri) { (2, 300) } else { (48, 2000) };
    for seed in 0..seeds {
        run::<C>(seed, steps);
    }
}

/// A small deterministic random number generator (SplitMix64), so a failing
/// seed replays the same way every time.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a random number below `n`. It panics if `n` is zero.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Returns `true` with a chance of `percent` in a hundred.
    pub(crate) fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

/// What the map should hold after the operations so far.
struct Model<C: GenMapConfig<u32> + TestKeys> {
    /// Every valid key and the value under it.
    live: Vec<(MapKey<C>, u32)>,
    /// Keys whose value `detach` took out, and keys that `reserve_key` or
    /// `try_reserve_key` returned, until `attach` or `release` is called for
    /// them.
    detached: Vec<MapKey<C>>,
    /// Keys whose value was removed. None of them may match anything, and a
    /// config that retires slots never hands one out again. A config that
    /// wraps can hand one out again, and that key then moves back to
    /// `live`.
    dead: Vec<MapKey<C>>,
    /// `next_value` is the last value that `fresh_value` handed out. Every
    /// value is different, so a value that shows up under the wrong key is
    /// caught.
    next_value: u32,
    /// How many slots were retired with `retire`. With a config that wraps,
    /// these slots cannot be told apart by their generation from free slots
    /// whose generation wrapped, since both have a generation of zero.
    retired: usize,
}

impl<C: GenMapConfig<u32> + TestKeys> Model<C> {
    fn fresh_value(&mut self) -> u32 {
        self.next_value += 1;
        self.next_value
    }

    /// Moves every valid key to `dead`, which is what `clear` and `drain` do.
    fn kill_all(&mut self) {
        self.dead.extend(self.live.drain(..).map(|(key, _)| key));
    }
}

fn run<C: GenMapConfig<u32> + TestKeys>(seed: u64, steps: usize)
where
    GenMap<u32, C>: Clone + Default,
    C::Len: LenCheck,
{
    let mut rng = Rng(seed);
    let mut map = GenMap::<u32, C>::default();
    let mut model = Model::<C> {
        live: Vec::new(),
        detached: Vec::new(),
        dead: Vec::new(),
        next_value: 0,
        retired: 0,
    };
    // The guard holds the current step. When a check fails, it prints the seed
    // and the step, so the failure can be replayed.
    let mut current_step = DropGuard::new(0, |step| {
        if std::thread::panicking() {
            std::eprintln!("the model check failed at seed {seed} step {step}");
        }
    });

    for step in 0..steps {
        *current_step = step;
        // The weights are out of a thousand.
        match rng.below(1000) {
            0..=299 => insert(&mut map, &mut model, &mut rng),
            300..=429 => remove(&mut map, &mut model, &mut rng),
            430..=449 => retire(&mut map, &mut model, &mut rng),
            450..=499 => look_up_invalid(&mut map, &mut model, &mut rng),
            500..=599 => overwrite(&mut map, &mut model, &mut rng),
            600..=649 => detach(&mut map, &mut model, &mut rng),
            650..=669 => reserve(&mut map, &mut model, &mut rng),
            670..=719 => attach(&mut map, &mut model, &mut rng),
            720..=739 => release(&mut map, &mut model, &mut rng),
            740..=769 => retain(&mut map, &mut model, &mut rng),
            770..=819 => get_disjoint(&mut map, &mut model, &mut rng),
            820..=879 => look_up_by_index(&map, &model, &mut rng),
            880..=909 => compare_clones(&map),
            910..=949 => drain(&mut map, &mut model, &mut rng),
            950..=989 => {
                map.clear();
                model.kill_all();
            }
            _ => {
                // Old keys may match new values after a reset, so the model
                // stops tracking all of them.
                map.reset();
                model.live.clear();
                model.detached.clear();
                model.dead.clear();
                model.retired = 0;
            }
        }
        check(&map, &model, &mut rng);
    }

    for key in &model.dead {
        assert!(map.get(*key).is_none());
    }
}

/// How many slots the keys of `C` let a map have, or `None` if that number
/// doesn't fit in a `usize`. Every index a key can hold gets a slot.
fn slot_count_limit<C: GenMapConfig<u32> + TestKeys>() -> Option<usize> {
    let max_idx = Idx::<C>::from_non_max(<MapKey<C> as Key>::max_idx());
    max_idx.into_usize()?.checked_add(1)
}

fn insert<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    // Dropping the entry leaves the map as it was, so the insert below must
    // hand out the key the entry promised.
    let promised = map.vacant_entry().ok().map(|entry| entry.key());

    if rng.chance(10) {
        match map.try_insert_with_key(Err::<u32, _>) {
            Err(InsertWithError::Rejected(key)) => assert_eq!(Some(key), promised),
            Err(InsertWithError::Full(_)) => assert!(promised.is_none()),
            Ok(_) => unreachable!("the closure always fails"),
        }
    }

    let value = model.fresh_value();
    match map.try_insert(value) {
        Ok(key) => {
            assert_eq!(Some(key), promised);
            check_new_key(model, key);
            model.live.push((key, value));
        }
        Err(error) => {
            let (full, back) = error.into_parts();
            assert_eq!(back, value);
            assert!(promised.is_none());
            assert_full(map, model, &full);
        }
    }
}

fn reserve<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    // A reserved key is the key the next insert would get.
    let promised = map.vacant_entry().ok().map(|entry| entry.key());
    // `reserve_key` panics when the map is full, so it only runs while the
    // map has room.
    let reserved = if promised.is_some() && rng.chance(50) {
        Ok(map.reserve_key())
    } else {
        map.try_reserve_key()
    };
    match reserved {
        Ok(key) => {
            assert_eq!(Some(key), promised);
            check_new_key(model, key);
            model.detached.push(key);
        }
        Err(full) => {
            assert!(promised.is_none());
            assert_full(map, model, &full);
        }
    }
}

/// Checks that `key`, which the map just handed out, is not a valid, detached
/// or removed key in the model. A config that wraps can hand out a removed key
/// again, so for such a config, this function takes `key` out of `dead`
/// instead of checking it.
fn check_new_key<C: GenMapConfig<u32> + TestKeys>(model: &mut Model<C>, key: MapKey<C>) {
    assert!(model.live.iter().all(|(live, _)| *live != key));
    assert!(!model.detached.contains(&key));
    if C::WRAP_ON_OVERFLOW {
        model.dead.retain(|dead| *dead != key);
    } else {
        assert!(!model.dead.contains(&key));
    }
}

/// Checks that the map is full for the reason that `full` gives.
fn assert_full<C: GenMapConfig<u32> + TestKeys, E>(
    map: &GenMap<u32, C>,
    model: &Model<C>,
    full: &FullError<E>,
) {
    match full {
        FullError::IndexExhausted => {
            // Every slot the keys can address exists.
            assert_eq!(Some(map.slots_len()), slot_count_limit::<C>());
        }
        FullError::StorageFull(_) => {
            // The storage holds as many slots as it can. The index has not
            // run out as well, because when both run out, the map reports
            // the index.
            assert_eq!(map.slots_len(), map.capacity());
            assert!(slot_count_limit::<C>().is_none_or(|limit| map.slots_len() < limit));
        }
    }
    assert_no_slot_is_free(map, model);
}

/// Checks that every slot holds a value, is detached or is retired, so none
/// of them can take a new value.
fn assert_no_slot_is_free<C: GenMapConfig<u32> + TestKeys>(map: &GenMap<u32, C>, model: &Model<C>) {
    let retired = if C::WRAP_ON_OVERFLOW {
        model.retired
    } else {
        // A slot detached at the largest generation can have generation zero
        // too, so the slots of detached keys are left out.
        (0..map.slots_len())
            .filter(|&position| {
                let idx = Idx::<C>::from_usize(position).unwrap();
                map.generation_at(idx) == Some(Gen::<C>::ZERO)
                    && !model.detached.iter().any(|key| key.plain_idx() == idx)
            })
            .count()
    };
    assert_eq!(
        model.live.len() + model.detached.len() + retired,
        map.slots_len()
    );
}

fn retire<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    if model.live.is_empty() {
        return;
    }
    let (key, value) = model.live.swap_remove(rng.below(model.live.len()));
    assert_eq!(map.retire(key), Some(value));
    assert_eq!(map.generation_at(key.plain_idx()), Some(Gen::<C>::ZERO));
    model.dead.push(key);
    model.retired += 1;
}

fn remove<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    if model.live.is_empty() {
        return;
    }
    let (key, value) = model.live.swap_remove(rng.below(model.live.len()));
    assert_eq!(map.remove(key), Some(value));
    model.dead.push(key);
}

/// Tries every kind of lookup with a removed, retired or detached key, none
/// of which may find anything.
fn look_up_invalid<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    let count = model.dead.len() + model.detached.len();
    if count == 0 {
        return;
    }
    let i = rng.below(count);
    let key = match model.dead.get(i) {
        Some(key) => *key,
        None => model.detached[i - model.dead.len()],
    };
    assert!(map.get(key).is_none());
    assert!(map.get_mut(key).is_none());
    assert!(!map.contains_key(key));
    assert!(map.remove(key).is_none());
    assert!(map.retire(key).is_none());
    assert!(map.detach(key).is_none());
}

fn overwrite<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    if model.live.is_empty() {
        return;
    }
    let i = rng.below(model.live.len());
    let value = model.fresh_value();
    let (key, old) = model.live[i];
    assert_eq!(map[key], old);
    map[key] = value;
    model.live[i].1 = value;
}

fn detach<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    if model.live.is_empty() {
        return;
    }
    let (key, value) = model.live.swap_remove(rng.below(model.live.len()));
    // Every key can be detached, including one at the largest generation.
    assert_eq!(map.detach(key), Some(value));
    model.detached.push(key);
}

fn attach<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    // Now and then the key is a live or dead one instead. The map must hand
    // the value back, and `check` then confirms that nothing changed.
    if rng.chance(20) {
        let count = model.live.len() + model.dead.len();
        if count == 0 {
            return;
        }
        let i = rng.below(count);
        let key = match model.live.get(i) {
            Some((key, _)) => *key,
            None => model.dead[i - model.live.len()],
        };
        let value = model.fresh_value();
        assert_eq!(map.attach(key, value), Err(value));
        return;
    }
    if model.detached.is_empty() {
        return;
    }
    let key = model.detached.swap_remove(rng.below(model.detached.len()));
    let value = model.fresh_value();
    map.attach(key, value).unwrap();
    model.live.push((key, value));
}

fn release<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    // Now and then the key is a live or dead one instead. The map must refuse
    // it, and `check` then confirms that nothing changed.
    if rng.chance(20) {
        let count = model.live.len() + model.dead.len();
        if count == 0 {
            return;
        }
        let i = rng.below(count);
        let key = match model.live.get(i) {
            Some((key, _)) => *key,
            None => model.dead[i - model.live.len()],
        };
        assert!(!map.release(key));
        return;
    }
    if model.detached.is_empty() {
        return;
    }
    let key = model.detached.swap_remove(rng.below(model.detached.len()));
    assert!(map.release(key));
    model.dead.push(key);
}

/// Keeps a random part of the values and changes the ones it keeps. It also
/// checks that `retain` visits every value once, in slot order.
fn retain<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    let mut visited = Vec::new();
    map.retain(|key, value| {
        let keep = rng.chance(70);
        visited.push((key, *value, keep));
        *value += 1_000_000;
        keep
    });

    let mut expected = model.live.clone();
    expected.sort();
    let seen: Vec<_> = visited
        .iter()
        .map(|&(key, value, _)| (key, value))
        .collect();
    assert_eq!(seen, expected);

    model.live.clear();
    for (key, value, keep) in visited {
        if keep {
            model.live.push((key, value + 1_000_000));
        } else {
            model.dead.push(key);
        }
    }
}

fn get_disjoint<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) {
    if let Some(key) = model.dead.first() {
        let first = model.live.first().map_or(*key, |(live, _)| *live);
        assert_eq!(
            map.get_disjoint_mut([first, *key]),
            Err(GetDisjointMutError::InvalidKey)
        );
    }
    if model.live.len() < 2 {
        return;
    }
    let i = rng.below(model.live.len());
    let j = (i + 1 + rng.below(model.live.len() - 1)) % model.live.len();
    let (a, value_a) = model.live[i];
    let (b, value_b) = model.live[j];

    assert_eq!(
        map.get_disjoint_mut([a, a]),
        Err(GetDisjointMutError::OverlappingKeys)
    );
    assert_eq!(
        map.get_disjoint_mut_at([a.plain_idx(), a.plain_idx()]),
        Err(GetDisjointMutAtError::OverlappingIndices)
    );

    let [x, y] = map.get_disjoint_mut([a, b]).unwrap();
    assert_eq!((*x, *y), (value_a, value_b));
    core::mem::swap(x, y);

    let [(key_b, y), (key_a, x)] = map
        .get_disjoint_mut_at([b.plain_idx(), a.plain_idx()])
        .unwrap();
    assert_eq!((key_a, key_b), (a, b));
    assert_eq!((*x, *y), (value_b, value_a));
    model.live[i].1 = value_b;
    model.live[j].1 = value_a;
}

/// Checks the lookups by index against the model at a random index, which
/// may be past the last slot.
fn look_up_by_index<C: GenMapConfig<u32> + TestKeys>(
    map: &GenMap<u32, C>,
    model: &Model<C>,
    rng: &mut Rng,
) {
    let position = rng.below(map.slots_len() + 1);
    let Some(idx) = Idx::<C>::from_usize(position) else {
        return;
    };
    let expected = model.live.iter().find(|(key, _)| key.plain_idx() == idx);
    assert_eq!(map.key_at(idx), expected.map(|(key, _)| *key));
    assert_eq!(map.get_at(idx), expected.map(|(key, value)| (*key, value)));
    assert_eq!(map.generation_at(idx).is_some(), position < map.slots_len());
    if let Some((key, _)) = expected {
        assert_eq!(
            map.generation_at(idx),
            Some(Gen::<C>::from_non_zero(key.generation().get()))
        );
    }
}

/// A clone, and a map that took the contents with `clone_from`, must hold
/// the same values and hand out the same key next.
fn compare_clones<C: GenMapConfig<u32> + TestKeys>(map: &GenMap<u32, C>)
where
    GenMap<u32, C>: Clone + Default,
{
    let mut copy = map.clone();
    let mut target = GenMap::<u32, C>::default();
    target.insert(0);
    target.clone_from(map);

    let next = map.clone().vacant_entry().ok().map(|entry| entry.key());
    for other in [&mut copy, &mut target] {
        assert!(other.iter().eq(map.iter()));
        assert_eq!(other.slots_len(), map.slots_len());
        assert_eq!(other.vacant_entry().ok().map(|entry| entry.key()), next);
    }
}

/// Takes a random number of values out of a drain, then drops the drain,
/// which removes the rest.
fn drain<C: GenMapConfig<u32> + TestKeys>(
    map: &mut GenMap<u32, C>,
    model: &mut Model<C>,
    rng: &mut Rng,
) where
    C::Len: LenCheck,
{
    let mut expected = model.live.clone();
    expected.sort();
    let take = rng.below(expected.len() + 1);

    let mut drain = map.drain();
    C::Len::assert_hint(drain.size_hint(), expected.len());
    let taken: Vec<_> = drain.by_ref().take(take).collect();
    drop(drain);
    assert_eq!(taken, expected[..take]);
    C::Len::assert_len(map, 0);
    assert!(map.iter().next().is_none());
    model.kill_all();
}

/// Checks the whole map against the model.
fn check<C: GenMapConfig<u32> + TestKeys>(map: &GenMap<u32, C>, model: &Model<C>, rng: &mut Rng)
where
    C::Len: LenCheck,
{
    C::Len::assert_len(map, model.live.len());

    // Iteration is in slot order, and at most one valid key points at each
    // slot, so slot order is also key order.
    let mut expected = model.live.clone();
    expected.sort();
    let actual: Vec<_> = map.iter().map(|(key, value)| (key, *value)).collect();
    assert_eq!(actual, expected);
    C::Len::assert_hint(map.iter().size_hint(), expected.len());

    for (key, value) in &model.live {
        assert_eq!(map.get(*key), Some(value));
        assert_eq!(map.key_at(key.plain_idx()), Some(*key));
    }
    for key in &model.detached {
        assert!(map.get(*key).is_none());
        assert!(map.key_at(key.plain_idx()).is_none());
    }
    // Checking every removed key on every step would be slow, so a few are
    // picked at random, and all of them are checked at the end of the run.
    for _ in 0..model.dead.len().min(8) {
        let key = model.dead[rng.below(model.dead.len())];
        assert!(map.get(key).is_none());
    }
}
