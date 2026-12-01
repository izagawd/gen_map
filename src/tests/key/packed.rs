use super::assert_ordered_by_parts;
use crate::key::PlainIdx;
use crate::tests::Cfg;
use crate::{
    FullError, GenMap, GenMapConfig, InsertError, KeepLen, Key, KeyPiece, MapConfig, MapKey,
    MapSlot, NonMax, Odd, PackedKey, SplitKey,
};
use core::mem::size_of;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::vec::Vec;

/// Four byte keys with 24 bits of index and 8 bits of generation. `Gen` is
/// exactly as wide as its field, and `Idx` is wider than its field.
struct Compact;

impl MapConfig for Compact {
    type Key = PackedKey<u32, 8>;
}

impl<T> GenMapConfig<T> for Compact {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// Two byte keys with 12 bits of index and 4 bits of generation, so a slot
/// retires after eight uses.
struct Tiny;

impl MapConfig for Tiny {
    type Key = PackedKey<u16, 4>;
}

impl<T> GenMapConfig<T> for Tiny {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// The same as [`Tiny`], but a slot wraps instead of retiring.
struct TinyWrap;

impl MapConfig for TinyWrap {
    type Key = PackedKey<u16, 4>;
}

impl<T> GenMapConfig<T> for TinyWrap {
    const WRAP_ON_OVERFLOW: bool = true;
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// One byte keys with 4 bits of index, so the map holds sixteen slots.
struct Byte;

impl MapConfig for Byte {
    type Key = PackedKey<u8, 4>;
}

impl<T> GenMapConfig<T> for Byte {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

/// Maps with this config hand out sixteen byte keys with a `u128` field and
/// 64 bits for each part, so the index and the generation are both a `u64`.
struct Huge;

impl MapConfig for Huge {
    type Key = PackedKey<u128, 64>;
}

impl<T> GenMapConfig<T> for Huge {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

fn key<K: Key>(idx: K::Idx, generation: K::Gen) -> K {
    crate::tests::key_from_parts(idx, generation)
}

#[test]
fn pack_refuses_parts_that_do_not_fit() {
    let odd = |n: u8| Odd::new(n).unwrap();
    let idx = |n: u16| NonMax::<u16>::new(n).unwrap();
    assert!(PackedKey::<u16, 4>::pack(idx(4095), odd(15)).is_some());
    assert!(PackedKey::<u16, 4>::pack(idx(4096), odd(15)).is_none());
    assert!(PackedKey::<u16, 4>::pack(idx(0), odd(17)).is_none());
    assert!(
        SplitKey::<u8, u8>::pack(NonMax::<u8>::new(u8::MAX - 1).unwrap(), odd(u8::MAX)).is_some()
    );
}

#[test]
fn packed_keys_are_the_size_of_their_field() {
    assert_eq!(size_of::<PackedKey<u32, 8>>(), 4);
    assert_eq!(size_of::<PackedKey<u16, 4>>(), 2);
    assert_eq!(size_of::<PackedKey<u8, 4>>(), 1);
    assert_eq!(size_of::<PackedKey<u128, 64>>(), 16);
}

#[test]
fn option_of_a_packed_key_costs_nothing_extra() {
    assert_eq!(size_of::<Option<PackedKey<u32, 8>>>(), 4);
    assert_eq!(size_of::<Option<PackedKey<u16, 4>>>(), 2);
    assert_eq!(size_of::<Option<PackedKey<u8, 4>>>(), 1);
    assert_eq!(size_of::<Option<PackedKey<u128, 64>>>(), 16);
}

#[test]
fn limits_follow_the_bit_counts() {
    assert_eq!(PackedKey::<u32, 8>::max_idx().get(), (1 << 24) - 1);
    assert_eq!(PackedKey::<u32, 8>::max_generation().get().get(), u8::MAX);
    assert_eq!(PackedKey::<u16, 4>::max_idx().get(), 4095);
    assert_eq!(PackedKey::<u16, 4>::max_generation().get().get(), 15);
    assert_eq!(PackedKey::<u8, 4>::max_idx().get(), 15);
    // The index field fills the whole index type here, so the largest index is
    // one less than the largest value of that type.
    assert_eq!(PackedKey::<u32, 16>::max_idx().get(), u16::MAX - 1);
    assert_eq!(PackedKey::<u128, 64>::max_idx().get(), u64::MAX - 1);
    assert_eq!(
        PackedKey::<u128, 64>::max_generation().get().get(),
        u64::MAX
    );
}

#[test]
fn split_limits_come_from_the_integer_limits() {
    assert_eq!(SplitKey::<u8, u16>::max_idx().get(), u8::MAX - 1);
    assert_eq!(SplitKey::<u8, u16>::max_generation().get().get(), u16::MAX);
    assert_eq!(SplitKey::<u128, usize>::max_idx().get(), u128::MAX - 1);
    assert_eq!(
        SplitKey::<u128, usize>::max_generation().get().get(),
        usize::MAX
    );
}

#[test]
fn parts_round_trip_through_a_packed_key() {
    let max_idx = PackedKey::<u32, 8>::max_idx().get();
    for (idx, generation) in [
        (0, 1),
        (1, 1),
        (7, 255),
        (max_idx, 1),
        (max_idx, 255),
        (12345, 99),
    ] {
        let k = key::<PackedKey<u32, 8>>(idx, generation);
        assert_eq!(k.idx().get(), idx);
        assert_eq!(k.generation().get().get(), generation);
    }

    let k = key::<PackedKey<u128, 64>>(u64::MAX - 1, u64::MAX);
    assert_eq!(k.idx().get(), u64::MAX - 1);
    assert_eq!(k.generation().get().get(), u64::MAX);

    let k = key::<PackedKey<u8, 4>>(15, 15);
    assert_eq!((k.idx().get(), k.generation().get().get()), (15, 15));
}

#[test]
fn packed_keys_work_with_the_map() {
    let mut map = GenMap::<&str, Compact>::new_with_config();
    let a = map.insert("a");
    let b = map.insert("b");
    assert_eq!((a.idx().get(), a.generation().get().get()), (0, 1));
    assert_eq!((b.idx().get(), b.generation().get().get()), (1, 1));
    assert_eq!(map[a], "a");
    assert_eq!(map.get(b), Some(&"b"));

    assert_eq!(map.remove(a), Some("a"));
    assert!(map.get(a).is_none());
    assert!(!map.contains_key(a));

    let c = map.insert("c");
    assert_eq!((c.idx().get(), c.generation().get().get()), (0, 3));
    assert_ne!(c, a);
    assert!(map.get(a).is_none());
    assert_eq!(map[c], "c");
    assert_eq!(map.len(), 2);

    let rebuilt = key::<PackedKey<u32, 8>>(c.idx().get(), c.generation().get().get());
    assert_eq!(rebuilt, c);
    assert_eq!(map.get(rebuilt), Some(&"c"));
}

#[test]
fn packed_keys_are_ordered_by_index_then_generation() {
    let a = key::<PackedKey<u32, 8>>(1, 3);
    let b = key::<PackedKey<u32, 8>>(1, 5);
    let c = key::<PackedKey<u32, 8>>(2, 1);
    assert!(a < b);
    assert!(b < c);
    let mut sorted = [c, b, a];
    sorted.sort();
    assert_eq!(sorted, [a, b, c]);
}

#[test]
fn packed_keys_of_every_shape_are_ordered_by_index_then_generation() {
    // A `PackedKey<u8, 4>` has sixteen indices and eight generations, so
    // these are all of its keys.
    let mut parts = Vec::new();
    for idx in 0..=15u8 {
        for generation in (1..=15u8).step_by(2) {
            parts.push((idx, generation));
        }
    }
    assert_ordered_by_parts::<PackedKey<u8, 4>>(&parts);

    assert_ordered_by_parts::<PackedKey<u16, 8>>(&[
        (0, 1),
        (0, u8::MAX),
        (1, 1),
        (u8::MAX - 1, 1),
        (u8::MAX - 1, u8::MAX),
    ]);
    let max_idx = (1 << 24) - 1;
    assert_ordered_by_parts::<PackedKey<u32, 8>>(&[
        (0, 1),
        (0, u8::MAX),
        (1, 1),
        (max_idx, 1),
        (max_idx, u8::MAX),
    ]);
    assert_ordered_by_parts::<PackedKey<u128, 64>>(&[
        (0, 1),
        (0, u64::MAX),
        (1, 1),
        (u64::MAX - 1, 1),
        (u64::MAX - 1, u64::MAX),
    ]);
}

#[test]
fn packed_keys_hash_and_compare_by_their_parts() {
    fn hash_of<K: Hash>(key: K) -> u64 {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }

    let a = key::<PackedKey<u32, 8>>(4, 7);
    let same = key::<PackedKey<u32, 8>>(4, 7);
    let other = key::<PackedKey<u32, 8>>(4, 9);
    assert_eq!(a, same);
    assert_eq!(hash_of(a), hash_of(same));
    assert_ne!(a, other);
}

#[test]
fn debug_prints_both_parts_of_a_packed_key() {
    let k = key::<PackedKey<u32, 8>>(4, 7);
    let text = std::format!("{k:?}");
    assert!(text.contains("idx: 4"));
    assert!(text.contains("generation: 7"));
    assert_eq!(text, "PackedKey { idx: 4, generation: 7 }");
}

/// Inserts and removes on one slot until its generation is the largest one
/// the key type holds, and returns the keys handed out along the way.
fn use_up_one_slot<C>(map: &mut GenMap<u32, C>) -> Vec<MapKey<C>>
where
    C: GenMapConfig<u32>,
    MapKey<C>: Key<Idx = u16, Gen = u8>,
{
    let mut keys = Vec::new();
    for i in 0..8u32 {
        let key = map.insert(i);
        assert_eq!(key.idx().get(), 0);
        assert_eq!(key.generation().get().get(), (2 * i + 1) as u8);
        keys.push(key);
        if i < 7 {
            assert_eq!(map.remove(key), Some(i));
        }
    }
    keys
}

#[test]
fn a_slot_retires_when_the_generation_field_is_full() {
    let mut map = GenMap::<u32, Tiny>::new_with_config();
    let keys = use_up_one_slot(&mut map);
    let last = keys[7];
    assert_eq!(last.generation().get().get(), 15);

    assert_eq!(map.remove(last), Some(7));
    assert!(map.get(last).is_none());
    assert_eq!(map.len(), 0);
    assert_eq!(map.slots_len(), 1);

    let fresh = map.insert(100);
    assert_eq!((fresh.idx().get(), fresh.generation().get().get()), (1, 1));
    assert_eq!(map.slots_len(), 2);
    for key in keys {
        assert!(map.get(key).is_none());
    }
}

#[test]
fn a_slot_wraps_when_the_generation_field_is_full_and_the_config_says_so() {
    let mut map = GenMap::<u32, TinyWrap>::new_with_config();
    let keys = use_up_one_slot(&mut map);
    assert_eq!(map.remove(keys[7]), Some(7));

    let again = map.insert(100);
    assert_eq!((again.idx().get(), again.generation().get().get()), (0, 1));
    assert_eq!(map.slots_len(), 1);
    assert_eq!(again, keys[0]);
    assert_eq!(map.get(keys[0]), Some(&100));
    assert!(map.get(keys[7]).is_none());
}

#[test]
fn detach_works_at_the_generation_limit() {
    let mut map = GenMap::<u32, Tiny>::new_with_config();
    let keys = use_up_one_slot(&mut map);
    let last = keys[7];
    // The generation goes to 16, one more than the largest generation that
    // four bits can hold, so no key matches the slot.
    assert_eq!(map.detach(last), Some(7));
    assert_eq!(map.generation_at(0), Some(16));
    assert_eq!(map.len(), 0);
    map.attach(last, 7).unwrap();
    assert_eq!(map.generation_at(0), Some(15));
    assert_eq!(map.get(last), Some(&7));
    assert_eq!(map.len(), 1);

    assert_eq!(map.remove(last), Some(7));
    let fresh = map.insert(8);
    assert_eq!(fresh.generation().get().get(), 1);
    assert_eq!(map.detach(fresh), Some(8));
    map.attach(fresh, 9).unwrap();
    assert_eq!(map[fresh], 9);
}

#[test]
fn the_index_field_limits_the_slot_count() {
    let mut map = GenMap::<u8, Byte>::new_with_config();
    let keys: Vec<_> = (0..16u8).map(|i| map.insert(i)).collect();
    for (i, key) in keys.iter().enumerate() {
        assert_eq!(key.idx().get() as usize, i);
        assert_eq!(map[*key], i as u8);
    }
    assert_eq!(map.slots_len(), 16);

    assert!(matches!(
        map.try_insert(16),
        Err(InsertError::IndexExhausted(16))
    ));
    assert!(matches!(map.vacant_entry(), Err(FullError::IndexExhausted)));
    assert_eq!(map.len(), 16);
    assert_eq!(map.slots_len(), 16);

    assert_eq!(map.remove(keys[5]), Some(5));
    let again = map.insert(50);
    assert_eq!((again.idx().get(), again.generation().get().get()), (5, 3));
    assert_eq!(map.len(), 16);
}

#[test]
#[should_panic(expected = "cannot address more than 16 slots")]
fn insert_panics_when_the_index_field_is_full() {
    let mut map = GenMap::<u8, Byte>::new_with_config();
    for i in 0..=16u8 {
        map.insert(i);
    }
}

#[test]
fn packed_keys_on_u128_work_with_the_map() {
    let mut huge = GenMap::<i32, Huge>::new_with_config();
    let k = huge.insert(1);
    assert_eq!((k.idx().get(), k.generation().get().get()), (0, 1));
    assert_eq!(huge.remove(k), Some(1));
    let k = huge.insert(2);
    assert_eq!((k.idx().get(), k.generation().get().get()), (0, 3));
    assert_eq!(huge[k], 2);
}

#[test]
fn a_packed_key_for_a_missing_slot_matches_nothing() {
    let mut map = GenMap::<i32, Compact>::new_with_config();
    let k = map.insert(1);
    let missing = key::<PackedKey<u32, 8>>(1000, 1);
    let stale = key::<PackedKey<u32, 8>>(k.idx().get(), 3);
    assert!(map.get(missing).is_none());
    assert!(map.get(stale).is_none());
    assert!(map.remove(missing).is_none());
    assert!(map.remove(stale).is_none());
    assert_eq!(map[k], 1);
}

#[test]
fn split_and_packed_hand_out_the_same_parts() {
    let mut split = GenMap::<u32, Cfg<u32, u32>>::new_with_config();
    let mut packed = GenMap::<u32, Compact>::new_with_config();
    let mut split_keys = Vec::new();
    let mut packed_keys = Vec::new();
    for i in 0..20 {
        split_keys.push(split.insert(i));
        packed_keys.push(packed.insert(i));
        if i % 3 == 0 {
            let at = (i as usize) / 2;
            assert_eq!(split.remove(split_keys[at]), packed.remove(packed_keys[at]));
        }
    }
    for (s, p) in split_keys.iter().zip(&packed_keys) {
        assert_eq!(s.idx(), p.idx());
        assert_eq!(
            s.generation().get().get(),
            u32::from(p.generation().get().get())
        );
        assert_eq!(split.get(*s), packed.get(*p));
    }
}

/// Maps with this config hand out keys with eight bits of index and eight
/// bits of generation in a `u16`, so the index type is `u8`.
struct Wide8;

impl MapConfig for Wide8 {
    type Key = PackedKey<u16, 8>;
}

impl<T> GenMapConfig<T> for Wide8 {
    type Len = KeepLen;
    type Storage = Vec<MapSlot<T, Self>>;
}

#[test]
fn an_index_field_that_fills_its_type_leaves_out_the_largest_index() {
    // The index of `PackedKey<u16, 8>` has eight bits, so its type is `u8`, and
    // no slot gets `u8::MAX`.
    let mut map = GenMap::<u32, Wide8>::new_with_config();
    for i in 0..255 {
        map.insert(i);
    }
    assert!(matches!(
        map.try_insert(255),
        Err(InsertError::IndexExhausted(255))
    ));
}

/// Returns the number of bits in the smallest unsigned integer with at least
/// `bits` bits.
fn smallest_bits(bits: u32) -> u32 {
    [8, 16, 32, 64, 128]
        .into_iter()
        .find(|&width| width >= bits)
        .unwrap()
}

/// Checks that the limits of `PackedKey<R, GEN_BITS>` follow its bit counts,
/// that a key is as large as `R`, and that the largest parts go into a key
/// and come back out unchanged.
fn check_packed_limits<R: KeyPiece, const GEN_BITS: u32>()
where
    PackedKey<R, GEN_BITS>: Key,
{
    let idx_bits = R::BITS - GEN_BITS;
    let max_idx =
        <PackedKey<R, GEN_BITS> as Key>::Idx::from_non_max(PackedKey::<R, GEN_BITS>::max_idx());
    let max_generation = PackedKey::<R, GEN_BITS>::max_generation();
    let max_generation_value =
        <PackedKey<R, GEN_BITS> as Key>::Gen::from_non_zero(max_generation.get());
    // When the index field fills the whole index type, the largest value of
    // the field is the largest value of the type, which no key holds.
    let field_max = (1u128 << idx_bits) - 1;
    if idx_bits == <<PackedKey<R, GEN_BITS> as Key>::Idx as KeyPiece>::BITS {
        assert_eq!(max_idx.into_u128(), field_max - 1);
    } else {
        assert_eq!(max_idx.into_u128(), field_max);
    }
    assert_eq!(max_generation_value.into_u128(), (1u128 << GEN_BITS) - 1);
    assert_eq!(size_of::<PackedKey<R, GEN_BITS>>(), size_of::<R>());
    assert_eq!(size_of::<Option<PackedKey<R, GEN_BITS>>>(), size_of::<R>());

    let largest = key::<PackedKey<R, GEN_BITS>>(max_idx, max_generation_value);
    assert_eq!(largest.plain_idx(), max_idx);
    assert_eq!(largest.generation(), max_generation);
    let smallest = key::<PackedKey<R, GEN_BITS>>(KeyPiece::ZERO, KeyPiece::ONE);
    assert_eq!(smallest.plain_idx().into_u128(), 0);
    let smallest_generation =
        <PackedKey<R, GEN_BITS> as Key>::Gen::from_non_zero(smallest.generation().get());
    assert_eq!(smallest_generation.into_u128(), 1);

    // A key has no room for an index one past the largest. That index only has
    // a `NonMax` form when the index field is narrower than the index type.
    if let Some(too_large) = max_idx
        .checked_add(KeyPiece::ONE)
        .and_then(KeyPiece::into_non_max)
    {
        assert!(PackedKey::<R, GEN_BITS>::pack(too_large, max_generation).is_none());
    }
}

/// Checks one `PackedKey` from the table. Its index and generation types
/// must be the smallest ones that fit, and its limits must follow its bit
/// counts.
fn check_packed<R: KeyPiece, const GEN_BITS: u32>()
where
    PackedKey<R, GEN_BITS>: Key,
{
    assert_eq!(
        <<PackedKey<R, GEN_BITS> as Key>::Idx as KeyPiece>::BITS,
        smallest_bits(R::BITS - GEN_BITS)
    );
    assert_eq!(
        <<PackedKey<R, GEN_BITS> as Key>::Gen as KeyPiece>::BITS,
        smallest_bits(GEN_BITS)
    );
    check_packed_limits::<R, GEN_BITS>();
}

/// Makes an array with a check for every `PackedKey` in the table that
/// `packed_table` hands it.
macro_rules! packed_checks {
    ($($r:ty { $($idx:ty, $gen:ty => $($gen_bits:literal)*;)* })*) => {
        [$($($(check_packed::<$r, $gen_bits> as fn(),)*)*)*]
    };
}

#[test]
fn every_packed_key_picks_the_smallest_types() {
    let checks = crate::key::layout::packed_table!(packed_checks);
    // Each `R` has a `PackedKey` for every `GEN_BITS` from 1 up to one less
    // than its bits.
    assert_eq!(checks.len(), 7 + 15 + 31 + 63 + 127);
    for check in checks {
        check();
    }
}
