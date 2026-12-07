pub(crate) mod layout;
pub(crate) mod parity;
pub(crate) mod piece;

use crate::key::parity::Odd;
use crate::key::piece::KeyPiece;

/// A `Key` is a key to a value in a [`GenMap`](crate::GenMap) or a
/// [`DenseGenMap`](crate::DenseGenMap). The map's `insert` returns the key of
/// the value it inserts. The type that implements `Key` chooses the types of
/// the key's index and generation, and how the key stores the two.
///
/// [`SplitKey<Idx, Gen>`](crate::SplitKey) keeps the index and the generation
/// as two fields, and [`PackedKey<R, GEN_BITS>`](crate::PackedKey) puts them
/// in the bits of one integer. Either one can be the
/// [`Key`](crate::MapConfig::Key) of a [`MapConfig`](crate::MapConfig).
///
/// # Safety
///
/// The maps' unsafe code relies on what a key returns. No key may unpack to
/// an index above [`max_idx`](Self::max_idx) or a generation above
/// [`max_generation`](Self::max_generation). For a key that
/// [`pack_unchecked`](Self::pack_unchecked) made, [`idx`](Self::idx) and
/// [`generation`](Self::generation) must return exactly the index and the
/// generation that `pack_unchecked` was given. `idx` and `generation` must
/// return the same values every time they are called on the same key, as long as
/// the key is not mutated.
/// `max_idx` and `max_generation` must return the same value every time,
/// because the maps pack parts again long after they first checked them
/// against those limits.
///
/// None of the methods of this trait may panic. The maps call them partway
/// through changes that a panic would leave half done, which can lead to
/// undefined behavior. The [`Clone`](core::clone::Clone) implementation of
/// a key type must behave like a copy, so it must not panic either.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a key type",
    label = "not a key type",
    note = "`SplitKey<Idx, Gen>` and `PackedKey<R, GEN_BITS>` are key types. `PackedKey` needs `R` to be `u8`, `u16`, `u32`, `u64` or `u128`, and `GEN_BITS` to be at least 1 and less than the bits of `R`"
)]
pub unsafe trait Key: Copy {
    /// `Idx` is the type that represents the index of a slot. A key holds its
    /// index as an [`Idx::NonMax`](KeyPiece::NonMax), so the index is never the
    /// largest value of `Idx`. It can be [`u1`](crate::u1), `u8`, `u16`, `u32`,
    /// `u64`, `u128` or `usize`.
    type Idx: KeyPiece;

    /// `Gen` is the type that represents the generation of a slot. It can be
    /// [`u1`](crate::u1), `u8`, `u16`, `u32`, `u64`, `u128` or `usize`.
    type Gen: KeyPiece;

    /// The largest index a key can hold.
    fn max_idx() -> <Self::Idx as KeyPiece>::NonMax;

    /// The largest generation a key can hold.
    fn max_generation() -> Odd<Self::Gen>;

    /// Packs an index and a generation into a key.
    ///
    /// # Safety
    ///
    /// `idx` must be at most [`max_idx`](Self::max_idx), and `generation` at
    /// most [`max_generation`](Self::max_generation).
    unsafe fn pack_unchecked(
        idx: <Self::Idx as KeyPiece>::NonMax,
        generation: Odd<Self::Gen>,
    ) -> Self;

    /// Packs an index and a generation into a key, or returns `None` if either
    /// is larger than the key type can hold.
    #[inline]
    fn pack(idx: <Self::Idx as KeyPiece>::NonMax, generation: Odd<Self::Gen>) -> Option<Self> {
        if idx <= Self::max_idx() && generation <= Self::max_generation() {
            // SAFETY: both parts were just checked to fit.
            Some(unsafe { Self::pack_unchecked(idx, generation) })
        } else {
            None
        }
    }

    /// Returns the index of the slot this key refers to.
    fn idx(self) -> <Self::Idx as KeyPiece>::NonMax;

    /// Returns the generation the key's slot has while the slot holds the
    /// key's value. The key matches the slot only while the slot has this
    /// generation.
    fn generation(self) -> Odd<Self::Gen>;
}

/// `PlainIdx` gives every key type a `plain_idx` method that only this crate
/// can call.
pub(crate) trait PlainIdx: Key {
    /// Returns the index of the slot this key refers to as a plain
    /// `Self::Idx`.
    #[inline]
    fn plain_idx(self) -> Self::Idx {
        Self::Idx::from_non_max(self.idx())
    }
}

impl<K: Key> PlainIdx for K {}
