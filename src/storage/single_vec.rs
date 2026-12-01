use crate::error::ReserveError;
use crate::key::piece::KeyPiece;
use crate::storage::buffer::{
    allocate, deallocate, grown_capacity, max_len, reallocate, saturating_usize,
};
use crate::storage::{Empty, ReserveStorage, SliceStorage, WithCapacity};
use alloc::alloc::{Allocator, Global};
use alloc::vec::Vec;
use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::mem::{size_of, DropGuard, ManuallyDrop};
use core::ops::{Deref, DerefMut};
use core::ptr::{self, NonNull};
use core::slice;

/// A `SingleVec` keeps one slice of items in a buffer on the heap. It is a
/// [`SliceStorage`] that works like a `Vec`, but it stores its length and
/// capacity as its length type, the second type parameter. The length type
/// can be [`u1`](crate::u1), `u8`, `u16`, `u32`, `u64`, `u128` or `usize`,
/// which is the default.
/// A `SingleVec` never holds more items than its length type can count, and
/// with a `u32` length type and the global allocator it takes 16 bytes on a
/// 64-bit target, where a `Vec` takes 24. A `SingleVec` needs the `alloc`
/// feature.
///
/// A `SingleVec` allocates its buffer from its allocator, the third type
/// parameter, which is the global allocator by default.
/// [`new_in`](Self::new_in) and [`with_capacity_in`](Self::with_capacity_in)
/// create a `SingleVec` with another allocator.
///
/// A `SingleVec` derefs to a slice of its items. When its items take no space,
/// it never allocates, and its capacity is the most items its length type can
/// count.
///
/// A `SingleVec` drops its items in its own `Drop` implementation, so the
/// compiler requires everything its items borrow to outlive it.
///
/// # Examples
///
/// ```
/// use gen_map::SingleVec;
///
/// let mut items = SingleVec::<&str, u32>::new();
/// items.push("a");
/// items.push("b");
/// assert_eq!(items[..], ["a", "b"]);
/// assert_eq!(items.len(), 2);
/// ```
pub struct SingleVec<T, L: KeyPiece = usize, A: Allocator = Global> {
    buffer: Buffer<T, L, A>,
    /// A `SingleVec` owns the items in its buffer.
    _items: PhantomData<T>,
}

/// A `Buffer` is the buffer of a [`SingleVec`] or a [`SingleVecIntoIter`],
/// together with its capacity, its length and its allocator. Dropping a
/// `Buffer` frees the memory without dropping any item in it.
struct Buffer<T, L: KeyPiece, A: Allocator> {
    pointer: NonNull<T>,
    /// How many items the buffer has room for.
    capacity: L,
    /// `len` is the number of items in a `SingleVec`. In a
    /// `SingleVecIntoIter`, the items from `start` up to `len` are the ones it
    /// has not yielded yet.
    len: L,
    /// `allocator` is the allocator that the memory of the buffer comes from.
    allocator: A,
}

impl<T, L: KeyPiece, A: Allocator> Buffer<T, L, A> {
    /// Returns a buffer that holds no memory, with `allocator` as its
    /// allocator. Its capacity is zero, or the largest value of the length
    /// type when the items take no space.
    #[inline]
    const fn new_in(allocator: A) -> Self {
        Self {
            pointer: NonNull::dangling(),
            capacity: if size_of::<T>() == 0 { L::MAX } else { L::ZERO },
            len: L::ZERO,
            allocator,
        }
    }

    /// Allocates a buffer with room for `capacity` items from `allocator`.
    fn with_capacity_in(capacity: usize, allocator: A) -> Result<Self, ReserveError> {
        let mut buffer = Self::new_in(allocator);
        // SAFETY: a new buffer holds no items.
        unsafe { buffer.replace_memory(capacity)? };
        Ok(buffer)
    }

    /// Allocates room for `capacity` items from the allocator of the buffer,
    /// and then frees the memory that the buffer held before. If the
    /// allocation fails, the buffer is left as it was.
    ///
    /// # Safety
    ///
    /// The buffer must hold no items, because the items are not moved to the
    /// new memory.
    unsafe fn replace_memory(&mut self, capacity: usize) -> Result<(), ReserveError> {
        debug_assert!(self.len == L::ZERO);
        let stored = L::from_usize(capacity).ok_or(ReserveError::CapacityOverflow)?;
        // Items that take no space need no memory, and the buffer already has
        // room for as many of them as the length type can count.
        if size_of::<T>() == 0 {
            return Ok(());
        }
        let pointer = allocate(&self.allocator, capacity)?;
        // SAFETY: unless the old capacity is zero, the allocator of the buffer
        // allocated the old memory with the layout `deallocate` expects, by
        // `allocate`, by `reallocate` or as the rules of `SingleVecRawParts`
        // require. The pointer to it is overwritten right away, so nothing
        // uses it afterwards.
        unsafe { deallocate(&self.allocator, self.pointer, self.capacity()) };
        self.pointer = pointer;
        self.capacity = stored;
        Ok(())
    }

    /// The number of items as a `usize`.
    #[inline]
    fn len(&self) -> usize {
        saturating_usize(self.len)
    }

    /// How many items the buffer has room for, as a `usize`. A capacity
    /// larger than the largest `usize` counts as the largest `usize`.
    #[inline]
    fn capacity(&self) -> usize {
        saturating_usize(self.capacity)
    }
}

impl<T, L: KeyPiece, A: Allocator> Drop for Buffer<T, L, A> {
    fn drop(&mut self) {
        // SAFETY: unless `capacity` items take no space, the allocator of the
        // buffer allocated it with the layout `deallocate` expects, by
        // `allocate`, by `reallocate` or as the rules of `SingleVecRawParts`
        // require. Nothing uses it after this.
        unsafe { deallocate(&self.allocator, self.pointer, self.capacity()) };
    }
}

impl<T, L: KeyPiece> SingleVec<T, L> {
    /// Creates a `SingleVec` with no items. It allocates nothing until an item
    /// is pushed.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::new_in(Global)
    }

    /// Creates a `SingleVec` with no items and room for at least `capacity` of
    /// them.
    ///
    /// # Panics
    ///
    /// Panics if the length type cannot count `capacity` items, or if a
    /// buffer with room for them would take more than `isize::MAX` bytes. If
    /// the allocation fails, `with_capacity` calls `handle_alloc_error`, which
    /// aborts the program by default.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_in(capacity, Global)
    }
}

impl<T, L: KeyPiece, A: Allocator> SingleVec<T, L, A> {
    /// Creates a `SingleVec` with no items. It allocates its buffer from
    /// `allocator`, and it allocates nothing until an item is pushed.
    ///
    /// # Examples
    ///
    /// ```
    /// use gen_map::SingleVec;
    /// use std::alloc::System;
    ///
    /// let mut items = SingleVec::<&str, u32, _>::new_in(System);
    /// items.push("a");
    /// assert_eq!(items[..], ["a"]);
    /// ```
    #[inline]
    #[must_use]
    pub const fn new_in(allocator: A) -> Self {
        Self {
            buffer: Buffer::new_in(allocator),
            _items: PhantomData,
        }
    }

    /// Creates a `SingleVec` with no items and room for at least `capacity` of
    /// them. It allocates its buffer from `allocator`.
    ///
    /// # Panics
    ///
    /// Panics if the length type cannot count `capacity` items, or if a
    /// buffer with room for them would take more than `isize::MAX` bytes. If
    /// the allocation fails, `with_capacity_in` calls `handle_alloc_error`,
    /// which aborts the program by default.
    #[inline]
    #[must_use]
    pub fn with_capacity_in(capacity: usize, allocator: A) -> Self {
        match Buffer::with_capacity_in(capacity, allocator) {
            Ok(buffer) => Self {
                buffer,
                _items: PhantomData,
            },
            Err(error) => error.handle(),
        }
    }

    /// Returns the allocator of the `SingleVec`.
    #[inline]
    pub fn allocator(&self) -> &A {
        &self.buffer.allocator
    }

    /// Appends `item`.
    ///
    /// # Panics
    ///
    /// Panics if the `SingleVec` would hold more items than its length type can
    /// count, or need a buffer that takes more than `isize::MAX` bytes. If an
    /// allocation fails, `push` calls `handle_alloc_error`, which aborts the
    /// program by default.
    #[inline]
    pub fn push(&mut self, item: T) {
        if let Err(error) = self.make_room(1) {
            error.handle();
        }
        // SAFETY: `make_room` just made room for one more item.
        unsafe { self.push_unchecked(item) };
    }

    /// Appends `item`.
    ///
    /// # Errors
    ///
    /// Hands `item` back if the `SingleVec` cannot make room for it.
    #[inline]
    pub fn try_push(&mut self, item: T) -> Result<(), T> {
        if self.make_room(1).is_err() {
            return Err(item);
        }
        // SAFETY: `make_room` just made room for one more item.
        unsafe { self.push_unchecked(item) };
        Ok(())
    }

    /// Returns a pointer to the first item, which can be written through. It
    /// does not borrow the items, so the references made from earlier pointers
    /// stay valid. The pointer stops being valid when the `SingleVec` is
    /// dropped or might reallocate its buffer, such as when it grows, even if
    /// the buffer keeps its address. It dangles while the `SingleVec` has no
    /// room for items.
    #[inline]
    pub fn as_non_null(&mut self) -> NonNull<T> {
        self.buffer.pointer
    }

    /// Returns the number of items.
    #[inline]
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Returns `true` if the `SingleVec` holds no items.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buffer.len == L::ZERO
    }

    /// Sets the length of the `SingleVec` to `len`.
    ///
    /// # Safety
    ///
    /// By the time the `SingleVec` is used again through a method other than
    /// [`as_non_null`](Self::as_non_null) and [`set_len`](Self::set_len), the
    /// length must follow the rules that [`SingleVecRawParts`] lists.
    #[inline]
    pub unsafe fn set_len(&mut self, len: L) {
        self.buffer.len = len;
    }

    /// Makes room for at least `additional` more items, and grows the buffer
    /// when it is too small.
    #[inline]
    fn make_room(&mut self, additional: usize) -> Result<(), ReserveError> {
        let required = self
            .buffer
            .len()
            .checked_add(additional)
            .ok_or(ReserveError::CapacityOverflow)?;
        if required <= self.buffer.capacity() {
            return Ok(());
        }
        self.grow(required)
    }

    /// Grows the buffer to the capacity that `grown_capacity` picks for
    /// `required` items, which must be more than its capacity. The grown buffer
    /// keeps the items.
    #[inline(never)]
    fn grow(&mut self, required: usize) -> Result<(), ReserveError> {
        let old_capacity = self.buffer.capacity();
        let capacity = grown_capacity(old_capacity, required, max_len::<L>(), size_of::<T>())?;
        let stored = L::from_usize(capacity).ok_or(ReserveError::CapacityOverflow)?;
        // SAFETY: unless `old_capacity` items take no space, the allocator of
        // the buffer allocated it for them, by `allocate`, by `reallocate` or
        // as the rules of `SingleVecRawParts` require. `grown_capacity` returns
        // at least `required`, which is more than `old_capacity`. The old
        // pointer is overwritten right away, so nothing uses it afterwards.
        self.buffer.pointer = unsafe {
            reallocate(
                &self.buffer.allocator,
                self.buffer.pointer,
                old_capacity,
                capacity,
            )?
        };
        self.buffer.capacity = stored;
        Ok(())
    }

    /// Appends `item` without checking that there is room for it.
    ///
    /// # Safety
    ///
    /// The length must be below the capacity.
    #[inline]
    unsafe fn push_unchecked(&mut self, item: T) {
        let len = self.buffer.len();
        debug_assert!(len < self.buffer.capacity());
        // SAFETY: the caller promises that the length is below the capacity,
        // so the buffer has room for an item at position `len`.
        unsafe { self.buffer.pointer.as_ptr().add(len).write(item) };
        // The length is below the capacity, which is a value of the length
        // type, so adding one does not wrap.
        self.buffer.len = self.buffer.len.wrapping_add(L::ONE);
    }

    /// Puts a clone of each item of `source` into the `SingleVec`. It writes
    /// each clone at its position and sets the length once at the end, so the
    /// compiler can copy many items at a time when cloning an item only copies
    /// it. If cloning an item panics, the `SingleVec` keeps the clones written
    /// before it.
    ///
    /// # Safety
    ///
    /// The `SingleVec` must have no items and room for every item of
    /// `source`.
    #[inline]
    unsafe fn fill_with_clones(&mut self, source: &Self)
    where
        T: Clone,
    {
        debug_assert!(self.buffer.len == L::ZERO);
        debug_assert!(source.buffer.len() <= self.buffer.capacity());
        let pointer = self.buffer.pointer.as_ptr();
        // The guard holds the number of items written so far, and it sets the
        // length to that number when it is dropped.
        let mut count = DropGuard::new(L::ZERO, |count| self.buffer.len = count);
        for (position, item) in source.iter().enumerate() {
            // SAFETY: the caller promises room for every item of `source`, so
            // the buffer has room for an item at `position`.
            unsafe { pointer.add(position).write(item.clone()) };
            // The count is below the capacity, which is a value of the length
            // type, so adding one does not wrap.
            *count = count.wrapping_add(L::ONE);
        }
    }
}

impl<T, L: KeyPiece> Default for SingleVec<T, L> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, L: KeyPiece, A: Allocator> Drop for SingleVec<T, L, A> {
    fn drop(&mut self) {
        let items = ptr::slice_from_raw_parts_mut(self.buffer.pointer.as_ptr(), self.buffer.len());
        // SAFETY: the first `len` items of the buffer are initialized, and
        // nothing uses them after this. `buffer` frees the memory afterwards,
        // even when dropping an item panics.
        unsafe { ptr::drop_in_place(items) };
    }
}

impl<T, L: KeyPiece, A: Allocator> Deref for SingleVec<T, L, A> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: the first `len` items of the buffer are initialized.
        unsafe { slice::from_raw_parts(self.buffer.pointer.as_ptr(), self.buffer.len()) }
    }
}

impl<T, L: KeyPiece, A: Allocator> DerefMut for SingleVec<T, L, A> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: the first `len` items of the buffer are initialized, and
        // `&mut self` keeps any other reference to them from existing.
        unsafe { slice::from_raw_parts_mut(self.buffer.pointer.as_ptr(), self.buffer.len()) }
    }
}

// SAFETY: the first `len` items of the buffer are initialized and are the
// items pushed since the last `clear` and not popped, in the order they were
// pushed. `pop` and `clear` lower the length before they move or drop an item,
// and growing moves the items with the buffer without changing them. Once
// `ensure_room` returns `Ok` for `n` items, the capacity is at least the
// length plus `n`, so the next `n` pushes fit without growing.
// `push_unchecked` writes the item without a check, and the rules only promise
// room while the length is below the capacity. `clone` and `clone_from` write
// a clone of each item at the position of the item and then set the length to
// the number of items, so the clone holds the same items in the same order.
// Only `with_capacity` panics on its own, and `clear` only panics when
// dropping an item does. `SingleVecIntoIter` yields the items in order, and
// `next_back` yields them starting from the last one. Its size hint and its
// length are exact, and it returns `None` from either end once it has yielded
// every item.
unsafe impl<T, L: KeyPiece, A: Allocator> SliceStorage for SingleVec<T, L, A> {
    type Item = T;
    type Error = ReserveError;

    #[inline]
    fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        self
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        self
    }

    #[inline]
    fn ensure_room(&mut self, additional: usize) -> Result<(), ReserveError> {
        self.make_room(additional)
    }

    #[inline]
    unsafe fn push_unchecked(&mut self, item: T) {
        // SAFETY: the caller guarantees that the rules of the trait promise
        // room for this call, and a `SingleVec` only promises room while its
        // length is below its capacity.
        unsafe { SingleVec::push_unchecked(self, item) };
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if self.buffer.len == L::ZERO {
            return None;
        }
        self.buffer.len = self.buffer.len.wrapping_sub(L::ONE);
        // SAFETY: the item at the new length was the initialized last item,
        // and lowering the length gave up ownership of it.
        Some(unsafe { self.buffer.pointer.as_ptr().add(self.buffer.len()).read() })
    }

    #[inline]
    fn clear(&mut self) {
        let items = ptr::slice_from_raw_parts_mut(self.buffer.pointer.as_ptr(), self.buffer.len());
        self.buffer.len = L::ZERO;
        // SAFETY: the items were initialized, and setting the length to zero
        // gave up ownership of them, so the storage is empty even when
        // dropping an item panics.
        unsafe { ptr::drop_in_place(items) };
    }

    #[inline]
    fn len(&self) -> usize {
        self.buffer.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.buffer.len == L::ZERO
    }
}

impl<T, L: KeyPiece, A: Allocator> ReserveStorage for SingleVec<T, L, A> {}

impl<T, L: KeyPiece> Empty for SingleVec<T, L> {
    #[inline]
    fn empty() -> Self {
        Self::new()
    }
}

impl<T, L: KeyPiece> WithCapacity for SingleVec<T, L> {
    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        SingleVec::with_capacity(capacity)
    }
}

// SAFETY: a `SingleVec` owns its items and its allocator the way a `Vec` does,
// so it can move to another thread when both can.
unsafe impl<T: Send, L: KeyPiece, A: Allocator + Send> Send for SingleVec<T, L, A> {}

// SAFETY: a shared `SingleVec` only hands out shared references to its items
// and to its allocator, so it can be shared between threads when both can.
unsafe impl<T: Sync, L: KeyPiece, A: Allocator + Sync> Sync for SingleVec<T, L, A> {}

impl<T: Clone, L: KeyPiece, A: Allocator + Clone> Clone for SingleVec<T, L, A> {
    /// Allocates the buffer of the clone from a clone of the allocator of
    /// `self`. Each of the two vecs frees its buffer through its own
    /// allocator, so neither allocator has to be able to free what the other
    /// one allocated.
    fn clone(&self) -> Self {
        let mut clone = Self::with_capacity_in(self.buffer.len(), self.buffer.allocator.clone());
        // SAFETY: `with_capacity_in` just made `clone` with no items and room
        // for every item of `self`.
        unsafe { clone.fill_with_clones(self) };
        clone
    }

    /// Reuses the buffer of `self` when it has room for every item of
    /// `source`, and otherwise allocates a buffer of the right size from the
    /// allocator of `self` before it clones any item. If cloning an item
    /// panics, `self` keeps the clones written before it.
    fn clone_from(&mut self, source: &Self) {
        SliceStorage::clear(self);
        if self.buffer.capacity() < source.buffer.len() {
            // SAFETY: `clear` left `self` with no items.
            if let Err(error) = unsafe { self.buffer.replace_memory(source.buffer.len()) } {
                error.handle();
            }
        }
        // SAFETY: `clear` left `self` with no items, and its buffer has room
        // for every item of `source`.
        unsafe { self.fill_with_clones(source) };
    }
}

impl<T: fmt::Debug, L: KeyPiece, A: Allocator> fmt::Debug for SingleVec<T, L, A> {
    /// Lists the items in the order they were pushed.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T, L: KeyPiece> FromIterator<T> for SingleVec<T, L> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut items = Self::with_capacity(iter.size_hint().0);
        for item in iter {
            items.push(item);
        }
        items
    }
}

impl<T, L: KeyPiece, A: Allocator> From<SingleVec<T, L, A>> for Vec<T, A> {
    /// Hands the buffer and the allocator of the `SingleVec` to the `Vec`,
    /// without copying the items.
    #[inline]
    fn from(items: SingleVec<T, L, A>) -> Self {
        let SingleVecRawParts {
            pointer,
            capacity,
            len,
            allocator,
        } = items.into_raw_parts();
        // SAFETY: the parts follow the rules of `SingleVecRawParts`. So when
        // the items take space and `capacity` is above zero, `allocator`
        // allocated the buffer with the layout that `Layout::array` gives for
        // `capacity` items, as a `Vec` with that capacity and that allocator
        // needs. That `capacity` fits in a `usize`, because the buffer takes
        // at most `isize::MAX` bytes. Otherwise a `Vec` only needs the pointer
        // to be aligned, and it is. The first `len` items are initialized, and
        // `len` is not more than `capacity`. Nothing uses the parts
        // afterwards, so the `Vec` is the only owner of the buffer and its
        // items.
        unsafe {
            Vec::from_raw_parts_in(
                pointer.as_ptr(),
                saturating_usize(len),
                saturating_usize(capacity),
                allocator,
            )
        }
    }
}

impl<T, L: KeyPiece, A: Allocator> IntoIterator for SingleVec<T, L, A> {
    type Item = T;
    type IntoIter = SingleVecIntoIter<T, L, A>;

    #[inline]
    fn into_iter(self) -> SingleVecIntoIter<T, L, A> {
        let items = ManuallyDrop::new(self);
        // SAFETY: `items` is never dropped, so the buffer moves into the
        // iterator and is only freed once, by the iterator.
        let buffer = unsafe { ptr::read(&items.buffer) };
        SingleVecIntoIter {
            buffer,
            start: 0,
            _items: PhantomData,
        }
    }
}

/// Owning iterator over the items of a [`SingleVec`], in the order they were
/// pushed. It is created by consuming a `SingleVec` with `into_iter`. Dropping
/// it drops the items it has not yielded yet.
pub struct SingleVecIntoIter<T, L: KeyPiece = usize, A: Allocator = Global> {
    /// The buffer of the `SingleVec`. Its length is one past the position of
    /// the item that `next_back` yields.
    buffer: Buffer<T, L, A>,
    /// The position of the item that `next` yields. The items from `start` up
    /// to the length of the buffer are initialized and not yielded yet.
    start: usize,
    /// The iterator owns the items it has not yielded yet.
    _items: PhantomData<T>,
}

impl<T, L: KeyPiece, A: Allocator> Iterator for SingleVecIntoIter<T, L, A> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.start == self.buffer.len() {
            return None;
        }
        let position = self.start;
        self.start += 1;
        // SAFETY: the item at `position` was not yielded yet, so it is
        // initialized, and raising `start` past it gave up ownership of it.
        Some(unsafe { self.buffer.pointer.as_ptr().add(position).read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.buffer.len() - self.start;
        (len, Some(len))
    }
}

impl<T, L: KeyPiece, A: Allocator> DoubleEndedIterator for SingleVecIntoIter<T, L, A> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        if self.start == self.buffer.len() {
            return None;
        }
        self.buffer.len = self.buffer.len.wrapping_sub(L::ONE);
        // SAFETY: the item at the new length was not yielded yet, so it is
        // initialized, and lowering the length to it gave up ownership of it.
        Some(unsafe { self.buffer.pointer.as_ptr().add(self.buffer.len()).read() })
    }
}

impl<T, L: KeyPiece, A: Allocator> ExactSizeIterator for SingleVecIntoIter<T, L, A> {}
impl<T, L: KeyPiece, A: Allocator> FusedIterator for SingleVecIntoIter<T, L, A> {}

impl<T, L: KeyPiece, A: Allocator> Drop for SingleVecIntoIter<T, L, A> {
    fn drop(&mut self) {
        let remaining = self.buffer.len() - self.start;
        // SAFETY: `start` is never more than the length, which is never more
        // than the capacity, so the pointer stays inside the buffer or one
        // past its end.
        let first = unsafe { self.buffer.pointer.as_ptr().add(self.start) };
        let items = ptr::slice_from_raw_parts_mut(first, remaining);
        // SAFETY: the items from `start` up to the length are initialized and
        // not yielded yet, and nothing uses them after this. `buffer` frees
        // the memory afterwards, even when dropping an item panics.
        unsafe { ptr::drop_in_place(items) };
    }
}

// SAFETY: the iterator owns the items it has not yielded yet and its
// allocator, the way a `SingleVec` owns its items and its allocator.
unsafe impl<T: Send, L: KeyPiece, A: Allocator + Send> Send for SingleVecIntoIter<T, L, A> {}

// SAFETY: a shared iterator hands out no references to its items or to its
// allocator.
unsafe impl<T: Sync, L: KeyPiece, A: Allocator + Sync> Sync for SingleVecIntoIter<T, L, A> {}

/// `SingleVecRawParts` holds the fields of a [`SingleVec`].
/// [`into_raw_parts`](SingleVec::into_raw_parts) takes a vec apart into these
/// fields, and [`from_raw_parts`](SingleVec::from_raw_parts) builds a vec from
/// them.
///
/// The parts given to `from_raw_parts` must follow every rule below, and the
/// parts that `into_raw_parts` returns always do.
///
/// # Rules
///
/// - If the items take space and `capacity` is above zero, `pointer` points
///   at a buffer that `allocator` allocated with the layout that
///   `Layout::array` gives for `capacity` items. Otherwise `pointer` only has
///   to be aligned for the items, as a dangling pointer is.
/// - `len` is not more than `capacity` or the largest `usize`.
/// - The first `len` items of the buffer are initialized.
/// - Nothing else uses, drops or frees the buffer or its items.
///
/// # Examples
///
/// ```
/// use core::mem::ManuallyDrop;
/// use core::ptr::NonNull;
/// use gen_map::{SingleVec, SingleVecRawParts};
/// use std::alloc::Global;
///
/// let mut vec = ManuallyDrop::new(vec![1, 2, 3]);
/// let parts = SingleVecRawParts {
///     pointer: NonNull::new(vec.as_mut_ptr()).unwrap(),
///     capacity: u32::try_from(vec.capacity()).unwrap(),
///     len: u32::try_from(vec.len()).unwrap(),
///     allocator: Global,
/// };
/// // SAFETY: the global allocator allocated the buffer of the `Vec` for its
/// // capacity, its first three items are initialized, and the `Vec` is never
/// // dropped, so nothing else frees the buffer.
/// let items: SingleVec<i32, u32> = unsafe { SingleVec::from_raw_parts(parts) };
/// assert_eq!(items[..], [1, 2, 3]);
/// ```
pub struct SingleVecRawParts<T, L: KeyPiece = usize, A: Allocator = Global> {
    // These fields are in the same order as the fields of the buffer of a
    // `SingleVec`, so the two structs can be read side by side.
    // `into_raw_parts` and `from_raw_parts` list every field of both, so the
    // compiler catches a field that only one struct has, but not a change in
    // order.
    /// `pointer` points at the buffer, which has room for `capacity` items.
    pub pointer: NonNull<T>,
    /// `capacity` is how many items the buffer has room for.
    pub capacity: L,
    /// `len` is the number of items. The first `len` items of the buffer are
    /// initialized.
    pub len: L,
    /// `allocator` is the allocator of the vec. It allocates and frees the
    /// buffer.
    pub allocator: A,
}

impl<T, L: KeyPiece, A: Allocator> SingleVec<T, L, A> {
    /// Takes the vec apart into its fields.
    /// [`from_raw_parts`](Self::from_raw_parts) builds a vec from them again,
    /// and [`SingleVecRawParts`] lists the rules they follow. Nothing drops
    /// the items or frees the buffer until a vec is built from the parts
    /// again.
    ///
    /// # Examples
    ///
    /// ```
    /// use gen_map::SingleVec;
    ///
    /// let mut items = SingleVec::<u32, u16>::new();
    /// items.push(1);
    /// items.push(2);
    ///
    /// let mut parts = items.into_raw_parts();
    /// assert_eq!(parts.len, 2);
    /// // Leaving out the last item keeps the parts following the rules.
    /// parts.len = 1;
    /// // SAFETY: the parts came from `into_raw_parts`, and only `len` went
    /// // down.
    /// let items = unsafe { SingleVec::from_raw_parts(parts) };
    /// assert_eq!(items[..], [1]);
    /// ```
    #[inline]
    pub fn into_raw_parts(self) -> SingleVecRawParts<T, L, A> {
        // The vec is never dropped, so its buffer and items now belong to the
        // parts.
        let items = ManuallyDrop::new(self);
        let Buffer {
            pointer,
            capacity,
            len,
            allocator,
        } = &items.buffer;
        SingleVecRawParts {
            pointer: *pointer,
            capacity: *capacity,
            len: *len,
            // SAFETY: the vec is never dropped or used again, so nothing else
            // reads or drops its allocator.
            allocator: unsafe { ptr::read(allocator) },
        }
    }

    /// Builds a vec from the fields that
    /// [`into_raw_parts`](Self::into_raw_parts) takes a vec apart into. When
    /// the items take no space, the vec's capacity is the largest value of the
    /// length type, whatever `capacity` the parts hold.
    ///
    /// # Safety
    ///
    /// `parts` must follow every rule listed on [`SingleVecRawParts`]. The
    /// vec's methods rely on those rules, and parts that break one can make
    /// them cause undefined behavior.
    #[inline]
    #[must_use]
    pub unsafe fn from_raw_parts(parts: SingleVecRawParts<T, L, A>) -> Self {
        let SingleVecRawParts {
            pointer,
            capacity,
            len,
            allocator,
        } = parts;
        Self {
            buffer: Buffer {
                pointer,
                capacity: if size_of::<T>() == 0 {
                    L::MAX
                } else {
                    capacity
                },
                len,
                allocator,
            },
            _items: PhantomData,
        }
    }
}
