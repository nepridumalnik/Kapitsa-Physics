use std::fmt;

/// Identifies an element in a [`DensePool`].
///
/// An ID is valid only in the pool that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DenseId {
    index: u32,
    generation: u32,
}

impl DenseId {
    pub fn index(self) -> u32 {
        self.index
    }

    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// Reason an element could not be inserted into a dense pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensePoolError {
    IndexOverflow,
    CapacityExceeded,
    InvalidFreeList,
    IdentifierExhausted,
}

impl fmt::Display for DensePoolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::IndexOverflow => "dense pool index exceeds the u32 range",
            Self::CapacityExceeded => "dense pool capacity could not be reserved",
            Self::InvalidFreeList => "dense pool free list is invalid",
            Self::IdentifierExhausted => "dense pool identifier space is exhausted",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for DensePoolError {}

#[derive(Clone, Debug)]
struct Slot {
    generation: u32,
    state: SlotState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Occupied { dense_index: u32 },
    Free { next: Option<u32> },
    Retired,
}

/// Stores live values densely and identifies them with stable generational IDs.
pub struct DensePool<T> {
    values: Vec<T>,
    dense_to_slot: Vec<u32>,
    slots: Vec<Slot>,
    free_head: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct InsertCheckpoint {
    values_len: usize,
    slots_len: usize,
    free_head: Option<u32>,
}

impl<T: Clone> DensePool<T> {
    pub(crate) fn checkpoint_from(&mut self, source: &Self) {
        self.values.clone_from(&source.values);
        self.dense_to_slot.clone_from(&source.dense_to_slot);
        self.slots.clone_from(&source.slots);
        self.free_head = source.free_head;
    }
}

impl<T> DensePool<T> {
    pub(crate) fn insert_checkpoint(&self) -> InsertCheckpoint {
        InsertCheckpoint {
            values_len: self.values.len(),
            slots_len: self.slots.len(),
            free_head: self.free_head,
        }
    }

    /// Undo the most recent insertion before it is externally observable.
    pub(crate) fn undo_insertion(
        &mut self,
        id: DenseId,
        checkpoint: InsertCheckpoint,
    ) -> Option<T> {
        if self.values.len() != checkpoint.values_len.checked_add(1)?
            || self.dense_to_slot.last().copied() != Some(id.index)
            || self.indices(id)?.1 != checkpoint.values_len
        {
            return None;
        }
        let slot_index = usize::try_from(id.index).ok()?;
        if let Some(free) = checkpoint.free_head {
            if free != id.index || self.slots.len() != checkpoint.slots_len {
                return None;
            }
            self.slots.get_mut(slot_index)?.state = SlotState::Free {
                next: self.free_head,
            };
        } else if slot_index != checkpoint.slots_len
            || self.slots.len() != checkpoint.slots_len.checked_add(1)?
        {
            return None;
        } else {
            self.slots.pop();
        }
        self.free_head = checkpoint.free_head;
        self.dense_to_slot.pop();
        self.values.pop()
    }
    pub const fn new() -> Self {
        Self {
            values: Vec::new(),
            dense_to_slot: Vec::new(),
            slots: Vec::new(),
            free_head: None,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn try_reserve_insertions(&mut self, count: usize) -> Result<(), DensePoolError> {
        if count == 0 {
            return Ok(());
        }

        let last_dense_index = self
            .values
            .len()
            .checked_add(count - 1)
            .ok_or(DensePoolError::IndexOverflow)?;
        u32::try_from(last_dense_index).map_err(|_| DensePoolError::IndexOverflow)?;

        let mut free_slots = 0usize;
        let mut next_free = self.free_head;
        let mut visited = std::collections::HashSet::new();
        visited
            .try_reserve(count.min(self.slots.len()))
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        while free_slots < count {
            let Some(slot_index) = next_free else {
                break;
            };
            if !visited.insert(slot_index) {
                return Err(DensePoolError::InvalidFreeList);
            }
            let slot_position =
                usize::try_from(slot_index).map_err(|_| DensePoolError::InvalidFreeList)?;
            let slot = self
                .slots
                .get(slot_position)
                .ok_or(DensePoolError::InvalidFreeList)?;
            next_free = match slot.state {
                SlotState::Free { next } => next,
                SlotState::Occupied { .. } | SlotState::Retired => {
                    return Err(DensePoolError::InvalidFreeList);
                }
            };
            free_slots += 1;
        }
        if next_free.is_some_and(|index| visited.contains(&index)) {
            return Err(DensePoolError::InvalidFreeList);
        }

        let new_slots = count - free_slots;
        if new_slots != 0 {
            let last_slot_index = self
                .slots
                .len()
                .checked_add(new_slots - 1)
                .ok_or(DensePoolError::IndexOverflow)?;
            u32::try_from(last_slot_index).map_err(|_| DensePoolError::IndexOverflow)?;
        }

        self.values
            .try_reserve(count)
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        self.dense_to_slot
            .try_reserve(count)
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        self.slots
            .try_reserve(new_slots)
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        Ok(())
    }

    pub fn insert(&mut self, value: T) -> Result<DenseId, crate::Error> {
        self.insert_recover(value)
            .map_err(|(error, _)| crate::Error::from(error))
    }

    /// Inserts a value, returning it unchanged if insertion fails.
    pub(crate) fn insert_recover(&mut self, value: T) -> Result<DenseId, (DensePoolError, T)> {
        let prepared = (|| -> Result<_, DensePoolError> {
            let dense_index =
                u32::try_from(self.values.len()).map_err(|_| DensePoolError::IndexOverflow)?;
            let (slot_index, slot_position, generation, next_free) = match self.free_head {
                Some(slot_index) => {
                    let slot_position =
                        usize::try_from(slot_index).map_err(|_| DensePoolError::InvalidFreeList)?;
                    let slot = self
                        .slots
                        .get(slot_position)
                        .ok_or(DensePoolError::InvalidFreeList)?;
                    let next_free = match slot.state {
                        SlotState::Free { next } => next,
                        SlotState::Occupied { .. } | SlotState::Retired => {
                            return Err(DensePoolError::InvalidFreeList);
                        }
                    };
                    (slot_index, slot_position, slot.generation, next_free)
                }
                None => {
                    let slot_index = u32::try_from(self.slots.len())
                        .map_err(|_| DensePoolError::IndexOverflow)?;
                    (slot_index, self.slots.len(), 0, None)
                }
            };

            self.values
                .try_reserve(1)
                .map_err(|_| DensePoolError::CapacityExceeded)?;
            self.dense_to_slot
                .try_reserve(1)
                .map_err(|_| DensePoolError::CapacityExceeded)?;
            if self.free_head.is_none() {
                self.slots
                    .try_reserve(1)
                    .map_err(|_| DensePoolError::CapacityExceeded)?;
            }

            Ok((
                dense_index,
                slot_index,
                slot_position,
                generation,
                next_free,
            ))
        })();
        let (dense_index, slot_index, slot_position, generation, next_free) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => return Err((error, value)),
        };

        if self.free_head.is_some() {
            let Some(slot) = self.slots.get_mut(slot_position) else {
                return Err((DensePoolError::InvalidFreeList, value));
            };
            slot.state = SlotState::Occupied { dense_index };
            self.free_head = next_free;
        } else {
            self.slots.push(Slot {
                generation,
                state: SlotState::Occupied { dense_index },
            });
        }
        self.values.push(value);
        self.dense_to_slot.push(slot_index);

        Ok(DenseId {
            index: slot_index,
            generation,
        })
    }

    /// Inserts all values, retaining their order and ownership on failure.
    pub(crate) fn try_insert_many_recover(
        &mut self,
        values: &mut Vec<T>,
    ) -> Result<Vec<DenseId>, DensePoolError> {
        self.try_insert_many_recover_inner(values, None)
    }

    #[cfg(test)]
    pub(crate) fn try_insert_many_recover_failing_after(
        &mut self,
        values: &mut Vec<T>,
        fail_after: usize,
    ) -> Result<Vec<DenseId>, DensePoolError> {
        self.try_insert_many_recover_inner(values, Some(fail_after))
    }

    fn try_insert_many_recover_inner(
        &mut self,
        values: &mut Vec<T>,
        fail_after: Option<usize>,
    ) -> Result<Vec<DenseId>, DensePoolError> {
        let count = values.len();
        self.try_reserve_insertions(count)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(count)
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(count.min(self.slots.len()))
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        let start_values = self.values.len();
        let start_slots = self.slots.len();
        let start_free_head = self.free_head;

        for index in 0..count {
            let error = if fail_after == Some(index) {
                Some(DensePoolError::CapacityExceeded)
            } else if let Some(value) = values.pop() {
                if let Some(slot_index) = self.free_head
                    && let Ok(position) = usize::try_from(slot_index)
                    && let Some(slot) = self.slots.get(position)
                {
                    slots.push((position, slot.generation, slot.state));
                }
                match self.insert_recover(value) {
                    Ok(id) => {
                        ids.push(id);
                        None
                    }
                    Err((error, value)) => {
                        values.push(value);
                        Some(error)
                    }
                }
            } else {
                Some(DensePoolError::InvalidFreeList)
            };
            if let Some(error) = error {
                while self.values.len() > start_values {
                    if let Some(value) = self.values.pop() {
                        values.push(value);
                    }
                }
                self.dense_to_slot.truncate(start_values);
                self.slots.truncate(start_slots);
                for (position, generation, state) in slots {
                    if let Some(slot) = self.slots.get_mut(position) {
                        slot.generation = generation;
                        slot.state = state;
                    }
                }
                self.free_head = start_free_head;
                return Err(error);
            }
        }
        ids.reverse();
        Ok(ids)
    }

    /// Inserts every value or leaves the pool unchanged.
    ///
    /// On failure, values inserted by this call are removed and the consumed
    /// slots are restored with their original generations and free-list links.
    pub(crate) fn try_insert_many(
        &mut self,
        values: Vec<T>,
    ) -> Result<Vec<DenseId>, DensePoolError> {
        self.try_insert_many_inner(values, None)
    }

    #[cfg(test)]
    pub(crate) fn try_insert_many_failing_after(
        &mut self,
        values: Vec<T>,
        fail_after: usize,
    ) -> Result<Vec<DenseId>, DensePoolError> {
        self.try_insert_many_inner(values, Some(fail_after))
    }

    fn try_insert_many_inner(
        &mut self,
        values: Vec<T>,
        fail_after: Option<usize>,
    ) -> Result<Vec<DenseId>, DensePoolError> {
        let count = values.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        self.try_reserve_insertions(count)?;

        let start_values = self.values.len();
        let start_slots = self.slots.len();
        let start_free_head = self.free_head;
        let mut consumed_slots = Vec::new();
        consumed_slots
            .try_reserve(count.min(start_slots))
            .map_err(|_| DensePoolError::CapacityExceeded)?;
        let mut ids = Vec::new();
        ids.try_reserve(count)
            .map_err(|_| DensePoolError::CapacityExceeded)?;

        for (index, value) in values.into_iter().enumerate() {
            if fail_after == Some(index) {
                self.rollback_batch(start_values, start_slots, start_free_head, &consumed_slots);
                return Err(DensePoolError::CapacityExceeded);
            }
            match self.insert_batch_value(value, &mut consumed_slots) {
                Ok(id) => ids.push(id),
                Err(error) => {
                    self.rollback_batch(
                        start_values,
                        start_slots,
                        start_free_head,
                        &consumed_slots,
                    );
                    return Err(error);
                }
            }
        }
        Ok(ids)
    }

    fn insert_batch_value(
        &mut self,
        value: T,
        consumed_slots: &mut Vec<(usize, u32, SlotState)>,
    ) -> Result<DenseId, DensePoolError> {
        let dense_index =
            u32::try_from(self.values.len()).map_err(|_| DensePoolError::IndexOverflow)?;
        let (slot_index, generation) = match self.free_head {
            Some(slot_index) => {
                let slot_position =
                    usize::try_from(slot_index).map_err(|_| DensePoolError::InvalidFreeList)?;
                let slot = self
                    .slots
                    .get(slot_position)
                    .ok_or(DensePoolError::InvalidFreeList)?;
                let next_free = match slot.state {
                    SlotState::Free { next } => next,
                    SlotState::Occupied { .. } | SlotState::Retired => {
                        return Err(DensePoolError::InvalidFreeList);
                    }
                };
                let generation = slot.generation;
                consumed_slots.push((slot_position, generation, slot.state));
                self.slots
                    .get_mut(slot_position)
                    .ok_or(DensePoolError::InvalidFreeList)?
                    .state = SlotState::Occupied { dense_index };
                self.free_head = next_free;
                (slot_index, generation)
            }
            None => {
                let slot_index =
                    u32::try_from(self.slots.len()).map_err(|_| DensePoolError::IndexOverflow)?;
                self.slots.push(Slot {
                    generation: 0,
                    state: SlotState::Occupied { dense_index },
                });
                (slot_index, 0)
            }
        };
        self.values.push(value);
        self.dense_to_slot.push(slot_index);
        Ok(DenseId {
            index: slot_index,
            generation,
        })
    }

    fn rollback_batch(
        &mut self,
        values_len: usize,
        slots_len: usize,
        free_head: Option<u32>,
        consumed_slots: &[(usize, u32, SlotState)],
    ) {
        self.values.truncate(values_len);
        self.dense_to_slot.truncate(values_len);
        self.slots.truncate(slots_len);
        for &(slot_position, generation, state) in consumed_slots {
            let slot = self
                .slots
                .get_mut(slot_position)
                .expect("consumed slot must exist during rollback");
            slot.generation = generation;
            slot.state = state;
        }
        self.free_head = free_head;
    }

    pub fn get(&self, id: DenseId) -> Option<&T> {
        let (_, dense_position) = self.indices(id)?;
        self.values.get(dense_position)
    }

    pub fn get_mut(&mut self, id: DenseId) -> Option<&mut T> {
        let (_, dense_position) = self.indices(id)?;
        self.values.get_mut(dense_position)
    }

    pub fn remove(&mut self, id: DenseId) -> Option<T> {
        let (slot_position, dense_position) = self.indices(id)?;
        let moved_dense_index = u32::try_from(dense_position).ok()?;
        let next_generation = self.slots.get(slot_position)?.generation.checked_add(1);
        let moved_slot_position = if dense_position < self.values.len().saturating_sub(1) {
            let moved_slot_index = *self.dense_to_slot.last()?;
            let moved_slot_position = usize::try_from(moved_slot_index).ok()?;
            let moved_slot = self.slots.get(moved_slot_position)?;
            match moved_slot.state {
                SlotState::Occupied { dense_index }
                    if usize::try_from(dense_index).ok()? == self.values.len() - 1 =>
                {
                    Some(moved_slot_position)
                }
                SlotState::Occupied { .. } | SlotState::Free { .. } | SlotState::Retired => {
                    return None;
                }
            }
        } else {
            None
        };

        let slot = self.slots.get_mut(slot_position)?;
        if let Some(generation) = next_generation {
            slot.generation = generation;
            slot.state = SlotState::Free {
                next: self.free_head,
            };
            self.free_head = Some(id.index);
        } else {
            slot.state = SlotState::Retired;
        }

        let removed = self.values.swap_remove(dense_position);
        self.dense_to_slot.swap_remove(dense_position);
        if let Some(moved_slot_position) = moved_slot_position
            && let Some(slot) = self.slots.get_mut(moved_slot_position)
        {
            slot.state = SlotState::Occupied {
                dense_index: moved_dense_index,
            };
        }
        Some(removed)
    }

    pub fn contains(&self, id: DenseId) -> bool {
        self.indices(id).is_some()
    }

    /// Returns the live values in dense storage order.
    ///
    /// The order is not guaranteed and may change after `remove`.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Mutably borrows the live values in dense storage order.
    ///
    /// The order is not guaranteed and may change after `remove`.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    pub fn iter(&self) -> impl Iterator<Item = (DenseId, &T)> {
        self.values
            .iter()
            .enumerate()
            .filter_map(move |(dense_position, value)| {
                let slot_index = *self.dense_to_slot.get(dense_position)?;
                let slot_position = usize::try_from(slot_index).ok()?;
                let slot = self.slots.get(slot_position)?;
                match slot.state {
                    SlotState::Occupied { dense_index }
                        if usize::try_from(dense_index).ok()? == dense_position =>
                    {
                        Some((
                            DenseId {
                                index: slot_index,
                                generation: slot.generation,
                            },
                            value,
                        ))
                    }
                    SlotState::Occupied { .. } | SlotState::Free { .. } | SlotState::Retired => {
                        None
                    }
                }
            })
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (DenseId, &mut T)> {
        let dense_to_slot = &self.dense_to_slot;
        let slots = &self.slots;
        self.values
            .iter_mut()
            .enumerate()
            .filter_map(move |(dense_position, value)| {
                let slot_index = *dense_to_slot.get(dense_position)?;
                let slot_position = usize::try_from(slot_index).ok()?;
                let slot = slots.get(slot_position)?;
                match slot.state {
                    SlotState::Occupied { dense_index }
                        if usize::try_from(dense_index).ok()? == dense_position =>
                    {
                        Some((
                            DenseId {
                                index: slot_index,
                                generation: slot.generation,
                            },
                            value,
                        ))
                    }
                    SlotState::Occupied { .. } | SlotState::Free { .. } | SlotState::Retired => {
                        None
                    }
                }
            })
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn indices(&self, id: DenseId) -> Option<(usize, usize)> {
        let slot_position = usize::try_from(id.index).ok()?;
        let slot = self.slots.get(slot_position)?;
        if slot.generation != id.generation {
            return None;
        }
        let dense_index = match slot.state {
            SlotState::Occupied { dense_index } => dense_index,
            SlotState::Free { .. } | SlotState::Retired => return None,
        };
        let dense_position = usize::try_from(dense_index).ok()?;
        (self.values.get(dense_position).is_some()
            && self.dense_to_slot.get(dense_position) == Some(&id.index))
        .then_some((slot_position, dense_position))
    }
}

impl<T> Default for DensePool<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "dense_pool_tests.rs"]
mod tests;
