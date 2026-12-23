//! Copies data between pages when CubeCL relocates memory.

use std::sync::Arc;

use cubecl_server::{
    memory_management::relocation::{RelocationCopier, StorageCopy, StreamsSubmitted},
    server::{IoError, ServerError},
    storage::StorageAllocator,
};

use super::page_storage::PageStorage;
use crate::gl::{GlDevice, PageBytes};

/// Copies slices between pages by reading them back to the host.
#[derive(Debug)]
pub struct PageCopier {
    device: Arc<GlDevice>,
}

impl PageCopier {
    /// Creates a copier for `device`. `StreamsSubmitted` proves that every stream has submitted its
    /// work.
    pub fn new(device: Arc<GlDevice>, _submitted: &StreamsSubmitted) -> Self {
        Self { device }
    }
}

// SAFETY: `new` takes a `StreamsSubmitted`, so every stream submitted its work before the copier
// was created. A single context runs everything in order, so a copy reads its source after all
// earlier work, and later work sees the copied data.
unsafe impl RelocationCopier<PageStorage> for PageCopier {
    fn wait_device(&mut self) -> Result<(), ServerError> {
        Ok(self.device.finish()?)
    }

    unsafe fn copy(
        &mut self,
        storage: &mut PageStorage,
        copy: &StorageCopy,
    ) -> Result<(), IoError> {
        self.device.ensure_usable()?;
        let source = storage.get(&copy.source);
        let target = storage.get(&copy.target);
        let bytes = self.device.read_bytes(&PageBytes {
            page: source.page.page(),
            offset_bytes: source.offset_bytes,
            size_bytes: source.size_bytes,
        });
        self.device
            .write_bytes(&target.page.page(), target.offset_bytes, &bytes);
        Ok(())
    }

    fn wait_copies(&mut self) -> Result<(), ServerError> {
        self.device.finish()?;
        Ok(self.device.check("a relocation")?)
    }
}
