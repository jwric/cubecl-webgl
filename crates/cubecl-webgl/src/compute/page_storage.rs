//! Buffer storage, with one page per allocation.

use std::sync::Arc;

use cubecl_environment::{collections::HashMap, sync::Mutex};
use cubecl_server::{
    server::IoError,
    storage::{StorageAllocator, StorageHandle, StorageId, StorageUtilization},
};

use super::page_recycler::PageRecycler;
use crate::gl::{Page, PageSize};

/// A page whose texture can be replaced by another of the same size while slices refer to it. The
/// texture is recycled on drop.
#[derive(Debug)]
pub struct SharedPage {
    page: Mutex<Page>,
    recycler: Arc<PageRecycler>,
}

impl SharedPage {
    /// Wraps `page`, which goes to `recycler` when it is replaced or dropped.
    pub fn new(page: Page, recycler: Arc<PageRecycler>) -> Self {
        Self {
            page: Mutex::new(page),
            recycler,
        }
    }

    /// Returns the current page.
    pub fn page(&self) -> Page {
        *self.page.lock()
    }

    /// Replaces the page with `page` and recycles the old one.
    pub fn replace(&self, page: Page) {
        let mut held = self.page.lock();
        self.recycler.recycle(core::mem::replace(&mut held, page));
    }
}

impl Drop for SharedPage {
    fn drop(&mut self) {
        self.recycler.recycle(self.page());
    }
}

/// A byte range in the texture that holds a buffer. This is the resource type of the runtime's
/// storage.
#[derive(Debug, Clone)]
pub struct PageSlice {
    /// The page.
    pub(super) page: Arc<SharedPage>,
    /// Offset of the first byte.
    pub(super) offset_bytes: u64,
    /// Length of the slice.
    pub(super) size_bytes: u64,
}

/// Allocates one page per storage handle.
#[derive(Debug)]
pub struct PageStorage {
    recycler: Arc<PageRecycler>,
    pages: HashMap<StorageId, Arc<SharedPage>>,
}

impl PageStorage {
    /// Creates an empty storage that takes its pages from `recycler`.
    pub fn new(recycler: Arc<PageRecycler>) -> Self {
        Self {
            recycler,
            pages: HashMap::new(),
        }
    }
}

impl StorageAllocator for PageStorage {
    type Resource = PageSlice;

    fn get(&mut self, handle: &StorageHandle) -> PageSlice {
        let page = self.pages.get(&handle.id);
        PageSlice {
            page: page.expect("the handle should name a live page").clone(),
            offset_bytes: handle.offset(),
            size_bytes: handle.size(),
        }
    }

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let page = self.recycler.take(PageSize::from_bytes(size))?;
        let id = StorageId::new();
        let page = SharedPage::new(page, self.recycler.clone());
        self.pages.insert(id, Arc::new(page));
        Ok(StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: 0,
                size_bytes: size,
            },
        ))
    }

    fn deallocate(&mut self, id: StorageId) {
        self.pages.remove(&id);
    }

    fn flush(&mut self) {
        self.recycler.trim();
    }

    fn bytes_allocated(&self) -> u64 {
        let pages = self.pages.values();
        pages.map(|page| page.page().size.size_bytes()).sum()
    }
}
