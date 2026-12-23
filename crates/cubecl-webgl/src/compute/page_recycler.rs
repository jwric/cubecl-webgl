//! Keeps unused pages for later allocations.

use std::sync::Arc;

use cubecl_environment::sync::{AtomicU32, Mutex, Ordering};

use crate::{
    gl::{ALL_WORDS, GlDevice, GlError, Page, PageFormat, PageSize, TexelRange},
    setting::setting,
};

/// Maximum total size of idle pages.
const MAX_IDLE_BYTES: u64 = 256 << 20;
/// Environment variable, or global variable in a browser, that fills every `RGBA32UI` page with
/// small numbers before it is handed out. Tests use it to find code that relies on the contents of
/// a new page. A driver may return zeros or whatever another program left there.
const SPOIL_VARIABLE: &str = "CUBECL_WEBGL_SPOIL_PAGES";
/// Upper bound on the first word written to spoiled pages. It is small so that the words look like
/// valid indices into small buffers.
const MAX_SPOILED_WORD: u32 = 61;

/// Hands out pages, reusing idle ones first.
///
/// # Assumptions
///
/// - Every function except [`recycle`](Self::recycle) is called on the device's thread.
#[derive(Debug)]
pub struct PageRecycler {
    device: Arc<GlDevice>,
    /// Idle pages, oldest first, which is the order they are deleted in. Lookups search linearly,
    /// since few pages are idle at any time.
    idle: Mutex<Vec<Page>>,
    /// Number of spoiled pages, or `None` if pages are not spoiled.
    spoiled_count: Option<AtomicU32>,
}

impl PageRecycler {
    /// Creates a recycler without idle pages.
    pub fn new(device: Arc<GlDevice>) -> Self {
        Self {
            device,
            idle: Mutex::new(Vec::new()),
            spoiled_count: setting(SPOIL_VARIABLE).map(|_| AtomicU32::new(0)),
        }
    }

    /// Returns the device that owns the pages.
    pub fn device(&self) -> &Arc<GlDevice> {
        &self.device
    }

    /// Keeps `page` for a later allocation of the same size. Can be called on any thread.
    pub fn recycle(&self, page: Page) {
        self.lock().push(page);
    }

    /// Takes a page of `size` with unspecified contents.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if the allocation fails even after deleting all idle pages.
    pub fn take(&self, size: PageSize) -> Result<Page, GlError> {
        self.take_as(size, PageFormat::Words)
    }

    /// Takes a page of `size` and `format` with unspecified contents.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if the allocation fails even after deleting all idle pages.
    pub fn take_as(&self, size: PageSize, format: PageFormat) -> Result<Page, GlError> {
        let idle = {
            let mut idle = self.lock();
            let mut pages = idle.iter();
            let found = pages.rposition(|page| (page.size, page.format) == (size, format));
            found.map(|place| idle.remove(place))
        };
        let page = idle.map_or_else(|| self.create(size, format), Ok)?;
        self.spoil(&page);
        Ok(page)
    }

    /// Takes a page of `format` for each of `sizes`, with unspecified contents.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for all of them. The pages taken until
    /// then are idle again.
    pub fn take_all(
        &self,
        sizes: impl IntoIterator<Item = PageSize>,
        format: PageFormat,
    ) -> Result<Vec<Page>, GlError> {
        let mut pages = Vec::new();
        let taken = sizes.into_iter().try_for_each(|size| {
            pages.push(self.take_as(size, format)?);
            Ok(())
        });
        match taken {
            Ok(()) => Ok(pages),
            Err(error) => {
                self.lock().extend(pages);
                Err(error)
            }
        }
    }

    /// Makes sure that a page can be taken for each of `sizes`, all at the same time.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for them.
    pub fn ensure(&self, sizes: impl IntoIterator<Item = PageSize>) -> Result<(), GlError> {
        let pages = self.take_all(sizes, PageFormat::Words)?;
        self.lock().extend(pages);
        Ok(())
    }

    /// Deletes the oldest idle pages until the rest fits in [`MAX_IDLE_BYTES`].
    pub fn trim(&self) {
        self.shrink_to_bytes(MAX_IDLE_BYTES);
    }

    /// Deletes all idle pages.
    pub fn clear(&self) {
        self.shrink_to_bytes(0);
    }
}

impl PageRecycler {
    fn lock(&self) -> impl core::ops::DerefMut<Target = Vec<Page>> {
        self.idle.lock()
    }

    /// Fills `page` with small numbers if [`SPOIL_VARIABLE`] is set. Float pages are left alone.
    fn spoil(&self, page: &Page) {
        let count = self.spoiled_count.as_ref();
        let Some(count) = count.filter(|_| page.format == PageFormat::Words) else {
            return;
        };
        let word = count.fetch_add(1, Ordering::Relaxed) % MAX_SPOILED_WORD;
        let texels = TexelRange {
            start: 0,
            end: page.size.texel_count(),
        };
        let words = core::array::from_fn(|lane| word + lane as u32);
        self.device.fill_texels(page, texels, words, ALL_WORDS);
    }

    fn create(&self, size: PageSize, format: PageFormat) -> Result<Page, GlError> {
        self.device.create_page(size, format).or_else(|_| {
            self.clear();
            self.device.create_page(size, format)
        })
    }

    fn shrink_to_bytes(&self, max_bytes: u64) {
        let mut idle = self.lock();
        let mut held_bytes: u64 = idle.iter().map(|page| page.size.size_bytes()).sum();
        let excess = idle.iter().take_while(|page| {
            let is_over = held_bytes > max_bytes;
            held_bytes -= page.size.size_bytes() * u64::from(is_over);
            is_over
        });
        let excess = excess.count();
        idle.drain(..excess)
            .for_each(|page| self.device.delete_page(page));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recycler() -> PageRecycler {
        let device = GlDevice::open(0).expect("this machine should have an OpenGL ES 3.0 device");
        PageRecycler::new(Arc::new(device))
    }

    fn size_of_rows(height_texels: u32) -> PageSize {
        PageSize {
            width_texels: 2048,
            height_texels,
        }
    }

    #[test]
    fn ensures_a_page_for_each_of_several_equal_sizes() {
        let recycler = recycler();
        recycler
            .ensure([size_of_rows(1); 3])
            .expect("the pages should fit");
        assert_eq!(recycler.lock().len(), 3);
        recycler.clear();
    }

    #[test]
    fn keeps_the_pages_taken_before_one_that_does_not_fit() {
        let recycler = recycler();
        let too_tall = recycler.device.limits().max_texture_size_texels + 1;
        let sizes = [size_of_rows(1), size_of_rows(2), size_of_rows(too_tall)];
        assert!(matches!(
            recycler.take_all(sizes, PageFormat::Words),
            Err(GlError::OutOfMemory { .. })
        ));
        assert_eq!(recycler.lock().len(), 2);
        recycler.clear();
    }
}
