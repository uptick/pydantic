//! Counts the live heap bytes allocated by Rust code. Only compiled with the `alloc-stats` feature.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicIsize, Ordering::Relaxed},
};

use pyo3::prelude::*;

const BUCKETS: usize = 257;

struct CountingAllocator;

static BYTES: AtomicIsize = AtomicIsize::new(0);
static BLOCKS: AtomicIsize = AtomicIsize::new(0);
/// Live blocks by size, in 16 byte steps. The last bucket holds everything larger.
static HISTOGRAM: [AtomicIsize; BUCKETS] = [const { AtomicIsize::new(0) }; BUCKETS];

fn record(size: usize, sign: isize) {
    BYTES.fetch_add(sign * size.cast_signed(), Relaxed);
    BLOCKS.fetch_add(sign, Relaxed);
    HISTOGRAM[size.div_ceil(16).min(BUCKETS - 1)].fetch_add(sign, Relaxed);
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(layout.size(), -1);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(layout.size(), -1);
        record(new_size, 1);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// `(live bytes, live blocks)`
#[pyfunction]
pub fn _alloc_stats() -> (isize, isize) {
    (BYTES.load(Relaxed), BLOCKS.load(Relaxed))
}

/// Live blocks per 16 byte size class.
#[pyfunction]
pub fn _alloc_histogram() -> Vec<isize> {
    HISTOGRAM.iter().map(|b| b.load(Relaxed)).collect()
}
