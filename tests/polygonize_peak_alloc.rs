//! Issue #39: `polygonize_with_limits` must not allocate an `O(W * H)` class table before the
//! edge budget can abort.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use isoline::{CellGrid, Error, Limits, Resource};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
        PEAK.fetch_max(live, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn edge_budget_abort_does_not_allocate_full_grid_class_table() {
    let side = 2048usize;
    let board: Vec<f32> = (0..side * side)
        .map(|i| ((i / side + i % side) % 2) as f32)
        .collect();
    let grid = CellGrid::from_f32([0.0, 0.0, 1.0, 1.0], side, side, &board[..]).unwrap();

    let base = LIVE.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let err = grid
        .polygonize_with_limits(Limits::UNLIMITED.with_max_edges(1_000))
        .unwrap_err();
    let extra = PEAK.load(Ordering::SeqCst) - base;

    assert!(
        matches!(
            err,
            Error::LimitExceeded {
                resource: Resource::Edges,
                ..
            }
        ),
        "{err:?}"
    );
    // The removed side table alone was `side * side * 16` bytes (64 MiB here).
    assert!(
        extra < 1 << 20,
        "polygonize allocated {extra} bytes before aborting"
    );
}
