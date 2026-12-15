use isoline::NodeGrid;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forward every allocation and matching deallocation unchanged to System.
// The counters do not allocate. This benchmark runs each case on the main thread.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(live, Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const NODATA: f32 = -9999.;
const LEVELS: [f64; 6] = [0.25, 0.5, 0.75, 1., 1.25, 1.5];
const BBOX: [f64; 4] = [0., 0., 1., 1.];

pub struct Dem {
    side: usize,
    values: Vec<f32>,
}

impl Dem {
    pub fn new(side: usize) -> Self {
        let values = (0..side * side)
            .map(|i| {
                let x = (i % side) as f32 / side as f32;
                let y = (i / side) as f32 / side as f32;
                if (0.4..0.6).contains(&x) && (0.2..0.7).contains(&y) {
                    NODATA
                } else {
                    x + y
                }
            })
            .collect();
        Self { side, values }
    }

    pub fn owned(&self) -> usize {
        let mut copy = self.values.clone();
        for v in &mut copy {
            if *v == NODATA {
                *v = f32::NAN;
            }
        }
        let grid = NodeGrid::pixel_centers_f32(BBOX, self.side, self.side, copy).unwrap();
        let contours = grid.contours(&LEVELS).unwrap();
        contours.iter().flat_map(|c| &c.lines).map(Vec::len).sum()
    }

    pub fn borrowed(&self) -> usize {
        let grid = NodeGrid::pixel_centers_f32(BBOX, self.side, self.side, &self.values)
            .unwrap()
            .with_nodata(NODATA);
        let mut vertices = 0;
        grid.visit_contours(&LEVELS, |_, line| vertices += line.len())
            .unwrap();
        vertices
    }

    pub fn report_peaks(&self) {
        let peak = |run: fn(&Self) -> usize| {
            let base = LIVE.load(Relaxed);
            PEAK.store(base, Relaxed);
            let count = run(self);
            (count, PEAK.load(Relaxed) - base)
        };
        let (vertices, owned) = peak(Self::owned);
        let (streamed, borrowed) = peak(Self::borrowed);
        assert_eq!(vertices, streamed);
        assert!(vertices > 0);
        println!(
            "{}² {vertices} vertices, peak bytes owned={owned} borrowed={borrowed}",
            self.side
        );
        assert!(owned >= borrowed + self.values.len() * size_of::<f32>());
    }
}
