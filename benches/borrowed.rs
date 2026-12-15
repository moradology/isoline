//! Offline paired throughput and peak heap check. Run with cargo bench --bench borrowed.
mod support;
use std::{hint::black_box, time::Instant};
use support::Dem;

fn main() {
    for side in [512, 4096] {
        let dem = Dem::new(side);
        dem.report_peaks();
        let mut times = [Vec::new(), Vec::new()];
        let runs = [Dem::owned, Dem::borrowed];
        for i in 0..if side == 512 { 21 } else { 5 } {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                black_box(runs[j](black_box(&dem)));
                times[j].push(start.elapsed());
            }
        }
        for (label, mut samples) in ["owned", "borrowed"].into_iter().zip(times) {
            samples.sort_unstable();
            let median = samples[samples.len() / 2].as_secs_f64();
            println!(
                "{label} median {:.2} ms, {:.2} million samples/s",
                median * 1000.,
                (side * side) as f64 / median / 1e6
            );
        }
    }
}
