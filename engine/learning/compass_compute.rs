use std::{ffi::c_char, slice};

#[no_mangle]
pub extern "C" fn compass_compute_source_v1() -> *const c_char {
    concat!(include_str!("compass_compute.rs"), "\0").as_ptr().cast()
}

/// The caller supplies a readable buffer of len doubles.
#[no_mangle]
pub unsafe extern "C" fn compass_ema_last_v1(closes: *const f64, len: usize) -> i32 {
    if len < 2 {
        return 0;
    }
    let closes = unsafe { slice::from_raw_parts(closes, len) };
    let (mut fast, mut slow) = (closes[0], closes[0]);
    let (mut previous, mut crossed) = (false, 0);
    for &close in &closes[1..] {
        fast += (2.0 / 10.0) * (close - fast);
        slow += (2.0 / 22.0) * (close - slow);
        let up = fast > slow;
        crossed = if up == previous { 0 } else if up { 1 } else { -1 };
        previous = up;
    }
    crossed
}

/// The caller supplies four doubles per mark and one writable funding output.
#[no_mangle]
pub unsafe extern "C" fn compass_fixed_exit_v1(
    rows: *const f64,
    len: usize,
    mut previous: f64,
    deadline: f64,
    stop: f64,
    target: f64,
    long: bool,
    prior_funding: *mut f64,
) -> isize {
    let rows = unsafe { slice::from_raw_parts(rows, len * 4) };
    let mut funding = 0.0;
    for (index, row) in rows.chunks_exact(4).enumerate() {
        let [ms, price, cash, forced] = [row[0], row[1], row[2], row[3]];
        if ms < previous || !price.is_finite() || price <= 0.0 || !cash.is_finite() {
            return -1;
        }
        let stop_hit = if long { price <= stop } else { price >= stop };
        let target_hit = if long { price >= target } else { price <= target };
        if forced != 0.0 || stop_hit || target_hit || ms >= deadline {
            unsafe { *prior_funding = funding };
            return index as isize;
        }
        funding += cash;
        previous = ms;
    }
    -1
}
