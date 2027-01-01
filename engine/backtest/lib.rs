// Shared native engine for research, exams and Demo. blocks.rs evaluates rules, book.rs replays trades, and deep_search.rs implements the older strategies.
mod blocks;
include!("deep_search.rs");
include!("book.rs");
use blocks::World;

/// The sources this library was made of: engine.py refuses a library of other ones.
#[no_mangle]
pub extern "C" fn engine_source_v1() -> *const c_char {
    concat!(include_str!("lib.rs"), include_str!("blocks.rs"), include_str!("book.rs"), include_str!("deep_search.rs"),
            include_str!("../learning/replay_prefilter.rs"), "\0").as_ptr().cast()
}
