# Makes engine_backtest.dll from the sources beside it; the same sources give the same bytes. bash engine/backtest/build.sh
set -e
cd "$(dirname "$0")"
T="${RUST_TOOLCHAIN:?Set RUST_TOOLCHAIN to a Windows GNU Rust toolchain}"
"$T/bin/rustc.exe" --edition=2021 --crate-type=cdylib --crate-name engine_backtest --target x86_64-pc-windows-gnu -C opt-level=3 -C panic=unwind -C strip=symbols -C link-self-contained=yes -C "linker=$T/lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained/x86_64-w64-mingw32-gcc.exe" -C link-arg=-Wl,--no-insert-timestamp -A dead_code lib.rs
rm -f libengine_backtest.dll.a
sed -i -E "s/^DLL_SHA256 = .*/DLL_SHA256 = \"$(sha256sum engine_backtest.dll | cut -c1-64)\"/" engine.py
sha256sum engine_backtest.dll
