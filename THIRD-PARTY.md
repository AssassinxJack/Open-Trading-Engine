# Third-party notices

The engine source is offered under AGPL-3.0-only. Third-party components retain their own licences.

## Distributed files

| Component | Origin and licence |
| --- | --- |
| Inter Variable | [Inter](https://github.com/rsms/inter), SIL OFL 1.1. See [the font licence](dashboard/fonts/OFL-Inter.txt). |
| Orbitron | [Orbitron](https://github.com/theleagueof/orbitron), SIL OFL 1.1. See [the font licence](dashboard/fonts/OFL-Orbitron.txt). |
| Windows backtest DLL | Built from [the Rust sources](engine/backtest/) using Rust 1.91.1 for `x86_64-pc-windows-gnu`. The [build script](engine/backtest/build.sh) documents the command. Rust runtime notices are [MIT](licenses/Rust-MIT.txt) and [Apache-2.0](licenses/Rust-Apache-2.0.txt). See the [MinGW-w64 runtime notice](licenses/MinGW-w64.txt) and the [GCC runtime exception](licenses/GCC-Runtime-Exception.txt) with [GPLv3](licenses/GCC-GPL-3.0.txt). |
| Binance perpetual contract types | `engine/market/kinds.json` maps Binance USD-M futures symbols to the public `underlyingType` field from [Binance Exchange Information](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Exchange-Information). |
| US economic release dates | Public schedule facts from the Federal Reserve, Bureau of Labor Statistics and Bureau of Economic Analysis, compiled in `announcements.csv`. |

The Windows DLL includes these crates through the Rust standard library:

| Crate | Version | Licence |
| --- | --- | --- |
| [addr2line](https://crates.io/crates/addr2line/0.25.0) | 0.25.0 | Apache-2.0 OR MIT |
| [gimli](https://crates.io/crates/gimli/0.32.0) | 0.32.0 | Apache-2.0 OR MIT |
| [hashbrown](https://crates.io/crates/hashbrown/0.15.5) | 0.15.5 | Apache-2.0 OR MIT |
| [memchr](https://crates.io/crates/memchr/2.7.5) | 2.7.5 | Unlicense OR MIT |
| [object](https://crates.io/crates/object/0.37.3) | 0.37.3 | Apache-2.0 OR MIT |
| [rustc-demangle](https://crates.io/crates/rustc-demangle/0.1.26) | 0.1.26 | Apache-2.0 OR MIT |

The strategy catalog cites published descriptions of trading rules.

## Installed separately

The Windows setup is made with [Inno Setup](https://jrsoftware.org/isinfo.php) ([licence](https://jrsoftware.org/files/is/license.txt)). It downloads [Python](https://www.python.org/) 3.13 (PSF-2.0) from python.org, and `msvc-runtime` from PyPI. Their versions stand in [installer/python.cmd](installer/python.cmd).

Pip downloads the following dependencies. The repository includes their version pins. Their distributions carry their notices and any notices for bundled dependencies.

| Package | Version | Licence |
| --- | --- | --- |
| [alembic](https://pypi.org/project/alembic/1.20.1/) | 1.20.1 | MIT |
| [anyio](https://pypi.org/project/anyio/4.16.0/) | 4.16.0 | MIT |
| [catboost](https://pypi.org/project/catboost/1.2.10/) | 1.2.10 | Apache-2.0 |
| [certifi](https://pypi.org/project/certifi/2026.10.23/) | 2026.10.23 | MPL-2.0 |
| [charset-normalizer](https://pypi.org/project/charset-normalizer/3.5.2/) | 3.5.2 | MIT |
| [click](https://pypi.org/project/click/8.5.1/) | 8.5.1 | BSD-3-Clause |
| [colorama](https://pypi.org/project/colorama/0.4.6/) | 0.4.6 | BSD-3-Clause |
| [colorlog](https://pypi.org/project/colorlog/6.12.0/) | 6.12.0 | MIT |
| [filelock](https://pypi.org/project/filelock/4.2.4/) | 4.2.4 | MIT |
| [fsspec](https://pypi.org/project/fsspec/2026.9.0/) | 2026.9.0 | BSD-3-Clause |
| [gymnasium](https://pypi.org/project/gymnasium/1.4.0/) | 1.4.0 | MIT |
| [h11](https://pypi.org/project/h11/0.16.0/) | 0.16.0 | MIT |
| [hf-xet](https://pypi.org/project/hf-xet/1.8.0/) | 1.8.0 | Apache-2.0 |
| [httpcore2](https://pypi.org/project/httpcore2/2.16.2/) | 2.16.2 | BSD-3-Clause |
| [httpx2](https://pypi.org/project/httpx2/2.16.2/) | 2.16.2 | BSD-3-Clause |
| [huggingface_hub](https://pypi.org/project/huggingface_hub/2.4.0/) | 2.4.0 | Apache-2.0 |
| [idna](https://pypi.org/project/idna/3.20/) | 3.20 | BSD-3-Clause |
| [iniconfig](https://pypi.org/project/iniconfig/2.3.1/) | 2.3.1 | MIT |
| [Jinja2](https://pypi.org/project/Jinja2/3.1.6/) | 3.1.6 | BSD-3-Clause |
| [lightgbm](https://pypi.org/project/lightgbm/4.7.0/) | 4.7.0 | MIT |
| [llvmlite](https://pypi.org/project/llvmlite/0.50.0/) | 0.50.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| [Mako](https://pypi.org/project/Mako/1.4.3/) | 1.4.3 | MIT |
| [MarkupSafe](https://pypi.org/project/MarkupSafe/3.0.4/) | 3.0.4 | BSD-3-Clause |
| [mpmath](https://pypi.org/project/mpmath/1.3.0/) | 1.3.0 | BSD-3-Clause |
| [msvc-runtime](https://pypi.org/project/msvc-runtime/14.51.36231/) | 14.51.36231 | Microsoft's C++ runtime files, redistributable under the Visual Studio 2022 licence terms |
| [narwhals](https://pypi.org/project/narwhals/2.29.0/) | 2.29.0 | MIT |
| [networkx](https://pypi.org/project/networkx/3.7/) | 3.7 | BSD-3-Clause |
| [numba](https://pypi.org/project/numba/0.68.1/) | 0.68.1 | BSD-2-Clause |
| [numpy](https://pypi.org/project/numpy/2.5.5/) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [optuna](https://pypi.org/project/optuna/5.1.0/) | 5.1.0 | MIT |
| [packaging](https://pypi.org/project/packaging/26.3/) | 26.3 | Apache-2.0 OR BSD-2-Clause |
| [Pillow](https://pypi.org/project/Pillow/13.0.0/) | 13.0.0 | MIT-CMU |
| [pluggy](https://pypi.org/project/pluggy/1.7.0/) | 1.7.0 | MIT |
| [pyarrow](https://pypi.org/project/pyarrow/26.0.1/) | 26.0.1 | Apache-2.0 |
| [Pygments](https://pypi.org/project/Pygments/2.21.0/) | 2.21.0 | BSD-2-Clause |
| [pystray](https://pypi.org/project/pystray/0.19.5/) | 0.19.5 | LGPL-3.0 |
| [pytest](https://pypi.org/project/pytest/9.2.0/) | 9.2.0 | MIT |
| [PyYAML](https://pypi.org/project/PyYAML/6.0.3/) | 6.0.3 | MIT |
| [requests](https://pypi.org/project/requests/2.34.2/) | 2.34.2 | Apache-2.0 |
| [river](https://pypi.org/project/river/0.27.0/) | 0.27.0 | BSD-3-Clause |
| [safetensors](https://pypi.org/project/safetensors/0.8.0/) | 0.8.0 | Apache-2.0 |
| [sb3-contrib](https://pypi.org/project/sb3-contrib/2.9.2/) | 2.9.2 | MIT |
| [scipy](https://pypi.org/project/scipy/1.18.1/) | 1.18.1 | BSD-3-Clause |
| [setuptools](https://pypi.org/project/setuptools/78.1.0/) | 78.1.0 | MIT |
| [six](https://pypi.org/project/six/1.17.0/) | 1.17.0 | MIT |
| [SQLAlchemy](https://pypi.org/project/SQLAlchemy/2.1.10/) | 2.1.10 | MIT |
| [stable-baselines3](https://pypi.org/project/stable-baselines3/2.9.2/) | 2.9.2 | MIT |
| [sympy](https://pypi.org/project/sympy/1.14.0/) | 1.14.0 | BSD-3-Clause |
| [timesfm](https://pypi.org/project/timesfm/3.0.2/) | 3.0.2 | Apache-2.0 |
| [torch](https://pypi.org/project/torch/2.15.0/) | 2.15.0 | BSD-3-Clause and other bundled notices |
| [tqdm](https://pypi.org/project/tqdm/4.70.1/) | 4.70.1 | MPL-2.0 AND MIT |
| [truststore](https://pypi.org/project/truststore/0.10.5/) | 0.10.5 | MIT |
| [typing_extensions](https://pypi.org/project/typing_extensions/4.16.0/) | 4.16.0 | PSF-2.0 |
| [tzdata](https://pypi.org/project/tzdata/2026.6/) | 2026.6 | Apache-2.0 |
| [urllib3](https://pypi.org/project/urllib3/2.8.0/) | 2.8.0 | MIT |
| [xgboost](https://pypi.org/project/xgboost/3.4.1/) | 3.4.1 | Apache-2.0 |

[Prefect](https://github.com/PrefectHQ/prefect) (Apache-2.0) is optional for distributed workers. The engine can run locally without it.

[TimesFM](https://github.com/google-research/timesfm) code is Apache-2.0. Its weights are downloaded separately from the model host. Check the linked model card before reuse. No weights are distributed here.
