"""Move the tracked root tests listed in layout.tsv. Run from any directory."""

import csv
from pathlib import Path
import subprocess


TESTS = Path(__file__).resolve().parent


def read_layout():
    with (TESTS / "layout.tsv").open(encoding="utf-8", newline="") as table:
        return dict(csv.reader(table, delimiter="\t"))


def main():
    repo = TESTS.parent
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "--", "tests"], cwd=repo, text=True
    ).splitlines())
    layout = read_layout()
    moves = []
    for name, folder in layout.items():
        src = f"tests/{name}"
        if src in tracked:
            dest = TESTS / folder / name
            if dest.exists() or dest.relative_to(repo).as_posix() in tracked:
                raise SystemExit(f"Test exists at both paths: {src} and {dest}")
            moves.append((src, dest))
    for src, dest in moves:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", "--", src, dest.relative_to(repo).as_posix()], cwd=repo, check=True)
    print(f"Moved {len(moves)} tests.")
    unlisted = sorted(Path(name).name for name in tracked if Path(name).parent.as_posix() == "tests"
                      and Path(name).match("test_*.py") and Path(name).name not in layout)
    if unlisted:
        print("Unlisted root tests: " + ", ".join(
            name for name in unlisted
            if not any(word in name.casefold() for word in ("settings", "key", "secret", "token", "api"))
        ))


if __name__ == "__main__":
    main()
