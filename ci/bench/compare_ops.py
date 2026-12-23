#!/usr/bin/env python3
"""The rows of two `callgrind_ops.py` CSVs, base and head, whose counts differ.

    compare_ops.py BASE.csv HEAD.csv [--noise N]
    compare_ops.py selftest              made-up pairs, each with the verdict it must give

Prints one line for each case and column that moved, and exits 1 if the head is above the base
anywhere, or lacks a row or an instruction count that the base has: an empty count is a run that was
lost. An allocator column is empty when nothing called the function, so there it reads as zero. A row
that only the head has is named and is no regression. Compare CSVs of one platform and one toolchain.

An instruction count has moved when it differs by more than `--noise` (default 0.1). One instruction
more in each iteration is 1, so the code of the row has not made a smaller difference: it is work
that the C library does once in many calls, and between two builds even the rows of `bytes` show it.
Allocator calls are compared exactly.
Standard library only.
"""
import argparse
import contextlib
import csv
import io
import os
import sys
import tempfile

# The routine less its setup, with and without the drops, and the allocator calls of each.
COLUMNS = ("ir_net_per_op", "ir_forget_net_per_op")
CALLS = ("malloc", "calloc", "realloc", "free")


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["platform"], r["case"]): r for r in csv.DictReader(f)}


def value(row, column):
    text = row.get(column, "")
    return float(text) if text not in ("", None) else None


def compare(base, head, noise):
    worse = []
    columns = list(COLUMNS)
    columns += [f"{name}{end}" for name in CALLS for end in ("_net", "_forget_net")]
    for key in sorted(base.keys() | head.keys()):
        name = "/".join(key)
        if key not in head:
            print(f"MISSING  {name}: the head has no such row")
            worse.append(name)
            continue
        if key not in base:
            print(f"new      {name}")
            continue
        for column in columns:
            a, b = value(base[key], column), value(head[key], column)
            if a == b:
                continue
            if b is None and column in COLUMNS:
                print(f"MISSING  {name} {column}: {a} -> no count")
                worse.append(name)
                continue
            step = (b or 0) - (a or 0)
            if column in COLUMNS and abs(step) <= noise:
                continue
            up = step > 0
            print(f"{'WORSE   ' if up else 'moved   '} {name} {column}: {a} -> {b} ({step:+g})")
            if up:
                worse.append(name)
    return worse


def report(base, head, noise):
    """Compares two CSV files, prints what moved and how much is worse, and returns the exit code."""
    worse = compare(rows(base), rows(head), noise)
    print(f"{len(worse)} regression(s)")
    return 1 if worse else 0


def table(*lines):
    """The text of a CSV file with one line per case."""
    head = "platform,case,ir_net_per_op,ir_forget_net_per_op,malloc_net"
    return "".join(f"{line}\n" for line in (head, *lines))


def selftest():
    same = table("p,a,10.000,8.000,1.000")
    more = table("p,a,11.000,8.000,1.000")
    # What the head does, the base, the head, --noise, the exit code, and a line it must print.
    cases = [
        ("has the same counts", same, same, 0, 0, "0 regression(s)"),
        ("runs more instructions", same, more, 0, 1, "WORSE    p/a ir_net_per_op"),
        ("makes more allocator calls", same, table("p,a,10.000,8.000,2.000"), 0, 1,
         "WORSE    p/a malloc_net"),
        ("runs fewer instructions", same, table("p,a,9.000,8.000,1.000"), 0, 0,
         "moved    p/a ir_net_per_op"),
        ("rises within the noise", same, table("p,a,10.001,8.024,1.000"), 0.1, 0, "0 regression(s)"),
        ("rises by more than the noise", same, more, 0.1, 1, "WORSE    p/a ir_net_per_op"),
        ("makes one allocator call more in a hundred", same, table("p,a,10.000,8.000,1.010"), 0.1, 1,
         "WORSE    p/a malloc_net"),
        ("lacks a row", same, table(), 0, 1, "MISSING  p/a: the head has no such row"),
        ("has a row of its own", table(), same, 0, 0, "new      p/a"),
        ("lacks an instruction count", same, table("p,a,,8.000,1.000"), 0, 1,
         "MISSING  p/a ir_net_per_op"),
        ("calls an allocator that the base did not", table("p,a,10.000,8.000,"), same, 0, 1,
         "WORSE    p/a malloc_net"),
    ]
    failed = 0
    with tempfile.TemporaryDirectory() as directory:
        paths = [os.path.join(directory, name) for name in ("base.csv", "head.csv")]
        for what, base, head, noise, code, line in cases:
            for path, text in zip(paths, (base, head)):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                got = report(*paths, noise)
            if got != code or line not in out.getvalue():
                print(f"selftest: a head that {what}: exit {got}, wanted {code} and {line!r}:")
                print(out.getvalue(), end="")
                failed = 1
    if not failed:
        print(f"ok: the comparison gives the right verdict on {len(cases)} made-up pairs")
    return failed


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--noise", type=float, default=0.1)
    args = ap.parse_args()
    return report(args.base, args.head, args.noise)


if __name__ == "__main__":
    sys.exit(main())
