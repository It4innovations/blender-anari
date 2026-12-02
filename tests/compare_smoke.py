# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Compare smoke test logs of the internal renderer and of the extension.

    python compare_smoke.py <log of the internal renderer> <log of the extension> [tolerance]

Prints the metrics which differ by more than the tolerance (0.02), and the failed tests of both.
"""

import re
import sys


def load(path):
    metrics, failed = {}, set()
    for line in open(path, errors="replace"):
        match = re.match(r"ANARI \w+: (.*)", line)
        if match:
            text = match.group(1).strip()
            key = re.split(r":? ?(?:brightness|relative diff|coverage|pattern|corner|mean|noise)",
                           text)[0].strip() or "basic"
            values = [float(x) for x in re.findall(r"-?\d+\.\d+", text)][-2:]
            metrics.setdefault(key, values)
        elif line.startswith(("FAIL:", "ERROR:")):
            failed.add(re.sub(r"\(__main__[^)]*\)", "", line.strip()))
    return metrics, failed


a, failed_a = load(sys.argv[1])
b, failed_b = load(sys.argv[2])
tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
common = [key for key in a if key in b and len(a[key]) == len(b[key]) and a[key]]
different = [key for key in common
             if max(abs(x - y) for x, y in zip(a[key], b[key])) > tolerance]
print("{:d} metrics, {:d} differ".format(len(common), len(different)))
for key in different:
    print("  {:40s} {!s:24s} {!s}".format(key, a[key], b[key]))
for name, failed in (("internal only", failed_a - failed_b), ("extension only", failed_b - failed_a),
                     ("both", failed_a & failed_b)):
    for item in sorted(failed):
        print("  failed, {:s}: {:s}".format(name, item))
