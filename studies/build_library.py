"""Labelled library with all twelve properties. python studies/build_library.py [count] [path]

The library of the study was computed by an earlier version of this code. This one has the same kind of cells, with other random numbers.
"""
import sys
import time
from invcells import Library

count = int(sys.argv[1]) if len(sys.argv) > 1 else 262144
path = sys.argv[2] if len(sys.argv) > 2 else "data/library.npz"
t = time.time()
Library.build(count).label(["logK11", "logK22"]).save(path)
print(f"{count} cells in {time.time() - t:.0f} s")
