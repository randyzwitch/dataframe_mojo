"""SQL front end: text to syntax tree.

The grammar covers queries only (`SELECT`, `WITH`, `VALUES` and set
operations). Parsing needs no frames, so this package does not depend on the
rest of the library.
"""
