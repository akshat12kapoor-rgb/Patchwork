# Fixture repository

Indexing input for the test suite, not a real project. Keep it small and keep every
file committed: this directory must look the same in a fresh clone as it does locally.

Do not add a file named `.env` here — the project's own `.gitignore` matches that name
at any depth, so it would be silently absent from a clone. The exclusion of
credential-shaped and binary files is asserted in
`tests/test_index_search.py::test_secrets_and_binaries_are_never_indexed`, which writes
its own files into a temporary directory.
