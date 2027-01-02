# Change Log

All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased] - ReleaseDate

### Added

- Added SIMD acceleration for ARM NEON
  (#[3](https://github.com/bfffs/byteshuffle/pull/3)

- `ParseSimdError` now implements `std::error::Error`.
  (#[7](https://github.com/bfffs/byteshuffle/pull/7)

### Changed

- `select_implementation` is now a safe function.
  (#[8](https://github.com/bfffs/byteshuffle/pull/8)

- Updated the unstable `nightly` feature to account for the `BorrowedCursor`
  changes in Rust 1.98.0 .
  (#[5](https://github.com/bfffs/byteshuffle/pull/5)

- Removed the ability to use `select_implementation` to select implementations
  that aren't available on the current processor.  `select_implementation` will
  now select the best available implementation up to what the user requested,
  and return the name of what it actually selected.
  (#[7](https://github.com/bfffs/byteshuffle/pull/7)

### Fixed

- Use the correct unshuffle routines when the user forces either the AVX2 or
  AVX512F implementations.
  (#[7](https://github.com/bfffs/byteshuffle/pull/7)

- Added missing CPU feature checks that could've resulted in crashes on CPUs
  with AVX512F but without either AVX512BW or AVX512VL
  (#[7](https://github.com/bfffs/byteshuffle/pull/7)

- Fixed a heap overflow in `unshuffle_objects` when the `src` array has the wrong length.
  (#[8](https://github.com/bfffs/byteshuffle/pull/8)

### Removed

- Removed the ability to shuffle arrays with typesize greater than 64 MiB,
  because that could generate overflow errors in some of the SIMD accelerated
  routines.
  (#[8](https://github.com/bfffs/byteshuffle/pull/8)

## [0.1.2] - 2026-01-13

### Fixed

- Fixed the build on non-Intel architectures.  But they don't have any SIMD
  acceleration.
  (#[2](https://github.com/bfffs/byteshuffle/pull/2)

- Fix the documentation on docs.rs.  No functional changes.
