//! SIMD-accelerated byte shuffle/unshuffle routines
//!
//! The byte-shuffle is a very efficient way to improve the compressibility of data that consists
//! of an array of fixed-size objects.  It rearranges the array in order to group all elements'
//! least significant bytes together, most-significant bytes together, and everything in between.
//! Since real applications' arrays often contain consecutive elements that are closely correlated
//! with each other, this filter frequently results in lengthy continuous runs of identical bytes.
//! Such runs are highly compressible by general-purpose compression libraries like gzip, lz4, etc.
//!
//! The [blosc](https://www.blosc.org) project was the original inspiration for this library.
//! Blosc is a C library intended primarily for HPC users, and it implements a shuffle filter,
//! among many other things.  This crate is a clean reimplementation of Blosc's shuffle filter.
//!
//! # Examples
//!
//! Typical use: a byte array consists of an arithmetic sequence.  Shuffle it, compress it,
//! decompress it, and then unshuffle it.
//! ```
//! # use byteshuffle::*;
//! const IN: [u8; 8] = [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04];
//! let shuffled = shuffle(2, &IN);
//! assert_ne!(IN, &shuffled[..]);
//! // In normal use, you would now serialize `shuffled`.  Then compress it, and later decompress
//! // and deserialize it.  Then unshuffle like below.
//! let unshuffled = unshuffle(2, &shuffled);
//! assert_eq!(IN, &unshuffled[..]);
//! ```
//!
//! # Crate Features
//!
//! This crate has a "nightly" feature.  It enables methods that require the use of types from the
//! standard library that aren't yet stabilized.
#![cfg_attr(feature = "nightly", feature(core_io_borrowed_buf))]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "nightly")]
use std::io::BorrowedCursor;
use std::{
    error::Error,
    fmt,
    mem,
    ptr,
    str::FromStr,
    sync::atomic::{AtomicPtr, Ordering},
};

use cfg_if::cfg_if;
use ctor::ctor;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512f;
mod generic;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse2;

type LlFunc = unsafe fn(usize, usize, *const u8, *mut u8);

struct Impl {
    shuffle:   LlFunc,
    unshuffle: LlFunc,
}

static GENERIC_IMPL: Impl = Impl {
    shuffle:   generic::shuffle,
    unshuffle: generic::unshuffle,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
static SSE2_IMPL: Impl = Impl {
    shuffle:   sse2::shuffle,
    unshuffle: sse2::unshuffle,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
static AVX2_IMPL: Impl = Impl {
    shuffle:   avx2::shuffle,
    unshuffle: avx2::unshuffle,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
static AVX512F_IMPL: Impl = Impl {
    shuffle:   avx512f::shuffle,
    unshuffle: avx2::unshuffle,
};
#[cfg(target_arch = "aarch64")]
static NEON_IMPL: Impl = Impl {
    shuffle:   neon::shuffle,
    unshuffle: neon::unshuffle,
};

static IMPL: AtomicPtr<Impl> = AtomicPtr::new(ptr::from_ref(&GENERIC_IMPL).cast_mut());

#[inline]
fn current_impl() -> &'static Impl {
    // Safe because IMPL always points to one of the immutable 'static Impl structs above.
    unsafe { &*IMPL.load(Ordering::Relaxed) }
}

/// The maximum supported `typesize` in bytes.
///
/// Passing a `typesize` larger than `MAX_TYPESIZE` to any shuffle or unshuffle
/// function will panic.  This limit guarantees that internal cannot overflow on either 32-bit or
/// 64-bit targets.
///
/// Since the compressibility benefit of shuffling diminishes with increasing typesize, there is
/// little point to shuffle huge objects anyway.
pub const MAX_TYPESIZE: usize = (u32::MAX / 64) as usize;

fn validate_typesize(typesize: usize) {
    assert!(
        typesize <= MAX_TYPESIZE,
        "typesize must not exceed MAX_TYPESIZE"
    );
}

/// Explicitly specify an instruction set to use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SimdImpl {
    /// Automatically determine the implementation to use
    Auto,
    /// Don't use any SIMD accelerations
    Generic,
    /// Use the SSE2 instruction set
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse2,
    /// Use the AVX2 instruction set
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    /// Use the AVX512F + AVX512BW + AVX512VL instruction sets
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512F,
    /// Use the NEON instruction set
    #[cfg(target_arch = "aarch64")]
    Neon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseSimdImplErr;

impl fmt::Display for ParseSimdImplErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid SIMD implementation")
    }
}

impl Error for ParseSimdImplErr {}

impl FromStr for SimdImpl {
    type Err = ParseSimdImplErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(SimdImpl::Auto),
            "generic" => Ok(SimdImpl::Generic),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "sse2" => Ok(SimdImpl::Sse2),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "avx2" => Ok(SimdImpl::Avx2),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "avx512f" => Ok(SimdImpl::Avx512F),
            #[cfg(target_arch = "aarch64")]
            "neon" => Ok(SimdImpl::Neon),
            _ => Err(ParseSimdImplErr),
        }
    }
}

#[ctor]
fn select_implementation_ctor() {
    select_implementation(SimdImpl::Auto);
}

/// Select the best available CPU instruction set up to `impl_`, globally.
///
/// The default behavior is to automatically select the best available implemenation.  But this
/// function may be used to cap the instruction set for test and benchmarking purposes, or if one
/// of the higher level optimizations does not work well.  If the requested instruction set is not
/// supported by the current CPU, it will automatically fall back to the best supported lower
/// instruction set.
///
/// Returns the [`SimdImpl`] that was actually selected.
pub fn select_implementation(impl_: SimdImpl) -> SimdImpl {
    cfg_if! {
        if #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
            let has_avx512 = is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl");
            let has_avx2 = is_x86_feature_detected!("avx2");
            let has_sse2 = is_x86_feature_detected!("sse2");

            let selected = match impl_ {
                SimdImpl::Auto | SimdImpl::Avx512F if has_avx512 => SimdImpl::Avx512F,
                SimdImpl::Auto | SimdImpl::Avx512F | SimdImpl::Avx2 if has_avx2 => SimdImpl::Avx2,
                SimdImpl::Auto | SimdImpl::Avx512F | SimdImpl::Avx2 | SimdImpl::Sse2
                    if has_sse2 =>
                {
                    SimdImpl::Sse2
                },
                _ => SimdImpl::Generic,
            };
            let vtable = match selected {
                SimdImpl::Avx512F => &AVX512F_IMPL,
                SimdImpl::Avx2 => &AVX2_IMPL,
                SimdImpl::Sse2 => &SSE2_IMPL,
                SimdImpl::Generic | SimdImpl::Auto => &GENERIC_IMPL,
            };
            IMPL.store(ptr::from_ref(vtable).cast_mut(), Ordering::Relaxed);
            selected
        } else if #[cfg(target_arch = "aarch64")] {
            match impl_ {
                SimdImpl::Auto | SimdImpl::Neon => {
                    // NEON is always available on aarch64
                    IMPL.store(ptr::from_ref(&NEON_IMPL).cast_mut(), Ordering::Relaxed);
                    SimdImpl::Neon
                },
                SimdImpl::Generic => {
                    IMPL.store(ptr::from_ref(&GENERIC_IMPL).cast_mut(), Ordering::Relaxed);
                    SimdImpl::Generic
                },
            }
        } else {
            let _ = impl_;
            IMPL.store(ptr::from_ref(&GENERIC_IMPL).cast_mut(), Ordering::Relaxed);
            SimdImpl::Generic
        }
    }
}

/// Shuffle an array of fixed-size objects.
///
/// The result will be a shuffled byte array.  Be aware that this byte array will usually not be
/// portable.  It can only be unshuffled by the same computer architecture as the one that shuffled
/// it, and sometimes only by the same compiler version.  If portability is desired, then first
/// serialize the data and then use [`shuffle`].
///
/// # Examples
/// ```
/// # use byteshuffle::*;
/// const IN: [u16; 4] = [0x01, 0x02, 0x03, 0x04];
/// let out = shuffle_objects(&IN);
#[cfg_attr(
    target_endian = "little",
    doc = "assert_eq!(out, [0x01, 0x02, 0x03, 0x04, 0x00, 0x00, 0x00, 0x00]);"
)]
#[cfg_attr(
    target_endian = "big",
    doc = "assert_eq!(out, [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04]);"
)]
/// ```
/// # Panics
///
/// Panics if `size_of::<T>() <= 1` or `size_of::<T>() > MAX_TYPESIZE`.
pub fn shuffle_objects<T: Copy>(src: &[T]) -> Vec<u8> {
    let ts = mem::size_of::<T>();
    assert!(ts > 1, "No point shuffling plain [u8]");
    assert!(ts <= MAX_TYPESIZE, "typesize must not exceed MAX_TYPESIZE");
    let mut dst = Vec::with_capacity(mem::size_of_val(src));
    // Safe because we src and dst have same length in bytes
    unsafe {
        (current_impl().shuffle)(
            ts,
            mem::size_of_val(src),
            src.as_ptr() as *const u8,
            dst.as_mut_ptr(),
        );
        dst.set_len(mem::size_of_val(src));
    };
    dst
}

/// Shuffle a byte array whose contents are known to approximately repeat with
/// period `typesize`.
///
/// # Panics
///
/// Panics if `typesize == 0` or `typesize > MAX_TYPESIZE`.
///
/// # Examples
/// ```
/// # use byteshuffle::*;
/// const IN: [u8; 8] = [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04];
/// let out = shuffle(2, &IN);
/// assert_eq!(out, [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04]);
/// ```
pub fn shuffle(typesize: usize, src: &[u8]) -> Vec<u8> {
    validate_typesize(typesize);
    let mut dst = Vec::with_capacity(src.len());
    // Safe because src and dst have the same capacity
    unsafe {
        (current_impl().shuffle)(typesize, src.len(), src.as_ptr(), dst.as_mut_ptr());
        dst.set_len(src.len());
    }
    dst
}

/// Like [`shuffle`], but allows the caller to control allocation for the output.
///
/// # Panics
///
/// Panics if `src.len() != dst.len()`, `typesize == 0`, or `typesize > MAX_TYPESIZE`.
///
/// # Examples
/// ```
/// # use byteshuffle::*;
/// const IN: [u8; 8] = [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04];
/// let mut out = [0u8; 8];
/// shuffle_into(2, &IN, &mut out);
/// assert_eq!(out, [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04]);
/// ```
pub fn shuffle_into(typesize: usize, src: &[u8], dst: &mut [u8]) {
    validate_typesize(typesize);
    assert_eq!(src.len(), dst.len());
    // Safe because src and dst have the same length
    unsafe {
        (current_impl().shuffle)(typesize, src.len(), src.as_ptr(), dst.as_mut_ptr());
    }
}

/// Like [`shuffle_into`], but works with uninitialized output buffers.
///
/// # Panics
///
/// Panics if `buf.capacity() < src.len()`, `typesize == 0`, or `typesize > MAX_TYPESIZE`.
///
/// # Example
/// ```
/// #![cfg_attr(feature = "nightly", feature(core_io_borrowed_buf))]
/// use byteshuffle::*;
/// use std::io::BorrowedBuf;
/// use std::mem::MaybeUninit;
///
/// const IN: [u8; 8] = [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04];
/// let mut outvec = [MaybeUninit::uninit(); 8];
/// let mut buf = BorrowedBuf::from(&mut outvec[..]);
/// shuffle_buf(2, &IN, buf.unfilled());
/// assert_eq!(buf.filled(), [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04]);
/// ```
#[cfg(feature = "nightly")]
#[cfg_attr(docsrs, doc(cfg(feature = "nightly")))]
pub fn shuffle_buf(typesize: usize, src: &[u8], mut buf: BorrowedCursor<'_, u8>) {
    validate_typesize(typesize);
    assert!(buf.capacity() >= src.len());
    unsafe {
        let dst: *mut u8 = buf.as_mut().as_mut_ptr().cast();
        (current_impl().shuffle)(typesize, src.len(), src.as_ptr(), dst);
        buf.advance(src.len());
    }
}

/// Unshuffle an array of fixed-size objects.
///
/// # Safety
///
/// The `src` must've originally been produced by [`shuffle_objects`], by a program that uses the
/// exact same byte layout as this one.  That means the same wordsize, same endianness, and may
/// even require the same compiler version.  If you can't guarantee those conditions, then
/// serialize and use [`shuffle`]/[`unshuffle`] instead.
///
/// # Panics
///
/// Panics if `size_of::<T>() <= 1`, `size_of::<T>() > MAX_TYPESIZE`, or
/// `src.len()` is not a multiple of `size_of::<T>()`.
///
/// # Examples
/// ```
/// # use byteshuffle::*;
/// const IN: [u16; 4] = [0x01, 0x02, 0x03, 0x04];
/// let mut shuffled = shuffle_objects(&IN);
/// let out = unsafe { unshuffle_objects(&shuffled) };
/// assert_eq!(IN, &out[..]);
/// ```
pub unsafe fn unshuffle_objects<T: Copy>(src: &[u8]) -> Vec<T> {
    let ts = mem::size_of::<T>();
    assert!(ts > 1, "No point shuffling plain [u8]");
    assert!(ts <= MAX_TYPESIZE, "typesize must not exceed MAX_TYPESIZE");
    assert_eq!(src.len() % ts, 0, "src must be a multiple of the typesize in length");
    let mut dst = Vec::with_capacity(src.len() / ts);
    // Safe because we src and dst have same length in bytes
    unsafe {
        (current_impl().unshuffle)(
            ts,
            mem::size_of_val(src),
            src.as_ptr(),
            dst.as_mut_ptr() as *mut u8,
        );
        dst.set_len(src.len() / ts);
    }
    debug_assert_eq!(mem::size_of_val(src), mem::size_of_val(&dst[..]));
    dst
}

/// Unshuffle a byte array whose contents are known to approximately repeat with
/// period `typesize`.
///
/// # Panics
///
/// Panics if `typesize == 0` or `typesize > MAX_TYPESIZE`.
///
/// # Examples
/// ```
/// # use byteshuffle::*;
/// const IN: [u8; 8] = [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04];
/// let out = unshuffle(2, &IN);
/// assert_eq!(out, [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04]);
/// ```
pub fn unshuffle(typesize: usize, src: &[u8]) -> Vec<u8> {
    validate_typesize(typesize);
    let mut dst = Vec::with_capacity(src.len());
    unsafe {
        (current_impl().unshuffle)(typesize, src.len(), src.as_ptr(), dst.as_mut_ptr());
        dst.set_len(src.len());
    }
    dst
}

/// Like [`unshuffle`], but allows the caller to control allocation for the destination.
///
/// # Panics
///
/// Panics if `src.len() != dst.len()`, `typesize == 0`, or `typesize > MAX_TYPESIZE`.
///
/// # Example
/// ```
/// use byteshuffle::*;
///
/// const IN: [u8; 8] = [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04];
/// let mut out = [0u8; 8];
/// unshuffle_into(2, &IN, &mut out);
/// assert_eq!(out, [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04]);
/// ```
pub fn unshuffle_into(typesize: usize, src: &[u8], dst: &mut [u8]) {
    validate_typesize(typesize);
    assert_eq!(src.len(), dst.len());
    unsafe {
        (current_impl().unshuffle)(typesize, src.len(), src.as_ptr(), dst.as_mut_ptr());
    }
}

/// Like [`unshuffle_into`], but works with uninitialized output buffers.
///
/// # Panics
///
/// Panics if `buf.capacity() < src.len()`, `typesize == 0`, or `typesize > MAX_TYPESIZE`.
///
/// # Example
/// ```
/// #![cfg_attr(feature = "nightly", feature(core_io_borrowed_buf))]
/// use byteshuffle::*;
/// use std::io::BorrowedBuf;
/// use std::mem::MaybeUninit;
///
/// const IN: [u8; 8] = [0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04];
/// let mut outvec = [MaybeUninit::uninit(); 8];
/// let mut buf = BorrowedBuf::from(&mut outvec[..]);
/// unshuffle_buf(2, &IN, buf.unfilled());
/// assert_eq!(buf.filled(), [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04]);
/// ```
#[cfg(feature = "nightly")]
#[cfg_attr(docsrs, doc(cfg(feature = "nightly")))]
pub fn unshuffle_buf(typesize: usize, src: &[u8], mut buf: BorrowedCursor<'_, u8>) {
    validate_typesize(typesize);
    assert!(buf.capacity() >= src.len());
    unsafe {
        let dst: *mut u8 = buf.as_mut().as_mut_ptr().cast();
        (current_impl().unshuffle)(typesize, src.len(), src.as_ptr(), dst);
        buf.advance(src.len());
    }
}

#[cfg(test)]
mod t {
    use super::*;

    /// Test the type-based shuffle_objects API
    mod shuffle_objects {
        use super::*;

        // Two elements of two bytes each
        #[test]
        fn twobytwo() {
            let src = [0x1234u16, 0x5678u16];
            let dst = shuffle_objects(&src[..]);
            cfg_if! {
                if #[cfg(target_endian = "big")] {
                    let expected = [0x12u8, 0x56, 0x34, 0x78];
                } else {
                    let expected = [0x34, 0x78u8, 0x12, 0x56];
                }
            }
            assert_eq!(dst, &expected[..]);
        }

        // Four elements of four bytes each
        #[test]
        fn fourbyfour() {
            let src = [0x11223344u32, 0x55667788, 0x99aabbcc, 0xddeeff00];
            let dst = shuffle_objects(&src[..]);
            cfg_if! {
                if #[cfg(target_endian = "big")] {
                    let expected = [0x11u8, 0x55, 0x99, 0xdd, 0x22, 0x66, 0xaa, 0xee,
                       0x33, 0x77, 0xbb, 0xff, 0x44, 0x88, 0xcc, 0x00];
                } else {
                    let expected = [0x44, 0x88, 0xcc, 0x00, 0x33, 0x77, 0xbb, 0xff,
                       0x22, 0x66, 0xaa, 0xee, 0x11, 0x55, 0x99, 0xdd];
                }
            }
            assert_eq!(dst, &expected[..]);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    mod shuffle {
        use rand::Rng;
        use rstest::rstest;

        /// Compare optimized results against generic results
        #[rstest]
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"),
            case::sse2(crate::sse2::shuffle, is_x86_feature_detected!("sse2")))]
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"),
            case::avx2(crate::avx2::shuffle, is_x86_feature_detected!("avx2")))]
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"),
            case::avx512f(crate::avx512f::shuffle,
                        is_x86_feature_detected!("avx512f")
                            && is_x86_feature_detected!("avx512bw")
                            && is_x86_feature_detected!("avx512vl")
            )
        )]
        #[cfg_attr(target_arch = "aarch64", case::neon(crate::neon::shuffle, true))]
        fn compare(
            #[values(2, 4, 8, 13, 16, 18, 32, 36, 43, 47)] typesize: usize,
            #[values(64, 65, 256, 258, 1024, 1028, 4096, 4112)] len: usize,
            #[case] f: unsafe fn(usize, usize, *const u8, *mut u8),
            #[case] has_feature: bool,
        ) {
            if !has_feature {
                eprintln!("Skipping: CPU feature unavailable.");
                return;
            }

            let mut rng = rand::rng();

            let src = (0..len).map(|_| rng.random()).collect::<Vec<u8>>();
            let mut generic_dst = vec![0u8; len];
            let mut opt_dst = vec![0u8; len];
            unsafe {
                crate::generic::shuffle(typesize, len, src.as_ptr(), generic_dst.as_mut_ptr());
                f(typesize, len, src.as_ptr(), opt_dst.as_mut_ptr());
            }
            assert_eq!(generic_dst, opt_dst);
        }
    }

    /// Test the type-based shuffle API
    mod unshuffle_objects {
        use super::*;

        // Two elements of two bytes each
        #[test]
        fn twobytwo() {
            cfg_if! {
                if #[cfg(target_endian = "big")] {
                    let src = [0x12u8, 0x56, 0x34, 0x78];
                } else {
                    let src = [0x34, 0x78u8, 0x12, 0x56];
                }
            }
            let dst = unsafe { unshuffle_objects::<u16>(&src[..]) };
            assert_eq!(dst, &[0x1234u16, 0x5678u16][..]);
        }

        // Four elements of four bytes each
        #[test]
        fn fourbyfour() {
            cfg_if! {
                if #[cfg(target_endian = "big")] {
                    let src = [0x11u8, 0x55, 0x99, 0xdd, 0x22, 0x66, 0xaa, 0xee,
                       0x33, 0x77, 0xbb, 0xff, 0x44, 0x88, 0xcc, 0x00];
                } else {
                    let src = [0x44, 0x88, 0xcc, 0x00, 0x33, 0x77, 0xbb, 0xff,
                       0x22, 0x66, 0xaa, 0xee, 0x11, 0x55, 0x99, 0xdd];
                }
            }
            let dst = unsafe { unshuffle_objects::<u32>(&src[..]) };
            assert_eq!(
                dst,
                &[0x11223344u32, 0x55667788, 0x99aabbcc, 0xddeeff00][..]
            );
        }
    }

    mod unshuffle {
        use rand::Rng;
        use rstest::rstest;

        /// Compare optimized results against generic results
        #[rstest]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"),
            case::sse2(crate::sse2::unshuffle, is_x86_feature_detected!("sse2")))]
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"),
            case::avx2(crate::avx2::unshuffle, is_x86_feature_detected!("avx2")))]
        #[cfg_attr(target_arch = "aarch64", case::neon(crate::neon::unshuffle, true))]
        fn compare(
            #[values(2, 4, 8, 16, 18, 32, 36, 43, 47)] typesize: usize,
            #[values(64, 65, 256, 258, 1024, 1028, 4096, 4112)] len: usize,
            #[case] f: unsafe fn(usize, usize, *const u8, *mut u8),
            #[case] has_feature: bool,
        ) {
            if !has_feature {
                eprintln!("Skipping: CPU feature unavailable.");
                return;
            }

            let mut rng = rand::rng();

            let src = (0..len).map(|_| rng.random()).collect::<Vec<u8>>();
            let mut generic_dst = vec![0u8; len];
            let mut opt_dst = vec![0u8; len];
            unsafe {
                crate::generic::unshuffle(typesize, len, src.as_ptr(), generic_dst.as_mut_ptr());
                f(typesize, len, src.as_ptr(), opt_dst.as_mut_ptr());
            }
            assert_eq!(generic_dst, opt_dst);
        }

        /// unshuffle should be the inverse of shuffle
        #[rstest]
        fn inverse(
            #[values(2, 4, 8, 16, 18, 32, 36, 43, 47)] typesize: usize,
            #[values(64, 65, 256, 258, 1024, 1028, 4096, 4112)] len: usize,
        ) {
            let mut rng = rand::rng();

            let src = (0..len).map(|_| rng.random()).collect::<Vec<u8>>();
            let mut shuffled = vec![0u8; len];
            let mut dst = vec![0u8; len];
            unsafe {
                crate::generic::shuffle(typesize, len, src.as_ptr(), shuffled.as_mut_ptr());
                crate::generic::unshuffle(typesize, len, shuffled.as_ptr(), dst.as_mut_ptr());
            }
            assert_eq!(src, dst);
        }
    }

    mod typesize_limits {
        use rstest::rstest;

        use super::*;

        #[test]
        fn max_typesize_allowed() {
            let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
            let shuffled = shuffle(MAX_TYPESIZE, &src);
            assert_eq!(shuffled, src);
            let unshuffled = unshuffle(MAX_TYPESIZE, &shuffled);
            assert_eq!(unshuffled, src);

            let mut dst = [0u8; 8];
            shuffle_into(MAX_TYPESIZE, &src, &mut dst);
            assert_eq!(dst, src);
            let mut out = [0u8; 8];
            unshuffle_into(MAX_TYPESIZE, &dst, &mut out);
            assert_eq!(out, src);
        }

        #[rstest]
        #[case::zero(0)]
        #[case::above_max(MAX_TYPESIZE + 1)]
        #[case::usize_max(usize::MAX)]
        #[should_panic]
        fn shuffle_invalid_typesize(#[case] typesize: usize) {
            let src = [0u8; 8];
            let _ = shuffle(typesize, &src);
        }

        #[rstest]
        #[case::zero(0)]
        #[case::above_max(MAX_TYPESIZE + 1)]
        #[case::usize_max(usize::MAX)]
        #[should_panic]
        fn shuffle_into_invalid_typesize(#[case] typesize: usize) {
            let src = [0u8; 8];
            let mut dst = [0u8; 8];
            shuffle_into(typesize, &src, &mut dst);
        }

        #[rstest]
        #[case::zero(0)]
        #[case::above_max(MAX_TYPESIZE + 1)]
        #[case::usize_max(usize::MAX)]
        #[should_panic]
        fn unshuffle_invalid_typesize(#[case] typesize: usize) {
            let src = [0u8; 8];
            let _ = unshuffle(typesize, &src);
        }

        #[rstest]
        #[case::zero(0)]
        #[case::above_max(MAX_TYPESIZE + 1)]
        #[case::usize_max(usize::MAX)]
        #[should_panic]
        fn unshuffle_into_invalid_typesize(#[case] typesize: usize) {
            let src = [0u8; 8];
            let mut dst = [0u8; 8];
            unshuffle_into(typesize, &src, &mut dst);
        }

        /// SIMD-accelerated shuffle should work with the maximum typesize
        #[rstest]
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        #[cfg_attr(
            target_arch = "x86_64",
            case::sse2(
                crate::sse2::shuffle,
                MAX_TYPESIZE,
                16 * MAX_TYPESIZE,
                is_x86_feature_detected!("sse2")
            )
        )]
        #[cfg_attr(
            target_arch = "x86_64",
            case::avx2(
                crate::avx2::shuffle,
                MAX_TYPESIZE,
                32 * MAX_TYPESIZE,
                is_x86_feature_detected!("avx2")
            )
        )]
        #[cfg_attr(
            target_arch = "x86_64",
            case::avx512f(
                crate::avx512f::shuffle,
                MAX_TYPESIZE & !3,
                8 * (MAX_TYPESIZE & !3),
                is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vl")
            )
        )]
        #[cfg_attr(
            target_arch = "aarch64",
            case::neon(crate::neon::shuffle, MAX_TYPESIZE, 16 * MAX_TYPESIZE, true)
        )]
        #[ignore = "requires up to ~4 GiB RAM"]
        fn shuffle_max_typesize_simd(
            #[case] f: unsafe fn(usize, usize, *const u8, *mut u8),
            #[case] typesize: usize,
            #[case] len: usize,
            #[case] has_feature: bool,
        ) {
            if !has_feature {
                eprintln!("Skipping: CPU feature unavailable.");
                return;
            }

            let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut dst: Vec<u8> = Vec::with_capacity(len);
            unsafe {
                f(typesize, len, src.as_ptr(), dst.as_mut_ptr());
                dst.set_len(len);
            }

            let total_elements = len / typesize;
            for j in 0..typesize {
                let row = &dst[j * total_elements..(j + 1) * total_elements];
                for (i, &actual) in row.iter().enumerate() {
                    let expected = ((i * typesize + j) % 251) as u8;
                    assert_eq!(actual, expected, "mismatch at element {i}, byte {j}");
                }
            }
        }

        /// SIMD-accelerated unshuffle should work with the maximum typesize
        #[rstest]
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        #[cfg_attr(
            target_arch = "x86_64",
            case::sse2(
                crate::sse2::unshuffle,
                MAX_TYPESIZE,
                16 * MAX_TYPESIZE,
                is_x86_feature_detected!("sse2")
            )
        )]
        #[cfg_attr(
            target_arch = "x86_64",
            case::avx2(
                crate::avx2::unshuffle,
                MAX_TYPESIZE,
                32 * MAX_TYPESIZE,
                is_x86_feature_detected!("avx2")
            )
        )]
        #[cfg_attr(
            target_arch = "aarch64",
            case::neon(crate::neon::unshuffle, MAX_TYPESIZE, 16 * MAX_TYPESIZE, true)
        )]
        #[ignore = "requires up to ~4 GiB RAM"]
        fn unshuffle_max_typesize_simd(
            #[case] f: unsafe fn(usize, usize, *const u8, *mut u8),
            #[case] typesize: usize,
            #[case] len: usize,
            #[case] has_feature: bool,
        ) {
            if !has_feature {
                eprintln!("Skipping: CPU feature unavailable.");
                return;
            }

            let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut dst: Vec<u8> = Vec::with_capacity(len);
            unsafe {
                f(typesize, len, src.as_ptr(), dst.as_mut_ptr());
                dst.set_len(len);
            }

            let total_elements = len / typesize;
            for i in 0..total_elements {
                let elem = &dst[i * typesize..(i + 1) * typesize];
                for (j, &actual) in elem.iter().enumerate() {
                    let expected = ((j * total_elements + i) % 251) as u8;
                    assert_eq!(actual, expected, "mismatch at element {i}, byte {j}");
                }
            }
        }
    }
}
