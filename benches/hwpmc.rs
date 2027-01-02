//! Benchmark shuffle/unshuffle functions using Performance Monitoring Counters instead of a simple
//! clock.

#[cfg(target_os = "freebsd")]
mod freebsd {
    use std::{env, time::Duration};

    use byteshuffle::{shuffle_into, unshuffle_into, SimdImpl};
    use criterion::{
        measurement::{Measurement, ValueFormatter},
        Criterion, Throughput,
    };
    use pmc::{CounterBuilder, ErrorKind, Running};

    struct Spec {
        name:     &'static str,
        typesize: usize,
        size:     usize,
    }

    impl Spec {
        const fn new(name: &'static str, typesize: usize, size: usize) -> Self {
            Spec {
                name,
                typesize,
                size,
            }
        }
    }

    const SPECS: &[Spec] = &[
        Spec::new("two", 2, 4096),
        Spec::new("four", 4, 4096),
        Spec::new("16x256", 16, 256),
        Spec::new("sixteen", 16, 4096),
        Spec::new("fs-32", 32, 36844),
        Spec::new("fs-36", 36, 6564),
        Spec::new("ridt-43", 43, 17255),
        Spec::new("ridt-47", 47, 15240),
        Spec::new("alloct-18", 18, 11478),
        Spec::new("256", 256, 65536),
    ];

    struct CyclesFormatter;

    impl ValueFormatter for CyclesFormatter {
        fn scale_values(&self, typical_value: f64, values: &mut [f64]) -> &'static str {
            let (denominator, unit) = if typical_value < 1e3 {
                (1.0, "cycles")
            } else if typical_value < 1e6 {
                (1e3, "Kcycles")
            } else if typical_value < 1e9 {
                (1e6, "Mcycles")
            } else {
                (1e9, "Gcycles")
            };

            for val in values {
                *val /= denominator;
            }
            unit
        }

        fn scale_throughputs(
            &self,
            _typical_value: f64,
            throughput: &Throughput,
            values: &mut [f64],
        ) -> &'static str {
            match *throughput {
                Throughput::Bytes(bytes) | Throughput::BytesDecimal(bytes) => {
                    for val in values {
                        *val /= bytes as f64;
                    }
                    "cycles/byte"
                },
                Throughput::Elements(elems) => {
                    for val in values {
                        *val /= elems as f64;
                    }
                    "cycles/elem"
                },
                Throughput::Bits(bits) => {
                    for val in values {
                        *val /= bits as f64;
                    }
                    "cycles/bit"
                },
            }
        }

        fn scale_for_machines(&self, _values: &mut [f64]) -> &'static str {
            "cycles"
        }
    }

    struct HwpmcCycles<'a>(&'a Running<'a>);

    impl Measurement for HwpmcCycles<'_> {
        type Intermediate = u64;
        type Value = u64;

        fn start(&self) -> Self::Intermediate {
            self.0.read().expect("failed to read hwpmc counter")
        }

        fn end(&self, start: Self::Intermediate) -> Self::Value {
            self.0
                .read()
                .expect("failed to read hwpmc counter")
                .saturating_sub(start)
        }

        fn add(&self, v1: &Self::Value, v2: &Self::Value) -> Self::Value {
            v1.saturating_add(*v2)
        }

        fn zero(&self) -> Self::Value {
            0
        }

        fn to_f64(&self, value: &Self::Value) -> f64 {
            *value as f64
        }

        fn formatter(&self) -> &dyn ValueFormatter {
            &CyclesFormatter
        }
    }

    const IMPLS: &[(&str, SimdImpl)] = &[
        ("generic", SimdImpl::Generic),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("sse2", SimdImpl::Sse2),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("avx2", SimdImpl::Avx2),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("avx512f", SimdImpl::Avx512F),
        #[cfg(target_arch = "aarch64")]
        ("neon", SimdImpl::Neon),
    ];

    fn bench_op(
        c: &mut Criterion<HwpmcCycles<'_>>,
        op_name: &str,
        op: fn(usize, &[u8], &mut [u8]),
    ) {
        for spec in SPECS {
            let mut g = c.benchmark_group(format!("hwpmc/{op_name}/{}", spec.name));
            // These benchmarks are very small and I/O-lite.  Reduce Criterion's sampling time.
            g.warm_up_time(Duration::from_millis(100));
            g.measurement_time(Duration::from_millis(250));
            g.throughput(Throughput::Bytes(spec.size as u64));

            let src = vec![0u8; spec.size];
            for &(impl_name, impl_) in IMPLS {
                if byteshuffle::select_implementation(impl_) != impl_ {
                    continue;
                }
                let mut dst = vec![0u8; spec.size];
                g.bench_function(impl_name, |b| {
                    b.iter(|| op(spec.typesize, &src[..], &mut dst[..]))
                });
            }
            g.finish();
        }
    }

    pub fn main() {
        let event = env::var("PMC_EVENT").unwrap_or_else(|_| "unhalted-cycles".to_string());
        let mut counter = CounterBuilder::default()
            .attach_to(vec![0])
            .allocate(&event)
            .unwrap_or_else(|err| {
                if *err.kind() == ErrorKind::Init {
                    panic!(
                        "failed to initialize hwpmc for event '{event}': {err} \
                         (is hwpmc.ko loaded? try 'sudo kldload hwpmc')"
                    );
                } else {
                    panic!("failed to allocate hwpmc counter for event '{event}': {err}");
                }
            });
        let running = counter
            .start()
            .expect("failed to start hwpmc counter");

        let mut criterion = Criterion::default()
            .with_measurement(HwpmcCycles(&running))
            .configure_from_args();

        bench_op(&mut criterion, "shuffle", shuffle_into);
        bench_op(&mut criterion, "unshuffle", unshuffle_into);

        criterion.final_summary();
    }
}

#[cfg(target_os = "freebsd")]
fn main() {
    freebsd::main();
}

#[cfg(not(target_os = "freebsd"))]
fn main() {
    eprintln!("hwpmc benchmark is only supported on FreeBSD");
}
