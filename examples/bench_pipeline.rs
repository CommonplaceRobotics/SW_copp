//! Stage timings and bit-exact result fingerprints for the path -> TOPP2-RA pipeline.
use copp::path::{Jet3, Path, SplineConfig, cos, sin};
use copp::robot::Robot;
use copp::solver::topp2_ra::{
    ReachSet2OptionsBuilder, Topp2ProblemBuilder, s_to_t_topp2, topp2_ra,
};
use nalgebra::DMatrix;
use std::hint::black_box;
use std::time::Instant;

fn fnv(h: &mut u64, xs: &[f64]) {
    for x in xs {
        for b in x.to_bits().to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
}

struct Case {
    name: &'static str,
    path: Box<dyn Fn() -> Path>,
    dim: usize,
    n: usize,
    v: f64,
    acc: f64,
    feed: Option<f64>,
}

fn run(c: &Case, t: &mut [f64; 5]) -> u64 {
    let mut cur = [0.0; 5];
    let h = run_once(c, &mut cur);
    for i in 0..5 {
        t[i] = t[i].min(cur[i]);
    }
    h
}

fn run_once(c: &Case, t: &mut [f64; 5]) -> u64 {
    let t0 = Instant::now();
    let path = (c.path)();
    let t1 = Instant::now();
    let n = c.n;
    let s_max = path.s_range().1;
    let s: Vec<f64> = (0..n).map(|k| s_max * k as f64 / (n - 1) as f64).collect();
    let mut robot = Robot::with_capacity(c.dim, n);
    robot
        .with_s(s.as_slice())
        .unwrap()
        .with_q_from_path_2nd(&path, 0, n)
        .unwrap()
        .with_axial_velocity(
            (vec![c.v; c.dim].as_slice(), n),
            (vec![-c.v; c.dim].as_slice(), n),
            0,
        )
        .unwrap()
        .with_axial_acceleration(
            (vec![c.acc; c.dim].as_slice(), n),
            (vec![-c.acc; c.dim].as_slice(), n),
            0,
        )
        .unwrap();
    if let Some(feed) = c.feed {
        robot
            .constraints
            .with_constraint_1order(vec![feed * feed; n].as_slice(), 0)
            .unwrap();
    }
    let t2 = Instant::now();
    let problem = Topp2ProblemBuilder::new(&robot, (0, n - 1), (0.0, 0.0))
        .build()
        .unwrap();
    let opts = ReachSet2OptionsBuilder::new().build().unwrap();
    let a = topp2_ra(&problem, &opts).unwrap();
    let t3 = Instant::now();
    let (tf, ts) = s_to_t_topp2(&s, &a, 0.0).unwrap();
    let t4 = Instant::now();
    t[0] += (t1 - t0).as_secs_f64();
    t[1] += (t2 - t1).as_secs_f64();
    t[2] += (t3 - t2).as_secs_f64();
    t[3] += (t4 - t3).as_secs_f64();
    t[4] += (t4 - t0).as_secs_f64();
    let mut h = 0xcbf29ce484222325;
    fnv(&mut h, &a);
    fnv(&mut h, &ts);
    fnv(&mut h, &[tf]);
    black_box(h)
}

fn main() {
    let half = |r: f64| {
        move || {
            Path::from_parametric(
                move |s: Jet3| vec![r * cos(s / r), r * sin(s / r)],
                0.0,
                std::f64::consts::PI * r,
            )
            .unwrap()
        }
    };
    let mut rng = 12345u64;
    let wp = DMatrix::from_fn(7, 20, |_, _| {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 11) as f64) / (1u64 << 53) as f64 - 0.5
    });
    let wp6 = DMatrix::from_fn(6, 8, |r, c| wp[(r, c)] * 3.0);
    let cases = vec![
        Case {
            name: "line1001",
            path: Box::new(|| Path::from_parametric(|s: Jet3| vec![s], 0.0, 1000.0).unwrap()),
            dim: 1,
            n: 1001,
            v: 1666.667,
            acc: 3000.0,
            feed: None,
        },
        Case {
            name: "arc1001",
            path: Box::new(half(1000.0)),
            dim: 2,
            n: 1001,
            v: 4000.0 / 3.0,
            acc: 3000.0,
            feed: Some(4000.0 / 3.0),
        },
        Case {
            name: "arc_nm10001",
            path: Box::new(half(1e9)),
            dim: 2,
            n: 10001,
            v: 4e9 / 3.0,
            acc: 3e9,
            feed: Some(4e9 / 3.0),
        },
        Case {
            name: "spline7x1001",
            path: Box::new(move || {
                Path::from_waypoints_interpolating(&wp, SplineConfig::default()).unwrap()
            }),
            dim: 7,
            n: 1001,
            v: 1.0,
            acc: 2.0,
            feed: None,
        },
        Case {
            name: "spline6x101",
            path: Box::new(move || {
                Path::from_waypoints_interpolating(&wp6, SplineConfig::default()).unwrap()
            }),
            dim: 6,
            n: 101,
            v: 1.0,
            acc: 2.0,
            feed: None,
        },
    ];
    let only = std::env::var("CASE").ok();
    for c in &cases {
        if only.as_deref().is_some_and(|o| o != c.name) {
            continue;
        }
        let reps: usize = std::env::var("REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300);
        let mut t = [f64::INFINITY; 5];
        let mut h = 0;
        for _ in 0..30 {
            h = run(c, &mut [f64::INFINITY; 5]);
        }
        for _ in 0..reps {
            assert_eq!(h, run(c, &mut t));
        }
        let ms = |x: f64| x * 1e3;
        println!(
            "{:14} hash={h:016x} path={:.4} robot={:.4} topp={:.4} s2t={:.4} total(min)={:.4} ms",
            c.name,
            ms(t[0]),
            ms(t[1]),
            ms(t[2]),
            ms(t[3]),
            ms(t[4])
        );
    }
}
