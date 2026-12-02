//! Synthetic test bench shared by the fast-TOPP3 benchmark/regression tests.
//!
//! It reproduces the inputs of `Calculation/PathTopp.cpp`:
//! - a 6R industrial robot (KUKA-like DH parameters) with constant tool orientation,
//! - Cartesian segments (line, circle arc, Bezier) in mm with the station grid of
//!   `calculateInterpolationPoints`,
//! - joint derivatives q', q'', q''' either exact (Taylor-series implicit differentiation of the
//!   IK solution) or through the production pipeline (float IK + window smoothing + finite
//!   differences), which is noisy,
//! - the same constraint set (joint v/a/j, Cartesian speed cap, 16 acceleration and 32 jerk
//!   directions) written into a `copp::robot::Robot`,
//! - the reference solver (TOPP2-RA + TOPP3-SOCP rounds like `PathTopp::doCalculation`) and a
//!   time-grid limit check like `PathTopp::checkResult`.
//!
//! Units: mm, s, degrees (joint space).
#![allow(dead_code)]

use copp::InterpolationMode;
use copp::robot::Robot;
use copp::solver::topp2_ra::{ReachSet2OptionsBuilder, Topp2ProblemBuilder, s_to_t_topp2, topp2_ra};
use copp::solver::topp3_socp::{
    ClarabelOptionsBuilder, Topp3ProblemBuilder, Topp3Profile, force_positive_a, s_to_t_topp3,
    t_to_s_topp3, topp3_socp,
};
use nalgebra::{DMatrix, SMatrix, SVector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::{FRAC_PI_2, PI};
use std::time::Instant;

pub const DEG: f64 = 180.0 / PI;

// ---------------------------------------------------------------------------------------------
// Truncated Taylor series (order 3) used for exact forward-mode differentiation of the FK.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Tay(pub [f64; 4]);

impl Tay {
    pub fn c(v: f64) -> Self {
        Tay([v, 0.0, 0.0, 0.0])
    }
    pub fn add(self, o: Tay) -> Tay {
        Tay([
            self.0[0] + o.0[0],
            self.0[1] + o.0[1],
            self.0[2] + o.0[2],
            self.0[3] + o.0[3],
        ])
    }
    pub fn sub(self, o: Tay) -> Tay {
        Tay([
            self.0[0] - o.0[0],
            self.0[1] - o.0[1],
            self.0[2] - o.0[2],
            self.0[3] - o.0[3],
        ])
    }
    pub fn scale(self, k: f64) -> Tay {
        Tay([self.0[0] * k, self.0[1] * k, self.0[2] * k, self.0[3] * k])
    }
    pub fn mul(self, o: Tay) -> Tay {
        let (a, b) = (self.0, o.0);
        Tay([
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0],
        ])
    }
    pub fn sin_cos(self) -> (Tay, Tay) {
        let (s0, c0) = self.0[0].sin_cos();
        let d = Tay([0.0, self.0[1], self.0[2], self.0[3]]);
        let d2 = d.mul(d);
        let d3 = d2.mul(d);
        let sin_d = d.sub(d3.scale(1.0 / 6.0));
        let cos_d = Tay::c(1.0).sub(d2.scale(0.5));
        (
            sin_d.scale(c0).add(cos_d.scale(s0)),
            cos_d.scale(c0).sub(sin_d.scale(s0)),
        )
    }
}

type M3 = [[Tay; 3]; 3];

/// 6R arm with standard-DH links. The tool orientation is held constant along a path.
#[derive(Clone)]
pub struct Kin6R {
    a: [f64; 6],
    alpha: [f64; 6],
    d: [f64; 6],
    off: [f64; 6],
}

impl Kin6R {
    pub fn kuka_like() -> Self {
        Kin6R {
            a: [25.0, 455.0, 35.0, 0.0, 0.0, 0.0],
            alpha: [-FRAC_PI_2, 0.0, -FRAC_PI_2, FRAC_PI_2, -FRAC_PI_2, 0.0],
            d: [400.0, 0.0, 0.0, 420.0, 0.0, 80.0],
            off: [0.0, -FRAC_PI_2, 0.0, 0.0, 0.0, 0.0],
        }
    }

    fn fk(&self, q: &[Tay; 6]) -> (M3, [Tay; 3]) {
        let z = Tay::c(0.0);
        let o = Tay::c(1.0);
        let mut r: M3 = [[o, z, z], [z, o, z], [z, z, o]];
        let mut p = [z; 3];
        for i in 0..6 {
            let th = q[i].add(Tay::c(self.off[i]));
            let (st, ct) = th.sin_cos();
            let (sa, ca) = self.alpha[i].sin_cos();
            let rot: M3 = [
                [ct, st.scale(-ca), st.scale(sa)],
                [st, ct.scale(ca), ct.scale(-sa)],
                [z, Tay::c(sa), Tay::c(ca)],
            ];
            let t = [ct.scale(self.a[i]), st.scale(self.a[i]), Tay::c(self.d[i])];
            for row in 0..3 {
                p[row] = p[row]
                    .add(r[row][0].mul(t[0]))
                    .add(r[row][1].mul(t[1]))
                    .add(r[row][2].mul(t[2]));
            }
            let mut rn: M3 = [[z; 3]; 3];
            for row in 0..3 {
                for col in 0..3 {
                    rn[row][col] = r[row][0]
                        .mul(rot[0][col])
                        .add(r[row][1].mul(rot[1][col]))
                        .add(r[row][2].mul(rot[2][col]));
                }
            }
            r = rn;
        }
        (r, p)
    }

    /// Pose vector `[p; vee(skew(Rt^T R))]`, zero rotation part means `R == Rt`.
    fn pose(&self, q: &[Tay; 6], rt: &[[f64; 3]; 3]) -> [Tay; 6] {
        let (r, p) = self.fk(q);
        let mut m = [[Tay::c(0.0); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = r[0][j]
                    .scale(rt[0][i])
                    .add(r[1][j].scale(rt[1][i]))
                    .add(r[2][j].scale(rt[2][i]));
            }
        }
        [
            p[0],
            p[1],
            p[2],
            m[2][1].sub(m[1][2]).scale(0.5),
            m[0][2].sub(m[2][0]).scale(0.5),
            m[1][0].sub(m[0][1]).scale(0.5),
        ]
    }

    pub fn tool_pose(&self, q: &[f64; 6]) -> ([f64; 3], [[f64; 3]; 3]) {
        let qt = q.map(Tay::c);
        let (r, p) = self.fk(&qt);
        let mut rr = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rr[i][j] = r[i][j].0[0];
            }
        }
        ([p[0].0[0], p[1].0[0], p[2].0[0]], rr)
    }

    fn jac(&self, q: &[f64; 6], rt: &[[f64; 3]; 3]) -> SMatrix<f64, 6, 6> {
        let mut jm = SMatrix::<f64, 6, 6>::zeros();
        for i in 0..6 {
            let mut qt = q.map(Tay::c);
            qt[i].0[1] = 1.0;
            let p = self.pose(&qt, rt);
            for r in 0..6 {
                jm[(r, i)] = p[r].0[1];
            }
        }
        jm
    }

    /// Newton IK for position `p_t` and constant orientation `rt`.
    pub fn ik(&self, p_t: &[f64; 3], rt: &[[f64; 3]; 3], seed: &[f64; 6]) -> Option<[f64; 6]> {
        let mut q = *seed;
        for _ in 0..40 {
            let pose = self.pose(&q.map(Tay::c), rt);
            let err = SVector::<f64, 6>::from_row_slice(&[
                p_t[0] - pose[0].0[0],
                p_t[1] - pose[1].0[0],
                p_t[2] - pose[2].0[0],
                -pose[3].0[0],
                -pose[4].0[0],
                -pose[5].0[0],
            ]);
            if err.norm() < 1e-11 {
                return Some(q);
            }
            let dq = self.jac(&q, rt).lu().solve(&err)?;
            for i in 0..6 {
                q[i] += dq[i];
            }
        }
        None
    }

    /// Exact q', q'', q''' (rad per path unit) from the Cartesian derivatives
    /// `xd = [x, x', x'', x''']` at joint configuration `q0`.
    pub fn path_derivs(
        &self,
        q0: &[f64; 6],
        xd: &[[f64; 3]; 4],
        rt: &[[f64; 3]; 3],
    ) -> Option<[[f64; 6]; 3]> {
        let lu = self.jac(q0, rt).lu();
        let mut c = [[0.0; 6]; 4];
        c[0] = *q0;
        let fact = [1.0, 1.0, 2.0, 6.0];
        for k in 1..=3 {
            let qt: [Tay; 6] = std::array::from_fn(|i| Tay([c[0][i], c[1][i], c[2][i], c[3][i]]));
            let pose = self.pose(&qt, rt);
            let mut rhs = SVector::<f64, 6>::zeros();
            for r in 0..3 {
                rhs[r] = xd[k][r] / fact[k] - pose[r].0[k];
            }
            for r in 3..6 {
                rhs[r] = -pose[r].0[k];
            }
            let sol = lu.solve(&rhs)?;
            for i in 0..6 {
                c[k][i] = sol[i];
            }
        }
        Some([
            c[1],
            std::array::from_fn(|i| 2.0 * c[2][i]),
            std::array::from_fn(|i| 6.0 * c[3][i]),
        ])
    }
}

// ---------------------------------------------------------------------------------------------
// Cartesian path geometry
// ---------------------------------------------------------------------------------------------

type V3 = [f64; 3];

fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul3(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm3(a: V3) -> f64 {
    dot3(a, a).sqrt()
}
fn unit3(a: V3) -> V3 {
    mul3(a, 1.0 / norm3(a))
}

#[derive(Clone, Debug)]
pub enum SegKind {
    Line { p0: V3, d: V3 },
    Arc { c: V3, u: V3, v: V3, r: f64 },
    Bezier { ctrl: Vec<V3> },
}

#[derive(Clone, Debug)]
pub struct Seg {
    pub kind: SegKind,
    pub s0: f64,
    pub s1: f64,
    pub vmax: f64,
}

fn bezier_derivative(ctrl: &[V3], order: usize, u: f64) -> V3 {
    let mut pts: Vec<V3> = ctrl.to_vec();
    for _ in 0..order {
        let n = pts.len() - 1;
        if n == 0 {
            return [0.0; 3];
        }
        pts = (0..n)
            .map(|i| mul3(sub3(pts[i + 1], pts[i]), n as f64))
            .collect();
    }
    let mut work = pts;
    while work.len() > 1 {
        work = (0..work.len() - 1)
            .map(|i| add3(mul3(work[i], 1.0 - u), mul3(work[i + 1], u)))
            .collect();
    }
    work[0]
}

impl Seg {
    pub fn len(&self) -> f64 {
        self.s1 - self.s0
    }

    /// `[x, x', x'', x''']` with respect to the global path parameter `s`.
    pub fn eval(&self, s: f64) -> [V3; 4] {
        let sl = s - self.s0;
        match &self.kind {
            SegKind::Line { p0, d } => [add3(*p0, mul3(*d, sl)), *d, [0.0; 3], [0.0; 3]],
            SegKind::Arc { c, u, v, r } => {
                let th = sl / r;
                let (st, ct) = th.sin_cos();
                let pos = add3(*c, add3(mul3(*u, r * ct), mul3(*v, r * st)));
                let d1 = add3(mul3(*u, -st), mul3(*v, ct));
                let d2 = mul3(add3(mul3(*u, ct), mul3(*v, st)), -1.0 / r);
                let d3 = mul3(add3(mul3(*u, st), mul3(*v, -ct)), 1.0 / (r * r));
                [pos, d1, d2, d3]
            }
            SegKind::Bezier { ctrl } => {
                let len = self.len();
                let u = (sl / len).clamp(0.0, 1.0);
                [
                    bezier_derivative(ctrl, 0, u),
                    mul3(bezier_derivative(ctrl, 1, u), 1.0 / len),
                    mul3(bezier_derivative(ctrl, 2, u), 1.0 / (len * len)),
                    mul3(bezier_derivative(ctrl, 3, u), 1.0 / (len * len * len)),
                ]
            }
        }
    }

    fn step(&self, p: &PathParams) -> f64 {
        match &self.kind {
            SegKind::Line { .. } => p.step_line,
            SegKind::Arc { .. } => p.step_circle,
            SegKind::Bezier { ctrl } => {
                if ctrl.len() <= 3 {
                    p.step_spline2
                } else {
                    p.step_spline7
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct PathParams {
    pub step_line: f64,
    pub step_circle: f64,
    pub step_spline2: f64,
    pub step_spline7: f64,
    pub fine_boundary: f64,
    pub fine_step: f64,
    pub min_spacing_tol: f64,
}

impl Default for PathParams {
    fn default() -> Self {
        PathParams {
            step_line: 1.0,
            step_circle: 0.2,
            step_spline2: 0.3,
            step_spline7: 0.1,
            fine_boundary: 1.0,
            fine_step: 0.1,
            min_spacing_tol: 0.01,
        }
    }
}

/// Station grid exactly like `PathTopp::calculateInterpolationPoints`.
pub fn make_stations(segs: &[Seg], p: &PathParams) -> (Vec<f64>, Vec<f64>) {
    let mut ps: Vec<f64> = Vec::new();
    let mut vcap: Vec<f64> = Vec::new();
    let g0 = segs.first().map_or(0.0, |s| s.s0);
    let g1 = segs.last().map_or(0.0, |s| s.s1);
    for (idx, seg) in segs.iter().enumerate() {
        ps.push(seg.s0);
        vcap.push(seg.vmax);
        let cur_step = seg.step(p);
        loop {
            let cur = *ps.last().unwrap();
            let in_start = (cur - g0) < p.fine_boundary;
            let in_end = (g1 - cur) <= (p.fine_boundary + p.min_spacing_tol);
            let step = if in_start || in_end {
                p.fine_step
            } else {
                cur_step
            };
            if cur >= seg.s1 - step - p.min_spacing_tol {
                break;
            }
            ps.push(cur + step);
            vcap.push(seg.vmax);
        }
        if idx + 1 == segs.len() {
            ps.push(seg.s1);
            vcap.push(seg.vmax);
        }
    }
    (ps, vcap)
}

pub fn eval_path(segs: &[Seg], s: f64) -> [V3; 4] {
    let total = segs.last().unwrap().s1;
    let sc = s.clamp(0.0, total);
    let seg = segs
        .iter()
        .find(|seg| sc <= seg.s1)
        .unwrap_or_else(|| segs.last().unwrap());
    seg.eval(sc)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathKind {
    Line,
    Arc,
    Bezier2,
    Bezier7,
    LineArcLine,
}

fn rand_unit(rng: &mut StdRng) -> V3 {
    loop {
        let v = [
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        ];
        let n = norm3(v);
        if n > 0.2 && n <= 1.0 {
            return mul3(v, 1.0 / n);
        }
    }
}

fn orthonormal_to(a: V3, rng: &mut StdRng) -> V3 {
    loop {
        let r = rand_unit(rng);
        let p = sub3(r, mul3(a, dot3(r, a)));
        if norm3(p) > 0.3 {
            return unit3(p);
        }
    }
}

fn polyline_len(ctrl: &[V3]) -> f64 {
    ctrl.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum()
}

pub fn make_segments(kind: PathKind, p0: V3, length: f64, vmax: f64, rng: &mut StdRng) -> Vec<Seg> {
    let dir = rand_unit(rng);
    match kind {
        PathKind::Line => vec![Seg {
            kind: SegKind::Line { p0, d: dir },
            s0: 0.0,
            s1: length,
            vmax,
        }],
        PathKind::Arc => {
            let r = rng.random_range(80.0..250.0_f64).min(length);
            let normal = orthonormal_to(dir, rng);
            let u = mul3(normal, -1.0);
            let c = sub3(p0, mul3(u, r));
            vec![Seg {
                kind: SegKind::Arc { c, u, v: dir, r },
                s0: 0.0,
                s1: length,
                vmax,
            }]
        }
        PathKind::Bezier2 => {
            let side = orthonormal_to(dir, rng);
            let p1 = add3(p0, add3(mul3(dir, length * 0.5), mul3(side, length * 0.35)));
            let p2 = add3(p0, mul3(add3(dir, mul3(side, 0.1)), length * 0.9));
            let ctrl = vec![p0, p1, p2];
            let len = polyline_len(&ctrl) * 0.93;
            vec![Seg {
                kind: SegKind::Bezier { ctrl },
                s0: 0.0,
                s1: len,
                vmax,
            }]
        }
        PathKind::Bezier7 => {
            let mut ctrl = vec![p0];
            for i in 1..=7 {
                let t = i as f64 / 7.0;
                let wob = mul3(rand_unit(rng), length * 0.12);
                ctrl.push(add3(add3(p0, mul3(dir, length * t)), wob));
            }
            let len = polyline_len(&ctrl) * 0.97;
            vec![Seg {
                kind: SegKind::Bezier { ctrl },
                s0: 0.0,
                s1: len,
                vmax,
            }]
        }
        PathKind::LineArcLine => {
            let l1 = length * 0.3;
            let l3 = length * 0.3;
            let l2 = length * 0.4;
            let r = rng.random_range(60.0..150.0_f64);
            let normal = orthonormal_to(dir, rng);
            let seg1 = Seg {
                kind: SegKind::Line { p0, d: dir },
                s0: 0.0,
                s1: l1,
                vmax,
            };
            let p_a = add3(p0, mul3(dir, l1));
            let c = add3(p_a, mul3(normal, r));
            let u = mul3(normal, -1.0);
            let seg2 = Seg {
                kind: SegKind::Arc { c, u, v: dir, r },
                s0: l1,
                s1: l1 + l2,
                vmax,
            };
            let th = l2 / r;
            let (st, ct) = th.sin_cos();
            let p_b = add3(c, add3(mul3(u, r * ct), mul3(dir, r * st)));
            let d_b = add3(mul3(u, -st), mul3(dir, ct));
            let seg3 = Seg {
                kind: SegKind::Line { p0: p_b, d: d_b },
                s0: l1 + l2,
                s1: l1 + l2 + l3,
                vmax,
            };
            vec![seg1, seg2, seg3]
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Limits and cases
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Limits {
    pub joint_vel: f64,
    pub joint_acc: f64,
    pub joint_jerk: f64,
    pub cart_vel: f64,
    pub cart_acc: f64,
    pub cart_jerk: f64,
    pub jerk_safety: f64,
    pub accel_dirs: usize,
    pub jerk_dirs: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            joint_vel: 45.0,
            joint_acc: 300.0,
            joint_jerk: 3000.0,
            cart_vel: 250.0,
            cart_acc: 1000.0,
            cart_jerk: 10000.0,
            jerk_safety: 0.9,
            accel_dirs: 16,
            jerk_dirs: 32,
        }
    }
}

pub const N_JOINTS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DerivMode {
    /// Exact derivatives from implicit differentiation of the IK solution.
    Exact,
    /// Production pipeline: float IK, window smoothing, finite differences.
    UserPipeline,
}

pub struct Case {
    pub name: String,
    pub kin: Kin6R,
    pub rt: [[f64; 3]; 3],
    pub segs: Vec<Seg>,
    pub s: Vec<f64>,
    pub seg_vmax: Vec<f64>,
    /// `[x, x', x'', x''']` per station.
    pub cart: Vec<[V3; 4]>,
    /// Joint configuration per station in degrees (double precision IK).
    pub q_deg: Vec<[f64; 6]>,
    /// Exact joint derivatives per station (deg, deg/mm, deg/mm^2, deg/mm^3).
    pub exact: [DMatrix<f64>; 4],
    pub q_start: [f64; 6],
}

impl Case {
    pub fn n(&self) -> usize {
        self.s.len()
    }
    pub fn length(&self) -> f64 {
        self.segs.last().unwrap().s1
    }
}

const Q_HOME: [f64; 6] = [0.30, -1.05, 1.35, 0.25, 0.90, -0.35];

/// Build a synthetic case, retrying with new random geometry until IK succeeds along the path.
pub fn make_case(seed: u64, kind: PathKind, length: f64, pp: &PathParams, lim: &Limits) -> Case {
    let kin = Kin6R::kuka_like();
    for attempt in 0..400u64 {
        let mut rng = StdRng::seed_from_u64(seed.wrapping_mul(7919).wrapping_add(attempt));
        let mut q_start = Q_HOME;
        for q in q_start.iter_mut() {
            *q += rng.random_range(-0.25..0.25);
        }
        let (p0, rt) = kin.tool_pose(&q_start);
        let segs = make_segments(kind, p0, length, lim.cart_vel, &mut rng);
        if let Some(case) = try_build_case(&kin, &rt, segs, &q_start, pp, kind, seed) {
            return case;
        }
    }
    panic!("make_case: no valid path found for seed {seed} kind {kind:?}");
}

fn try_build_case(
    kin: &Kin6R,
    rt: &[[f64; 3]; 3],
    segs: Vec<Seg>,
    q_start: &[f64; 6],
    pp: &PathParams,
    kind: PathKind,
    seed: u64,
) -> Option<Case> {
    let (s, seg_vmax) = make_stations(&segs, pp);
    let n = s.len();
    let mut cart = Vec::with_capacity(n);
    let mut q_deg = Vec::with_capacity(n);
    let mut exact = [
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
    ];
    let mut q_prev = *q_start;
    for (k, &sk) in s.iter().enumerate() {
        let xd = eval_path(&segs, sk);
        let q = kin.ik(&xd[0], rt, &q_prev)?;
        if q.iter().any(|v| v.abs() > 170.0_f64.to_radians()) || q[4].abs() < 10.0_f64.to_radians() {
            return None;
        }
        let d = kin.path_derivs(&q, &xd, rt)?;
        for j in 0..N_JOINTS {
            exact[0][(j, k)] = q[j] * DEG;
            exact[1][(j, k)] = d[0][j] * DEG;
            exact[2][(j, k)] = d[1][j] * DEG;
            exact[3][(j, k)] = d[2][j] * DEG;
        }
        if (0..N_JOINTS).any(|j| exact[1][(j, k)].abs() > 1.5) {
            return None;
        }
        q_deg.push(q.map(|v| v * DEG));
        cart.push(xd);
        q_prev = q;
    }
    Some(Case {
        name: format!("{kind:?}-seed{seed}-n{n}"),
        kin: kin.clone(),
        rt: *rt,
        segs,
        s,
        seg_vmax,
        cart,
        q_deg,
        exact,
        q_start: *q_start,
    })
}

// ---------------------------------------------------------------------------------------------
// Production derivative pipeline (port of PathTopp::SmoothAndDifferentiateQ)
// ---------------------------------------------------------------------------------------------

/// Quantize like the float-based kinematics of the production code.
pub fn quantize_f32(q_deg: &[[f64; 6]], noise_deg: f64, seed: u64) -> Vec<[f64; 6]> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x9E37_79B9);
    q_deg
        .iter()
        .map(|q| {
            std::array::from_fn(|j| {
                let n = if noise_deg > 0.0 {
                    rng.random_range(-noise_deg..noise_deg)
                } else {
                    0.0
                };
                ((q[j] + n) as f32) as f64
            })
        })
        .collect()
}

pub fn user_pipeline_derivs(s: &[f64], qs: &[[f64; 6]]) -> [DMatrix<f64>; 4] {
    let n = s.len();
    let mut out = [
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
    ];
    let radius = 4usize;
    let mut sm = vec![[0.0; 6]; n];
    for k in 0..n {
        let b = k.saturating_sub(radius);
        let e = (n - 1).min(k + radius);
        for ax in 0..N_JOINTS {
            let (mut ws, mut wt) = (0.0, 0.0);
            for idx in b..=e {
                let dist = (if idx > k { idx - k } else { k - idx }) as f64;
                let w = 1.0 / (1.0 + dist);
                ws += w * qs[idx][ax];
                wt += w;
            }
            sm[k][ax] = if wt > 0.0 { ws / wt } else { qs[k][ax] };
        }
    }
    for ax in 0..N_JOINTS {
        for k in 0..n {
            out[0][(ax, k)] = sm[k][ax];
        }
    }
    if n < 2 {
        return out;
    }
    let ds = |a: usize, b: usize| (s[b] - s[a]).abs().max(1e-9);
    for ax in 0..N_JOINTS {
        out[1][(ax, 0)] = (sm[1][ax] - sm[0][ax]) / ds(0, 1);
        for k in 1..n - 1 {
            out[1][(ax, k)] = (sm[k + 1][ax] - sm[k - 1][ax]) / ds(k - 1, k + 1);
        }
        out[1][(ax, n - 1)] = (sm[n - 1][ax] - sm[n - 2][ax]) / ds(n - 2, n - 1);
    }
    if n < 3 {
        return out;
    }
    for ax in 0..N_JOINTS {
        for k in 1..n - 1 {
            let h0 = ds(k - 1, k);
            let h1 = ds(k, k + 1);
            let sp = (sm[k][ax] - sm[k - 1][ax]) / h0;
            let sn = (sm[k + 1][ax] - sm[k][ax]) / h1;
            out[2][(ax, k)] = 2.0 * (sn - sp) / (h0 + h1).max(1e-9);
        }
        out[2][(ax, 0)] = out[2][(ax, 1)];
        out[2][(ax, n - 1)] = out[2][(ax, n - 2)];
    }
    if n < 4 {
        return out;
    }
    for ax in 0..N_JOINTS {
        for k in 1..n - 1 {
            let h0 = ds(k - 1, k);
            let h1 = ds(k, k + 1);
            let sp = (out[2][(ax, k)] - out[2][(ax, k - 1)]) / h0;
            let sn = (out[2][(ax, k + 1)] - out[2][(ax, k)]) / h1;
            out[3][(ax, k)] = 2.0 * (sn - sp) / (h0 + h1).max(1e-9);
        }
        out[3][(ax, 0)] = out[3][(ax, 1)];
        out[3][(ax, n - 1)] = out[3][(ax, n - 2)];
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Local polynomial regression derivatives (prototype of the noise-robust derivative estimator)
// ---------------------------------------------------------------------------------------------

pub struct LocalPolyParams {
    pub degree: usize,
    /// Half window in path units (mm).
    pub half_window: f64,
    pub min_points: usize,
    pub max_points: usize,
}

/// Estimate q, q', q'', q''' at every station by weighted local polynomial regression on a
/// physical window. `breaks` are path positions where derivatives may jump; windows never cross
/// them.
pub fn local_poly_derivs(
    s: &[f64],
    qs: &[[f64; 6]],
    breaks: &[f64],
    p: &LocalPolyParams,
) -> [DMatrix<f64>; 4] {
    let n = s.len();
    let deg = p.degree;
    let m = deg + 1;
    let mut out = [
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
        DMatrix::<f64>::zeros(N_JOINTS, n),
    ];
    let fact = [1.0, 1.0, 2.0, 6.0];
    for k in 0..n {
        // segment limits for station k
        let lo_s = breaks.iter().cloned().filter(|b| *b <= s[k] + 1e-9).fold(f64::NEG_INFINITY, f64::max);
        let hi_s = breaks.iter().cloned().filter(|b| *b > s[k] + 1e-9).fold(f64::INFINITY, f64::min);
        let mut a = k;
        while a > 0 && s[a - 1] >= lo_s - 1e-9 && s[k] - s[a - 1] <= p.half_window && k - a < p.max_points {
            a -= 1;
        }
        let mut b = k;
        while b + 1 < n && s[b + 1] < hi_s - 1e-9 && s[b + 1] - s[k] <= p.half_window && b - k < p.max_points {
            b += 1;
        }
        // ensure enough points, extend one-sided inside the segment
        while b - a + 1 < p.min_points {
            let can_left = a > 0 && s[a - 1] >= lo_s - 1e-9;
            let can_right = b + 1 < n && s[b + 1] < hi_s - 1e-9;
            if can_left && (!can_right || s[k] - s[a - 1] <= s[b + 1] - s[k]) {
                a -= 1;
            } else if can_right {
                b += 1;
            } else {
                break;
            }
        }
        let w_eff = (s[k] - s[a]).max(s[b] - s[k]).max(1e-9) * 1.0001;
        // Gram matrix and right-hand sides in the scaled local coordinate x = (s - s_k) / w_eff
        let mut g = nalgebra::DMatrix::<f64>::zeros(m, m);
        let mut rhs = nalgebra::DMatrix::<f64>::zeros(m, N_JOINTS);
        for i in a..=b {
            let x = (s[i] - s[k]) / w_eff;
            let u = x.abs();
            let w = (1.0 - u * u * u).powi(3).max(1e-6);
            let mut pw = vec![1.0; 2 * m];
            for e in 1..2 * m {
                pw[e] = pw[e - 1] * x;
            }
            for r in 0..m {
                for c in 0..m {
                    g[(r, c)] += w * pw[r + c];
                }
                for j in 0..N_JOINTS {
                    rhs[(r, j)] += w * pw[r] * qs[i][j];
                }
            }
        }
        let sol = match g.clone().cholesky() {
            Some(ch) => ch.solve(&rhs),
            None => g.lu().solve(&rhs).unwrap_or_else(|| nalgebra::DMatrix::zeros(m, N_JOINTS)),
        };
        for j in 0..N_JOINTS {
            for o in 0..4 {
                if o < m {
                    out[o][(j, k)] = fact[o] * sol[(o, j)] / w_eff.powi(o as i32);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Constraint assembly (port of PathTopp::calculateTimingPath / calculateAndAddCartesianLimits)
// ---------------------------------------------------------------------------------------------

fn sphere_net(count: usize) -> Vec<V3> {
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden * i as f64;
            [r * phi.cos(), r * phi.sin(), z]
        })
        .collect()
}

fn covering_angle(net: &[V3]) -> f64 {
    let mut worst = 0.0_f64;
    for t in sphere_net(5000) {
        let best = net.iter().map(|u| dot3(t, *u)).fold(-1.0, f64::max);
        worst = worst.max(best.min(1.0).acos());
    }
    worst
}

pub struct RobotBundle {
    pub robot: Robot<usize>,
    pub s: Vec<f64>,
}

pub fn build_robot(case: &Case, lim: &Limits, mode: DerivMode, noise_deg: f64) -> RobotBundle {
    let n = case.n();
    let q_mats: [DMatrix<f64>; 4] = match mode {
        DerivMode::Exact => case.exact.clone(),
        DerivMode::UserPipeline => {
            let qs = quantize_f32(&case.q_deg, noise_deg, 1);
            user_pipeline_derivs(&case.s, &qs)
        }
    };
    let mut robot = Robot::with_capacity(N_JOINTS, n);
    robot.with_s(case.s.as_slice()).unwrap();
    robot
        .with_q(
            &q_mats[0].as_view(),
            &q_mats[1].as_view(),
            &q_mats[2].as_view(),
            Some(&q_mats[3].as_view()),
            0,
        )
        .unwrap();
    let vmax = vec![lim.joint_vel; N_JOINTS];
    let vmin = vec![-lim.joint_vel; N_JOINTS];
    let amax = vec![lim.joint_acc; N_JOINTS];
    let amin = vec![-lim.joint_acc; N_JOINTS];
    let jmax = vec![lim.joint_jerk * lim.jerk_safety; N_JOINTS];
    let jmin = vec![-lim.joint_jerk * lim.jerk_safety; N_JOINTS];
    robot
        .with_axial_velocity((vmax.as_slice(), n), (vmin.as_slice(), n), 0)
        .unwrap()
        .with_axial_acceleration((amax.as_slice(), n), (amin.as_slice(), n), 0)
        .unwrap()
        .with_axial_jerk((jmax.as_slice(), n), (jmin.as_slice(), n), 0)
        .unwrap();

    // Cartesian limits.
    let na = lim.accel_dirs;
    let nj = lim.jerk_dirs;
    let mut acc_a = DMatrix::<f64>::zeros(na, n);
    let mut acc_b = DMatrix::<f64>::zeros(na, n);
    let mut acc_max = DMatrix::<f64>::zeros(na, n);
    let mut jrk_a = DMatrix::<f64>::zeros(nj, n);
    let mut jrk_b = DMatrix::<f64>::zeros(nj, n);
    let mut jrk_c = DMatrix::<f64>::zeros(nj, n);
    let jrk_d = DMatrix::<f64>::zeros(nj, n);
    let mut jrk_max = DMatrix::<f64>::zeros(nj, n);
    let net = sphere_net(nj);
    let max_a_any = lim.cart_acc * (PI / na as f64).cos();
    let max_j_any = lim.cart_jerk * lim.jerk_safety * covering_angle(&net).cos();
    let mut vcap = vec![0.0; n];
    for k in 0..n {
        let x1 = case.cart[k][1];
        let x2 = case.cart[k][2];
        let x3 = case.cart[k][3];
        let x1n2 = dot3(x1, x1);
        vcap[k] = case.seg_vmax[k] * case.seg_vmax[k];
        if x1n2 < 1e-12 {
            for r in 0..na {
                acc_max[(r, k)] = f64::MAX;
            }
            for r in 0..nj {
                jrk_max[(r, k)] = f64::MAX;
            }
            continue;
        }
        vcap[k] /= x1n2;
        let e1 = unit3(x1);
        let along = dot3(x2, e1);
        let mut perp = sub3(x2, mul3(e1, along));
        if norm3(perp) < 1e-9 {
            perp = if e1[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let d = dot3(perp, e1);
            perp = sub3(perp, mul3(e1, d));
        }
        let e2 = unit3(perp);
        for r in 0..na {
            let phi = 2.0 * PI * r as f64 / na as f64;
            let u = add3(mul3(e1, phi.cos()), mul3(e2, phi.sin()));
            acc_a[(r, k)] = dot3(u, x2);
            acc_b[(r, k)] = dot3(u, x1);
            acc_max[(r, k)] = max_a_any;
        }
        for r in 0..nj {
            let u = net[r];
            jrk_a[(r, k)] = dot3(u, x3);
            jrk_b[(r, k)] = 3.0 * dot3(u, x2);
            jrk_c[(r, k)] = dot3(u, x1);
            jrk_max[(r, k)] = max_j_any;
        }
    }
    robot
        .constraints
        .with_constraint_1order(vcap.as_slice(), 0)
        .unwrap();
    robot
        .constraints
        .with_constraint_2order(
            &acc_a.as_view(),
            &acc_b.as_view(),
            &acc_max.as_view(),
            0,
            false,
        )
        .unwrap();
    robot
        .constraints
        .with_constraint_3order(
            &jrk_a.as_view(),
            &jrk_b.as_view(),
            &jrk_c.as_view(),
            &jrk_d.as_view(),
            &jrk_max.as_view(),
            0,
            false,
        )
        .unwrap();
    RobotBundle {
        robot,
        s: case.s.clone(),
    }
}

// ---------------------------------------------------------------------------------------------
// Reference solver (port of PathTopp::doCalculation)
// ---------------------------------------------------------------------------------------------

pub struct RefResult {
    pub profile: Option<Topp3Profile>,
    pub t_final: f64,
    pub t_final_topp2: f64,
    pub rounds: usize,
    pub ms_total: f64,
    pub ms_topp2: f64,
    pub ms_rounds: Vec<f64>,
    pub log: String,
}

pub struct RefOptions {
    pub max_rounds: usize,
    pub max_time_diff_stop: f64,
}

impl Default for RefOptions {
    fn default() -> Self {
        RefOptions {
            max_rounds: 10,
            max_time_diff_stop: 0.02,
        }
    }
}

pub fn solve_reference(b: &mut RobotBundle, opt: &RefOptions) -> RefResult {
    let n = b.s.len();
    let t_all = Instant::now();
    let t0 = Instant::now();
    let a2 = {
        let p = Topp2ProblemBuilder::new(&b.robot, (0, n - 1), (0.0, 0.0))
            .build()
            .unwrap();
        let o = ReachSet2OptionsBuilder::new().build().unwrap();
        topp2_ra(&p, &o).unwrap()
    };
    let (t2, _) = s_to_t_topp2(&b.s, &a2, 0.0).unwrap();
    let ms_topp2 = t0.elapsed().as_secs_f64() * 1e3;

    let options = ClarabelOptionsBuilder::new()
        .allow_almost_solved(true)
        .build()
        .unwrap();
    let mut a_lin = a2.clone();
    let mut best: Option<Topp3Profile> = None;
    let mut best_t = f64::INFINITY;
    let mut ms_rounds = Vec::new();
    let mut log = String::new();
    let mut rounds = 0;
    for round in 1..=opt.max_rounds {
        let tr = Instant::now();
        let res = (|| -> Result<(Topp3Profile, f64, bool), String> {
            let problem = Topp3ProblemBuilder::new(&mut b.robot, 0, &a_lin, (0.0, 0.0), (0.0, 0.0))
                .build_with_linearization()
                .map_err(|e| e.to_string())?;
            let mut prof = topp3_socp(&problem, &options).map_err(|e| e.to_string())?;
            let _ = force_positive_a(prof.as_parts_mut(), &b.s, 0.0);
            let ex = b
                .robot
                .constraints
                .exceed_topp3(0, &prof.a, &prof.b, prof.num_stationary);
            let exceeded = ex.0 > 0.0 || ex.1 > 0.0 || ex.2 > 0.0;
            let (tf, _) = s_to_t_topp3(&b.s, prof.as_parts(), 0.0).map_err(|e| e.to_string())?;
            Ok((prof, tf, exceeded))
        })();
        let ms = tr.elapsed().as_secs_f64() * 1e3;
        ms_rounds.push(ms);
        rounds = round;
        match res {
            Ok((prof, tf, exceeded)) => {
                log.push_str(&format!(
                    "round {round}: t={tf:.4} exceeded={exceeded} ms={ms:.1}\n"
                ));
                if !tf.is_finite() || exceeded {
                    break;
                }
                a_lin = prof.a.clone();
                let mut done = false;
                if tf < best_t {
                    if best_t - tf < opt.max_time_diff_stop {
                        done = true;
                    }
                    best_t = tf;
                    best = Some(prof);
                } else {
                    done = true;
                }
                let near = (tf - t2) <= (0.05_f64).max(0.05 * t2);
                if near || done {
                    break;
                }
            }
            Err(e) => {
                log.push_str(&format!("round {round}: failed {e}\n"));
                break;
            }
        }
    }
    RefResult {
        profile: best,
        t_final: best_t,
        t_final_topp2: t2,
        rounds,
        ms_total: t_all.elapsed().as_secs_f64() * 1e3,
        ms_topp2,
        ms_rounds,
        log,
    }
}

// ---------------------------------------------------------------------------------------------
// Fast solver run
// ---------------------------------------------------------------------------------------------

pub struct FastRun {
    pub profile: Option<Topp3Profile>,
    pub error: Option<String>,
    pub t_final: f64,
    pub ms_total: f64,
    pub ms_topp2: f64,
    pub ms_fast: f64,
    pub round_times: Vec<f64>,
    pub exceed: (f64, f64, f64),
    pub ws_rows: (usize, usize),
    pub timing: Option<copp::solver::topp3_fast::Topp3FastTiming>,
    pub status_degraded: bool,
    pub passes: usize,
}

pub fn solve_fast(
    b: &RobotBundle,
    opts: &copp::solver::topp3_fast::Topp3FastOptions,
    use_ra: bool,
) -> FastRun {
    let n = b.s.len();
    let t_all = Instant::now();
    let a2 = if use_ra {
        let p = Topp2ProblemBuilder::new(&b.robot, (0, n - 1), (0.0, 0.0))
            .build()
            .unwrap();
        let o = ReachSet2OptionsBuilder::new().build().unwrap();
        Some(topp2_ra(&p, &o).unwrap())
    } else {
        None
    };
    let ms_topp2 = t_all.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let res = copp::solver::topp3_fast::topp3_fast(
        &b.robot.constraints,
        0,
        n,
        a2.as_deref(),
        (0.0, 0.0),
        (0.0, 0.0),
        opts,
    );
    let ms_fast = t1.elapsed().as_secs_f64() * 1e3;
    match res {
        Ok(r) => {
            let exceed = b
                .robot
                .constraints
                .exceed_topp3(0, &r.profile.a, &r.profile.b, r.profile.num_stationary);
            let tf = s_to_t_topp3(&b.s, r.profile.as_parts(), 0.0)
                .map(|v| v.0)
                .unwrap_or(f64::NAN);
            FastRun {
                profile: Some(r.profile),
                error: None,
                t_final: tf,
                ms_total: t_all.elapsed().as_secs_f64() * 1e3,
                ms_topp2,
                ms_fast,
                round_times: r.round_times,
                exceed,
                ws_rows: r.working_set_rows,
                timing: Some(r.timing),
                status_degraded: r.status == copp::solver::topp3_fast::Topp3FastStatus::Degraded,
                passes: r.passes,
            }
        }
        Err(e) => FastRun {
            profile: None,
            error: Some(e.to_string()),
            t_final: f64::NAN,
            ms_total: t_all.elapsed().as_secs_f64() * 1e3,
            ms_topp2,
            ms_fast,
            round_times: vec![],
            exceed: (f64::NAN, f64::NAN, f64::NAN),
            ws_rows: (0, 0),
            timing: None,
            status_degraded: false,
            passes: 0,
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Time-grid check (port of PathTopp::checkResult, on exact IK values)
// ---------------------------------------------------------------------------------------------

fn diff1(v: &[f64], h: f64) -> Vec<f64> {
    let n = v.len();
    let mut d = vec![0.0; n];
    if n < 5 {
        return d;
    }
    let k = 1.0 / (12.0 * h);
    for i in 2..n - 2 {
        d[i] = (v[i - 2] - 8.0 * v[i - 1] + 8.0 * v[i + 1] - v[i + 2]) * k;
    }
    d[0] = d[2];
    d[1] = d[2];
    d[n - 2] = d[n - 3];
    d[n - 1] = d[n - 3];
    d
}

fn diff2(v: &[f64], h: f64) -> Vec<f64> {
    let n = v.len();
    let mut d = vec![0.0; n];
    if n < 5 {
        return d;
    }
    let k = 1.0 / (12.0 * h * h);
    for i in 2..n - 2 {
        d[i] = (-v[i - 2] + 16.0 * v[i - 1] - 30.0 * v[i] + 16.0 * v[i + 1] - v[i + 2]) * k;
    }
    d[0] = d[2];
    d[1] = d[2];
    d[n - 2] = d[n - 3];
    d[n - 1] = d[n - 3];
    d
}

fn diff3(v: &[f64], h: f64) -> Vec<f64> {
    let n = v.len();
    let mut d = vec![0.0; n];
    if n < 5 {
        return d;
    }
    let k = 1.0 / (2.0 * h * h * h);
    for i in 2..n - 2 {
        d[i] = (v[i - 2] - 2.0 * v[i - 1] + 2.0 * v[i + 1] - v[i + 2]) * k;
    }
    d[0] = d[2];
    d[1] = d[2];
    d[n - 2] = d[n - 3];
    d[n - 1] = d[n - 3];
    d
}

/// Maximum utilisation (value / limit, jerk limits including the safety factor) on the time grid.
#[derive(Clone, Debug, Default)]
pub struct CheckReport {
    pub joint_vel: f64,
    pub joint_acc: f64,
    pub joint_jerk: f64,
    /// Path position `s`, joint and time-grid sample of the worst joint jerk.
    pub joint_jerk_at: (f64, usize, usize),
    pub joint_vel_at: (f64, usize, usize),
    pub cart_vel: f64,
    pub cart_acc: f64,
    pub cart_jerk: f64,
}

impl CheckReport {
    pub fn worst(&self) -> f64 {
        [
            self.joint_vel,
            self.joint_acc,
            self.joint_jerk,
            self.cart_vel,
            self.cart_acc,
            self.cart_jerk,
        ]
        .into_iter()
        .fold(0.0, f64::max)
    }
}

/// Sample `s(t)` of a TOPP3 profile on a uniform time grid.
pub fn sample_s_t(s: &[f64], profile: &Topp3Profile, dt: f64) -> (f64, Vec<f64>) {
    let (t_final, t_s) = s_to_t_topp3(s, profile.as_parts(), 0.0).unwrap();
    let s_t = t_to_s_topp3(
        s,
        profile.as_parts(),
        &t_s,
        InterpolationMode::UniformTimeGrid(0.0, dt, false),
    )
    .unwrap();
    (t_final, s_t)
}

pub fn check_time_grid(case: &Case, lim: &Limits, s_t: &[f64], dt: f64) -> CheckReport {
    let m = s_t.len();
    let mut q: Vec<Vec<f64>> = vec![Vec::with_capacity(m); N_JOINTS];
    let (mut x, mut y, mut z) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    let mut seed = case.q_start;
    for (k, &sk) in s_t.iter().enumerate() {
        let xd = eval_path(&case.segs, sk);
        let qk = case.kin.ik(&xd[0], &case.rt, &seed).unwrap_or(seed);
        seed = qk;
        for j in 0..N_JOINTS {
            q[j].push(qk[j] * DEG);
        }
        x[k] = xd[0][0];
        y[k] = xd[0][1];
        z[k] = xd[0][2];
    }
    let mut rep = CheckReport::default();
    for j in 0..N_JOINTS {
        let v = diff1(&q[j], dt);
        let a = diff2(&q[j], dt);
        let jk = diff3(&q[j], dt);
        for k in 0..m {
            let vu = v[k].abs() / lim.joint_vel;
            if vu > rep.joint_vel {
                rep.joint_vel = vu;
                rep.joint_vel_at = (s_t[k], j, k);
            }
            rep.joint_acc = rep.joint_acc.max(a[k].abs() / lim.joint_acc);
            let ju = jk[k].abs() / (lim.joint_jerk * lim.jerk_safety);
            if ju > rep.joint_jerk {
                rep.joint_jerk = ju;
                rep.joint_jerk_at = (s_t[k], j, k);
            }
        }
    }
    let (vx, vy, vz) = (diff1(&x, dt), diff1(&y, dt), diff1(&z, dt));
    let (ax, ay, az) = (diff2(&x, dt), diff2(&y, dt), diff2(&z, dt));
    let (jx, jy, jz) = (diff3(&x, dt), diff3(&y, dt), diff3(&z, dt));
    for k in 0..m {
        rep.cart_vel = rep
            .cart_vel
            .max((vx[k] * vx[k] + vy[k] * vy[k] + vz[k] * vz[k]).sqrt() / lim.cart_vel);
        rep.cart_acc = rep
            .cart_acc
            .max((ax[k] * ax[k] + ay[k] * ay[k] + az[k] * az[k]).sqrt() / lim.cart_acc);
        rep.cart_jerk = rep.cart_jerk.max(
            (jx[k] * jx[k] + jy[k] * jy[k] + jz[k] * jz[k]).sqrt()
                / (lim.cart_jerk * lim.jerk_safety),
        );
    }
    rep
}

pub fn mean_std(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64;
    (m, var.sqrt())
}
