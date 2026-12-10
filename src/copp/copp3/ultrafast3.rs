//! Ultrafast third-order time-optimal path parameterization (TOPP3) without a conic solver.
//!
//! # Idea
//! On every ordinary interval the profile `a(s) = s_dot^2` is a quadratic in `s` (constant
//! `c = db/ds`), and it is `C^1` across the stations. Such a profile is a quadratic B-spline, and
//! its B-spline coefficients `m[j]` (the middle Bezier value of interval `j`,
//! `m[j] = a[j] + ds[j] * b[j]`) are *free* variables: the dynamic equalities
//! `a[k+1] = a[k] + (b[k] + b[k+1]) * ds[k]` hold for every choice of `m`. In these coordinates
//! each first-, second- and third-order row touches at most three neighbouring coefficients, so
//! the Newton system of an interior-point method is pentadiagonal and is solved in `O(n)` with a
//! handful of flops per station.
//!
//! The solver is a primal-dual interior-point method with Mehrotra's predictor-corrector:
//!
//! - **Always feasible.** It starts from a strictly feasible profile (a smoothed, scaled-down
//!   second-order profile) and keeps every iterate strictly inside all limits, so it can stop at
//!   any time and the delivered profile satisfies every row at every station.
//! - **No fixed linearization.** The nonlinear third-order row
//!   `sqrt(a) * (g_a a + g_b b + g_c c + g_d) <= g_max` is used as
//!   `g_a a + g_b b + g_c c + g_d <= g_max / sqrt(a)` and re-linearized at the current iterate in
//!   every iteration. The tangent of `1 / sqrt(a)` lies below the function, so each step stays
//!   feasible for the nonlinear row and the method converges to a stationary point of the
//!   nonlinear problem instead of the optimum of one linearization.
//! - **Same model.** Stations, stationary boundary blocks, rows and time objective mirror
//!   [`topp3_socp`](crate::solver::topp3_socp::topp3_socp), so the delivered
//!   [`Topp3Profile`] works with `s_to_t_topp3`, `t_to_s_topp3` and `Constraints::exceed_topp3`.
//!
//! # Scope
//! Rest-to-rest motion (`a = b = 0` at both ends) with at least one stationary interval per end.

// `!(x > 0.0)` is used on purpose: it also rejects NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

use crate::copp::constraints::Constraints;
use crate::copp::copp3::Topp3Profile;
use crate::diag::CoppError;

const NAME: &str = "topp3_ultrafast";

/// Options of [`topp3_ultrafast`].
#[derive(Clone, Debug)]
pub struct Topp3UltrafastOptions {
    /// Maximum number of interior-point iterations. With `0` the feasible starting profile is
    /// returned unchanged.
    pub max_iter: usize,
    /// Relative optimality tolerance: the iteration stops once the complementarity gap is below
    /// this fraction of the traversal time. The profile is feasible at every iteration, so a
    /// looser value only costs traversal time, never limit compliance.
    pub tol_rel: f64,
    /// Stationary intervals at the start and at the end of the window (each at least 1).
    pub num_stationary: (usize, usize),
    /// Fraction of the distance to the nearest limit a step may cover (`0 < value < 1`).
    pub step_fraction: f64,
    /// Complementarity gap of the starting point relative to its traversal time.
    pub gap_start: f64,
    /// Lower bound of the centering parameter. The predictor is too optimistic while the profile
    /// is still far from the optimum, and a floor keeps the iterates away from the limits.
    pub centering_min: f64,
    /// Use the baseline kernels even where wider registers are available. Both run the same
    /// operations in the same order and give identical results; this only exists for testing.
    pub portable_kernels: bool,
}

impl Default for Topp3UltrafastOptions {
    fn default() -> Self {
        Self {
            max_iter: 60,
            tol_rel: 1e-4,
            num_stationary: (1, 1),
            step_fraction: 0.99,
            gap_start: 10.0,
            centering_min: 0.3,
            portable_kernels: false,
        }
    }
}

/// Outcome of [`topp3_ultrafast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topp3UltrafastStatus {
    /// The optimality tolerance was reached.
    Converged,
    /// The iteration limit was reached first; the profile is feasible but may be slower than
    /// the optimum.
    MaxIterations,
}

/// Result of [`topp3_ultrafast`].
#[derive(Clone, Debug)]
pub struct Topp3UltrafastResult {
    /// Feasible third-order profile.
    pub profile: Topp3Profile,
    /// Traversal time of the discrete model (the solver's objective).
    pub time: f64,
    /// Interior-point iterations that were run.
    pub iterations: usize,
    /// Final complementarity gap relative to the traversal time.
    pub gap_rel: f64,
    /// Outcome.
    pub status: Topp3UltrafastStatus,
}

/// Row family of one slot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `l . x <= rhs`.
    Linear,
    /// Third-order row of station `j` using `c` of interval `j`.
    JerkFwd,
    /// Third-order row of station `j + 1` using `c` of interval `j`.
    JerkBwd,
}

/// One row per window base `j`, acting on `(x[j], x[j+1], x[j+2])`.
///
/// A linear row reads `f = rhs - l . x - cst > 0`, a third-order row
/// `f = rhs - sqrt(a) * (l . x + cst) > 0` with the `a` of the row's station. Bases without a row
/// hold the neutral row `l = 0, rhs = 1, cst = 0` (`f = 1`).
struct Slot {
    kind: Kind,
    l0: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    rhs: Vec<f64>,
    cst: Vec<f64>,
    lam: Vec<f64>,
    inv: Vec<f64>,
    /// Weight of the station gradient in a third-order row's gradient.
    wg: Vec<f64>,
    u: Vec<f64>,
    dlam: Vec<f64>,
}

impl Slot {
    fn new(kind: Kind, len: usize) -> Self {
        Slot {
            kind,
            l0: vec![0.0; len],
            l1: vec![0.0; len],
            l2: vec![0.0; len],
            rhs: vec![1.0; len],
            cst: vec![0.0; len],
            lam: vec![0.0; len],
            inv: vec![1.0; len],
            wg: vec![0.0; len],
            u: vec![0.0; len],
            dlam: vec![0.0; len],
        }
    }
}

/// Station geometry and per-iteration station values (all padded to `m + 2`).
struct Stations {
    /// `a[t] = al[t] * x[t] + ar[t] * x[t+1]`.
    al: Vec<f64>,
    ar: Vec<f64>,
    /// Objective weights.
    w: Vec<f64>,
    /// `1 / sqrt(a[t])` and `sqrt(a[t])`.
    r: Vec<f64>,
    sq: Vec<f64>,
    /// Relative change `da[t] / a[t]` along the current direction.
    e: Vec<f64>,
}

/// Band accumulators indexed by window base.
struct Accum {
    p00: Vec<f64>,
    p11: Vec<f64>,
    p22: Vec<f64>,
    p01: Vec<f64>,
    p12: Vec<f64>,
    p02: Vec<f64>,
    /// `sum inv * g`.
    v0: Vec<f64>,
    v1: Vec<f64>,
    v2: Vec<f64>,
    /// `sum u * g`.
    c0: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
}

impl Accum {
    fn new(len: usize) -> Self {
        let z = || vec![0.0; len];
        Accum {
            p00: z(),
            p11: z(),
            p22: z(),
            p01: z(),
            p12: z(),
            p02: z(),
            v0: z(),
            v1: z(),
            v2: z(),
            c0: z(),
            c1: z(),
            c2: z(),
        }
    }

    fn clear(&mut self) {
        for v in [
            &mut self.p00,
            &mut self.p11,
            &mut self.p22,
            &mut self.p01,
            &mut self.p12,
            &mut self.p02,
            &mut self.v0,
            &mut self.v1,
            &mut self.v2,
            &mut self.c0,
            &mut self.c1,
            &mut self.c2,
        ] {
            v.fill(0.0);
        }
    }
}

/// Min/max of the step ratios and the sums Mehrotra's centering needs.
#[derive(Clone, Copy)]
struct Ratios {
    /// Largest `g . dx / f` (primal step bound).
    primal: f64,
    /// Largest `-dlam / lam` (dual step bound).
    dual: f64,
    /// `sum lam * (g . dx)`.
    s1: f64,
    /// `sum lam * (g . dx) * (1 - rho)`.
    s2: f64,
}

impl Ratios {
    fn new() -> Self {
        Ratios {
            primal: 0.0,
            dual: 0.0,
            s1: 0.0,
            s2: 0.0,
        }
    }
}

/// Station offset of a slot's third-order rows and whether the rows are nonlinear.
#[inline(always)]
fn kind_offset(kind: Kind) -> (usize, bool) {
    match kind {
        Kind::Linear => (0, false),
        Kind::JerkFwd => (0, true),
        Kind::JerkBwd => (1, true),
    }
}

/// Gradient `g = -grad f` of one row on its window.
macro_rules! row_gradient {
    ($nonlinear:expr, $bwd:expr, $l0:expr, $l1:expr, $l2:expr, $sq:expr, $wg:expr, $al:expr, $ar:expr) => {{
        if $nonlinear {
            if $bwd {
                ($sq * $l0, $sq * $l1 + $wg * $al, $sq * $l2 + $wg * $ar)
            } else {
                ($sq * $l0 + $wg * $al, $sq * $l1 + $wg * $ar, $sq * $l2)
            }
        } else {
            ($l0, $l1, $l2)
        }
    }};
}

/// Sum with four independent partial sums (vectorizable without reassociation).
#[inline(always)]
fn sum4(v: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 4];
    let chunks = v.chunks_exact(4);
    let rest = chunks.remainder();
    for c in chunks {
        for k in 0..4 {
            acc[k] += c[k];
        }
    }
    let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &x in rest {
        total += x;
    }
    total
}

/// Maximum with four independent partial maxima.
#[inline(always)]
fn max4(v: &[f64]) -> f64 {
    let mut acc = [f64::NEG_INFINITY; 4];
    let chunks = v.chunks_exact(4);
    let rest = chunks.remainder();
    for c in chunks {
        for k in 0..4 {
            acc[k] = if c[k] > acc[k] { c[k] } else { acc[k] };
        }
    }
    let mut total = f64::NEG_INFINITY;
    for &x in acc.iter().chain(rest) {
        total = if x > total { x } else { total };
    }
    total
}

/// Minimum with four independent partial minima.
#[inline(always)]
fn min4(v: &[f64]) -> f64 {
    let mut acc = [f64::INFINITY; 4];
    let chunks = v.chunks_exact(4);
    let rest = chunks.remainder();
    for c in chunks {
        for k in 0..4 {
            acc[k] = if c[k] < acc[k] { c[k] } else { acc[k] };
        }
    }
    let mut total = f64::INFINITY;
    for &x in acc.iter().chain(rest) {
        total = if x < total { x } else { total };
    }
    total
}

/// Loop bodies of the three row passes. Every array is a separate argument so that the
/// compiler knows they do not overlap and can vectorize the loops.
macro_rules! row_kernels {
    ($assemble:ident, $predict:ident, $correct:ident $(, $feature:literal)?) => {
        /// Assembly: applies the pending dual step, evaluates slacks and gradients and
        /// accumulates the scaled outer products. `prod` receives `lam * f`.
        $(#[target_feature(enable = $feature)])?
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn $assemble<const NL: bool, const BWD: bool>(
            x0: &[f64], x1: &[f64], x2: &[f64],
            l0: &[f64], l1: &[f64], l2: &[f64],
            rhs: &[f64], cst: &[f64],
            r: &[f64], sq: &[f64], al: &[f64], ar: &[f64],
            dlam: &[f64], alpha_d: f64,
            lam: &mut [f64], inv: &mut [f64], wg: &mut [f64], prod: &mut [f64],
            p00: &mut [f64], p11: &mut [f64], p22: &mut [f64],
            p01: &mut [f64], p12: &mut [f64], p02: &mut [f64],
            v0: &mut [f64], v1: &mut [f64], v2: &mut [f64],
        ) {
            let n = l0.len();
            let (x0, x1, x2) = (&x0[..n], &x1[..n], &x2[..n]);
            let (l1, l2, rhs, cst) = (&l1[..n], &l2[..n], &rhs[..n], &cst[..n]);
            let (r, sq, al, ar, dlam) = (&r[..n], &sq[..n], &al[..n], &ar[..n], &dlam[..n]);
            let (lam, inv, wg, prod) =
                (&mut lam[..n], &mut inv[..n], &mut wg[..n], &mut prod[..n]);
            let (p00, p11, p22) = (&mut p00[..n], &mut p11[..n], &mut p22[..n]);
            let (p01, p12, p02) = (&mut p01[..n], &mut p12[..n], &mut p02[..n]);
            let (v0, v1, v2) = (&mut v0[..n], &mut v1[..n], &mut v2[..n]);
            for j in 0..n {
                let lin = l0[j] * x0[j] + l1[j] * x1[j] + l2[j] * x2[j] + cst[j];
                let (f, w) = if NL {
                    (rhs[j] - sq[j] * lin, 0.5 * r[j] * lin)
                } else {
                    (rhs[j] - lin, 0.0)
                };
                wg[j] = w;
                let (g0, g1, g2) =
                    row_gradient!(NL, BWD, l0[j], l1[j], l2[j], sq[j], w, al[j], ar[j]);
                let lm = lam[j] + alpha_d * dlam[j];
                lam[j] = lm;
                let iv = 1.0 / f;
                inv[j] = iv;
                prod[j] = lm * f;
                let d = lm * iv;
                let (d0, d1, d2) = (d * g0, d * g1, d * g2);
                p00[j] += d0 * g0;
                p11[j] += d1 * g1;
                p22[j] += d2 * g2;
                p01[j] += d0 * g1;
                p12[j] += d1 * g2;
                p02[j] += d0 * g2;
                v0[j] += iv * g0;
                v1[j] += iv * g1;
                v2[j] += iv * g2;
            }
        }

        /// Predictor: `rhos` receives `g . dx / f`, `lgs` receives `lam * (g . dx)`, and the
        /// second-order correction terms are accumulated.
        $(#[target_feature(enable = $feature)])?
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn $predict<const NL: bool, const BWD: bool>(
            x0: &[f64], x1: &[f64], x2: &[f64],
            l0: &[f64], l1: &[f64], l2: &[f64],
            sq: &[f64], al: &[f64], ar: &[f64],
            lam: &[f64], inv: &[f64], wg: &[f64],
            u: &mut [f64], rhos: &mut [f64], lgs: &mut [f64],
            c0: &mut [f64], c1: &mut [f64], c2: &mut [f64],
        ) {
            let n = l0.len();
            let (x0, x1, x2) = (&x0[..n], &x1[..n], &x2[..n]);
            let (l1, l2, sq, al, ar) = (&l1[..n], &l2[..n], &sq[..n], &al[..n], &ar[..n]);
            let (lam, inv, wg) = (&lam[..n], &inv[..n], &wg[..n]);
            let (u, rhos, lgs) = (&mut u[..n], &mut rhos[..n], &mut lgs[..n]);
            let (c0, c1, c2) = (&mut c0[..n], &mut c1[..n], &mut c2[..n]);
            for j in 0..n {
                let (g0, g1, g2) =
                    row_gradient!(NL, BWD, l0[j], l1[j], l2[j], sq[j], wg[j], al[j], ar[j]);
                let gd = g0 * x0[j] + g1 * x1[j] + g2 * x2[j];
                let rho = gd * inv[j];
                rhos[j] = rho;
                lgs[j] = lam[j] * gd;
                let uj = lam[j] * rho * (1.0 - rho);
                u[j] = uj;
                c0[j] += uj * g0;
                c1[j] += uj * g1;
                c2[j] += uj * g2;
            }
        }

        /// Corrector: dual direction, `rhos` receives the primal and `duals` the dual step
        /// ratio of every row.
        $(#[target_feature(enable = $feature)])?
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn $correct<const NL: bool, const BWD: bool>(
            x0: &[f64], x1: &[f64], x2: &[f64],
            l0: &[f64], l1: &[f64], l2: &[f64],
            sq: &[f64], al: &[f64], ar: &[f64], e: &[f64],
            lam: &[f64], inv: &[f64], wg: &[f64], u: &[f64], sigma_mu: f64,
            dlam: &mut [f64], rhos: &mut [f64], duals: &mut [f64],
        ) {
            let n = l0.len();
            let (x0, x1, x2) = (&x0[..n], &x1[..n], &x2[..n]);
            let (l1, l2, sq, al, ar, e) =
                (&l1[..n], &l2[..n], &sq[..n], &al[..n], &ar[..n], &e[..n]);
            let (lam, inv, wg, u) = (&lam[..n], &inv[..n], &wg[..n], &u[..n]);
            let (dlam, rhos, duals) = (&mut dlam[..n], &mut rhos[..n], &mut duals[..n]);
            for j in 0..n {
                let (g0, g1, g2) =
                    row_gradient!(NL, BWD, l0[j], l1[j], l2[j], sq[j], wg[j], al[j], ar[j]);
                let gd = g0 * x0[j] + g1 * x1[j] + g2 * x2[j];
                let rho = gd * inv[j];
                let dl = sigma_mu * inv[j] - u[j] - lam[j] + lam[j] * rho;
                dlam[j] = dl;
                // A third-order row is safe while its `1 / sqrt(a)` form stays positive.
                let safe = if NL { rho + 0.5 * e[j] } else { rho };
                rhos[j] = if safe > rho { safe } else { rho };
                duals[j] = -dl / lam[j];
            }
        }
    };
}

row_kernels!(assemble_base, predict_base, correct_base);
#[cfg(target_arch = "x86_64")]
row_kernels!(assemble_avx2, predict_avx2, correct_avx2, "avx2");

/// Whether the wide kernels can be used on this machine. They run the same operations in the
/// same order on wider registers, so the result does not depend on the choice.
fn use_wide_kernels() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Call a row kernel for the slot's kind, on the wide or the base instruction set.
macro_rules! dispatch {
    ($wide:expr, $kind:expr, $base:ident, $avx2:ident, ($($arg:expr),* $(,)?)) => {{
        macro_rules! call {
            ($nl:literal, $bwd:literal) => {{
                #[cfg(target_arch = "x86_64")]
                if $wide {
                    // SAFETY: `wide` is only set after AVX2 was detected at run time.
                    unsafe { $avx2::<$nl, $bwd>($($arg),*) }
                } else {
                    $base::<$nl, $bwd>($($arg),*)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = $wide;
                    $base::<$nl, $bwd>($($arg),*)
                }
            }};
        }
        match $kind {
            Kind::Linear => call!(false, false),
            Kind::JerkFwd => call!(true, false),
            Kind::JerkBwd => call!(true, true),
        }
    }};
}

/// Scratch arrays of the row passes.
struct Scratch {
    t0: Vec<f64>,
    t1: Vec<f64>,
}

/// Assembly pass over all slots. Returns `(sum lam * f, min lam * f)`.
fn pass_assemble(
    wide: bool,
    slots: &mut [Slot],
    x: &[f64],
    st: &Stations,
    acc: &mut Accum,
    sc: &mut Scratch,
    alpha_d: f64,
) -> (f64, f64) {
    let (mut gap, mut pmin) = (0.0, f64::INFINITY);
    for slot in slots.iter_mut() {
        let n = slot.l0.len();
        let off = kind_offset(slot.kind).0;
        dispatch!(
            wide,
            slot.kind,
            assemble_base,
            assemble_avx2,
            (
                &x[..n],
                &x[1..n + 1],
                &x[2..n + 2],
                &slot.l0,
                &slot.l1,
                &slot.l2,
                &slot.rhs,
                &slot.cst,
                &st.r[off..],
                &st.sq[off..],
                &st.al[off..],
                &st.ar[off..],
                &slot.dlam,
                alpha_d,
                &mut slot.lam,
                &mut slot.inv,
                &mut slot.wg,
                &mut sc.t0,
                &mut acc.p00,
                &mut acc.p11,
                &mut acc.p22,
                &mut acc.p01,
                &mut acc.p12,
                &mut acc.p02,
                &mut acc.v0,
                &mut acc.v1,
                &mut acc.v2,
            )
        );
        gap += sum4(&sc.t0[..n]);
        pmin = pmin.min(min4(&sc.t0[..n]));
    }
    (gap, pmin)
}

/// Predictor pass over all slots.
fn pass_predict(
    wide: bool,
    slots: &mut [Slot],
    dx: &[f64],
    st: &Stations,
    acc: &mut Accum,
    sc: &mut Scratch,
    rt: &mut Ratios,
) {
    for slot in slots.iter_mut() {
        let n = slot.l0.len();
        let (off, nonlinear) = kind_offset(slot.kind);
        dispatch!(
            wide,
            slot.kind,
            predict_base,
            predict_avx2,
            (
                &dx[..n],
                &dx[1..n + 1],
                &dx[2..n + 2],
                &slot.l0,
                &slot.l1,
                &slot.l2,
                &st.sq[off..],
                &st.al[off..],
                &st.ar[off..],
                &slot.lam,
                &slot.inv,
                &slot.wg,
                &mut slot.u,
                &mut sc.t0,
                &mut sc.t1,
                &mut acc.c0,
                &mut acc.c1,
                &mut acc.c2,
            )
        );
        let (rhos, lgs) = (&mut sc.t0[..n], &mut sc.t1[..n]);
        rt.s1 += sum4(lgs);
        rt.dual = rt.dual.max(1.0 - min4(rhos));
        rt.primal = rt.primal.max(max4(rhos));
        for j in 0..n {
            lgs[j] *= 1.0 - rhos[j];
        }
        rt.s2 += sum4(lgs);
        if nonlinear {
            // The row is safe while its `1 / sqrt(a)` form stays positive along the step.
            let e = &st.e[off..off + n];
            for j in 0..n {
                rhos[j] += 0.5 * e[j];
            }
            rt.primal = rt.primal.max(max4(rhos));
        }
    }
}

/// Corrector pass over all slots.
fn pass_correct(
    wide: bool,
    slots: &mut [Slot],
    dx: &[f64],
    st: &Stations,
    sc: &mut Scratch,
    sigma_mu: f64,
    rt: &mut Ratios,
) {
    for slot in slots.iter_mut() {
        let n = slot.l0.len();
        let off = kind_offset(slot.kind).0;
        dispatch!(
            wide,
            slot.kind,
            correct_base,
            correct_avx2,
            (
                &dx[..n],
                &dx[1..n + 1],
                &dx[2..n + 2],
                &slot.l0,
                &slot.l1,
                &slot.l2,
                &st.sq[off..],
                &st.al[off..],
                &st.ar[off..],
                &st.e[off..],
                &slot.lam,
                &slot.inv,
                &slot.wg,
                &slot.u,
                sigma_mu,
                &mut slot.dlam,
                &mut sc.t0,
                &mut sc.t1,
            )
        );
        rt.primal = rt.primal.max(max4(&sc.t0[..n]));
        rt.dual = rt.dual.max(max4(&sc.t1[..n]));
    }
}

/// Smallest positive root of `k x^3 + d x - m` for `m >= 0` (`inf` if there is none).
fn smallest_cubic_root(k: f64, d: f64, m: f64) -> f64 {
    let h = |x: f64| k * x * x * x + d * x - m;
    let hi = if k > 0.0 {
        (m / k).cbrt() + (d.abs() / k).sqrt()
    } else if d > 0.0 {
        if k == 0.0 {
            return m / d;
        }
        // Rises to a maximum at `xm` and falls afterwards.
        let xm = (d / (-3.0 * k)).sqrt();
        if h(xm) < 0.0 {
            return f64::INFINITY;
        }
        xm
    } else {
        return f64::INFINITY;
    };
    let (mut lo, mut hi) = (0.0_f64, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if h(mid) <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Upper bound of the block-edge `a` of a stationary boundary block.
///
/// Inside the block the profile follows the constant-path-jerk law
/// `a(d) = A (d / D)^(4/3)`, `b = a / (1.5 d)`, `c = a / (4.5 d^2)` with the signed distance `d`
/// to the resting end, so every row of the block's stations bounds the single value `A`.
fn stationary_bound(
    cons: &Constraints,
    idx_rest: usize,
    idx_edge: usize,
) -> Result<f64, CoppError> {
    let s_rest = cons.s_unchecked(idx_rest);
    let dist = cons.s_unchecked(idx_edge) - s_rest;
    let mut bound = f64::INFINITY;
    let infeasible = |what: &str| {
        Err(CoppError::Infeasible(
            NAME.into(),
            format!("a {what} row excludes the resting state at a stationary boundary"),
        ))
    };
    // Resting end itself: sqrt(a) * c = A^(3/2) / (4.5 D^2) is all that survives.
    {
        let (_, _, jc, _, jmax) = cons.jerk_constraints_unchecked(idx_rest);
        for (&c, &m) in jc.iter().zip(jmax.iter()) {
            if !m.is_finite() {
                continue;
            }
            if m < 0.0 {
                return infeasible("third-order");
            }
            let k = c / (4.5 * dist * dist);
            if k > 0.0 {
                let x = (m / k).cbrt();
                bound = bound.min(x * x);
            }
        }
    }
    let (lo, hi) = if idx_rest < idx_edge {
        (idx_rest + 1, idx_edge)
    } else {
        (idx_edge, idx_rest - 1)
    };
    for i in lo..=hi {
        let d = cons.s_unchecked(i) - s_rest;
        let mut alpha = d / dist;
        alpha *= alpha.cbrt();
        let amax = cons.amax_unchecked(i);
        if amax.is_finite() {
            if amax < 0.0 {
                return infeasible("first-order");
            }
            bound = bound.min(amax / alpha);
        }
        let (aa, ab, am) = cons.acc_constraints_unchecked(i);
        for ((&ca, &cb), &m) in aa.iter().zip(ab.iter()).zip(am.iter()) {
            if !m.is_finite() {
                continue;
            }
            if m < 0.0 {
                return infeasible("second-order");
            }
            let coef = (ca + cb / (1.5 * d)) * alpha;
            if coef > 0.0 {
                bound = bound.min(m / coef);
            }
        }
        let (ja, jb, jc, jd, jm) = cons.jerk_constraints_unchecked(i);
        for ((((&ca, &cb), &cc), &cd), &m) in ja
            .iter()
            .zip(jb.iter())
            .zip(jc.iter())
            .zip(jd.iter())
            .zip(jm.iter())
        {
            if !m.is_finite() {
                continue;
            }
            if m < 0.0 {
                return infeasible("third-order");
            }
            // sqrt(a_i) * (k a_i + d) <= m with a_i = alpha * A.
            let k = ca + cb / (1.5 * d) + cc / (4.5 * d * d);
            let x = if cd == 0.0 {
                if k > 0.0 {
                    (m / k).cbrt()
                } else {
                    f64::INFINITY
                }
            } else {
                smallest_cubic_root(k, cd, m)
            };
            bound = bound.min(x * x / alpha);
        }
    }
    Ok(bound)
}

/// Two passes of a centered moving average with half width `hw` (zero padded).
fn smooth(values: &[f64], hw: usize) -> Vec<f64> {
    if hw == 0 {
        return values.to_vec();
    }
    let n = values.len();
    let mut cur = values.to_vec();
    let mut prefix = vec![0.0; n + 1];
    for _ in 0..2 {
        for i in 0..n {
            prefix[i + 1] = prefix[i] + cur[i];
        }
        let scale = 1.0 / (2 * hw + 1) as f64;
        for (i, c) in cur.iter_mut().enumerate() {
            let lo = i.saturating_sub(hw);
            let hi = (i + hw + 1).min(n);
            *c = (prefix[hi] - prefix[lo]) * scale;
        }
    }
    cur
}

/// Solve the symmetric positive definite pentadiagonal system on indices `1..=m`.
///
/// `d0[i]`, `d1[i]`, `d2[i]` hold the entries `(i, i)`, `(i, i+1)`, `(i, i+2)`. `fac` receives
/// `(1/d, l1, l2)` of the `L D L^T` factorization.
fn factor(d0: &[f64], d1: &[f64], d2: &[f64], m: usize, fac: &mut [[f64; 3]]) {
    let (mut dm1, mut dm2) = (0.0, 0.0); // pivots of i-1, i-2
    let mut l1m1 = 0.0; // l1 of i-1
    for i in 1..=m {
        let e2 = if i >= 3 { d2[i - 2] } else { 0.0 };
        let e1 = if i >= 2 { d1[i - 1] } else { 0.0 };
        let (di1, di2) = (fac[i - 1][0], if i >= 2 { fac[i - 2][0] } else { 0.0 });
        let l2 = e2 * di2;
        let l1 = (e1 - l2 * l1m1 * dm2) * di1;
        let mut d = d0[i] - l1 * l1 * dm1 - l2 * l2 * dm2;
        if !(d > d0[i] * 1e-13) {
            d = d0[i].abs().max(f64::MIN_POSITIVE) * 1e-13;
        }
        fac[i] = [1.0 / d, l1, l2];
        dm2 = dm1;
        dm1 = d;
        l1m1 = l1;
    }
}

/// Solve with the factorization of [`factor`]; `x` holds the right-hand side on entry.
fn solve(fac: &[[f64; 3]], m: usize, x: &mut [f64]) {
    let (mut y1, mut y2) = (0.0, 0.0);
    for i in 1..=m {
        let y = x[i] - fac[i][1] * y1 - fac[i][2] * y2;
        x[i] = y;
        y2 = y1;
        y1 = y;
    }
    let (mut x1, mut x2) = (0.0, 0.0);
    let (mut l1n, mut l2n, mut l2nn) = (0.0, 0.0, 0.0); // l1[i+1], l2[i+1], l2[i+2]
    for i in (1..=m).rev() {
        let v = x[i] * fac[i][0] - l1n * x1 - l2nn * x2;
        x[i] = v;
        x2 = x1;
        x1 = v;
        l2nn = l2n;
        l1n = fac[i][1];
        l2n = fac[i][2];
    }
}

/// Solve rest-to-rest TOPP3 on the station window `idx_s_interval` (closed interval).
///
/// `a_reference` is any second-order profile on the same window (normally the
/// [`topp2_ra`](crate::solver::topp2_ra::topp2_ra) result); only its shape is used to build the
/// starting point, so it does not have to respect the third-order rows.
///
/// # Errors
/// Returns [`CoppError`] if the window is too short, the reference has the wrong length, a row
/// excludes the resting state, or no strictly feasible starting profile is found.
pub fn topp3_ultrafast(
    constraints: &Constraints,
    idx_s_interval: (usize, usize),
    a_reference: &[f64],
    options: &Topp3UltrafastOptions,
) -> Result<Topp3UltrafastResult, CoppError> {
    let cons = constraints;
    let (idx0, idx1) = idx_s_interval;
    let invalid = |msg: String| Err(CoppError::InvalidInput(NAME.into(), msg));
    if idx1 <= idx0 || cons.check_s_in_bounds(idx0, idx1 - idx0 + 1).is_err() {
        return invalid(format!(
            "station window {idx_s_interval:?} is not available"
        ));
    }
    let n = idx1 - idx0;
    let (ns0, ns1) = options.num_stationary;
    if ns0 == 0 || ns1 == 0 {
        return Err(CoppError::InvalidOptions(
            NAME.into(),
            "num_stationary must be at least 1 at both ends".into(),
        ));
    }
    if !(options.step_fraction > 0.0 && options.step_fraction < 1.0) || !(options.tol_rel > 0.0) {
        return Err(CoppError::InvalidOptions(
            NAME.into(),
            "step_fraction must lie in (0, 1) and tol_rel must be positive".into(),
        ));
    }
    // Checked sums: huge counts must be rejected, not wrap around.
    let needed = ns0.checked_add(ns1).and_then(|v| v.checked_add(2));
    if needed.is_none_or(|needed| n < needed) {
        return invalid(format!(
            "{} stations are too few for num_stationary = {:?}",
            n + 1,
            options.num_stationary
        ));
    }
    if a_reference.len() != n + 1 {
        return invalid(format!(
            "a_reference has {} entries for {} stations",
            a_reference.len(),
            n + 1
        ));
    }
    let s = cons.s_vec(idx0, idx1 + 1)?;
    if s.windows(2).any(|w| !(w[1] > w[0])) {
        return invalid("stations must be strictly increasing".into());
    }
    // Moving stations t = 0..=m map to window stations ns0 + t; x[j + 1] is the middle Bezier
    // value of moving interval j.
    let m = n - ns0 - ns1;
    let len = m + 1;
    let nv = m + 3;
    let h: Vec<f64> = (0..m).map(|j| s[ns0 + j + 1] - s[ns0 + j]).collect();
    let dist0 = s[ns0] - s[0];
    let dist1 = s[n] - s[n - ns1];

    // Station geometry: a[t] = al x[t] + ar x[t+1], b[t] = bl x[t] + br x[t+1].
    let mut st = Stations {
        al: vec![0.0; m + 2],
        ar: vec![0.0; m + 2],
        w: vec![0.0; m + 2],
        r: vec![1.0; m + 2],
        sq: vec![1.0; m + 2],
        e: vec![0.0; m + 2],
    };
    let mut bl = vec![0.0; m + 2];
    let mut br = vec![0.0; m + 2];
    st.ar[0] = 1.5 * dist0 / (1.5 * dist0 + h[0]);
    br[0] = 1.0 / (1.5 * dist0 + h[0]);
    st.al[m] = 1.5 * dist1 / (1.5 * dist1 + h[m - 1]);
    bl[m] = -1.0 / (1.5 * dist1 + h[m - 1]);
    for t in 1..m {
        let sum = 1.0 / (h[t - 1] + h[t]);
        st.al[t] = h[t] * sum;
        st.ar[t] = h[t - 1] * sum;
        bl[t] = -sum;
        br[t] = sum;
    }
    st.w[0] = 3.0 * dist0 + 0.5 * h[0];
    st.w[m] = 3.0 * dist1 + 0.5 * h[m - 1];
    for t in 1..m {
        st.w[t] = 0.5 * (h[t - 1] + h[t]);
    }

    // Rows.
    let mut slots: Vec<Slot> = Vec::new();
    // Largest `g_a / g_max` of the third-order rows of each moving station: with `b = c = 0`
    // such a row allows `a^(3/2) <= g_max / g_a`.
    let mut jerk_cap = vec![0.0_f64; len];
    let mut has_cst = false;
    let mut edge_bound = (f64::INFINITY, f64::INFINITY);
    let infeasible_rest = |what: &str| {
        Err(CoppError::Infeasible(
            NAME.into(),
            format!("a {what} row has a negative bound, which excludes slow motion"),
        ))
    };
    {
        // First order: block-edge bounds at t = 0 and t = m, amax in between.
        let mut slot = Slot::new(Kind::Linear, len);
        let mut any = false;
        for t in 0..=m {
            let bound = if t == 0 {
                edge_bound.0 = stationary_bound(cons, idx0, idx0 + ns0)?;
                edge_bound.0
            } else if t == m {
                edge_bound.1 = stationary_bound(cons, idx1, idx1 - ns1)?;
                edge_bound.1
            } else {
                cons.amax_unchecked(idx0 + ns0 + t)
            };
            if bound.is_finite() {
                if bound <= 0.0 {
                    return infeasible_rest("first-order");
                }
                slot.l0[t] = st.al[t];
                slot.l1[t] = st.ar[t];
                slot.rhs[t] = bound;
                slot.cst[t] = 0.0;
                any = true;
            }
        }
        if any {
            slots.push(slot);
        }
    }
    {
        // Second order on the interior moving stations.
        let mut acc_slots: Vec<Slot> = Vec::new();
        for t in 1..m {
            let (aa, ab, am) = cons.acc_constraints_unchecked(idx0 + ns0 + t);
            let rows = aa.nrows();
            while acc_slots.len() < rows {
                acc_slots.push(Slot::new(Kind::Linear, len));
            }
            for (row, ((&ca, &cb), &mx)) in aa.iter().zip(ab.iter()).zip(am.iter()).enumerate() {
                if !mx.is_finite() {
                    continue;
                }
                if mx < 0.0 {
                    return infeasible_rest("second-order");
                }
                let slot = &mut acc_slots[row];
                slot.l0[t] = ca * st.al[t] + cb * bl[t];
                slot.l1[t] = ca * st.ar[t] + cb * br[t];
                slot.rhs[t] = mx;
                slot.cst[t] = 0.0;
            }
        }
        slots.append(&mut acc_slots);
    }
    {
        // Third order: every moving station against the `c` of both adjacent moving intervals.
        let mut fwd: Vec<Slot> = Vec::new();
        let mut bwd: Vec<Slot> = Vec::new();
        for t in 0..=m {
            let (ja, jb, jc, jd, jm) = cons.jerk_constraints_unchecked(idx0 + ns0 + t);
            let rows = ja.nrows();
            while fwd.len() < rows {
                fwd.push(Slot::new(Kind::JerkFwd, len));
                bwd.push(Slot::new(Kind::JerkBwd, len));
            }
            for (row, ((((&ca, &cb), &cc), &cd), &mx)) in ja
                .iter()
                .zip(jb.iter())
                .zip(jc.iter())
                .zip(jd.iter())
                .zip(jm.iter())
                .enumerate()
            {
                if !mx.is_finite() {
                    continue;
                }
                if mx < 0.0 || (mx == 0.0 && cd > 0.0) {
                    return infeasible_rest("third-order");
                }
                has_cst |= cd != 0.0;
                if mx > 0.0 {
                    jerk_cap[t] = jerk_cap[t].max(ca / mx);
                }
                let (alt, art, blt, brt) = (st.al[t], st.ar[t], bl[t], br[t]);
                if t < m {
                    // c[t] = (bl[t+1] x[t+1] + br[t+1] x[t+2] - bl[t] x[t] - br[t] x[t+1]) / h[t]
                    let ch = cc / h[t];
                    let slot = &mut fwd[row];
                    slot.l0[t] = ca * alt + cb * blt - ch * blt;
                    slot.l1[t] = ca * art + cb * brt + ch * (bl[t + 1] - brt);
                    slot.l2[t] = ch * br[t + 1];
                    slot.rhs[t] = mx;
                    slot.cst[t] = cd;
                }
                if t > 0 {
                    // c[t-1] = (bl[t] x[t] + br[t] x[t+1] - bl[t-1] x[t-1] - br[t-1] x[t]) / h[t-1]
                    let ch = cc / h[t - 1];
                    let slot = &mut bwd[row];
                    slot.l0[t - 1] = -ch * bl[t - 1];
                    slot.l1[t - 1] = ca * alt + cb * blt + ch * (blt - br[t - 1]);
                    slot.l2[t - 1] = ca * art + cb * brt + ch * brt;
                    slot.rhs[t - 1] = mx;
                    slot.cst[t - 1] = cd;
                }
            }
        }
        slots.append(&mut fwd);
        slots.append(&mut bwd);
    }
    if slots.is_empty() {
        return invalid("the constraints hold no finite limit row on the station window".into());
    }
    let n_rows = (slots.len() * len + m) as f64;
    if !(options.gap_start > 0.0) || !(0.0..1.0).contains(&options.centering_min) {
        return Err(CoppError::InvalidOptions(
            NAME.into(),
            "gap_start must be positive and centering_min must lie in [0, 1)".into(),
        ));
    }

    // Station values for a given x.
    let eval_stations = |x: &[f64], st: &mut Stations| -> bool {
        let mut ok = true;
        for t in 0..=m {
            let a = st.al[t] * x[t] + st.ar[t] * x[t + 1];
            ok &= a > 0.0;
            let sq = a.sqrt();
            st.sq[t] = sq;
            st.r[t] = 1.0 / sq;
        }
        ok
    };

    // Strictly feasible start: cap the reference by what the third-order rows allow with
    // `b = c = 0`, smooth it, taper it towards the resting ends, and scale it under every row.
    let a_ref_max = a_reference.iter().fold(0.0_f64, |acc, &v| acc.max(v));
    if !(a_ref_max > 0.0) || a_reference.iter().any(|v| !v.is_finite()) {
        return invalid("a_reference must be finite with a positive maximum".into());
    }
    let mut capped = vec![0.0; n + 1];
    for (i, c) in capped.iter_mut().enumerate() {
        let mut v = a_reference[i].max(0.0);
        if i >= ns0 && i <= n - ns1 {
            let cap = jerk_cap[i - ns0];
            if cap > 0.0 {
                let root = cap.cbrt();
                v = v.min(1.0 / (root * root));
            }
        }
        *c = v;
    }
    let mut x = vec![0.0; nv];
    let mut cand = vec![0.0; nv];
    let mut best_time = f64::INFINITY;
    for hw in [m / 24, m / 64] {
        let mut sm = smooth(&capped, hw);
        // Next to a resting end the smoothed profile rises linearly, but constant path jerk
        // needs `a ~ distance^(4/3)`. Taper it so that it follows that law at the end and is
        // unchanged far from it.
        for (dist, bound, edge, rest) in [
            (dist0, edge_bound.0, ns0, 0),
            (dist1, edge_bound.1, n - ns1, n),
        ] {
            if !bound.is_finite() || !(sm[edge] > 0.0) {
                continue;
            }
            let ratio = sm[edge] / bound;
            let length = dist * ratio * ratio * ratio;
            for (i, v) in sm.iter_mut().enumerate() {
                let d = (s[i] - s[rest]).abs();
                *v *= (d / (d + length)).cbrt();
            }
        }
        for j in 0..m {
            cand[j + 1] = (0.5 * (sm[ns0 + j] + sm[ns0 + j + 1])).max(1e-9 * a_ref_max);
        }
        if !eval_stations(&cand, &mut st) {
            continue;
        }
        // Largest uniform scale: linear rows scale with sigma, third-order rows with sigma^1.5.
        let (mut rho_lin, mut rho_jerk) = (0.0_f64, 0.0_f64);
        for slot in &slots {
            let (off, nonlinear) = kind_offset(slot.kind);
            let (l0, l1, l2, rhs) = (
                &slot.l0[..len],
                &slot.l1[..len],
                &slot.l2[..len],
                &slot.rhs[..len],
            );
            let (c0, c1, c2) = (&cand[..len], &cand[1..len + 1], &cand[2..len + 2]);
            let sq = &st.sq[off..off + len];
            let mut rho = 0.0_f64;
            for j in 0..len {
                let lin = l0[j] * c0[j] + l1[j] * c1[j] + l2[j] * c2[j];
                let scale = if nonlinear { sq[j] } else { 1.0 };
                let v = if rhs[j] > 0.0 {
                    lin * scale / rhs[j]
                } else if lin > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                rho = if v > rho { v } else { rho };
            }
            if nonlinear {
                rho_jerk = rho_jerk.max(rho);
            } else {
                rho_lin = rho_lin.max(rho);
            }
        }
        let mut sigma = f64::INFINITY;
        if rho_lin > 0.0 {
            sigma = sigma.min(1.0 / rho_lin);
        }
        if rho_jerk > 0.0 {
            let c = rho_jerk.cbrt();
            sigma = sigma.min(1.0 / (c * c));
        }
        if !sigma.is_finite() {
            sigma = 1.0;
        }
        if !(sigma > 0.0) {
            continue;
        }
        sigma *= 0.8;
        if has_cst {
            // Rows with a constant term do not scale homogeneously: verify and shrink.
            let mut ok = false;
            let mut trial = vec![0.0; nv];
            for _ in 0..80 {
                for (tv, cv) in trial.iter_mut().zip(&cand) {
                    *tv = cv * sigma;
                }
                eval_stations(&trial, &mut st);
                let mut fmin = f64::INFINITY;
                for slot in &slots {
                    let (off, nonlinear) = kind_offset(slot.kind);
                    for j in 0..len {
                        let lin = slot.l0[j] * trial[j]
                            + slot.l1[j] * trial[j + 1]
                            + slot.l2[j] * trial[j + 2];
                        let sq = if nonlinear { st.sq[off + j] } else { 1.0 };
                        let f = slot.rhs[j] - sq * (lin + slot.cst[j]);
                        let scale = slot.rhs[j].abs() + (sq * slot.cst[j]).abs();
                        fmin = fmin.min(f / scale.max(f64::MIN_POSITIVE));
                    }
                }
                if fmin > 1e-6 {
                    ok = true;
                    break;
                }
                sigma *= 0.5;
            }
            if !ok {
                continue;
            }
            eval_stations(&cand, &mut st);
        }
        // The traversal time scales with 1 / sqrt(sigma).
        let time: f64 = (0..=m).map(|t| st.w[t] * st.r[t]).sum::<f64>() / sigma.sqrt();
        if time < best_time {
            best_time = time;
            for (xv, cv) in x.iter_mut().zip(&cand) {
                *xv = cv * sigma;
            }
        }
    }
    if !best_time.is_finite() {
        return Err(CoppError::Infeasible(
            NAME.into(),
            "no strictly feasible starting profile was found".into(),
        ));
    }

    // Work arrays.
    let mut acc = Accum::new(len);
    let mut sc = Scratch {
        t0: vec![0.0; len],
        t1: vec![0.0; len],
    };
    let wide = !options.portable_kernels && use_wide_kernels();
    let mut lamb = vec![0.0; nv]; // multipliers of x > 0
    let mut dlamb = vec![0.0; nv];
    let mut ub = vec![0.0; nv];
    let mut d0 = vec![0.0; nv];
    let mut d1 = vec![0.0; nv];
    let mut d2 = vec![0.0; nv];
    let mut gphi = vec![0.0; nv];
    let mut vsum = vec![0.0; nv];
    let mut csum = vec![0.0; nv];
    let mut dx_aff = vec![0.0; nv];
    let mut dx = vec![0.0; nv];
    let mut fac = vec![[0.0; 3]; nv];
    let mut go0 = vec![0.0; len];
    let mut go1 = vec![0.0; len];

    let tau = options.step_fraction;
    let mut alpha_d = 0.0;
    let mut time: f64;
    let mut gap_rel: f64;
    let mut status = Topp3UltrafastStatus::MaxIterations;
    let mut iterations = 0;
    let mut initialized = false;

    loop {
        // Station values, objective gradient and Hessian.
        acc.clear();
        if !eval_stations(&x, &mut st) {
            return Err(CoppError::Other(NAME.into(), "lost positivity of a".into()));
        }
        let mut phi = 0.0;
        for t in 0..=m {
            let (r, w) = (st.r[t], st.w[t]);
            let r3 = r * r * r;
            phi += w * r;
            let gcoef = -0.5 * w * r3;
            go0[t] = gcoef * st.al[t];
            go1[t] = gcoef * st.ar[t];
            let hcoef = 0.75 * w * r3 * r * r;
            acc.p00[t] += hcoef * st.al[t] * st.al[t];
            acc.p11[t] += hcoef * st.ar[t] * st.ar[t];
            acc.p01[t] += hcoef * st.al[t] * st.ar[t];
        }
        time = phi;
        gphi.fill(0.0);
        for j in 0..len {
            gphi[j] += go0[j];
            gphi[j + 1] += go1[j];
        }

        // Rows.
        let mut gap = 0.0;
        let mut fmin = f64::INFINITY;
        let (g, f) = pass_assemble(wide, &mut slots, &x, &st, &mut acc, &mut sc, alpha_d);
        gap += g;
        fmin = fmin.min(f);
        let feasible = if initialized {
            fmin > 0.0
        } else {
            slots
                .iter()
                .all(|slot| slot.inv.iter().all(|&iv| iv > 0.0 && iv.is_finite()))
        };
        if !feasible {
            return Err(CoppError::Other(
                NAME.into(),
                "lost strict feasibility".into(),
            ));
        }
        // Band of the row terms and `sum inv * g`.
        d0.fill(0.0);
        d1.fill(0.0);
        d2.fill(0.0);
        vsum.fill(0.0);
        for j in 0..len {
            d0[j] += acc.p00[j];
            d0[j + 1] += acc.p11[j];
            d0[j + 2] += acc.p22[j];
            d1[j] += acc.p01[j];
            d1[j + 1] += acc.p12[j];
            d2[j] += acc.p02[j];
            vsum[j] += acc.v0[j];
            vsum[j + 1] += acc.v1[j];
            vsum[j + 2] += acc.v2[j];
        }
        // Bounds x > 0 (g = -1).
        for i in 1..=m {
            let lm = lamb[i] + alpha_d * dlamb[i];
            lamb[i] = lm;
            let iv = 1.0 / x[i];
            gap += lm * x[i];
            d0[i] += lm * iv;
            vsum[i] -= iv;
        }

        if !initialized {
            // Start high on the central path: a large barrier parameter lets the first
            // iterations reshape the profile with full steps before the limits take over.
            let mu0 = options.gap_start * phi / n_rows;
            for slot in slots.iter_mut() {
                for j in 0..len {
                    slot.lam[j] = mu0 * slot.inv[j];
                }
            }
            for i in 1..=m {
                lamb[i] = mu0 / x[i];
            }
            initialized = true;
            alpha_d = 0.0;
            continue;
        }

        let mu = gap / n_rows;
        gap_rel = gap / phi;
        if gap_rel <= options.tol_rel {
            status = Topp3UltrafastStatus::Converged;
            break;
        }
        if iterations == options.max_iter {
            break;
        }
        iterations += 1;

        // Predictor.
        factor(&d0, &d1, &d2, m, &mut fac);
        for i in 0..nv {
            dx_aff[i] = -gphi[i];
        }
        dx_aff[0] = 0.0;
        dx_aff[m + 1] = 0.0;
        dx_aff[m + 2] = 0.0;
        solve(&fac, m, &mut dx_aff);
        for t in 0..=m {
            st.e[t] = (st.al[t] * dx_aff[t] + st.ar[t] * dx_aff[t + 1]) * st.r[t] * st.r[t];
        }
        let mut rt = Ratios::new();
        pass_predict(wide, &mut slots, &dx_aff, &st, &mut acc, &mut sc, &mut rt);
        csum.fill(0.0);
        for j in 0..len {
            csum[j] += acc.c0[j];
            csum[j + 1] += acc.c1[j];
            csum[j + 2] += acc.c2[j];
        }
        for i in 1..=m {
            let gd = -dx_aff[i];
            let rho = gd / x[i];
            rt.primal = rt.primal.max(rho);
            rt.dual = rt.dual.max(1.0 - rho);
            let lg = lamb[i] * gd;
            rt.s1 += lg;
            rt.s2 += lg * (1.0 - rho);
            let uj = lamb[i] * rho * (1.0 - rho);
            ub[i] = uj;
            csum[i] -= uj;
        }
        let ap = if rt.primal > 1.0 {
            1.0 / rt.primal
        } else {
            1.0
        };
        let ad = if rt.dual > 1.0 { 1.0 / rt.dual } else { 1.0 };
        let gap_aff = (1.0 - ad) * gap + (ad - ap) * rt.s1 + ap * ad * rt.s2;
        let ratio = (gap_aff / gap).clamp(0.0, 1.0);
        let sigma = (ratio * ratio * ratio).max(options.centering_min);
        let sigma_mu = sigma * mu;

        // Corrector.
        for i in 1..=m {
            dx[i] = -gphi[i] - sigma_mu * vsum[i] + csum[i];
        }
        dx[0] = 0.0;
        dx[m + 1] = 0.0;
        dx[m + 2] = 0.0;
        solve(&fac, m, &mut dx);
        for t in 0..=m {
            st.e[t] = (st.al[t] * dx[t] + st.ar[t] * dx[t + 1]) * st.r[t] * st.r[t];
        }
        let mut rt = Ratios::new();
        pass_correct(wide, &mut slots, &dx, &st, &mut sc, sigma_mu, &mut rt);
        for i in 1..=m {
            let iv = 1.0 / x[i];
            let rho = -dx[i] * iv;
            let dl = sigma_mu * iv - ub[i] - lamb[i] + lamb[i] * rho;
            dlamb[i] = dl;
            rt.primal = rt.primal.max(rho);
            rt.dual = rt.dual.max(-dl / lamb[i]);
        }
        let alpha_p = if rt.primal > tau {
            tau / rt.primal
        } else {
            1.0
        };
        alpha_d = if rt.dual > tau { tau / rt.dual } else { 1.0 };
        for i in 1..=m {
            x[i] += alpha_p * dx[i];
        }
    }

    // Node profile on the whole window.
    let mut a = vec![0.0; n + 1];
    let mut b = vec![0.0; n + 1];
    for t in 0..=m {
        a[ns0 + t] = st.al[t] * x[t] + st.ar[t] * x[t + 1];
        b[ns0 + t] = bl[t] * x[t] + br[t] * x[t + 1];
    }
    for i in 1..ns0 {
        let d = s[i] - s[0];
        let mut alpha = d / dist0;
        alpha *= alpha.cbrt();
        a[i] = alpha * a[ns0];
        b[i] = a[i] / (1.5 * d);
    }
    for i in (n - ns1 + 1)..n {
        let d = s[i] - s[n];
        let mut alpha = d / -dist1;
        alpha *= alpha.cbrt();
        a[i] = alpha * a[n - ns1];
        b[i] = a[i] / (1.5 * d);
    }
    Ok(Topp3UltrafastResult {
        profile: Topp3Profile::new(a, b, (ns0, ns1)),
        time,
        iterations,
        gap_rel,
        status,
    })
}

/// Per-axis velocity, acceleration and jerk limits of [`plan_ultrafast`].
#[derive(Clone, Debug)]
pub struct AxisLimits {
    /// Upper velocity limit of every axis (positive).
    pub vel_max: Vec<f64>,
    /// Lower velocity limit of every axis (negative).
    pub vel_min: Vec<f64>,
    /// Upper acceleration limit of every axis (positive).
    pub acc_max: Vec<f64>,
    /// Lower acceleration limit of every axis (negative).
    pub acc_min: Vec<f64>,
    /// Upper jerk limit of every axis (positive).
    pub jerk_max: Vec<f64>,
    /// Lower jerk limit of every axis (negative).
    pub jerk_min: Vec<f64>,
}

impl AxisLimits {
    /// Limits `-vel <= q_dot <= vel`, `-acc <= q_ddot <= acc`, `-jerk <= q_dddot <= jerk`.
    pub fn symmetric(vel: &[f64], acc: &[f64], jerk: &[f64]) -> Self {
        let neg = |v: &[f64]| v.iter().map(|x| -x).collect::<Vec<f64>>();
        AxisLimits {
            vel_max: vel.to_vec(),
            vel_min: neg(vel),
            acc_max: acc.to_vec(),
            acc_min: neg(acc),
            jerk_max: jerk.to_vec(),
            jerk_min: neg(jerk),
        }
    }

    fn check(&self, dim: usize) -> Result<(), CoppError> {
        let ok = [
            (&self.vel_max, 1.0),
            (&self.vel_min, -1.0),
            (&self.acc_max, 1.0),
            (&self.acc_min, -1.0),
            (&self.jerk_max, 1.0),
            (&self.jerk_min, -1.0),
        ]
        .iter()
        .all(|(v, sign)| v.len() == dim && v.iter().all(|x| x * sign > 0.0 && x.is_finite()));
        if ok {
            Ok(())
        } else {
            Err(CoppError::InvalidInput(
                "AxisLimits".into(),
                format!(
                    "every limit needs {dim} finite entries, positive upper and negative lower ones"
                ),
            ))
        }
    }
}

/// Options of [`plan_ultrafast`].
#[derive(Clone, Debug)]
pub struct UltrafastPlanOptions {
    /// Number of stations spread over the path parameter (8 to 1 000 000).
    pub stations: usize,
    /// Limit checks per station interval after every solve (`0` is treated as 1). The solver
    /// enforces the limits at the stations; the check also covers the points in between. The
    /// delivered motion is always checked once more with at least 8 subsamples per interval.
    pub subsamples: usize,
    /// Fraction of every limit that is held back, e.g. `0.01` plans against 99 % of the limits.
    pub limit_margin: f64,
    /// How strongly the stations follow time instead of the path parameter, from `0` (uniform
    /// in `s`) to `1` (uniform in the time of a second-order profile).
    pub time_grading: f64,
    /// Extra solves after the first limit check. A correction pass hands the solver less of a
    /// limit only at the stations next to which the motion exceeded it, which costs far less
    /// time than stretching the whole motion. The fastest checked motion is returned. At most 64.
    pub correction_passes: usize,
    /// A correction pass runs only if the time scale exceeds `1 + correction_threshold`
    /// (not negative).
    pub correction_threshold: f64,
    /// Options of the underlying [`topp3_ultrafast`] solve.
    pub solver: Topp3UltrafastOptions,
}

impl Default for UltrafastPlanOptions {
    fn default() -> Self {
        Self {
            stations: 201,
            subsamples: 2,
            limit_margin: 1e-3,
            time_grading: 0.8,
            correction_passes: 2,
            correction_threshold: 2e-3,
            solver: Topp3UltrafastOptions::default(),
        }
    }
}

/// Largest ratio of velocity, acceleration and jerk to their limits found by [`limit_usage`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitUsage {
    /// Largest `q_dot / limit` over all axes and samples.
    pub velocity: f64,
    /// Largest `q_ddot / limit` over all axes and samples.
    pub acceleration: f64,
    /// Largest `q_dddot / limit` over all axes and samples.
    pub jerk: f64,
}

impl LimitUsage {
    /// Factor by which the motion must be stretched in time to bring every ratio to at most 1
    /// (below 1 if the motion may be compressed).
    pub fn time_scale(&self) -> f64 {
        self.velocity
            .max(self.acceleration.sqrt())
            .max(self.jerk.cbrt())
    }
}

/// Result of [`plan_ultrafast`].
#[derive(Clone, Debug)]
pub struct UltrafastPlan {
    /// Stations of the path parameter.
    pub s: Vec<f64>,
    /// Third-order profile on `s`, usable with `s_to_t_topp3` and `t_to_s_topp3`.
    pub profile: Topp3Profile,
    /// Time at which each station is reached.
    pub t_s: Vec<f64>,
    /// Traversal time.
    pub duration: f64,
    /// Uniform time scale applied after the limit check (1 means the solver's profile was kept).
    pub time_scale: f64,
    /// Limit ratios of the delivered motion at the samples the planner checked (each at most
    /// `1 - limit_margin` there; a finer [`limit_usage`] check can be slightly higher).
    pub usage: LimitUsage,
    /// Interior-point iterations over all solves.
    pub iterations: usize,
    /// Number of solves that were run (1 if no correction pass was needed).
    pub passes: usize,
}

/// Evaluate the motion `q(s(t))` of a third-order profile against per-axis limits.
///
/// Every station interval is sampled at `subsamples + 1` points including both ends, with the
/// interval's own `c`, so the jump of the jerk at a station is seen from both sides. The path is
/// evaluated exactly at every sample; nothing is interpolated.
///
/// # Errors
/// Returns [`CoppError`] if the sizes disagree, `s` is not finite and strictly increasing, the
/// profile is not finite, more than 2^22 samples are requested, or the path cannot be evaluated
/// on `s`.
pub fn limit_usage(
    path: &crate::path::Path,
    s: &[f64],
    profile: &Topp3Profile,
    limits: &AxisLimits,
    subsamples: usize,
) -> Result<LimitUsage, CoppError> {
    let n = check_usage_input(path, s, profile, limits)?;
    let intervals = (0..n).collect::<Vec<usize>>();
    let mut per_interval = vec![[0.0; 3]; n];
    sample_usage(
        path,
        s,
        profile,
        limits,
        &intervals,
        subsamples.max(1),
        &mut per_interval,
    )
}

/// Largest number of path samples one limit check may evaluate (station intervals times
/// `subsamples + 1`). Larger requests are rejected instead of exhausting the memory.
const MAX_USAGE_SAMPLES: usize = 1 << 22;
/// Largest number of stations `plan_ultrafast` spreads over the path.
const MAX_PLAN_STATIONS: usize = 1_000_000;
/// Largest accepted `UltrafastPlanOptions::correction_passes`.
const MAX_CORRECTION_PASSES: usize = 64;

/// Subsamples used by the planner in the intervals that decide the time scale.
const REFINED_SUBSAMPLES: usize = 24;
/// Subsamples of the final check of the delivered motion, in every interval.
const FINAL_SUBSAMPLES: usize = 8;
/// Intervals whose time-scale demand reaches this share of the largest one are refined.
const REFINE_SHARE: f64 = 0.97;

/// [`limit_usage`] with `subsamples` everywhere and [`REFINED_SUBSAMPLES`] in the intervals
/// that come close to deciding the time scale, where a peak between two samples would matter.
/// Also returns the ratios of every station interval.
fn limit_usage_refined(
    path: &crate::path::Path,
    s: &[f64],
    profile: &Topp3Profile,
    limits: &AxisLimits,
    subsamples: usize,
) -> Result<(LimitUsage, Vec<[f64; 3]>), CoppError> {
    let n = check_usage_input(path, s, profile, limits)?;
    let intervals = (0..n).collect::<Vec<usize>>();
    let mut per_interval = vec![[0.0; 3]; n];
    let k_sub = subsamples.max(1);
    let mut usage = sample_usage(
        path,
        s,
        profile,
        limits,
        &intervals,
        k_sub,
        &mut per_interval,
    )?;
    if k_sub >= REFINED_SUBSAMPLES {
        return Ok((usage, per_interval));
    }
    let demand = |u: &[f64; 3]| u[0].max(u[1].sqrt()).max(u[2].cbrt());
    let threshold = REFINE_SHARE * per_interval.iter().map(demand).fold(0.0_f64, f64::max);
    let critical = (0..n)
        .filter(|&k| demand(&per_interval[k]) >= threshold)
        .collect::<Vec<usize>>();
    let mut fine = vec![[0.0; 3]; critical.len()];
    let refined = sample_usage(
        path,
        s,
        profile,
        limits,
        &critical,
        REFINED_SUBSAMPLES,
        &mut fine,
    )?;
    usage.velocity = usage.velocity.max(refined.velocity);
    usage.acceleration = usage.acceleration.max(refined.acceleration);
    usage.jerk = usage.jerk.max(refined.jerk);
    for (&k, f) in critical.iter().zip(&fine) {
        for (u, &v) in per_interval[k].iter_mut().zip(f) {
            *u = u.max(v);
        }
    }
    Ok((usage, per_interval))
}

fn check_usage_input(
    path: &crate::path::Path,
    s: &[f64],
    profile: &Topp3Profile,
    limits: &AxisLimits,
) -> Result<usize, CoppError> {
    limits.check(path.dim())?;
    let invalid = |msg: &str| Err(CoppError::InvalidInput("limit_usage".into(), msg.into()));
    let n = s.len().saturating_sub(1);
    let (ns0, ns1) = profile.num_stationary;
    // Checked sum: huge stationary counts must be rejected, not wrap around.
    if n < 1
        || profile.a.len() != s.len()
        || profile.b.len() != s.len()
        || ns0.checked_add(ns1).is_none_or(|v| v > n)
    {
        return invalid("profile and stations disagree in length");
    }
    // The ratios are collected with `f64::max`, which would silently drop a NaN.
    if s.iter().any(|v| !v.is_finite()) || s.windows(2).any(|w| !(w[1] > w[0])) {
        return invalid("stations must be finite and strictly increasing");
    }
    if profile
        .a
        .iter()
        .chain(profile.b.iter())
        .any(|v| !v.is_finite())
    {
        return invalid("the profile must be finite");
    }
    Ok(n)
}

/// Sample the listed station intervals at `k_sub + 1` points each. Returns the largest limit
/// ratios and writes the ratios of every listed interval to `per_interval`.
fn sample_usage(
    path: &crate::path::Path,
    s: &[f64],
    profile: &Topp3Profile,
    limits: &AxisLimits,
    intervals: &[usize],
    k_sub: usize,
    per_interval: &mut [[f64; 3]],
) -> Result<LimitUsage, CoppError> {
    let dim = path.dim();
    let n = s.len() - 1;
    let (ns0, ns1) = profile.num_stationary;
    let count = k_sub
        .checked_add(1)
        .and_then(|per| per.checked_mul(intervals.len()))
        .filter(|&count| count <= MAX_USAGE_SAMPLES);
    let Some(count) = count else {
        return Err(CoppError::InvalidInput(
            "limit_usage".into(),
            format!(
                "{} station intervals with {k_sub} subsamples exceed {MAX_USAGE_SAMPLES} samples",
                intervals.len()
            ),
        ));
    };
    let per = k_sub + 1;
    let mut points = Vec::with_capacity(count);
    for &k in intervals {
        let h = s[k + 1] - s[k];
        for j in 0..k_sub {
            points.push(s[k] + h * (j as f64 / k_sub as f64));
        }
        points.push(s[k + 1]);
    }
    let der = path.evaluate_up_to_3rd(&points)?;
    let (dq, ddq, dddq) = match (&der.dq, &der.ddq, &der.dddq) {
        (Some(dq), Some(ddq), Some(dddq)) => (dq, ddq, dddq),
        _ => {
            return Err(CoppError::Other(
                "limit_usage".into(),
                "the path returned no third-order derivatives".into(),
            ));
        }
    };
    let (dq, ddq, dddq) = (dq.as_slice(), ddq.as_slice(), dddq.as_slice());
    let (a, b) = (&profile.a, &profile.b);
    let mut total = [0.0_f64; 3];
    let ratio = |value: f64, max: f64, min: f64| {
        if value >= 0.0 {
            value / max
        } else {
            value / min
        }
    };
    for (idx, &k) in intervals.iter().enumerate() {
        let h = s[k + 1] - s[k];
        // Path jerk of a stationary block: sqrt(a) * c is constant there.
        let block = if k < ns0 {
            let dist = s[ns0] - s[0];
            Some((s[0], dist, a[ns0].max(0.0)))
        } else if k >= n - ns1 {
            let dist = s[n] - s[n - ns1];
            Some((s[n], -dist, a[n - ns1].max(0.0)))
        } else {
            None
        };
        let c = (b[k + 1] - b[k]) / h;
        let mut usage = [0.0_f64; 3];
        for j in 0..per {
            let p = idx * per + j;
            let (ak, bk, s3);
            match block {
                Some((s_rest, dist, a_edge)) => {
                    let d = points[p] - s_rest;
                    let mut alpha = d / dist;
                    alpha *= alpha.cbrt();
                    ak = alpha * a_edge;
                    bk = if d == 0.0 { 0.0 } else { ak / (1.5 * d) };
                    s3 = a_edge * a_edge.sqrt() / (4.5 * dist * dist);
                }
                None => {
                    let ds = points[p] - s[k];
                    ak = (a[k] + ds * (2.0 * b[k] + c * ds)).max(0.0);
                    bk = b[k] + c * ds;
                    s3 = ak.sqrt() * c;
                }
            }
            let sd = ak.sqrt();
            for i in 0..dim {
                let (d1, d2, d3) = (dq[p * dim + i], ddq[p * dim + i], dddq[p * dim + i]);
                let vel = d1 * sd;
                let accel = d2 * ak + d1 * bk;
                let jerk = d1 * s3 + sd * (3.0 * d2 * bk + d3 * ak);
                usage[0] = usage[0].max(ratio(vel, limits.vel_max[i], limits.vel_min[i]));
                usage[1] = usage[1].max(ratio(accel, limits.acc_max[i], limits.acc_min[i]));
                usage[2] = usage[2].max(ratio(jerk, limits.jerk_max[i], limits.jerk_min[i]));
            }
        }
        per_interval[idx] = usage;
        for (t, u) in total.iter_mut().zip(usage) {
            *t = t.max(u);
        }
    }
    Ok(LimitUsage {
        velocity: total[0],
        acceleration: total[1],
        jerk: total[2],
    })
}

/// Plan a rest-to-rest motion along `path` that is as fast as the per-axis velocity,
/// acceleration and jerk limits allow.
///
/// The motion stays exactly on `path` (`q(t) = path(s(t))`), so its deviation from the path is
/// zero. Steps: sample the path, take a second-order profile as the starting shape, solve the
/// third-order problem with [`topp3_ultrafast`], check the limits on a finer sampling than the
/// stations with [`limit_usage`], and stretch or compress the whole motion uniformly in time so
/// that the most used limit is met exactly. A uniform time scale `k` divides velocities by `k`,
/// accelerations by `k^2` and jerks by `k^3`, so it restores every limit at once.
///
/// The check samples the intervals that decide the time scale densely. If the scale exceeds
/// `1 + correction_threshold`, up to `correction_passes` further solves hand the solver less of
/// a limit at the stations next to which it was exceeded, and the fastest checked motion wins.
/// The winner is checked once more with at least 8 subsamples in every interval and stretched
/// if needed.
/// The limits are verified by sampling, not by a proof, so keep a `limit_margin` above zero.
///
/// # Errors
/// Returns [`CoppError`] for invalid options or limits, or if one of the steps fails.
pub fn plan_ultrafast(
    path: &crate::path::Path,
    limits: &AxisLimits,
    options: &UltrafastPlanOptions,
) -> Result<UltrafastPlan, CoppError> {
    limits.check(path.dim())?;
    if !(8..=MAX_PLAN_STATIONS).contains(&options.stations)
        || !(0.0..=1.0).contains(&options.time_grading)
        || !(0.0..1.0).contains(&options.limit_margin)
    {
        return Err(CoppError::InvalidOptions(
            "plan_ultrafast".into(),
            format!(
                "stations must lie in [8, {MAX_PLAN_STATIONS}], time_grading in [0, 1] and \
                 limit_margin in [0, 1)"
            ),
        ));
    }
    let n = options.stations;
    let (s_min, s_max) = path.s_range();
    let uniform = |count: usize| -> Vec<f64> {
        let mut s: Vec<f64> = (0..count)
            .map(|j| s_min + (s_max - s_min) * (j as f64 / (count - 1) as f64))
            .collect();
        s[count - 1] = s_max;
        s
    };
    if options.time_grading == 0.0 {
        return plan_ultrafast_with_stations(path, limits, uniform(n), options);
    }

    // Stations that are evenly spread in time resolve the slow parts of the motion, where the
    // profile changes quickly in `s`. A second-order profile on a coarse uniform grid gives the
    // time map; the stations are then spread evenly in a blend of that time and `s`.
    let coarse = uniform((n / 4).max(33));
    let nc = coarse.len();
    let keep = 1.0 - options.limit_margin;
    let keep_coarse = [(); 3].map(|_| vec![keep; coarse.len()]);
    let a_coarse = second_order_profile(path, limits, &coarse, &keep_coarse)?.1;
    let mut key = vec![0.0; nc];
    for k in 1..nc {
        let dt = 2.0 * (coarse[k] - coarse[k - 1]) / (a_coarse[k - 1].sqrt() + a_coarse[k].sqrt());
        key[k] = key[k - 1] + dt;
    }
    let total = key[nc - 1];
    if !(total > 0.0) || !total.is_finite() {
        return plan_ultrafast_with_stations(path, limits, uniform(n), options);
    }
    let blend = options.time_grading;
    for k in 0..nc {
        key[k] = blend * key[k] / total + (1.0 - blend) * (k as f64 / (nc - 1) as f64);
    }
    let mut s = Vec::with_capacity(n);
    let mut k = 0;
    for j in 0..n {
        let target = j as f64 / (n - 1) as f64;
        while k + 2 < nc && key[k + 1] < target {
            k += 1;
        }
        let w = ((target - key[k]) / (key[k + 1] - key[k])).clamp(0.0, 1.0);
        s.push(coarse[k] + w * (coarse[k + 1] - coarse[k]));
    }
    s[0] = s_min;
    s[n - 1] = s_max;
    if s.windows(2).any(|w| !(w[1] > w[0])) {
        s = uniform(n);
    }
    plan_ultrafast_with_stations(path, limits, s, options)
}

/// Sample `path` on `s`, apply the limits scaled per station by `keep` (velocity, acceleration,
/// jerk), and solve the second-order problem. Returns the constraint storage and the
/// second-order profile.
fn second_order_profile(
    path: &crate::path::Path,
    limits: &AxisLimits,
    s: &[f64],
    keep: &[Vec<f64>; 3],
) -> Result<(crate::robot::Robot<usize>, Vec<f64>), CoppError> {
    use crate::copp::copp2::stable::basic::Topp2ProblemBuilder;
    use crate::copp::copp2::stable::topp2_ra::{ReachSet2OptionsBuilder, topp2_ra};
    use nalgebra::DMatrix;

    let n = s.len();
    let dim = path.dim();
    let scaled = |limit: &[f64], keep: &[f64]| DMatrix::from_fn(dim, n, |i, k| limit[i] * keep[k]);
    let (vel_max, vel_min) = (
        scaled(&limits.vel_max, &keep[0]),
        scaled(&limits.vel_min, &keep[0]),
    );
    let (acc_max, acc_min) = (
        scaled(&limits.acc_max, &keep[1]),
        scaled(&limits.acc_min, &keep[1]),
    );
    let (jerk_max, jerk_min) = (
        scaled(&limits.jerk_max, &keep[2]),
        scaled(&limits.jerk_min, &keep[2]),
    );
    let mut robot = crate::robot::Robot::with_capacity(dim, n);
    robot
        .with_s(s)?
        .with_q_from_path_3rd(path, 0, n)?
        .with_axial_velocity(
            &vel_max.columns_with_step(0, n, 0),
            &vel_min.columns_with_step(0, n, 0),
            0,
        )?
        .with_axial_acceleration(
            &acc_max.columns_with_step(0, n, 0),
            &acc_min.columns_with_step(0, n, 0),
            0,
        )?
        .with_axial_jerk(
            &jerk_max.columns_with_step(0, n, 0),
            &jerk_min.columns_with_step(0, n, 0),
            0,
        )?;
    let a = topp2_ra(
        &Topp2ProblemBuilder::new(&robot, (0, n - 1), (0.0, 0.0)).build()?,
        &ReachSet2OptionsBuilder::new().build()?,
    )?;
    Ok((robot, a))
}

/// [`plan_ultrafast`] on caller-chosen stations `s` (strictly increasing, at least 8);
/// `options.stations` is ignored.
///
/// # Errors
/// Returns [`CoppError`] for invalid options, limits or stations, or if one of the steps fails.
pub fn plan_ultrafast_with_stations(
    path: &crate::path::Path,
    limits: &AxisLimits,
    s: Vec<f64>,
    options: &UltrafastPlanOptions,
) -> Result<UltrafastPlan, CoppError> {
    use crate::copp::copp3::interpolation::s_to_t_topp3;

    const PLAN: &str = "plan_ultrafast";
    let dim = path.dim();
    limits.check(dim)?;
    let n = s.len();
    if n < 8 || !(0.0..1.0).contains(&options.limit_margin) {
        return Err(CoppError::InvalidOptions(
            PLAN.into(),
            "at least 8 stations are needed and limit_margin must lie in [0, 1)".into(),
        ));
    }
    if options.correction_passes > MAX_CORRECTION_PASSES || !(options.correction_threshold >= 0.0) {
        return Err(CoppError::InvalidOptions(
            PLAN.into(),
            format!(
                "correction_passes must be at most {MAX_CORRECTION_PASSES} and \
                 correction_threshold must not be negative"
            ),
        ));
    }
    let keep = 1.0 - options.limit_margin;
    let interval = (0, n - 1);
    // Share of each limit (velocity, acceleration, jerk) handed to the solver per station.
    let mut station_keep = [(); 3].map(|_| vec![keep; n]);
    let mut best: Option<UltrafastPlan> = None;
    let mut solves = 0;
    for pass in 0..=options.correction_passes {
        solves = pass + 1;
        let (robot, a_reference) = second_order_profile(path, limits, &s, &station_keep)?;
        let solved = topp3_ultrafast(&robot.constraints, interval, &a_reference, &options.solver)?;
        let mut profile = solved.profile;

        // Limit check between the stations, then one uniform time scale.
        // With a margin the most used limit is brought to `1 - limit_margin` instead of 1.
        let (usage, per_interval) =
            limit_usage_refined(path, &s, &profile, limits, options.subsamples)?;
        let time_scale = LimitUsage {
            velocity: usage.velocity / keep,
            acceleration: usage.acceleration / keep,
            jerk: usage.jerk / keep,
        }
        .time_scale();
        if !(time_scale > 0.0) || !time_scale.is_finite() {
            return Err(CoppError::Other(
                PLAN.into(),
                "the planned motion does not move".into(),
            ));
        }
        let inv2 = 1.0 / (time_scale * time_scale);
        for v in profile.a.iter_mut().chain(profile.b.iter_mut()) {
            *v *= inv2;
        }
        let usage = LimitUsage {
            velocity: usage.velocity / time_scale,
            acceleration: usage.acceleration * inv2,
            jerk: usage.jerk * inv2 / time_scale,
        };
        let (duration, t_s) = s_to_t_topp3(&s, profile.as_parts(), 0.0)?;
        let iterations = solved.iterations + best.as_ref().map_or(0, |plan| plan.iterations);
        if best.as_ref().is_none_or(|plan| duration < plan.duration) {
            best = Some(UltrafastPlan {
                s: s.clone(),
                profile,
                t_s,
                duration,
                time_scale,
                usage,
                iterations,
                passes: solves,
            });
        } else if let Some(plan) = best.as_mut() {
            plan.iterations = iterations;
        }
        if pass == options.correction_passes || time_scale <= 1.0 + options.correction_threshold {
            break;
        }
        // Where the motion exceeded a limit between two stations, hand the solver less of
        // that limit at both stations, so the next solve needs (almost) no global stretch.
        for (q, keep_q) in station_keep.iter_mut().enumerate() {
            let shrink = |k: usize| (keep / per_interval[k][q]).min(1.0);
            let mut left = 1.0_f64;
            for k in 0..n - 1 {
                let right = shrink(k);
                keep_q[k] *= left.min(right);
                left = right;
            }
            keep_q[n - 1] *= left;
        }
    }
    let mut plan =
        best.ok_or_else(|| CoppError::Other(PLAN.into(), "no plan was produced".into()))?;
    plan.passes = solves;
    // Final check of the delivered motion with more samples in every interval. The passes
    // above sample only the intervals that came close to deciding the time scale densely, so a
    // peak between the samples of another interval can still exceed a limit, mostly on coarse
    // stations.
    if options.subsamples < FINAL_SUBSAMPLES {
        let dense = limit_usage(path, &plan.s, &plan.profile, limits, FINAL_SUBSAMPLES)?;
        let usage = LimitUsage {
            velocity: plan.usage.velocity.max(dense.velocity),
            acceleration: plan.usage.acceleration.max(dense.acceleration),
            jerk: plan.usage.jerk.max(dense.jerk),
        };
        let stretch = LimitUsage {
            velocity: usage.velocity / keep,
            acceleration: usage.acceleration / keep,
            jerk: usage.jerk / keep,
        }
        .time_scale();
        if stretch > 1.0 && stretch.is_finite() {
            let inv2 = 1.0 / (stretch * stretch);
            for v in plan.profile.a.iter_mut().chain(plan.profile.b.iter_mut()) {
                *v *= inv2;
            }
            for t in plan.t_s.iter_mut() {
                *t *= stretch;
            }
            plan.duration *= stretch;
            plan.time_scale *= stretch;
            plan.usage = LimitUsage {
                velocity: usage.velocity / stretch,
                acceleration: usage.acceleration * inv2,
                jerk: usage.jerk * inv2 / stretch,
            };
        } else {
            plan.usage = usage;
        }
    }
    Ok(plan)
}
