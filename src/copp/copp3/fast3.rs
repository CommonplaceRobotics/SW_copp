//! Fast third-order time-optimal path parameterization (TOPP3) by backward controllable sets.
//!
//! # Idea
//! With `a = s_dot^2`, `b = s_ddot` and `c = db/ds` piecewise constant, the discretized TOPP3
//! problem is a linear system `x[k+1] = M x[k] + N u[k]` with state `x = (a, b)` and control
//! `u[k] = b[k+1]`, subject to polyhedral stage constraints in `(x[k], u[k])` (after the
//! third-order rows have been linearized with a tangent of `1/sqrt(a)`, which is an inner
//! approximation for every anchor).
//!
//! 1. A **backward pass** computes the controllable sets `C[k]`, i.e. all states `(a, b)` from which
//!    the end state can still be reached. Each `C[k]` is a convex polygon in the `(a, b)` plane
//!    obtained from the stage polytope by Fourier-Motzkin elimination of `u`.
//!    Polygons are simplified from the inside to a few vertices, which keeps the result feasible.
//! 2. A **forward pass** starts at the start state and always takes the largest admissible
//!    `u[k]` that keeps `x[k+1]` inside `C[k+1]`. Every second- and third-order row is evaluated
//!    exactly at the actual state, so an accepted profile satisfies all rows.
//! 3. A second round re-anchors the linearization at the previous profile (as the SOCP/LP solvers
//!    do) and tightens the result.
//!
//! The backward pass only sees a *working set* of the rows (those that bound the state most
//! tightly at a reference profile). If the forward pass runs into a row that is not in the working
//! set it records the stage, the rows around it join the working set and the pass is repeated.
//!
//! The model (stationary head/tail templates, interval rows, anchors) mirrors the Clarabel based
//! [`topp3_socp`](crate::solver::topp3_socp), so the delivered [`Topp3Profile`] is interchangeable
//! with it (for example in `s_to_t_topp3`, `t_to_s_topp3` and `Constraints::exceed_topp3`).
//!
//! # Current scope
//! Rest-to-rest motion (`a = b = 0` at both ends) over a strictly increasing station grid.

use crate::copp::constraints::Constraints;
use crate::copp::copp3::Topp3Profile;
use crate::diag::CoppError;
use std::time::Instant;

/// Options of the fast TOPP3 solver.
#[derive(Clone, Debug)]
pub struct Topp3FastOptions {
    /// Number of linearization rounds before the result is accepted (at least 1). One round is
    /// already within about 1 % of the converged traversal time; two rounds are the default.
    pub max_rounds: usize,
    /// Stop after the second round when the estimated traversal time improved by less than this
    /// fraction.
    pub rel_improvement_stop: f64,
    /// All velocity, acceleration and jerk limits are tightened by this fraction. The discretized
    /// model only enforces limits at the stations, so a margin of about `0.005` keeps the
    /// continuous-time signal below the nominal limit as well.
    pub limit_margin: f64,
    /// Rows are shifted inwards by this margin (in scaled units) to survive round-off.
    pub margin: f64,
    /// Lower floor of the linearization anchors relative to the largest anchor.
    pub anchor_floor_rel: f64,
    /// Rows whose utilization at the reference state exceeds this value enter the working set
    /// (`0` keeps every row).
    pub working_set_utilization: f64,
    /// Number of rows per station and side that bound the state most tightly at the reference
    /// state and always enter the working set.
    pub working_set_keep: usize,
    /// Controllable-set polygons are simplified (inner approximation) to at most this many
    /// vertices.
    pub max_poly_vertices: usize,
    /// First-round anchors are the light TOPP2 profile times this factor.
    pub anchor_scale: f64,
}

impl Default for Topp3FastOptions {
    fn default() -> Self {
        Self {
            max_rounds: 2,
            rel_improvement_stop: 2e-3,
            limit_margin: 0.0,
            margin: 1e-9,
            anchor_floor_rel: 1e-8,
            working_set_utilization: 0.6,
            working_set_keep: 2,
            max_poly_vertices: 12,
            anchor_scale: 1.0,
        }
    }
}

/// Outcome of the fast solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topp3FastStatus {
    /// The last round improved the time by less than the stop threshold.
    Converged,
    /// The round limit was hit while the time was still improving.
    MaxRounds,
    /// The regular run found no admissible profile; the result belongs to a tightened problem
    /// (smaller limits) and is feasible but conservative.
    Degraded,
}

/// Wall-clock split of one solver call in milliseconds (diagnostics only).
#[derive(Clone, Debug, Default)]
pub struct Topp3FastTiming {
    /// Row extraction from the constraint storage.
    pub setup_ms: f64,
    /// Light TOPP2 profile.
    pub topp2_ms: f64,
    /// Working-set selection, state polygons and linearization.
    pub linearize_ms: f64,
    /// Backward passes.
    pub backward_ms: f64,
    /// Forward passes.
    pub forward_ms: f64,
    /// Backward-pass counters: stages, pair rows tested, pair rows that changed the polygon,
    /// accumulated polygon edge count, accumulated `p` and `q` row counts, passes.
    pub stats: [usize; 7],
}

/// Result of [`topp3_fast`].
#[derive(Clone, Debug)]
pub struct Topp3FastResult {
    /// Feasible profile of the best round.
    pub profile: Topp3Profile,
    /// Estimated traversal time of each accepted round.
    pub round_times: Vec<f64>,
    /// Number of second/third-order rows in the final working set and in total.
    pub working_set_rows: (usize, usize),
    /// Number of backward/forward passes that were run (including repeated ones).
    pub passes: usize,
    /// Outcome.
    pub status: Topp3FastStatus,
    /// Timing split.
    pub timing: Topp3FastTiming,
}

const GAMMA_EPS: f64 = 1e-12;
const BIG: f64 = 1e4;
const PMAX: usize = 64;

#[derive(Clone, Copy, Debug)]
struct Row {
    a: f64,
    b: f64,
    g: f64,
}

/// Convex polygon with fixed storage (counter-clockwise). Clipping alternates between two vertex
/// buffers so that no storage has to be cleared or copied per call.
#[derive(Clone)]
struct Poly {
    n: usize,
    cur: usize,
    buf: [[[f64; 2]; PMAX]; 2],
    f: [f64; PMAX],
}

#[derive(PartialEq)]
enum Clip {
    Unchanged,
    Clipped,
    Empty,
}

impl Poly {
    fn new() -> Self {
        Poly {
            n: 0,
            cur: 0,
            buf: [[[0.0; 2]; PMAX]; 2],
            f: [0.0; PMAX],
        }
    }

    #[inline]
    fn verts(&self) -> &[[f64; 2]] {
        &self.buf[self.cur][..self.n]
    }

    fn set(&mut self, pts: &[[f64; 2]]) {
        self.n = pts.len();
        self.buf[self.cur][..pts.len()].copy_from_slice(pts);
    }

    fn rect(a0: f64, a1: f64, b0: f64, b1: f64) -> Self {
        let mut p = Poly::new();
        p.set(&[[a0, b0], [a1, b0], [a1, b1], [a0, b1]]);
        p
    }

    /// Clip by `ra * x + rb * y <= rg`; the row need not be normalized.
    #[inline]
    fn clip(&mut self, ra: f64, rb: f64, rg: f64) -> Clip {
        let n = self.n;
        let tol = 1e-13 * (ra.abs() + rb.abs() + rg.abs());
        let mut max_f = f64::NEG_INFINITY;
        let mut min_f = f64::INFINITY;
        {
            let src = &self.buf[self.cur];
            for i in 0..n {
                let p = src[i];
                let fi = ra * p[0] + rb * p[1] - rg;
                self.f[i] = fi;
                max_f = max_f.max(fi);
                min_f = min_f.min(fi);
            }
        }
        if max_f <= tol {
            return Clip::Unchanged;
        }
        if min_f >= 0.0 {
            self.n = 0;
            return Clip::Empty;
        }
        let next = 1 - self.cur;
        let mut m = 0;
        for i in 0..n {
            let j = if i + 1 == n { 0 } else { i + 1 };
            let (fp, fq) = (self.f[i], self.f[j]);
            let p = self.buf[self.cur][i];
            if fp <= 0.0 {
                self.buf[next][m] = p;
                m += 1;
            }
            if (fp < 0.0 && fq > 0.0) || (fp > 0.0 && fq < 0.0) {
                let t = fp / (fp - fq);
                let q = self.buf[self.cur][j];
                if m < PMAX {
                    self.buf[next][m] = [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
                    m += 1;
                }
            }
        }
        if m < 3 {
            self.n = 0;
            return Clip::Empty;
        }
        self.cur = next;
        self.n = m;
        Clip::Clipped
    }

    /// Outward edge rows (unit normals).
    fn edges(&self, out: &mut Vec<Row>) {
        let n = self.n;
        let v = self.verts();
        for i in 0..n {
            let p = v[i];
            let q = v[if i + 1 == n { 0 } else { i + 1 }];
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            let len = dx.hypot(dy);
            if len < 1e-13 {
                continue;
            }
            let (nx, ny) = (dy / len, -dx / len);
            out.push(Row {
                a: nx,
                b: ny,
                g: nx * p[0] + ny * p[1],
            });
        }
    }

    /// Inner simplification: repeatedly drop the vertex whose removal loses the least area until
    /// at most `max_vertices` remain.
    fn simplify(&mut self, max_vertices: usize) {
        while self.n > max_vertices && self.n > 3 {
            let n = self.n;
            let mut best = 0;
            let mut best_area = f64::INFINITY;
            let v = &mut self.buf[self.cur];
            for i in 0..n {
                let p = v[if i == 0 { n - 1 } else { i - 1 }];
                let c = v[i];
                let q = v[if i + 1 == n { 0 } else { i + 1 }];
                let area = ((c[0] - p[0]) * (q[1] - p[1]) - (c[1] - p[1]) * (q[0] - p[0])).abs();
                if area < best_area {
                    best_area = area;
                    best = i;
                }
            }
            for i in best..n - 1 {
                v[i] = v[i + 1];
            }
            self.n -= 1;
        }
    }
}

/// Station data in scaled coordinates.
struct Data {
    /// Number of intervals (stations - 1).
    n: usize,
    ds: Vec<f64>,
    amax: Vec<f64>,
    acc_off: Vec<usize>,
    /// Scaled second-order rows `(alpha, beta, gamma)`.
    acc: Vec<[f64; 3]>,
    jerk_off: Vec<usize>,
    /// Nonlinear third-order rows in original units `(A, B, C, D, J)`.
    jerk: Vec<[f64; 5]>,
    a_scale: f64,
    b_scale: f64,
    s_ref: f64,
    s_orig: Vec<f64>,
}

fn extract(
    constraints: &Constraints,
    idx0: usize,
    s: &[f64],
    a_scale: f64,
    s_ref: f64,
    limit_margin: f64,
) -> Data {
    let n_st = s.len();
    let b_scale = a_scale / s_ref;
    // every physical signal (speed, acceleration, jerk) is tightened by `1 - limit_margin`
    let f = 1.0 - limit_margin;
    let mut amax = Vec::with_capacity(n_st);
    let mut acc_off = Vec::with_capacity(n_st + 1);
    let mut acc = Vec::new();
    let mut jerk_off = Vec::with_capacity(n_st + 1);
    let mut jerk = Vec::new();
    for k in 0..n_st {
        let idx = idx0 + k;
        let am = constraints.amax_unchecked(idx);
        amax.push(if am.is_finite() { am * f * f / a_scale } else { BIG });
        acc_off.push(acc.len());
        let (aa, ab, ag) = constraints.acc_constraints_unchecked(idx);
        if k == 0 {
            acc.reserve(aa.len() * n_st);
        }
        for ((&al, &be), &ga) in aa.iter().zip(ab.iter()).zip(ag.iter()) {
            if ga.is_finite() && ga < 1e200 {
                acc.push([al * a_scale, be * b_scale, ga * f]);
            }
        }
        jerk_off.push(jerk.len());
        let (ja, jb, jc, jd, jm) = constraints.jerk_constraints_unchecked(idx);
        if k == 0 {
            jerk.reserve(ja.len() * n_st);
        }
        for ((((&a_, &b_), &c_), &d_), &m_) in ja
            .iter()
            .zip(jb.iter())
            .zip(jc.iter())
            .zip(jd.iter())
            .zip(jm.iter())
        {
            if m_.is_finite() && m_ < 1e200 {
                jerk.push([a_, b_, c_, d_, m_ * f]);
            }
        }
    }
    acc_off.push(acc.len());
    jerk_off.push(jerk.len());
    let ds: Vec<f64> = s.windows(2).map(|w| (w[1] - w[0]) / s_ref).collect();
    Data {
        n: n_st - 1,
        ds,
        amax,
        acc_off,
        acc,
        jerk_off,
        jerk,
        a_scale,
        b_scale,
        s_ref,
        s_orig: s.to_vec(),
    }
}

/// Cheap TOPP2-like profile (original units) used to seed the anchors: static speed caps, then a
/// forward pass with the maximal acceleration and a backward pass with the maximal deceleration
/// allowed by the second-order rows.
fn light_topp2(d: &Data) -> Vec<f64> {
    let n = d.n;
    let mut a_cap = vec![0.0; n + 1];
    for k in 0..=n {
        let mut cap = d.amax[k];
        for r in &d.acc[d.acc_off[k]..d.acc_off[k + 1]] {
            if r[0] > 1e-300 && r[2] > 0.0 {
                cap = cap.min(r[2] / r[0]);
            }
        }
        a_cap[k] = cap.max(0.0);
    }
    let mut a = a_cap.clone();
    a[0] = 0.0;
    a[n] = 0.0;
    // forward: maximal acceleration
    for k in 0..n {
        let mut b_hi = f64::INFINITY;
        for r in &d.acc[d.acc_off[k]..d.acc_off[k + 1]] {
            if r[1] > 1e-300 {
                b_hi = b_hi.min((r[2] - r[0] * a[k]) / r[1]);
            }
        }
        let reach = if b_hi.is_finite() {
            a[k] + 2.0 * d.ds[k] * b_hi.max(0.0)
        } else {
            f64::INFINITY
        };
        a[k + 1] = a[k + 1].min(reach);
    }
    // backward: maximal deceleration
    for k in (0..n).rev() {
        let mut b_lo = f64::NEG_INFINITY;
        for r in &d.acc[d.acc_off[k + 1]..d.acc_off[k + 2]] {
            if r[1] < -1e-300 {
                b_lo = b_lo.max((r[2] - r[0] * a[k + 1]) / r[1]);
            }
        }
        let reach = if b_lo.is_finite() {
            a[k + 1] - 2.0 * d.ds[k] * b_lo.min(0.0)
        } else {
            f64::INFINITY
        };
        a[k] = a[k].min(reach);
    }
    a.iter().map(|v| v * d.a_scale).collect()
}

/// Grow the masks with the rows that bound the state most tightly at the reference state, plus
/// rows that are already close to active there (reference in original units).
struct Selection<'a> {
    d: &'a Data,
    ref_a: &'a [f64],
    ref_b: &'a [f64],
    util_min: f64,
    keep: usize,
}

const KMAX: usize = 6;

#[inline]
fn insert_best(list: &mut [(f64, usize); KMAX], keep: usize, bound: f64, idx: usize, smallest: bool) {
    let mut i = keep;
    while i > 0 && (if smallest { bound < list[i - 1].0 } else { bound > list[i - 1].0 }) {
        i -= 1;
    }
    if i < keep {
        for j in (i + 1..keep).rev() {
            list[j] = list[j - 1];
        }
        list[i] = (bound, idx);
    }
}

impl Selection<'_> {
    /// Third-order rows (original units, nonlinear form).
    fn jerk(&self, mask: &mut [bool]) {
        let d = self.d;
        let n = d.n;
        let a_low = 0.01 * d.a_scale;
        for k in 0..=n {
            let a = self.ref_a[k].max(0.0);
            // the reference is unreliable at low speed: select more generously there
            let low = a < a_low;
            let keep = if low { (self.keep + 2).min(KMAX) } else { self.keep.min(KMAX) };
            let util_min = if low { 0.5 * self.util_min } else { self.util_min };
            let sq = a.sqrt().max(1e-150);
            let b = self.ref_b[k];
            let c_r = if k < n {
                (self.ref_b[k + 1] - b) / (d.ds[k] * d.s_ref)
            } else {
                0.0
            };
            let c_l = if k > 0 {
                (b - self.ref_b[k - 1]) / (d.ds[k - 1] * d.s_ref)
            } else {
                0.0
            };
            let mut up = [(f64::INFINITY, usize::MAX); KMAX];
            let mut lo = [(f64::NEG_INFINITY, usize::MAX); KMAX];
            for idx in d.jerk_off[k]..d.jerk_off[k + 1] {
                let r = &d.jerk[idx];
                let base = r[0] * a + r[1] * b + r[3];
                let cap = r[4] / sq;
                let ur = (base + r[2] * c_r) / cap;
                let ul = (base + r[2] * c_l) / cap;
                if ur > util_min || ul > util_min {
                    mask[idx] = true;
                }
                if keep == 0 || r[2].abs() <= 1e-300 {
                    continue;
                }
                let bound = (cap - base) / r[2];
                if r[2] > 0.0 {
                    insert_best(&mut up, keep, bound, idx, true);
                } else {
                    insert_best(&mut lo, keep, bound, idx, false);
                }
            }
            for i in 0..keep {
                if up[i].1 != usize::MAX {
                    mask[up[i].1] = true;
                }
                if lo[i].1 != usize::MAX {
                    mask[lo[i].1] = true;
                }
            }
        }
    }

    /// Second-order rows (scaled units). Returns the stations that gained rows.
    fn acc(&self, mask: &mut [bool], dirty: &mut [bool]) {
        let d = self.d;
        let a_low = 0.01 * d.a_scale;
        for k in 0..=d.n {
            let low = self.ref_a[k] < a_low;
            let keep = if low { (self.keep + 2).min(KMAX) } else { self.keep.min(KMAX) };
            let util_min = if low { 0.5 * self.util_min } else { self.util_min };
            let a = self.ref_a[k] / d.a_scale;
            let b = self.ref_b[k] / d.b_scale;
            let mut up_b = [(f64::INFINITY, usize::MAX); KMAX];
            let mut lo_b = [(f64::NEG_INFINITY, usize::MAX); KMAX];
            let mut up_a = [(f64::INFINITY, usize::MAX); KMAX];
            for idx in d.acc_off[k]..d.acc_off[k + 1] {
                let r = &d.acc[idx];
                let v = r[0] * a + r[1] * b;
                let util = if r[2] > 0.0 { v / r[2] } else { 2.0 };
                if util > util_min && !mask[idx] {
                    mask[idx] = true;
                    dirty[k] = true;
                }
                if keep == 0 {
                    continue;
                }
                if r[1] > 1e-300 {
                    insert_best(&mut up_b, keep, (r[2] - r[0] * a) / r[1], idx, true);
                } else if r[1] < -1e-300 {
                    insert_best(&mut lo_b, keep, (r[2] - r[0] * a) / r[1], idx, false);
                }
                if r[0] > 1e-300 {
                    insert_best(&mut up_a, keep, (r[2] - r[1] * b) / r[0], idx, true);
                }
            }
            for list in [&up_b, &lo_b, &up_a] {
                for e in list.iter().take(keep) {
                    if e.1 != usize::MAX && !mask[e.1] {
                        mask[e.1] = true;
                        dirty[k] = true;
                    }
                }
            }
        }
    }
}

/// Flat polygon vertex storage of the state sets `S[k]` (amax and working-set second-order rows).
#[derive(Default)]
struct StatePolys {
    off: Vec<usize>,
    pts: Vec<[f64; 2]>,
}

fn build_state_polys(d: &Data, acc_mask: &[bool], margin: f64, out: &mut StatePolys) {
    out.off.clear();
    out.pts.clear();
    for k in 0..=d.n {
        out.off.push(out.pts.len());
        let mut poly = Poly::rect(0.0, d.amax[k].min(BIG), -BIG, BIG);
        for idx in d.acc_off[k]..d.acc_off[k + 1] {
            if !acc_mask[idx] {
                continue;
            }
            let r = &d.acc[idx];
            let nrm = r[0].hypot(r[1]);
            if nrm > 1e-300 {
                poly.clip(r[0] / nrm, r[1] / nrm, (r[2] - margin * nrm) / nrm);
            }
        }
        out.pts.extend_from_slice(poly.verts());
    }
    out.off.push(out.pts.len());
}

/// Working set of linearized, scaled third-order rows `(A, B, C, H)` grouped per station.
#[derive(Default)]
struct WorkingSet {
    off: Vec<usize>,
    rows: Vec<[f64; 4]>,
}

fn build_working_set(d: &Data, mask: &[bool], a_anchor: &[f64], out: &mut WorkingSet) {
    out.off.clear();
    out.rows.clear();
    let cs = d.b_scale / d.s_ref;
    for k in 0..=d.n {
        out.off.push(out.rows.len());
        let al = a_anchor[k];
        let inv_sqrt = 1.0 / al.sqrt();
        let inv_32 = inv_sqrt * inv_sqrt * inv_sqrt;
        for idx in d.jerk_off[k]..d.jerk_off[k + 1] {
            if !mask[idx] {
                continue;
            }
            let r = &d.jerk[idx];
            out.rows.push([
                (r[0] + 0.5 * r[4] * inv_32) * d.a_scale,
                r[1] * d.b_scale,
                r[2] * cs,
                1.5 * r[4] * inv_sqrt - r[3],
            ]);
        }
    }
    out.off.push(out.rows.len());
}

#[derive(Default)]
struct StageRows {
    /// state-only rows `a*x + b*y <= g` (not normalized)
    z: Vec<Row>,
    /// `u <= r - alpha*a - beta*b`
    p: Vec<[f64; 3]>,
    /// `u >= alpha*a + beta*b - r`
    q: Vec<[f64; 3]>,
    /// rows of the next controllable set, same convention as `p` / `q`
    cp: Vec<[f64; 3]>,
    cq: Vec<[f64; 3]>,
    infeasible: bool,
}

impl StageRows {
    fn clear(&mut self) {
        self.z.clear();
        self.p.clear();
        self.q.clear();
        self.cp.clear();
        self.cq.clear();
        self.infeasible = false;
    }

    /// Add `alpha*a + beta*b + gamma*u <= r`.
    #[inline]
    fn push(&mut self, alpha: f64, beta: f64, gamma: f64, r: f64) {
        let scale = alpha.abs() + beta.abs();
        if gamma > GAMMA_EPS * scale && gamma > 1e-300 {
            let inv = 1.0 / gamma;
            self.p.push([alpha * inv, beta * inv, r * inv]);
        } else if gamma < -GAMMA_EPS * scale && gamma < -1e-300 {
            let inv = -1.0 / gamma;
            self.q.push([alpha * inv, beta * inv, r * inv]);
        } else if scale > 1e-300 {
            self.z.push(Row {
                a: alpha,
                b: beta,
                g: r,
            });
        } else if r < -1e-12 {
            self.infeasible = true;
        }
    }
}

enum Next<'a> {
    /// Rows (and optionally vertices) of the controllable set at station `k+1`.
    Poly(&'a [Row], Option<&'a [[f64; 2]]>),
    /// Tail stationary anchor: `a[k+1] = -kappa * b[k+1]` with `a[k+1]` in `[amin, amax]`.
    Tail { kappa: f64, amin: f64, amax: f64 },
}

/// Collect the stage rows. The rows of the next set stay in `cp`/`cq`; their mutual elimination
/// is the projection interval of the sheared polygon (`w = a + ds*b`), which is added as two
/// state rows when the vertices of the next set are known.
fn stage_rows(d: &Data, ws: &WorkingSet, k: usize, next: &Next, margin: f64, out: &mut StageRows) {
    out.clear();
    let ds = d.ds[k];
    let inv_ds = 1.0 / ds;
    // third-order rows at station k (right interval): c = (u - b) / ds
    for r in &ws.rows[ws.off[k]..ws.off[k + 1]] {
        let (a_, b_, c_, h_) = (r[0], r[1], r[2], r[3]);
        out.push(a_, b_ - c_ * inv_ds, c_ * inv_ds, h_);
    }
    // third-order rows at station k+1 (left interval): a[k+1] = a + ds*(b + u), b[k+1] = u
    for r in &ws.rows[ws.off[k + 1]..ws.off[k + 2]] {
        let (a_, b_, c_, h_) = (r[0], r[1], r[2], r[3]);
        out.push(a_, a_ * ds - c_ * inv_ds, a_ * ds + b_ + c_ * inv_ds, h_);
    }
    // interval positivity of a(s)
    out.push(-2.0, -ds, 0.0, 0.0);
    out.push(-2.0, -2.0 * ds, -ds, 0.0);
    match next {
        Next::Poly(rows, verts) => {
            for r in rows.iter() {
                let gamma = r.a * ds + r.b;
                let alpha = r.a;
                let beta = r.a * ds;
                let rhs = r.g - margin;
                let scale = alpha.abs() + beta.abs();
                if gamma > GAMMA_EPS * scale && gamma > 1e-300 {
                    let inv = 1.0 / gamma;
                    out.cp.push([alpha * inv, beta * inv, rhs * inv]);
                } else if gamma < -GAMMA_EPS * scale && gamma < -1e-300 {
                    let inv = -1.0 / gamma;
                    out.cq.push([alpha * inv, beta * inv, rhs * inv]);
                } else {
                    out.push(alpha, beta, 0.0, rhs);
                }
            }
            if let Some(vs) = verts {
                // w = a' - ds*b' over the vertices of the next set
                let mut w_hi = f64::NEG_INFINITY;
                let mut w_lo = f64::INFINITY;
                for v in vs.iter() {
                    let w = v[0] - ds * v[1];
                    w_hi = w_hi.max(w);
                    w_lo = w_lo.min(w);
                }
                let m = margin * (1.0 + ds);
                out.z.push(Row { a: 1.0, b: ds, g: w_hi - m });
                out.z.push(Row { a: -1.0, b: -ds, g: -w_lo - m });
            }
        }
        Next::Tail { kappa, amin, amax } => {
            // eliminate u = -(a + ds*b) / (ds + kappa) and bound a[k+1] = -kappa * u
            let w = 1.0 / (ds + kappa);
            let p = std::mem::take(&mut out.p);
            let q = std::mem::take(&mut out.q);
            for r in &p {
                out.push(r[0] - w, r[1] - ds * w, 0.0, r[2]);
            }
            for r in &q {
                out.push(r[0] + w, r[1] + ds * w, 0.0, r[2]);
            }
            out.p = p;
            out.q = q;
            out.p.clear();
            out.q.clear();
            let ka = kappa * w;
            out.push(ka, ka * ds, 0.0, *amax - margin);
            out.push(-ka, -ka * ds, 0.0, -*amin - margin);
        }
    }
}

struct Anchors {
    head_amin: f64,
    head_amax: f64,
    tail_amin: f64,
    tail_amax: f64,
}

/// Flat storage of polygon rows per station.
#[derive(Default)]
struct CSets {
    off: Vec<usize>,
    rows: Vec<Row>,
}

impl CSets {
    fn get(&self, k: usize) -> &[Row] {
        &self.rows[self.off[k]..self.off[k + 1]]
    }
}

struct Scratch {
    rows: StageRows,
    stats: [usize; 7],
}

/// Backward pass. Controllable-set rows for stations `2..=n-2`, head interval of `b[1]`.
#[allow(clippy::too_many_arguments)]
fn backward(
    d: &Data,
    ws: &WorkingSet,
    sp: &StatePolys,
    anch: &Anchors,
    margin: f64,
    max_vertices: usize,
    sc: &mut Scratch,
) -> Option<(CSets, (f64, f64))> {
    let n = d.n;
    let t = n - 1; // tail anchor station
    let h = 1usize; // head anchor station
    let kappa_t = 1.5 * d.ds[t];
    let kappa_h = 1.5 * d.ds[0];
    let mut per_station: Vec<(usize, usize)> = vec![(0, 0); n + 1];
    let mut vert_range: Vec<(usize, usize)> = vec![(0, 0); n + 1];
    let mut rows_rev: Vec<Row> = Vec::with_capacity((t - h) * 12);
    let mut verts_rev: Vec<[f64; 2]> = Vec::with_capacity((t - h) * 12);
    let mut poly = Poly::new();
    sc.stats[6] += 1;
    for k in (h..t).rev() {
        let next = if k == t - 1 {
            Next::Tail {
                kappa: kappa_t,
                amin: anch.tail_amin,
                amax: anch.tail_amax,
            }
        } else {
            let (s0, s1) = per_station[k + 1];
            let (v0, v1) = vert_range[k + 1];
            Next::Poly(&rows_rev[s0..s1], Some(&verts_rev[v0..v1]))
        };
        stage_rows(d, ws, k, &next, margin, &mut sc.rows);
        if sc.rows.infeasible {
            return None;
        }
        let rows = &sc.rows;
        if k == h {
            let mut lo = anch.head_amin / kappa_h;
            let mut hi = anch.head_amax / kappa_h;
            let mut apply = |coef: f64, rhs: f64| {
                if coef > 1e-300 {
                    hi = hi.min(rhs / coef);
                } else if coef < -1e-300 {
                    lo = lo.max(rhs / coef);
                } else if rhs < -1e-12 {
                    hi = f64::NEG_INFINITY;
                }
            };
            for r in &rows.z {
                apply(r.a * kappa_h + r.b, r.g);
            }
            for p in rows.p.iter().chain(rows.cp.iter()) {
                for q in rows.q.iter().chain(rows.cq.iter()) {
                    apply((p[0] + q[0]) * kappa_h + (p[1] + q[1]), p[2] + q[2]);
                }
            }
            if !(lo <= hi) {
                return None;
            }
            let mut cs = CSets {
                off: vec![0; n + 2],
                rows: Vec::with_capacity(rows_rev.len()),
            };
            for st in 0..=n {
                cs.off[st] = cs.rows.len();
                let (s0, s1) = per_station[st];
                cs.rows.extend_from_slice(&rows_rev[s0..s1]);
            }
            cs.off[n + 1] = cs.rows.len();
            return Some((cs, (lo, hi)));
        }
        poly.set(&sp.pts[sp.off[k]..sp.off[k + 1]]);
        for r in &rows.z {
            if poly.clip(r.a, r.b, r.g) == Clip::Empty {
                return None;
            }
        }
        sc.stats[0] += 1;
        sc.stats[4] += rows.p.len() + rows.cp.len();
        sc.stats[5] += rows.q.len() + rows.cq.len();
        // pairs: own p x own q, own p x next q, next p x own q; next p x next q is the w-interval
        for (ps, qs) in [
            (&rows.p, &rows.q),
            (&rows.p, &rows.cq),
            (&rows.cp, &rows.q),
        ] {
            for p in ps.iter() {
                for q in qs.iter() {
                    let (ra, rb, rg) = (p[0] + q[0], p[1] + q[1], p[2] + q[2]);
                    sc.stats[1] += 1;
                    match poly.clip(ra, rb, rg) {
                        Clip::Empty => return None,
                        Clip::Clipped => sc.stats[2] += 1,
                        Clip::Unchanged => {}
                    }
                }
            }
        }
        let start = rows_rev.len();
        poly.simplify(max_vertices);
        poly.edges(&mut rows_rev);
        sc.stats[3] += rows_rev.len() - start;
        per_station[k] = (start, rows_rev.len());
        let vstart = verts_rev.len();
        verts_rev.extend_from_slice(poly.verts());
        vert_range[k] = (vstart, verts_rev.len());
    }
    None
}

/// Forward pass with *all* rows evaluated exactly at the actual state: the third-order rows at the
/// current station use the nonlinear form, the rows of the next station use the tangent at the
/// anchor. Returns `(a, b)` per station (scaled) and the stages at which no admissible `u`
/// existed (a compromise value is used there, so the profile is then only a reference).
#[allow(clippy::too_many_arguments)]
fn forward_exact(
    d: &Data,
    a_anchor: &[f64],
    csets: &CSets,
    b_head: f64,
    anch: &Anchors,
    margin: f64,
) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    let n = d.n;
    let t = n - 1;
    let h = 1usize;
    let kappa_t = 1.5 * d.ds[t];
    let kappa_h = 1.5 * d.ds[0];
    let (a_s, b_s) = (d.a_scale, d.b_scale);
    let mut a = vec![0.0; n + 1];
    let mut b = vec![0.0; n + 1];
    let mut fails: Vec<usize> = Vec::new();
    b[h] = b_head;
    a[h] = kappa_h * b_head;
    for k in h..t {
        let (x, y) = (a[k], b[k]);
        let ds = d.ds[k];
        let ds_o = ds * d.s_ref;
        let (a_o, b_o) = (x * a_s, y * b_s);
        let mut u_hi = f64::INFINITY;
        let mut u_lo = f64::NEG_INFINITY;
        // slope of the limiting row with respect to `u` (scaled units), for the tolerance below
        let mut slope_hi = 1.0_f64;
        let mut slope_lo = 1.0_f64;
        let mut fail = false;
        // third-order rows at station k: exact nonlinear form, c = (u - b) / ds
        let sqa = a_o.max(0.0).sqrt();
        if sqa > 1e-150 {
            for r in &d.jerk[d.jerk_off[k]..d.jerk_off[k + 1]] {
                let rhs = r[4] / sqa - (r[0] * a_o + r[1] * b_o + r[3]);
                if r[2].abs() <= 1e-300 {
                    if rhs < -1e-9 * r[4] / sqa {
                        fail = true;
                    }
                    continue;
                }
                let u_bound = (b_o + ds_o * rhs / r[2]) / b_s;
                if r[2] > 0.0 {
                    u_hi = u_hi.min(u_bound);
                } else {
                    u_lo = u_lo.max(u_bound);
                }
            }
        }
        // interval positivity: 2a + 2 ds b + ds u >= 0
        u_lo = u_lo.max(-(2.0 * x + 2.0 * ds * y) / ds);
        if k == t - 1 {
            // tail template determines u
            let u = -(x + ds * y) / (ds + kappa_t);
            let a1 = x + ds * (y + u);
            let mut bad = fail
                || a1 < anch.tail_amin - 1e-8
                || a1 > anch.tail_amax + 1e-8
                || u < u_lo - 1e-8 * (1.0 + u.abs())
                || u > u_hi + 1e-8 * (1.0 + u.abs());
            let u_o = u * b_s;
            let al = a_anchor[k + 1];
            let inv = 1.0 / al.sqrt();
            let inv32 = inv * inv * inv;
            for r in &d.jerk[d.jerk_off[k + 1]..d.jerk_off[k + 2]] {
                let a_lin = r[0] + 0.5 * r[4] * inv32;
                let hh = 1.5 * r[4] * inv - r[3];
                let lhs = a_lin * (a_o + ds_o * (b_o + u_o)) + r[1] * u_o + r[2] * (u_o - b_o) / ds_o;
                if lhs > hh + 1e-8 * r[4] * inv {
                    bad = true;
                }
            }
            if bad {
                fails.push(k);
            }
            a[k + 1] = a1;
            b[k + 1] = u;
            continue;
        }
        // third-order rows at station k+1: tangent at the anchor
        let al = a_anchor[k + 1];
        let inv = 1.0 / al.sqrt();
        let inv32 = inv * inv * inv;
        for r in &d.jerk[d.jerk_off[k + 1]..d.jerk_off[k + 2]] {
            let a_lin = r[0] + 0.5 * r[4] * inv32;
            let hh = 1.5 * r[4] * inv - r[3];
            let g = a_lin * ds_o + r[1] + r[2] / ds_o;
            let cst = a_lin * (a_o + ds_o * b_o) - r[2] * b_o / ds_o;
            let rhs = hh - cst;
            if g.abs() <= 1e-300 {
                if rhs < -1e-9 * r[4] * inv {
                    fail = true;
                }
                continue;
            }
            let u_bound = rhs / g / b_s;
            if g > 0.0 {
                u_hi = u_hi.min(u_bound);
            } else {
                u_lo = u_lo.max(u_bound);
            }
        }
        // second-order rows and speed cap at station k+1 (scaled)
        for r in &d.acc[d.acc_off[k + 1]..d.acc_off[k + 2]] {
            let nrm = r[0].hypot(r[1]);
            let coef = r[0] * ds + r[1];
            let rhs = r[2] - margin * nrm - r[0] * (x + ds * y);
            if coef.abs() <= 1e-300 {
                if rhs < -1e-9 * r[2].abs() {
                    fail = true;
                }
                continue;
            }
            if coef > 0.0 {
                if rhs / coef < u_hi {
                    u_hi = rhs / coef;
                    slope_hi = coef.abs() / nrm.max(1e-300);
                }
            } else if rhs / coef > u_lo {
                u_lo = rhs / coef;
                slope_lo = coef.abs() / nrm.max(1e-300);
            }
        }
        let amax_u = (d.amax[k + 1] - margin - x - ds * y) / ds;
        if amax_u < u_hi {
            u_hi = amax_u;
            slope_hi = ds;
        }
        // controllable set of the next station
        for r in csets.get(k + 1) {
            let coef = r.a * ds + r.b;
            let rhs = r.g - margin - r.a * (x + ds * y);
            if coef.abs() <= 1e-300 {
                if rhs < -1e-9 {
                    fail = true;
                }
                continue;
            }
            if coef > 0.0 {
                if rhs / coef < u_hi {
                    u_hi = rhs / coef;
                    slope_hi = coef.abs();
                }
            } else if rhs / coef > u_lo {
                u_lo = rhs / coef;
                slope_lo = coef.abs();
            }
        }
        if !u_hi.is_finite() {
            // no upper bound at all: fall back to the lower one (or zero)
            u_hi = if u_lo.is_finite() { u_lo } else { y };
            fail = true;
        }
        let width = if u_lo.is_finite() {
            u_hi - u_lo
        } else {
            f64::INFINITY
        };
        // a conflict that stays within the numerical margin of the limiting rows is accepted
        let tol_u = (1e-9 * (1.0 + u_hi.abs())).max(2.0 * margin / slope_hi.min(slope_lo).max(1e-12));
        if fail || width < -tol_u {
            fails.push(k);
        }
        let u = if width < 0.0 {
            0.5 * (u_hi + u_lo)
        } else {
            u_hi - (1e-9 * (1.0 + u_hi.abs())).min(0.5 * width)
        };
        a[k + 1] = (x + ds * (y + u)).max(0.0);
        b[k + 1] = u;
    }
    (a, b, fails)
}

fn estimate_time(s: &[f64], a: &[f64]) -> f64 {
    let mut t = 0.0;
    for k in 0..s.len() - 1 {
        let v = a[k].max(0.0).sqrt() + a[k + 1].max(0.0).sqrt();
        t += 2.0 * (s[k + 1] - s[k]) / v.max(1e-9);
    }
    t
}

fn solve_once(
    constraints: &Constraints,
    idx_s_start: usize,
    n_stations: usize,
    a_init: Option<&[f64]>,
    options: &Topp3FastOptions,
    limit_margin: f64,
) -> Result<Topp3FastResult, CoppError> {
    let t_setup = Instant::now();
    let n_st = n_stations;
    let err = |m: &str| CoppError::InvalidInput("topp3_fast".into(), m.into());
    if n_st < 6 {
        return Err(err("at least 6 stations are required"));
    }
    if let Some(a) = a_init {
        if a.len() != n_st || a.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(err("invalid a_init"));
        }
    }
    let s = constraints
        .s_vec(idx_s_start, idx_s_start + n_st)
        .map_err(|e| err(&format!("{e}")))?;
    let s_total = s[n_st - 1] - s[0];
    let s_ref = 0.05 * s_total;
    // scale of `a`: the largest finite speed cap (or the seed profile)
    let mut a_scale = a_init.map_or(0.0, |a| a.iter().cloned().fold(0.0, f64::max));
    if !(a_scale > 0.0) {
        for k in 0..n_st {
            let am = constraints.amax_unchecked(idx_s_start + k);
            if am.is_finite() {
                a_scale = a_scale.max(am);
            }
        }
    }
    if !(a_scale > 0.0) {
        return Err(err("no finite speed limit"));
    }
    let d = extract(constraints, idx_s_start, &s, a_scale, s_ref, limit_margin);
    let n = d.n;
    let margin = options.margin;
    let mut timing = Topp3FastTiming {
        setup_ms: t_setup.elapsed().as_secs_f64() * 1e3,
        ..Default::default()
    };

    let t_t2 = Instant::now();
    let floor = options.anchor_floor_rel * a_scale;
    let a_seed: Vec<f64> = match a_init {
        Some(a) => a.to_vec(),
        None => light_topp2(&d),
    };
    let mut a_anchor: Vec<f64> = a_seed
        .iter()
        .map(|v| (v * options.anchor_scale).max(floor))
        .collect();
    // reference b from the TOPP2 relation b = a'/2 (central differences)
    let mut b_ref: Vec<f64> = (0..=n)
        .map(|k| {
            let (k0, k1) = (k.saturating_sub(1), (k + 1).min(n));
            (a_anchor[k1] - a_anchor[k0]) / (2.0 * (s[k1] - s[k0]))
        })
        .collect();
    timing.topp2_ms = t_t2.elapsed().as_secs_f64() * 1e3;

    let all = options.working_set_utilization <= 0.0;
    let mut jerk_mask = vec![all; d.jerk.len()];
    let mut acc_mask = vec![all; d.acc.len()];
    let mut dirty = vec![true; n + 1];
    let mut ws = WorkingSet::default();
    let mut sp = StatePolys::default();
    let mut sc = Scratch {
        rows: StageRows::default(),
        stats: [0; 7],
    };
    let mut best: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut best_t = f64::INFINITY;
    let mut round_times = Vec::new();
    let mut converged = false;
    let rounds_wanted = options.max_rounds.max(1);
    let mut retries = 0usize;
    let mut round = 0usize;
    let mut attempts = 0usize;
    let mut anchor_backup: Option<Vec<f64>> = None;
    while round < rounds_wanted {
        attempts += 1;
        if attempts > rounds_wanted + 8 {
            break;
        }
        if retries >= 4 {
            jerk_mask.iter_mut().for_each(|m| *m = true);
            acc_mask.iter_mut().for_each(|m| *m = true);
            dirty.iter_mut().for_each(|m| *m = true);
        }
        let t0 = Instant::now();
        if !all {
            let sel = Selection {
                d: &d,
                ref_a: &a_anchor,
                ref_b: &b_ref,
                util_min: options.working_set_utilization,
                keep: options.working_set_keep,
            };
            sel.jerk(&mut jerk_mask);
            sel.acc(&mut acc_mask, &mut dirty);
        }
        if dirty.iter().any(|v| *v) || sp.off.is_empty() {
            build_state_polys(&d, &acc_mask, margin, &mut sp);
            dirty.iter_mut().for_each(|v| *v = false);
        }
        build_working_set(&d, &jerk_mask, &a_anchor, &mut ws);
        let (hmax, hmin) =
            constraints.stationary_constraint_topp3::<false>(&a_anchor, idx_s_start, 1);
        let (tmax, tmin) = constraints.stationary_constraint_topp3::<true>(&a_anchor, idx_s_start, 1);
        let anch = Anchors {
            head_amin: hmin / d.a_scale,
            head_amax: if hmax.is_finite() { hmax * (1.0 - limit_margin) / d.a_scale } else { BIG },
            tail_amin: tmin / d.a_scale,
            tail_amax: if tmax.is_finite() { tmax * (1.0 - limit_margin) / d.a_scale } else { BIG },
        };
        timing.linearize_ms += t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let bw = backward(&d, &ws, &sp, &anch, margin, options.max_poly_vertices, &mut sc);
        timing.backward_ms += t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        let outcome = match bw {
            Some((csets, (lo, hi))) => {
                let b_head = hi - (1e-9 * (1.0 + hi.abs())).min(0.5 * (hi - lo));
                Some(forward_exact(&d, &a_anchor, &csets, b_head, &anch, margin))
            }
            None => None,
        };
        timing.forward_ms += t2.elapsed().as_secs_f64() * 1e3;
        let Some((a_s, b_s, fails)) = outcome else {
            // anchors taken from an inexact profile can make the inner approximation empty:
            // go back to the previous anchors first, the working set stays enlarged
            if let Some(previous) = anchor_backup.take() {
                a_anchor = previous;
                continue;
            }
            // backward pass infeasible with the working set: enable every row
            if all_masked(&jerk_mask, &acc_mask) {
                if best.is_some() {
                    break;
                }
                return Err(CoppError::Infeasible(
                    "topp3_fast".into(),
                    "backward pass found no admissible profile".into(),
                ));
            }
            jerk_mask.iter_mut().for_each(|m| *m = true);
            acc_mask.iter_mut().for_each(|m| *m = true);
            dirty.iter_mut().for_each(|m| *m = true);
            continue;
        };
        let a: Vec<f64> = a_s.iter().map(|v| v * d.a_scale).collect();
        let b: Vec<f64> = b_s.iter().map(|v| v * d.b_scale).collect();
        let clean = fails.is_empty();
        log::debug!(
            "topp3_fast pass {attempts}: {} failing stages (first {:?})",
            fails.len(),
            fails.iter().take(4).collect::<Vec<_>>()
        );
        let t_est = estimate_time(&d.s_orig, &a);
        anchor_backup = if clean { None } else { Some(std::mem::take(&mut a_anchor)) };
        a_anchor = a.iter().map(|v| v.max(floor)).collect();
        b_ref = b.clone();
        if !clean {
            // enlarge the working set around the failing stages, the profile is the next reference
            retries += 1;
            for &stage in &fails {
                let lo = stage.saturating_sub(3);
                let hi = (stage + 3).min(n);
                for k in lo..=hi {
                    for m in &mut jerk_mask[d.jerk_off[k]..d.jerk_off[k + 1]] {
                        *m = true;
                    }
                    for m in &mut acc_mask[d.acc_off[k]..d.acc_off[k + 1]] {
                        *m = true;
                    }
                    dirty[k] = true;
                }
            }
            continue;
        }
        round_times.push(t_est);
        let improvement = (best_t - t_est) / best_t.min(1e30);
        if t_est < best_t {
            best_t = t_est;
            best = Some((a, b));
        }
        round += 1;
        if round >= 2 && improvement < options.rel_improvement_stop {
            converged = true;
            break;
        }
    }
    let ws_rows = (
        jerk_mask.iter().filter(|m| **m).count() + acc_mask.iter().filter(|m| **m).count(),
        jerk_mask.len() + acc_mask.len(),
    );
    timing.stats = sc.stats;
    let (a, b) = match best {
        Some(v) => v,
        None => {
            return Err(CoppError::Infeasible(
                "topp3_fast".into(),
                "no verified profile".into(),
            ));
        }
    };
    Ok(Topp3FastResult {
        profile: Topp3Profile::new(a, b, (1, 1)),
        round_times,
        working_set_rows: ws_rows,
        passes: attempts,
        status: if converged {
            Topp3FastStatus::Converged
        } else {
            Topp3FastStatus::MaxRounds
        },
        timing,
    })
}

fn all_masked(jerk_mask: &[bool], acc_mask: &[bool]) -> bool {
    jerk_mask.iter().all(|m| *m) && acc_mask.iter().all(|m| *m)
}

/// Fast TOPP3 for rest-to-rest motion over the stations `[idx_s_start, idx_s_start + n_stations)`
/// of `constraints`.
///
/// The constraint rows are used exactly as the Clarabel based solvers use them (so the cartesian
/// 16/32-direction polygons of an application are fine); no linearization has to be prepared.
///
/// * `a_init` optionally seeds the linearization anchors (for example the TOPP2-RA profile). When
///   it is `None` a light internal TOPP2 estimate is used.
/// * `a_boundary` and `b_boundary` are `(start, end)` values of `a = s_dot^2` and `b = s_ddot`.
///   Only rest-to-rest `(0, 0)` boundaries are supported at the moment.
///
/// If the regular run finds no admissible profile (for example because of round-off at an almost
/// degenerate station), the problem is retried with slightly smaller limits; such a result is
/// feasible but conservative and flagged with [`Topp3FastStatus::Degraded`]. An error is only
/// returned for invalid input or when even the tightened problems are infeasible.
///
/// # Errors
/// [`CoppError::InvalidInput`] for invalid input and [`CoppError::Infeasible`] when no profile
/// exists.
pub fn topp3_fast(
    constraints: &Constraints,
    idx_s_start: usize,
    n_stations: usize,
    a_init: Option<&[f64]>,
    a_boundary: (f64, f64),
    b_boundary: (f64, f64),
    options: &Topp3FastOptions,
) -> Result<Topp3FastResult, CoppError> {
    if a_boundary != (0.0, 0.0) || b_boundary != (0.0, 0.0) {
        return Err(CoppError::InvalidInput(
            "topp3_fast".into(),
            "only rest-to-rest boundaries (a = b = 0 at both ends) are supported".into(),
        ));
    }
    if !(0.0..0.5).contains(&options.limit_margin) {
        return Err(CoppError::InvalidInput(
            "topp3_fast".into(),
            "limit_margin must lie in [0, 0.5)".into(),
        ));
    }
    let first = solve_once(
        constraints,
        idx_s_start,
        n_stations,
        a_init,
        options,
        options.limit_margin,
    );
    match first {
        Ok(result) => Ok(result),
        Err(CoppError::Infeasible(..)) => {
            // conservative second chances: slightly and then clearly smaller limits
            let mut relaxed = options.clone();
            relaxed.margin = (options.margin * 1e3).max(1e-6);
            relaxed.max_poly_vertices = options.max_poly_vertices + 4;
            let mut last = first;
            for extra in [0.02, 0.1, 0.3] {
                let margin = (options.limit_margin + extra).min(0.45);
                match solve_once(constraints, idx_s_start, n_stations, a_init, &relaxed, margin) {
                    Ok(mut result) => {
                        result.status = Topp3FastStatus::Degraded;
                        return Ok(result);
                    }
                    Err(e @ CoppError::Infeasible(..)) => last = Err(e),
                    Err(e) => return Err(e),
                }
            }
            last
        }
        Err(e) => Err(e),
    }
}
