//! Reachable-set construction for second-order path parameterization.
//!
//! # Method identity
//! This module implements the reachable-set stage via **Reachability Analysis (RA)** in
//! a **Dynamic Programming (DP)** compatible form, which can be used by:
//! - **Time-Optimal Path Parameterization (TOPP2)**,
//! - **Convex-Objective Path Parameterization (COPP2)**.
//!
//! # Discrete variables (local notation)
//! On a path grid `s[0..=n]`:
//! - `a[k]` denotes $\dot{s}_k^2$ (nonnegative scalar state);
//! - reachable interval at station `k` is `[a_min[k], a_max[k]]`.
//!
//! # High-level pipeline
//! 1. Validate boundary feasibility at both interval ends.
//! 2. Backward pass from terminal boundary to construct feasible intervals.
//! 3. Optional forward clipping (when bidirectional mode is enabled) to enforce start boundary.
//! 4. Return interval arrays `a_min` / `a_max` for downstream solvers.

use crate::copp::constraints::{Topp2RowVisitor, Topp2Rows};
use crate::copp::copp2::formulation::Topp2Problem;
use crate::copp::{ApproxOrdering, approx_order, approx_order_of};
use crate::diag::{
    CoppError, DebugVerboser, SilentVerboser, SummaryVerboser, TraceVerboser, Verboser, Verbosity,
    check_abs_rel_tol, check_strictly_positive, format_duration_human,
};
use crate::math::numerical::{
    EPS_ZERO, LP_BOUND, Lp1dStream, Lp2dWarmStart, LpToleranceOptions, lp_1d, lp_2d_incre_max_y,
    lp_2d_max_y_warm_fast, normalize_lp2d, normalize_lp2d_row,
};
use core::f64;

/// Reachable intervals of $a(s)=\dot{s}^2$ for TOPP2/COPP2.
/// For each point `s[k]`, the reachable set is `a_min[k] <= a[k] <= a_max[k]`.
pub struct ReachSet2 {
    /// Upper reachable bound `a_max[k]` at each station.
    pub a_max: Vec<f64>,
    /// Lower reachable bound `a_min[k]` at each station.
    pub a_min: Vec<f64>,
}

/// Compute backward-only reachable intervals of $a(s)=\dot{s}^2$ using Reachability Analysis.
///
/// Performs a single backward pass from the terminal boundary; the start boundary
/// is **not** enforced.  Use this when only the terminal state is constrained, or
/// as an intermediate step before bidirectional analysis.
///
/// # Returns
/// [`ReachSet2`](crate::solver::reach_set2::ReachSet2) with `a_min[k] <= a[k] <= a_max[k]` for every station.
///
/// # Errors
/// Returns [`CoppError`](crate::diag::CoppError) when boundary states are infeasible, LP subproblems fail,
/// or numerical comparisons violate configured tolerances.
///
/// # Contract
/// - `problem` indices and boundaries must be consistent with the constraints domain.
/// - `options` tolerances must be positive and numerically meaningful.
#[inline]
pub fn reach_set2_backward(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
) -> Result<ReachSet2, CoppError> {
    match options.verbosity {
        Verbosity::Silent => reach_set2_core::<false>(problem, (options, SilentVerboser)),
        Verbosity::Summary => reach_set2_core::<false>(problem, (options, SummaryVerboser::new())),
        Verbosity::Debug => reach_set2_core::<false>(problem, (options, DebugVerboser::new())),
        Verbosity::Trace => reach_set2_core::<false>(problem, (options, TraceVerboser::new())),
    }
}

/// Compute bidirectional reachable intervals of $a(s)=\dot{s}^2$.
///
/// Performs a backward pass then clips the result with a forward pass to enforce
/// **both** the start and terminal boundary constraints simultaneously.
///
/// # Returns
/// [`ReachSet2`](crate::solver::reach_set2::ReachSet2) with `a_min[k] <= a[k] <= a_max[k]` for every station.
///
/// # Errors
/// Returns [`CoppError`](crate::diag::CoppError) when boundary states are infeasible, LP subproblems fail,
/// or numerical comparisons violate configured tolerances.
///
/// # Contract
/// - `problem` indices and boundaries must be consistent with the constraints domain.
/// - `options` tolerances must be positive and numerically meaningful.
#[inline]
pub fn reach_set2_bidirectional(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
) -> Result<ReachSet2, CoppError> {
    match options.verbosity {
        Verbosity::Silent => reach_set2_core::<true>(problem, (options, SilentVerboser)),
        Verbosity::Summary => reach_set2_core::<true>(problem, (options, SummaryVerboser::new())),
        Verbosity::Debug => reach_set2_core::<true>(problem, (options, DebugVerboser::new())),
        Verbosity::Trace => reach_set2_core::<true>(problem, (options, TraceVerboser::new())),
    }
}

/// Core RA implementation with layered verbosity.
fn reach_set2_core<const BIDIRECTION: bool>(
    problem: &Topp2Problem,
    options_verboser: (&ReachSet2Options, impl Verboser),
) -> Result<ReachSet2, CoppError> {
    let (options, mut verboser) = options_verboser;
    if verboser.is_enabled(Verbosity::Summary) {
        verboser.record_start_time();
        crate::verbosity_log!(
            crate::diag::Verbosity::Summary,
            "reach_set2 started: {} <= idx_s <= {}, a_start = {}, a_final = {}.",
            problem.idx_s_interval.0,
            problem.idx_s_interval.1,
            problem.a_boundary.0,
            problem.a_boundary.1,
        );
        if BIDIRECTION {
            crate::verbosity_log!(
                crate::diag::Verbosity::Summary,
                "Bidirectional reachable set will be computed."
            );
        } else {
            crate::verbosity_log!(
                crate::diag::Verbosity::Summary,
                "Backward reachable set will be computed."
            );
        }
    }

    let (idx_s_start, idx_s_final) = problem.idx_s_interval;
    let mut rows = problem.constraints.topp2_rows();
    let a_max_0 = rows.amax(problem.idx_s_interval.0);
    if matches!(
        approx_order(
            problem.a_boundary.0,
            a_max_0,
            options.a_cmp_abs_tol,
            options.a_cmp_rel_tol,
        ),
        ApproxOrdering::Greater
    ) {
        let err = CoppError::Infeasible(
            "reach_set2".into(),
            format!(
                "The initial state a_start = {} cannot be greater than the maximum feasible state a_max[0] = {a_max_0} at idx_s_start = {idx_s_start}",
                problem.a_boundary.0,
            ),
        );
        if verboser.is_enabled(Verbosity::Debug) {
            crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
        } else if verboser.is_enabled(Verbosity::Summary) {
            crate::verbosity_log!(
                crate::diag::Verbosity::Debug,
                "reach_set2: the backward pass failed at index {idx_s_start} due to infeasibility of the initial state."
            );
        }
        return Err(err);
    }
    let a_max_f = rows.amax(problem.idx_s_interval.1);
    if matches!(
        approx_order(
            problem.a_boundary.1,
            a_max_f,
            options.a_cmp_abs_tol,
            options.a_cmp_rel_tol,
        ),
        ApproxOrdering::Greater
    ) {
        let err = CoppError::Infeasible(
            "reach_set2".into(),
            format!(
                "The final state a_final = {} cannot be greater than the maximum feasible state a_max[n] = {a_max_f} at idx_s_final = {idx_s_final}",
                problem.a_boundary.1,
            ),
        );
        if verboser.is_enabled(Verbosity::Debug) {
            crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
        } else if verboser.is_enabled(Verbosity::Summary) {
            crate::verbosity_log!(
                crate::diag::Verbosity::Debug,
                "reach_set2: the backward pass failed at index {idx_s_final} due to infeasibility of the final state."
            );
        }
        return Err(err);
    }

    // Step 1. Initialize a_max and a_min at s_final
    let n = idx_s_final - idx_s_start;
    let mut a_max = vec![f64::INFINITY; n + 1];
    let mut a_min = vec![0.0; n + 1];
    *a_max.last_mut().unwrap() = problem.a_boundary.1;
    *a_min.last_mut().unwrap() = problem.a_boundary.1;
    // Step 2. Backward pass
    if verboser.is_enabled(Verbosity::Debug) {
        crate::verbosity_log!(crate::diag::Verbosity::Summary, "Backward pass started.");
    }

    let mut a_b = Vec::<(f64, f64, f64)>::with_capacity(3 + 2 * problem.constraints.acc_rows());
    let mut a_max_next = problem.a_boundary.1;
    let mut a_min_next = problem.a_boundary.1;
    // Plain slices and an index: the station loop carries nothing but `k`.
    let (a_max_all, a_min_all) = (&mut a_max[..n], &mut a_min[..n]);
    // Ordering of `a_max_next` against `a_min_next`. The closing check of a
    // step compares the same pair, so it leaves this behind for the next one.
    let mut order_next = approx_order(
        a_max_next,
        a_min_next,
        options.a_cmp_abs_tol,
        options.a_cmp_rel_tol,
    );
    for k in (0..n).rev() {
        let (a_max_k, a_min_k) = (&mut a_max_all[k], &mut a_min_all[k]);
        let idx_s = idx_s_start + k;
        if verboser.is_enabled(Verbosity::Trace) {
            crate::verbosity_log!(
                crate::diag::Verbosity::Summary,
                "\tBackward pass at k = {k} (idx_s = {idx_s}) to compute a[k]: {a_min_next} <= a[k+1] <= {a_max_next}."
            );
        }

        // Rows of this step, as `r.0 * a[k+1] + r.1 * a[k] <= r.2` with unit
        // normals: `a[k+1] <= a_max_next`, `-a[k+1] <= -a_min_next`,
        // `a[k] <= amax[k]`, then the second-order rows. They are produced
        // once and every 1D reduction over them is taken in that same pass.
        let amax_k = rows.amax(idx_s);
        let (a_max_curr, a_min_curr) = match order_next {
            ApproxOrdering::Equal => {
                let a_next_mid = 0.5 * (a_max_next + a_min_next);
                if verboser.is_enabled(Verbosity::Trace) {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Summary,
                        "\t\ta[k+1] = {a_next_mid}"
                    );
                }
                // r.1 * a[k] <= r.2 - r.0 * a[k+1]
                let mut lp = Lp1dStream::new();
                lp.push(1.0, amax_k - 0.0 * a_next_mid, options.lp_feas_tol);
                rows.visit_acc_topp2::<true>(idx_s, |a, b, c| {
                    let r = normalize_lp2d_row((a, b, c));
                    lp.push(r.1, r.2 - r.0 * a_next_mid, options.lp_feas_tol);
                });
                lp.finish_autonan(options.lp_feas_tol)
            }
            ApproxOrdering::Greater => {
                if verboser.is_enabled(Verbosity::Trace) {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Summary,
                        "\t\t{a_min_next} <= a[k+1] <= {a_max_next}"
                    );
                }
                let a_min_seed = *a_min_k;
                let (a_max_curr, a_min_curr, flag_need_min) = backward_step_interval(
                    &mut rows,
                    &mut a_b,
                    idx_s,
                    amax_k,
                    (a_max_next, a_min_next),
                    a_min_seed,
                    options.lp_feas_tol,
                );
                if verboser.is_enabled(Verbosity::Trace) {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Summary,
                        "\t\tBackward skip checks at idx_s = {idx_s}: need_max = true, need_min = {flag_need_min}."
                    );
                }
                (a_max_curr, a_min_curr)
            }
            ApproxOrdering::Less => {
                let err = CoppError::Infeasible(
                    "reach_set2".into(),
                    format!(
                        "The reachable set is empty at index {idx_s} during the backward pass where a_max_next = {a_max_next}, a_min_next = {a_min_next}"
                    ),
                );
                if verboser.is_enabled(Verbosity::Debug) {
                    crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
                } else if verboser.is_enabled(Verbosity::Summary) {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Debug,
                        "reach_set2: the backward pass failed at index {idx_s} due to infeasibility."
                    );
                }
                return Err(err);
            }
        };

        if a_max_curr.is_nan() || a_min_curr.is_nan() {
            let err = CoppError::Infeasible(
                "reach_set2".into(),
                format!(
                    "The reachable set is empty at index {idx_s} during the backward pass where a_max = {a_max_curr}, a_min = {a_min_curr}"
                ),
            );
            if verboser.is_enabled(Verbosity::Debug) {
                crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
            } else if verboser.is_enabled(Verbosity::Summary) {
                crate::verbosity_log!(
                    crate::diag::Verbosity::Debug,
                    "reach_set2: the backward pass failed at index {idx_s} due to infeasibility."
                );
            }
            return Err(err);
        }
        if verboser.is_enabled(Verbosity::Trace) {
            crate::verbosity_log!(
                crate::diag::Verbosity::Summary,
                "\t\tBackward LP result at k = {k}: {a_min_curr} <= a[k] <= {a_max_curr}."
            );
        }

        *a_max_k = a_max_curr.min(amax_k);
        *a_min_k = a_min_curr.max(0.0);

        if verboser.is_enabled(Verbosity::Trace) {
            crate::verbosity_log!(
                crate::diag::Verbosity::Summary,
                "\t\tAfter clipping with path constraints at k = {k}: {} <= a[k] <= {}.",
                *a_min_k,
                *a_max_k
            );
        }

        // The interval endpoints are computed from the next interval by subtraction, so
        // rounding is at the scale of `a_max_next`, not of the endpoints themselves.
        // `approx_order` of the two endpoints, once with the absolute tolerance
        // widened to the scale of `a_max_next` and, where the interval stays as
        // it is, once more with the plain one for the next step.
        let a_cmp_rel = options.a_cmp_rel_tol * a_max_k.abs().max(a_min_k.abs());
        let a_cmp_dx = *a_max_k - *a_min_k;
        match approx_order_of(
            a_cmp_dx,
            options
                .a_cmp_abs_tol
                .max(options.a_cmp_rel_tol * a_max_next.abs())
                .max(a_cmp_rel),
        ) {
            ApproxOrdering::Less => {
                let err = CoppError::Infeasible(
                    "reach_set2".into(),
                    format!(
                        "The reachable set is empty at k = {k} (idx_s = {idx_s}) during the backward pass where a_max = {a_max_k}, a_min = {a_min_k}"
                    ),
                );
                if verboser.is_enabled(Verbosity::Debug) {
                    crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
                } else if verboser.is_enabled(Verbosity::Summary) {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Debug,
                        "reach_set2: the backward pass failed at k = {k} (idx_s = {idx_s}) due to infeasibility."
                    );
                }
                return Err(err);
            }
            ApproxOrdering::Equal => {
                if verboser.is_enabled(Verbosity::Debug) && k < n - 1 {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Summary,
                        "The backward reachable set at k = {k} (idx_s = {idx_s}) is degenerate since a_max = {a_max_k} and a_min = {a_min_k} are approximately equal."
                    );
                }
                *a_max_k = 0.5 * (*a_max_k + *a_min_k);
                *a_min_k = *a_max_k;
                order_next = approx_order(
                    *a_max_k,
                    *a_min_k,
                    options.a_cmp_abs_tol,
                    options.a_cmp_rel_tol,
                );
            }
            ApproxOrdering::Greater => {
                order_next = approx_order_of(a_cmp_dx, options.a_cmp_abs_tol.max(a_cmp_rel));
            }
        }
        a_max_next = *a_max_k;
        a_min_next = *a_min_k;

        if verboser.is_enabled(Verbosity::Trace) {
            crate::verbosity_log!(
                crate::diag::Verbosity::Summary,
                "\t\tBackward propagated interval to k-1: {a_min_next} <= a[k] <= {a_max_next}."
            );
        }
    }

    if BIDIRECTION {
        if verboser.is_enabled(Verbosity::Debug) {
            crate::verbosity_log!(crate::diag::Verbosity::Summary, "Forward pass started.");
        }

        *a_max.first_mut().unwrap() = problem.a_boundary.0;
        *a_min.first_mut().unwrap() = problem.a_boundary.0;
        let mut a_max_prev = problem.a_boundary.0;
        let mut a_min_prev = problem.a_boundary.0;
        for (k, (a_max_k, a_min_k)) in a_max.iter_mut().zip(a_min.iter_mut()).enumerate().skip(1) {
            let idx_s = idx_s_start + k;
            if verboser.is_enabled(Verbosity::Trace) {
                crate::verbosity_log!(
                    crate::diag::Verbosity::Summary,
                    "\tForward pass at k = {k} (idx_s = {idx_s}): prev interval {} <= a[k-1] <= {}, backward interval {} <= a[k] <= {}.",
                    a_min_prev,
                    a_max_prev,
                    *a_min_k,
                    *a_max_k
                );
            }

            a_b.clear();
            a_b.push((1.0, 0.0, a_max_prev));
            a_b.push((-1.0, 0.0, -a_min_prev));
            a_b.push((0.0, 1.0, rows.amax(idx_s)));
            rows.fill_acc_topp2::<false>(&mut a_b, idx_s_start + k - 1);
            // a_b.0 * a[k-1] + a_b.1 * a[k] <= a_b.2
            // The three leading rows are unit rows already.
            normalize_lp2d(&mut a_b[3..]);

            let a_prev_mid = 0.5 * (a_max_prev + a_min_prev);
            let (a_max_curr, a_min_curr) = match approx_order(
                a_max_prev,
                a_min_prev,
                options.a_cmp_abs_tol,
                options.a_cmp_rel_tol,
            ) {
                ApproxOrdering::Equal => {
                    lp_1d::<true>(
                        a_b.iter().skip(2).map(|&coeffs| {
                            // coeffs.0 * a_prev  + coeffs.1* a_curr <= coeffs.2
                            // coeffs.1 * a_curr <= coeffs.2 - coeffs.0 * a_prev
                            (coeffs.1, coeffs.2 - coeffs.0 * a_prev_mid)
                        }),
                        &LpToleranceOptions::with_feas_tol(options.lp_feas_tol),
                    )
                }
                ApproxOrdering::Greater => {
                    // Check whether the forward pass of `amax_curr` can be skipped
                    let (a_test_max, a_test_min) = lp_1d::<true>(
                        a_b.iter().skip(2).map(|&coeffs| {
                            // coeffs.0 * a_prev  + coeffs.1* a_curr <= coeffs.2
                            // coeffs.0 * a_prev <= coeffs.2 - coeffs.1 * a_curr
                            (coeffs.0, coeffs.2 - coeffs.1 * *a_max_k)
                        }),
                        &LpToleranceOptions::with_feas_tol(options.lp_feas_tol),
                    );
                    let flag_need_max = a_test_max.is_nan()
                        || a_test_min.is_nan()
                        || a_test_max < a_min_prev
                        || a_test_max > a_max_prev;
                    // Check whether the forward pass of `amin_curr` can be skipped
                    let (a_test_max, a_test_min) = lp_1d::<true>(
                        a_b.iter().skip(2).map(|&coeffs| {
                            // coeffs.0 * a_prev  + coeffs.1* a_curr <= coeffs.2
                            // coeffs.0 * a_prev <= coeffs.2 - coeffs.1 * a_curr
                            (coeffs.0, coeffs.2 - coeffs.1 * *a_min_k)
                        }),
                        &LpToleranceOptions::with_feas_tol(options.lp_feas_tol),
                    );
                    let flag_need_min = a_test_max.is_nan()
                        || a_test_min.is_nan()
                        || a_test_max < a_min_prev
                        || a_test_max > a_max_prev;

                    if verboser.is_enabled(Verbosity::Trace) {
                        crate::verbosity_log!(
                            crate::diag::Verbosity::Summary,
                            "\t\tForward skip checks at idx_s = {idx_s}: need_max = {flag_need_max}, need_min = {flag_need_min}."
                        );
                    }

                    // forward and backward is the same
                    match (flag_need_max, flag_need_min) {
                        (true, true) => backward_bound_a_next::<true, true>(
                            &mut a_b,
                            a_prev_mid,
                            options.lp_feas_tol,
                        ),
                        (true, false) => (
                            backward_bound_a_next::<true, false>(
                                &mut a_b,
                                a_prev_mid,
                                options.lp_feas_tol,
                            )
                            .0,
                            *a_min_k,
                        ),
                        (false, true) => (
                            *a_max_k,
                            backward_bound_a_next::<false, true>(
                                &mut a_b,
                                a_prev_mid,
                                options.lp_feas_tol,
                            )
                            .1,
                        ),
                        (false, false) => (*a_max_k, *a_min_k),
                    }
                }
                ApproxOrdering::Less => {
                    let err = CoppError::Infeasible(
                        "reach_set2".into(),
                        format!(
                            "The reachable set is empty at index {idx_s} during the forward pass where a_max_prev = {a_max_prev}, a_min_prev = {a_min_prev}"
                        ),
                    );
                    if verboser.is_enabled(Verbosity::Debug) {
                        crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
                    } else if verboser.is_enabled(Verbosity::Summary) {
                        crate::verbosity_log!(
                            crate::diag::Verbosity::Debug,
                            "reach_set2: the forward pass failed at index {idx_s} due to infeasibility."
                        );
                    }
                    return Err(err);
                }
            };

            if verboser.is_enabled(Verbosity::Trace) {
                crate::verbosity_log!(
                    crate::diag::Verbosity::Summary,
                    "\t\tForward LP result at idx_s = {idx_s}: {a_min_curr} <= a[k] <= {a_max_curr}."
                );
            }

            if a_max_curr.is_nan() || a_min_curr.is_nan() {
                let err = CoppError::Infeasible(
                    "reach_set2".into(),
                    format!(
                        "The reachable set is empty at index {idx_s} during the forward pass where a_max = {a_max_curr}, a_min = {a_min_curr}"
                    ),
                );
                if verboser.is_enabled(Verbosity::Debug) {
                    crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
                } else if verboser.is_enabled(Verbosity::Summary) {
                    crate::verbosity_log!(
                        crate::diag::Verbosity::Debug,
                        "reach_set2: the forward pass failed at index {idx_s} due to infeasibility."
                    );
                }
                return Err(err);
            }

            let a_prev_scale = a_max_prev.abs();
            a_max_prev = a_max_curr.min(*a_max_k);
            a_min_prev = a_min_curr.max(*a_min_k);
            if verboser.is_enabled(Verbosity::Trace) {
                crate::verbosity_log!(
                    crate::diag::Verbosity::Summary,
                    "\t\tAfter intersecting with backward interval at idx_s = {idx_s}: {a_min_prev} <= a[k] <= {a_max_prev}."
                );
            }
            match approx_order(
                a_max_prev,
                a_min_prev,
                options
                    .a_cmp_abs_tol
                    .max(options.a_cmp_rel_tol * a_prev_scale),
                options.a_cmp_rel_tol,
            ) {
                ApproxOrdering::Less => {
                    let err = CoppError::Infeasible(
                        "reach_set2".into(),
                        format!(
                            "The reachable set is empty at index {idx_s} during the forward pass where a_max = {a_max_prev}, a_min = {a_min_prev}"
                        ),
                    );
                    if verboser.is_enabled(Verbosity::Debug) {
                        crate::verbosity_log!(crate::diag::Verbosity::Summary, "{err:?}");
                    } else if verboser.is_enabled(Verbosity::Summary) {
                        crate::verbosity_log!(
                            crate::diag::Verbosity::Debug,
                            "reach_set2: the forward pass failed at index {idx_s} due to infeasibility."
                        );
                    }
                    return Err(err);
                }
                ApproxOrdering::Equal => {
                    if verboser.is_enabled(Verbosity::Debug) && k < n - 1 {
                        crate::verbosity_log!(
                            crate::diag::Verbosity::Summary,
                            "The forward reachable set at idx_s = {idx_s} is degenerate since a_max_prev and a_min_prev are approximately equal at {a_prev_mid}."
                        );
                    }
                    a_max_prev = 0.5 * (a_max_prev + a_min_prev);
                    a_min_prev = a_max_prev;
                }
                ApproxOrdering::Greater => {}
            }
            if verboser.is_enabled(Verbosity::Trace) {
                crate::verbosity_log!(
                    crate::diag::Verbosity::Summary,
                    "\t\tForward propagated interval to next step: {a_min_prev} <= a[k] <= {a_max_prev}."
                );
            }
            *a_max_k = a_max_prev;
            *a_min_k = a_min_prev;
        }
    }

    if verboser.is_enabled(Verbosity::Summary) {
        crate::verbosity_log!(
            crate::diag::Verbosity::Summary,
            "reach_set2: {}backward total elapsed time = {}.",
            if BIDIRECTION { "forward + " } else { "" },
            format_duration_human(verboser.elapsed())
        );
    }

    Ok(ReachSet2 { a_max, a_min })
}

/// One backward step from a proper interval `a_next.1 < a_next.0` of `a[k+1]`.
///
/// Returns `(a_max_curr, a_min_curr, need_min)`, where `need_min` tells whether
/// the lower bound had to be solved for instead of keeping `a_min_seed`.
///
/// Kept out of line: the station loop around it is large, and on its own this
/// step holds the row cursor and the running reductions in registers.
#[inline(never)]
fn backward_step_interval(
    rows: &mut Topp2Rows<'_>,
    a_b: &mut Vec<(f64, f64, f64)>,
    idx_s: usize,
    amax_k: f64,
    a_next: (f64, f64),
    a_min_seed: f64,
    lp_feas_tol: f64,
) -> (f64, f64, bool) {
    let (a_max_next, a_min_next) = a_next;
    let a_next_mid = 0.5 * (a_max_next + a_min_next);
    // Rows of this step, as `r.0 * a[k+1] + r.1 * a[k] <= r.2` with unit
    // normals: `a[k+1] <= a_max_next`, `-a[k+1] <= -a_min_next`,
    // `a[k] <= amax[k]`, then the second-order rows. They are produced
    // once and every 1D reduction over them is taken in that same pass.
    // Alongside the rows:
    // - the test whether the solve for `a_min[k]` can be skipped,
    //   r.0 * a[k+1] <= r.2 - r.1 * a_min[k];
    // - an upper bound of `a[k]` over the `a[k+1]` box, from every
    //   row with a positive `a[k]` coefficient. The incremental LP
    //   only moves its start point down along `a[k]`, so it has to
    //   start at or above the true maximum.
    let a_next_abs = a_max_next.abs().max((-a_min_next).abs());
    let mut reductions = BackwardReductions {
        skip_test: Lp1dStream::new(),
        a_curr_upper: f64::INFINITY.min((amax_k + 0.0 * a_next_abs) / 1.0),
        a_min_seed,
        a_next_abs,
        lp_feas_tol,
    };
    reductions
        .skip_test
        .push_zero(amax_k - 1.0 * a_min_seed, lp_feas_tol);
    a_b.clear();
    a_b.extend_from_slice(&[
        (1.0, 0.0, a_max_next),
        (-1.0, 0.0, -a_min_next),
        (0.0, 1.0, amax_k),
    ]);
    rows.fill_acc_topp2_normalized::<true, _>(a_b, idx_s, &mut reductions);
    let a_curr_upper = reductions.a_curr_upper;
    let (a_test_max, a_test_min) = reductions.skip_test.finish_autonan(lp_feas_tol);
    let flag_need_min = a_test_max.is_nan()
        || a_test_min.is_nan()
        || a_test_max < a_min_next
        || a_test_max > a_max_next;
    if flag_need_min {
        let (a_max_curr, a_min_curr) =
            backward_bound_from_upper::<true, true>(a_b, a_next_mid, a_curr_upper, lp_feas_tol);
        (a_max_curr, a_min_curr, true)
    } else {
        (
            backward_bound_from_upper::<true, false>(a_b, a_next_mid, a_curr_upper, lp_feas_tol).0,
            a_min_seed,
            false,
        )
    }
}

/// The 1D reductions [`backward_step_interval`] takes over the rows while they
/// are produced.
struct BackwardReductions {
    /// `r.0 * a[k+1] <= r.2 - r.1 * a_min_seed`.
    skip_test: Lp1dStream,
    /// Upper bound of `a[k]` over the `a[k+1]` box.
    a_curr_upper: f64,
    a_min_seed: f64,
    a_next_abs: f64,
    lp_feas_tol: f64,
}

impl Topp2RowVisitor for BackwardReductions {
    #[inline(always)]
    fn visit(&mut self, (a, b, c): (f64, f64, f64)) {
        self.skip_test
            .push(a, c - b * self.a_min_seed, self.lp_feas_tol);
        if b > EPS_ZERO {
            self.a_curr_upper = self.a_curr_upper.min((c + a.abs() * self.a_next_abs) / b);
        }
    }
}

/// Backward propagation to compute feasible `a[k]` bounds at the current step given the next step's `a[k+1]=a_next` bounds.
/// a_b.0 * a[k+1] + a_b.1 * a[k] <= a_b.2
/// The rows must be unit-normalized; the first three are `a_next <= a_max_next`,
/// `-a_next <= -a_min_next` and `a[k] <= amax[k]`.
/// Returns (a_max_curr, a_min_curr)
fn backward_bound_a_next<const MAX: bool, const MIN: bool>(
    a_b: &mut [(f64, f64, f64)],
    a_next_mid: f64,
    lp_fea_tol: f64,
) -> (f64, f64) {
    // The incremental LP only moves the initial point down along `a[k]`, so it must start
    // from a value no smaller than the true maximum. Bound `a[k]` from above using every
    // row with a positive `a[k]` coefficient over the `a_next` box; `LP_BOUND` is only a
    // fallback for the degenerate case where nothing bounds `a[k]`.
    let a_next_abs = a_b[0].2.abs().max(a_b[1].2.abs());
    let a_curr_upper = a_b
        .iter()
        .skip(2)
        .filter(|&&(_, b, _)| b > EPS_ZERO)
        .map(|&(a, b, c)| (c + a.abs() * a_next_abs) / b)
        .fold(f64::INFINITY, f64::min);
    backward_bound_from_upper::<MAX, MIN>(a_b, a_next_mid, a_curr_upper, lp_fea_tol)
}

/// [`backward_bound_a_next`] with the upper bound `a_curr_upper` of `a[k]` over
/// the `a[k+1]` box already known.
#[inline]
fn backward_bound_from_upper<const MAX: bool, const MIN: bool>(
    a_b: &mut [(f64, f64, f64)],
    a_next_mid: f64,
    a_curr_upper: f64,
    lp_fea_tol: f64,
) -> (f64, f64) {
    let warm_start = Lp2dWarmStart {
        x0: (
            a_next_mid,
            if a_curr_upper.is_finite() {
                a_curr_upper
            } else {
                LP_BOUND
            },
        ),
        skip: 3,
    };

    // Both solves try the regular-path kernel first; it declines whenever the
    // general solver would do anything beyond plain pivots.
    let a_curr_max = if MAX {
        match lp_2d_max_y_warm_fast::<false>(a_b, warm_start.x0, lp_fea_tol) {
            Some(a_curr_max) => a_curr_max,
            None => {
                lp_2d_incre_max_y::<_, false>(
                    a_b,
                    &warm_start,
                    &LpToleranceOptions::with_feas_tol(lp_fea_tol),
                )
                .1
            }
        }
    } else {
        f64::INFINITY
    };

    let a_curr_min = if MIN {
        let a_curr_min_neg = match lp_2d_max_y_warm_fast::<true>(a_b, warm_start.x0, lp_fea_tol) {
            Some(a_curr_min_neg) => a_curr_min_neg,
            None => {
                // Better than transform the sign inside the LP kernel itself.
                a_b.iter_mut().for_each(|(_, b, _)| {
                    *b = -*b;
                });
                lp_2d_incre_max_y::<_, false>(
                    a_b,
                    &warm_start,
                    &LpToleranceOptions::with_feas_tol(lp_fea_tol),
                )
                .1
            }
        };
        -(a_curr_min_neg.min(0.0))
    } else {
        0.0
    };

    (a_curr_max, a_curr_min)
}

/// Builder for [`ReachSet2Options`](crate::solver::reach_set2::ReachSet2Options).
pub struct ReachSet2OptionsBuilder {
    /// Feasibility tolerance used by LP subproblems in reachable-set computation.
    pub lp_feas_tol: f64,
    /// Absolute tolerance for comparing interval bounds `a_max` and `a_min`.
    pub a_cmp_abs_tol: f64,
    /// Relative tolerance for comparing interval bounds `a_max` and `a_min`.
    pub a_cmp_rel_tol: f64,
    /// Verbosity level for diagnostics during reachability analysis.
    pub verbosity: Verbosity,
}

impl Default for ReachSet2OptionsBuilder {
    #[inline]
    fn default() -> Self {
        Self {
            lp_feas_tol: 1e-8,
            a_cmp_abs_tol: 1e-8,
            a_cmp_rel_tol: 1e-8,
            verbosity: Verbosity::default(),
        }
    }
}

impl ReachSet2OptionsBuilder {
    /// Create a new [`ReachSet2OptionsBuilder`](crate::solver::reach_set2::ReachSet2OptionsBuilder) with default values.
    pub fn new() -> Self {
        Default::default()
    }

    /// Set the tolerance for checking the feasibility of the linear program.
    /// The default value is 1E-8.
    pub fn lp_feas_tol(mut self, tol: f64) -> Self {
        self.lp_feas_tol = tol;
        self
    }

    /// Set the absolute tolerance for comparing `a_max` and `a_min` to determine whether the reachable set is empty (`a_max < a_min`) or degenerated (`a_max == a_min`).
    /// Let `tol = max(a_cmp_abs_tol, a_cmp_rel_tol * max(|a_max|, |a_min|, |a_nbr|))`, where `a_nbr` is the
    /// neighbouring state the interval was propagated from (its rounding is inherited by the endpoints).
    /// + If `a_max < a_min - tol`, then the reachable set is empty.
    /// + If `a_max > a_min + tol`, then the reachable set is non-degenerated.
    /// + Otherwise, the reachable set is degenerated into a single point.
    ///
    /// The default value is 1E-8.
    #[inline]
    pub fn a_cmp_abs_tol(mut self, tol: f64) -> Self {
        self.a_cmp_abs_tol = tol;
        self
    }

    /// Set the relative tolerance for comparing `a_max` and `a_min`. More details refer to `a_cmp_abs_tol`.
    /// The default value is 1E-8.
    #[inline]
    pub fn a_cmp_rel_tol(mut self, tol: f64) -> Self {
        self.a_cmp_rel_tol = tol;
        self
    }

    /// Set the verbosity level for logging. More details refer to [`Verbosity`](crate::diag::Verbosity).
    /// The default value is [`Verbosity::Silent`](crate::diag::Verbosity::Silent).
    #[inline]
    pub fn verbosity(mut self, verbosity: Verbosity) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Build the [`ReachSet2Options`](crate::solver::reach_set2::ReachSet2Options) from the builder where the validity of the options is checked.
    #[inline]
    pub fn build(self) -> Result<ReachSet2Options, CoppError> {
        self.validate()?;
        Ok(ReachSet2Options {
            lp_feas_tol: self.lp_feas_tol,
            a_cmp_abs_tol: self.a_cmp_abs_tol,
            a_cmp_rel_tol: self.a_cmp_rel_tol,
            verbosity: self.verbosity,
        })
    }

    /// This function checks the validity of the options and returns an error if any option is invalid.
    #[inline]
    pub fn validate(&self) -> Result<(), CoppError> {
        check_strictly_positive("ReachSet2OptionsBuilder", "lp_feas_tol", self.lp_feas_tol)?;
        check_abs_rel_tol(
            "ReachSet2OptionsBuilder",
            "a_cmp_abs_tol",
            self.a_cmp_abs_tol,
            "a_cmp_rel_tol",
            self.a_cmp_rel_tol,
        )?;
        Ok(())
    }
}

/// The options for [`reach_set2`](crate::solver::reach_set2).
pub struct ReachSet2Options {
    pub(crate) lp_feas_tol: f64,
    pub(crate) a_cmp_abs_tol: f64,
    pub(crate) a_cmp_rel_tol: f64,
    pub(crate) verbosity: Verbosity,
}

impl ReachSet2Options {
    #[inline]
    /// Return the LP feasibility tolerance used by reachability subproblems.
    pub fn lp_feas_tol(&self) -> f64 {
        self.lp_feas_tol
    }
    #[inline]
    /// Return the absolute tolerance used for comparing `a` bounds.
    pub fn a_cmp_abs_tol(&self) -> f64 {
        self.a_cmp_abs_tol
    }
    #[inline]
    /// Return the relative tolerance used for comparing `a` bounds.
    pub fn a_cmp_rel_tol(&self) -> f64 {
        self.a_cmp_rel_tol
    }
    #[inline]
    /// Return the verbosity level used for reach-set diagnostics.
    pub fn verbosity(&self) -> Verbosity {
        self.verbosity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copp::copp2::stable::basic::Topp2ProblemBuilder;
    use crate::copp::copp2::stable::reach_set2::reach_set2_backward;
    use crate::copp::copp2::stable::topp2_ra::topp2_ra;
    use crate::path::{add_symmetric_axial_limits_for_test, lissajous_path_for_test};
    use crate::robot::robot_core::Robot;

    #[test]
    fn test_reach_set2() -> Result<(), CoppError> {
        let dim = 7;
        let n: usize = 1000;

        let options = ReachSet2OptionsBuilder::new()
            .lp_feas_tol(1E-9)
            .a_cmp_abs_tol(1E-9)
            .a_cmp_rel_tol(1E-9)
            .verbosity(Verbosity::Summary)
            .build()?;

        let mut robot = Robot::with_capacity(dim, n);
        let mut rng = rand::rng();

        let (s, path, _, _) = lissajous_path_for_test(dim, n, &mut rng).map_err(|e| {
            CoppError::InvalidInput(
                "test_reach_set2_with_path_helper".into(),
                format!("failed to generate test path: {e}"),
            )
        })?;

        robot
            .with_s(&s.as_view())?
            .with_q_from_path_3rd(&path, 0, n)?;

        add_symmetric_axial_limits_for_test(&mut robot, 1.0, 1.0, Some(5.0)).map_err(|e| {
            CoppError::InvalidInput(
                "test_reach_set2_with_path_helper".into(),
                format!("failed to add symmetric axial limits: {e}"),
            )
        })?;

        let topp2_problem = Topp2ProblemBuilder::new(&robot, (0, n - 1), (0.0, 0.0)).build()?;

        let reach_set_back = reach_set2_backward(&topp2_problem, &options)?;
        let reach_set_for = reach_set2_bidirectional(&topp2_problem, &options)?;
        let a_ra = topp2_ra(&topp2_problem, &options)?;

        crate::verbosity_log!(
            crate::diag::Verbosity::Summary,
            "a_max_back.len() = {};",
            reach_set_back.a_max.len()
        );
        crate::verbosity_log!(
            crate::diag::Verbosity::Summary,
            "a_max_for.len() = {};",
            reach_set_for.a_max.len()
        );
        crate::verbosity_log!(
            crate::diag::Verbosity::Summary,
            "a_ra.len() = {};",
            a_ra.len()
        );

        Ok(())
    }
}
