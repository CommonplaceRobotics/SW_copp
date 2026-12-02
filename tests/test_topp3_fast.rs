//! Regression tests of the fast TOPP3 solver (`solver::topp3_fast`) on synthetic 6-axis paths.
//!
//! The paths use the unit conventions of the robot controller this solver was written for
//! (mm, deg, 10 ms time grid); see `tests/common/mod.rs`.

mod common;

use common::*;
use copp::diag::CoppError;
use copp::solver::topp3_fast::{Topp3FastOptions, Topp3FastStatus, topp3_fast};

fn thin_grid() -> PathParams {
    PathParams {
        step_circle: 1.0,
        step_spline2: 1.0,
        step_spline7: 1.0,
        ..PathParams::default()
    }
}

fn cases() -> Vec<(u64, PathKind, f64)> {
    vec![
        (101, PathKind::Line, 80.0),
        (102, PathKind::Arc, 120.0),
        (103, PathKind::Bezier2, 150.0),
        (104, PathKind::Bezier7, 120.0),
        (105, PathKind::LineArcLine, 160.0),
    ]
}

#[test]
fn feasible_deterministic_and_not_faster_than_topp2() {
    let lim = Limits::default();
    for (seed, kind, len) in cases() {
        let case = make_case(seed, kind, len, &thin_grid(), &lim);
        let bundle = build_robot(&case, &lim, DerivMode::Exact, 0.0);
        let opts = Topp3FastOptions::default();
        let first = solve_fast(&bundle, &opts, false);
        let second = solve_fast(&bundle, &opts, false);
        let p1 = first.profile.as_ref().unwrap_or_else(|| panic!("{}: {:?}", case.name, first.error));
        let p2 = second.profile.as_ref().unwrap();
        // library check of all three constraint orders (<= 0 means feasible)
        let (e1, e2, e3) = first.exceed;
        assert!(e1 <= 1e-9 && e2 <= 1e-9 && e3 <= 1e-9, "{}: exceed = {:?}", case.name, first.exceed);
        // bitwise deterministic
        assert_eq!(p1.a, p2.a, "{}: a differs between runs", case.name);
        assert_eq!(p1.b, p2.b, "{}: b differs between runs", case.name);
        // TOPP3 cannot beat the second-order bound
        let with_ra = solve_fast(&bundle, &opts, true);
        assert!(with_ra.profile.is_some());
        let mut b2 = build_robot(&case, &lim, DerivMode::Exact, 0.0);
        let ref2 = solve_reference(&mut b2, &RefOptions { max_rounds: 1, ..RefOptions::default() });
        assert!(first.t_final >= 0.995 * ref2.t_final_topp2, "{}: {} < topp2 {}", case.name, first.t_final, ref2.t_final_topp2);
        assert!(first.t_final.is_finite() && first.t_final > 0.0);
    }
}

#[test]
fn close_to_the_clarabel_reference_on_a_short_line() {
    let lim = Limits::default();
    let case = make_case(21, PathKind::Line, 100.0, &PathParams::default(), &lim);
    let mut bundle = build_robot(&case, &lim, DerivMode::Exact, 0.0);
    let reference = solve_reference(&mut bundle, &RefOptions::default());
    assert!(reference.profile.is_some());
    let run = solve_fast(&bundle, &Topp3FastOptions::default(), false);
    let ratio = run.t_final / reference.t_final;
    assert!((0.97..=1.02).contains(&ratio), "duration ratio {ratio}");
}

#[test]
fn limit_margin_keeps_the_time_grid_limits() {
    let lim = Limits::default();
    let case = make_case(22, PathKind::Line, 400.0, &thin_grid(), &lim);
    let bundle = build_robot(&case, &lim, DerivMode::Exact, 0.0);
    let opts = Topp3FastOptions {
        limit_margin: 0.005,
        ..Topp3FastOptions::default()
    };
    let run = solve_fast(&bundle, &opts, false);
    let profile = run.profile.expect("profile");
    let (_, s_t) = sample_s_t(&case.s, &profile, 0.01);
    let report = check_time_grid(&case, &lim, &s_t, 0.01);
    assert!(report.worst() <= 1.001, "worst utilization {report:?}");
}

#[test]
fn one_round_is_close_to_two_rounds() {
    let lim = Limits::default();
    let case = make_case(23, PathKind::Bezier2, 200.0, &thin_grid(), &lim);
    let bundle = build_robot(&case, &lim, DerivMode::Exact, 0.0);
    let one = solve_fast(
        &bundle,
        &Topp3FastOptions {
            max_rounds: 1,
            ..Topp3FastOptions::default()
        },
        false,
    );
    let two = solve_fast(&bundle, &Topp3FastOptions::default(), false);
    assert!(one.t_final >= two.t_final * 0.999);
    assert!(one.t_final <= two.t_final * 1.03, "{} vs {}", one.t_final, two.t_final);
}

#[test]
fn rejects_unsupported_input() {
    let lim = Limits::default();
    let case = make_case(24, PathKind::Line, 60.0, &thin_grid(), &lim);
    let bundle = build_robot(&case, &lim, DerivMode::Exact, 0.0);
    let n = case.n();
    let opts = Topp3FastOptions::default();
    let constraints = &bundle.robot.constraints;
    // non-stationary boundary
    let r = topp3_fast(constraints, 0, n, None, (1.0, 0.0), (0.0, 0.0), &opts);
    assert!(matches!(r, Err(CoppError::InvalidInput(..))));
    // too few stations
    let r = topp3_fast(constraints, 0, 5, None, (0.0, 0.0), (0.0, 0.0), &opts);
    assert!(matches!(r, Err(CoppError::InvalidInput(..))));
    // window outside the stored stations
    let r = topp3_fast(constraints, 3, n, None, (0.0, 0.0), (0.0, 0.0), &opts);
    assert!(r.is_err());
    // nonsense margin
    let bad = Topp3FastOptions {
        limit_margin: 0.7,
        ..Topp3FastOptions::default()
    };
    let r = topp3_fast(constraints, 0, n, None, (0.0, 0.0), (0.0, 0.0), &bad);
    assert!(matches!(r, Err(CoppError::InvalidInput(..))));
}

#[test]
fn status_reports_convergence() {
    let lim = Limits::default();
    let case = make_case(25, PathKind::Line, 150.0, &thin_grid(), &lim);
    let bundle = build_robot(&case, &lim, DerivMode::Exact, 0.0);
    let n = case.n();
    let result = topp3_fast(
        &bundle.robot.constraints,
        0,
        n,
        None,
        (0.0, 0.0),
        (0.0, 0.0),
        &Topp3FastOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        result.status,
        Topp3FastStatus::Converged | Topp3FastStatus::MaxRounds
    ));
    assert_eq!(result.profile.a.len(), n);
    assert_eq!(result.profile.num_stationary, (1, 1));
    assert!(result.passes >= 2);
}
