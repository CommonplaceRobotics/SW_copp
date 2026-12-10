//! Tests of the ultrafast TOPP3 solver and planner.

use copp::InterpolationMode;
use copp::diag::CoppError;
use copp::path::{Jet3, Path, SplineConfig, sin};
use copp::robot::Robot;
use copp::solver::topp2_ra::{ReachSet2OptionsBuilder, Topp2ProblemBuilder, topp2_ra};
use copp::solver::topp3_socp::{
    ClarabelOptionsBuilder, Topp3ProblemBuilder, s_to_t_topp3, t_to_s_topp3, topp3_socp,
};
use copp::solver::topp3_ultrafast::{
    AxisLimits, Topp3UltrafastOptions, Topp3UltrafastStatus, UltrafastPlanOptions, limit_usage,
    plan_ultrafast, topp3_ultrafast,
};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;

fn lissajous() -> Result<Path, CoppError> {
    Ok(Path::from_parametric(
        |s: Jet3| {
            vec![
                sin(2.0 * PI * s + 0.0),
                sin(3.0 * PI * s + 0.3),
                sin(5.0 * PI * s + 0.7),
            ]
        },
        0.0,
        1.0,
    )?)
}

fn unit_robot(path: &Path, n: usize) -> Result<(Robot<usize>, Vec<f64>), CoppError> {
    let dim = path.dim();
    let s: Vec<f64> = (0..n).map(|j| j as f64 / (n - 1) as f64).collect();
    let one = vec![1.0; dim];
    let neg = vec![-1.0; dim];
    let mut robot = Robot::with_capacity(dim, n);
    robot
        .with_s(s.as_slice())?
        .with_q_from_path_3rd(path, 0, n)?
        .with_axial_velocity((one.as_slice(), n), (neg.as_slice(), n), 0)?
        .with_axial_acceleration((one.as_slice(), n), (neg.as_slice(), n), 0)?
        .with_axial_jerk((one.as_slice(), n), (neg.as_slice(), n), 0)?;
    Ok((robot, s))
}

/// On the same stations the solver must satisfy every row and must not be slower than
/// TOPP3-SOCP, which optimizes one fixed linearization of the same model.
#[test]
fn not_slower_than_socp_and_feasible() -> Result<(), CoppError> {
    let path = lissajous()?;
    let n = 301;
    let (mut robot, s) = unit_robot(&path, n)?;
    let interval = (0, n - 1);
    let a_ra = topp2_ra(
        &Topp2ProblemBuilder::new(&robot, interval, (0.0, 0.0)).build()?,
        &ReachSet2OptionsBuilder::new().build()?,
    )?;

    let result = topp3_ultrafast(
        &robot.constraints,
        interval,
        &a_ra,
        &Topp3UltrafastOptions::default(),
    )?;
    assert_eq!(result.status, Topp3UltrafastStatus::Converged);
    let profile = &result.profile;
    let exceed = robot
        .constraints
        .exceed_topp3(0, &profile.a, &profile.b, profile.num_stationary);
    assert!(
        exceed.0 <= 0.0 && exceed.1 <= 0.0 && exceed.2 <= 0.0,
        "{exceed:?}"
    );
    // The dynamic equalities hold for every station pair.
    for k in 1..n - 2 {
        let ds = s[k + 1] - s[k];
        let residual = profile.a[k + 1] - profile.a[k] - (profile.b[k] + profile.b[k + 1]) * ds;
        assert!(
            residual.abs() <= 1e-12 * (1.0 + profile.a[k].abs()),
            "k={k} {residual:e}"
        );
    }
    let (time_ultrafast, _) = s_to_t_topp3(&s, profile.as_parts(), 0.0)?;

    robot.constraints.amax_substitute(&a_ra, 0)?;
    let socp_options = ClarabelOptionsBuilder::new()
        .allow_almost_solved(true)
        .build()?;
    let socp = {
        let problem = Topp3ProblemBuilder::new(&mut robot, 0, &a_ra, (0.0, 0.0), (0.0, 0.0))
            .build_with_linearization()?;
        topp3_socp(&problem, &socp_options)?
    };
    let (time_socp, _) = s_to_t_topp3(&s, socp.as_parts(), 0.0)?;
    assert!(
        time_ultrafast <= time_socp * (1.0 + 1e-3),
        "ultrafast {time_ultrafast} vs socp {time_socp}"
    );
    Ok(())
}

/// The wide and the baseline kernels run the same operations and must agree bit for bit.
#[test]
fn kernels_agree_bitwise() -> Result<(), CoppError> {
    let path = lissajous()?;
    let n = 203;
    let (robot, _) = unit_robot(&path, n)?;
    let interval = (0, n - 1);
    let a_ra = topp2_ra(
        &Topp2ProblemBuilder::new(&robot, interval, (0.0, 0.0)).build()?,
        &ReachSet2OptionsBuilder::new().build()?,
    )?;
    let wide = topp3_ultrafast(&robot.constraints, interval, &a_ra, &Default::default())?;
    let portable = topp3_ultrafast(
        &robot.constraints,
        interval,
        &a_ra,
        &Topp3UltrafastOptions {
            portable_kernels: true,
            ..Default::default()
        },
    )?;
    assert_eq!(wide.iterations, portable.iterations);
    for (x, y) in wide.profile.a.iter().zip(&portable.profile.a) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    for (x, y) in wide.profile.b.iter().zip(&portable.profile.b) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    Ok(())
}

/// The planned motion keeps every limit on a much finer sampling than the planner checked.
#[test]
fn plan_keeps_limits_between_stations() -> Result<(), CoppError> {
    let path = lissajous()?;
    let limits = AxisLimits::symmetric(&[1.0; 3], &[1.0; 3], &[1.0; 3]);
    let plan = plan_ultrafast(&path, &limits, &UltrafastPlanOptions::default())?;
    let dense = limit_usage(&path, &plan.s, &plan.profile, &limits, 64)?;
    assert!(dense.velocity <= 1.0, "{dense:?}");
    assert!(dense.acceleration <= 1.0, "{dense:?}");
    assert!(dense.jerk <= 1.0, "{dense:?}");
    // Some limit is used almost fully, and the motion beats TOPP3-SOCP on 1001 stations
    // (17.994 s for this path).
    assert!(dense.time_scale() > 0.995, "{dense:?}");
    assert!(plan.duration < 17.9, "duration {}", plan.duration);
    assert_eq!(plan.t_s.len(), plan.s.len());
    assert!((plan.t_s[plan.s.len() - 1] - plan.duration).abs() < 1e-9);
    Ok(())
}

/// Independent check in the time domain: sample `q(s(t))` every millisecond and difference it.
#[test]
fn plan_keeps_limits_in_time_domain() -> Result<(), CoppError> {
    let path = lissajous()?;
    let limits = AxisLimits::symmetric(&[1.0; 3], &[1.0; 3], &[1.0; 3]);
    let plan = plan_ultrafast(&path, &limits, &UltrafastPlanOptions::default())?;
    let dt = 1e-3;
    let s_t = t_to_s_topp3(
        &plan.s,
        plan.profile.as_parts(),
        &plan.t_s,
        InterpolationMode::UniformTimeGrid(0.0, dt, true),
    )?;
    assert!(
        s_t.windows(2).all(|w| w[1] >= w[0]),
        "s(t) must not go backwards"
    );
    assert_eq!(s_t[0], 0.0);
    assert_eq!(*s_t.last().unwrap(), 1.0);
    // The motion is the path evaluated at s(t), so it never leaves the path.
    let q = path.evaluate_q(&s_t)?.q;
    let (mut vmax, mut amax, mut jmax) = (0.0_f64, 0.0_f64, 0.0_f64);
    // The last sample is the end of the path, not a full time step.
    let m = s_t.len() - 1;
    for axis in 0..3 {
        for i in 2..m - 2 {
            let (qm2, qm1, q0, qp1, qp2) = (
                q[(axis, i - 2)],
                q[(axis, i - 1)],
                q[(axis, i)],
                q[(axis, i + 1)],
                q[(axis, i + 2)],
            );
            vmax = vmax.max(((qp1 - qm1) / (2.0 * dt)).abs());
            amax = amax.max(((qp1 - 2.0 * q0 + qm1) / (dt * dt)).abs());
            jmax = jmax.max(((qp2 - 2.0 * qp1 + 2.0 * qm1 - qm2) / (2.0 * dt * dt * dt)).abs());
        }
    }
    assert!(vmax <= 1.0, "velocity {vmax}");
    assert!(amax <= 1.0 + 1e-3, "acceleration {amax}");
    // A third difference of double-precision samples carries noise of about 1e-16 / dt^3.
    assert!(jmax <= 1.0 + 2e-2, "jerk {jmax}");
    Ok(())
}

/// Random spline paths with random asymmetric limits in several dimensions.
#[test]
fn random_splines_stay_within_limits() -> Result<(), CoppError> {
    let mut rng = StdRng::seed_from_u64(20261210);
    for case in 0..40 {
        let dim = [2, 3, 6, 7][case % 4];
        let num_waypoints = rng.random_range(4..14);
        let mut waypoints = DMatrix::<f64>::zeros(dim, num_waypoints);
        for value in waypoints.iter_mut() {
            *value = rng.random_range(-1.5..1.5);
        }
        let path = Path::from_waypoints_interpolating(&waypoints, SplineConfig::default())?;
        let mut pick = |nominal: f64| -> (Vec<f64>, Vec<f64>) {
            let max = (0..dim)
                .map(|_| nominal * rng.random_range(0.5..2.0))
                .collect::<Vec<f64>>();
            let min = (0..dim)
                .map(|_| -nominal * rng.random_range(0.5..2.0))
                .collect::<Vec<f64>>();
            (max, min)
        };
        let scale = [0.2, 1.0, 5.0][case % 3];
        let (vel_max, vel_min) = pick(scale);
        let (acc_max, acc_min) = pick(2.0 * scale * scale);
        let (jerk_max, jerk_min) = pick(10.0 * scale * scale * scale);
        let limits = AxisLimits {
            vel_max,
            vel_min,
            acc_max,
            acc_min,
            jerk_max,
            jerk_min,
        };
        let options = UltrafastPlanOptions {
            stations: [101, 201, 400][case % 3],
            ..Default::default()
        };
        let plan = plan_ultrafast(&path, &limits, &options)
            .map_err(|e| CoppError::Other(format!("case {case}"), e.to_string()))?;
        let dense = limit_usage(&path, &plan.s, &plan.profile, &limits, 40)?;
        assert!(
            dense.velocity <= 1.0 && dense.acceleration <= 1.0 && dense.jerk <= 1.0,
            "case {case}: {dense:?}"
        );
        assert!(dense.time_scale() > 0.99, "case {case}: {dense:?}");
        assert!(
            plan.iterations < 60,
            "case {case}: {} iterations",
            plan.iterations
        );
        assert!(plan.duration.is_finite() && plan.duration > 0.0);
    }
    Ok(())
}

#[test]
fn rejects_invalid_input() -> Result<(), CoppError> {
    let path = lissajous()?;
    let n = 50;
    let (robot, _) = unit_robot(&path, n)?;
    let reference = vec![1.0; n];
    let options = Topp3UltrafastOptions::default();
    // Wrong reference length.
    assert!(
        topp3_ultrafast(
            &robot.constraints,
            (0, n - 1),
            &reference[..n - 1],
            &options
        )
        .is_err()
    );
    // Window outside the stored stations.
    assert!(topp3_ultrafast(&robot.constraints, (0, n), &reference, &options).is_err());
    // Too few stations.
    assert!(topp3_ultrafast(&robot.constraints, (0, 2), &reference[..3], &options).is_err());
    // Limits of the wrong size or sign.
    let bad = AxisLimits::symmetric(&[1.0; 2], &[1.0; 3], &[1.0; 3]);
    assert!(plan_ultrafast(&path, &bad, &Default::default()).is_err());
    let bad = AxisLimits::symmetric(&[1.0, -1.0, 1.0], &[1.0; 3], &[1.0; 3]);
    assert!(plan_ultrafast(&path, &bad, &Default::default()).is_err());

    // Counts far out of range are errors, not overflows or huge allocations.
    for num_stationary in [
        (usize::MAX, 1),
        (usize::MAX - 1, 2),
        (usize::MAX, usize::MAX),
    ] {
        let options = Topp3UltrafastOptions {
            num_stationary,
            ..Default::default()
        };
        assert!(topp3_ultrafast(&robot.constraints, (0, n - 1), &reference, &options).is_err());
    }
    let mut nan_reference = reference.clone();
    nan_reference[7] = f64::NAN;
    assert!(topp3_ultrafast(&robot.constraints, (0, n - 1), &nan_reference, &options).is_err());
    let limits = AxisLimits::symmetric(&[1.0; 3], &[1.0; 3], &[1.0; 3]);
    let plan_with = |change: fn(&mut UltrafastPlanOptions)| {
        let mut options = UltrafastPlanOptions::default();
        change(&mut options);
        plan_ultrafast(&path, &limits, &options)
    };
    let plan = plan_with(|_| {})?;
    assert!(plan_with(|o| o.stations = usize::MAX).is_err());
    assert!(plan_with(|o| o.subsamples = usize::MAX).is_err());
    assert!(plan_with(|o| o.correction_passes = usize::MAX).is_err());
    assert!(plan_with(|o| o.correction_threshold = -1.0).is_err());
    assert!(plan_with(|o| o.correction_threshold = f64::NAN).is_err());

    // The limit check rejects what it cannot judge.
    assert!(limit_usage(&path, &plan.s, &plan.profile, &limits, 4).is_ok());
    assert!(limit_usage(&path, &plan.s, &plan.profile, &limits, usize::MAX).is_err());
    let mut profile = plan.profile.clone();
    profile.num_stationary = (usize::MAX, 1);
    assert!(limit_usage(&path, &plan.s, &profile, &limits, 4).is_err());
    let mut profile = plan.profile.clone();
    profile.a[20] = f64::NAN;
    assert!(limit_usage(&path, &plan.s, &profile, &limits, 4).is_err());
    let mut s = plan.s.clone();
    s[20] = s[21];
    assert!(limit_usage(&path, &s, &plan.profile, &limits, 4).is_err());
    Ok(())
}
