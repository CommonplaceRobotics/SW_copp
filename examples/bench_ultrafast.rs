//! Compares the ultrafast TOPP3 solver with TOPP3-SOCP on the 3-axis example path.
//!
//! `N` sets the number of stations, `REPS` the repetitions (best time is printed).

use copp::diag::CoppError;
use copp::path::{Jet3, Path, sin};
use copp::robot::Robot;
use copp::solver::topp2_ra::{ReachSet2OptionsBuilder, Topp2ProblemBuilder, topp2_ra};
use copp::solver::topp3_socp::{
    ClarabelOptionsBuilder, Topp3ProblemBuilder, s_to_t_topp3, topp3_socp,
};
use copp::solver::topp3_ultrafast::{
    AxisLimits, Topp3UltrafastOptions, UltrafastPlanOptions, limit_usage, plan_ultrafast,
    topp3_ultrafast,
};
use std::f64::consts::PI;
use std::time::Instant;

fn env<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), CoppError> {
    let reps: usize = env("REPS", 20);
    let n: usize = env("N", 1001);
    let with_socp = env("SOCP", 1usize) == 1;
    const DIM: usize = 3;
    let path = Path::from_parametric(
        |s: Jet3| {
            vec![
                sin(2.0 * PI * s + 0.0),
                sin(3.0 * PI * s + 0.3),
                sin(5.0 * PI * s + 0.7),
            ]
        },
        0.0,
        1.0,
    )?;
    let s: Vec<f64> = (0..n).map(|j| j as f64 / (n - 1) as f64).collect();
    let one = vec![1.0; DIM];
    let neg = vec![-1.0; DIM];
    let build = || -> Result<Robot<usize>, CoppError> {
        let mut robot = Robot::with_capacity(DIM, n);
        robot
            .with_s(s.as_slice())?
            .with_q_from_path_3rd(&path, 0, n)?
            .with_axial_velocity((one.as_slice(), n), (neg.as_slice(), n), 0)?
            .with_axial_acceleration((one.as_slice(), n), (neg.as_slice(), n), 0)?
            .with_axial_jerk((one.as_slice(), n), (neg.as_slice(), n), 0)?;
        Ok(robot)
    };
    let interval = (0, n - 1);
    let ra_options = ReachSet2OptionsBuilder::new().build()?;
    let options = Topp3UltrafastOptions {
        tol_rel: env("TOL", 1e-4),
        ..Default::default()
    };

    // Ultrafast.
    let (mut best_topp2, mut best_solve) = (f64::INFINITY, f64::INFINITY);
    let mut report = String::new();
    for _ in 0..reps {
        let robot = build()?;
        let t0 = Instant::now();
        let a_ra = topp2_ra(
            &Topp2ProblemBuilder::new(&robot, interval, (0.0, 0.0)).build()?,
            &ra_options,
        )?;
        let t1 = Instant::now();
        let result = topp3_ultrafast(&robot.constraints, interval, &a_ra, &options)?;
        let t2 = Instant::now();
        best_topp2 = best_topp2.min((t1 - t0).as_secs_f64());
        best_solve = best_solve.min((t2 - t1).as_secs_f64());
        let (t_final, _) = s_to_t_topp3(&s, result.profile.as_parts(), 0.0)?;
        let exceed = robot.constraints.exceed_topp3(
            0,
            &result.profile.a,
            &result.profile.b,
            result.profile.num_stationary,
        );
        report = format!(
            "t_final={t_final:.9} iterations={} status={:?} gap_rel={:.2e} exceed={exceed:?}",
            result.iterations, result.status, result.gap_rel
        );
    }
    println!(
        "ultrafast N={n}: topp2={:.3} ms solve={:.3} ms {report}",
        best_topp2 * 1e3,
        best_solve * 1e3
    );

    // Complete plan (path sampling, start profile, solve, limit check, time scale) for
    // several station counts, with an independent 32-fold limit check of the result.
    let limits = AxisLimits::symmetric(&one, &one, &one);
    for stations in [51, 101, 151, 201, 301, 401, 601, 1001] {
        let plan_options = UltrafastPlanOptions {
            stations,
            subsamples: env("SUB", 2),
            limit_margin: env("MARGIN", 1e-3),
            time_grading: env("GRADING", 0.8),
            correction_passes: env("PASSES", 2),
            solver: options.clone(),
            ..Default::default()
        };
        let mut best = f64::INFINITY;
        let mut plan = plan_ultrafast(&path, &limits, &plan_options)?;
        for _ in 0..reps {
            let t0 = Instant::now();
            plan = plan_ultrafast(&path, &limits, &plan_options)?;
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let dense = limit_usage(&path, &plan.s, &plan.profile, &limits, 32)?;
        println!(
            "plan stations={stations:5}: {:.3} ms duration={:.6} scale={:.6} it={} passes={} dense usage v={:.6} a={:.6} j={:.6}",
            best * 1e3,
            plan.duration,
            plan.time_scale,
            plan.iterations,
            plan.passes,
            dense.velocity,
            dense.acceleration,
            dense.jerk
        );
    }

    // TOPP3-SOCP reference.
    if with_socp {
        let mut best = f64::INFINITY;
        let mut report = String::new();
        for _ in 0..reps.min(5) {
            let mut robot = build()?;
            let a_ra = topp2_ra(
                &Topp2ProblemBuilder::new(&robot, interval, (0.0, 0.0)).build()?,
                &ra_options,
            )?;
            let t0 = Instant::now();
            robot.constraints.amax_substitute(&a_ra, 0)?;
            let socp_options = ClarabelOptionsBuilder::new()
                .allow_almost_solved(true)
                .build()?;
            let profile = {
                let problem =
                    Topp3ProblemBuilder::new(&mut robot, 0, &a_ra, (0.0, 0.0), (0.0, 0.0))
                        .build_with_linearization()?;
                topp3_socp(&problem, &socp_options)?
            };
            best = best.min(t0.elapsed().as_secs_f64());
            let (t_final, _) = s_to_t_topp3(&s, profile.as_parts(), 0.0)?;
            let exceed =
                robot
                    .constraints
                    .exceed_topp3(0, &profile.a, &profile.b, profile.num_stationary);
            report = format!("t_final={t_final:.9} exceed={exceed:?}");
        }
        println!("socp      N={n}: solve={:.3} ms {report}", best * 1e3);
    }
    Ok(())
}
