//! This example uses [`topp3_socp`] to convert an analytic path into a
//! third-order time-optimal trajectory whose axial velocity, acceleration, and
//! jerk all stay within `[-1, 1]`.

use copp::InterpolationMode;
use copp::diag::CoppError;
use copp::path::{Jet3, Path, sin};
use copp::robot::Robot;
use copp::solver::topp2_ra::{ReachSet2OptionsBuilder, Topp2ProblemBuilder, topp2_ra};
use copp::solver::topp3_socp::{
    ClarabelOptionsBuilder, Topp3ProblemBuilder, s_to_t_topp3, t_to_s_topp3, topp3_socp,
};
use std::f64::consts::PI;

fn main() -> Result<(), CoppError> {
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let nn: usize = std::env::var("N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1001);
    let mut best = [f64::INFINITY; 6];
    let mut fp = 0u64;
    let mut t_final = 0.0f64;
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        // 1) Deterministic 3-axis Lissajous path q(s), s in [0, 1]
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

        // `n` is the number of path samples (s_i) to build robot constraints on.
        let n = nn;
        let s: Vec<f64> = (0..n).map(|j| j as f64 / (n - 1) as f64).collect();

        // 2) Build robot constraints (3-axis), then apply symmetric limits vel/acc/jerk = 1
        const DIM: usize = 3;
        let mut robot = Robot::with_capacity(DIM, n);
        // The axial velocity is -1 <= vel <= 1 for each axis in this example
        let vel_max = vec![1.0; DIM];
        let vel_min = vec![-1.0; DIM];
        // The axial acceleration is -1 <= acc <= 1 for each axis in this example.
        let acc_max = vec![1.0; DIM];
        let acc_min = vec![-1.0; DIM];
        // The axial jerk is -1 <= jerk <= 1 for each axis in this example.
        let jerk_max = vec![1.0; DIM];
        let jerk_min = vec![-1.0; DIM];
        robot
            .with_s(s.as_slice())?
            .with_q_from_path_3rd(&path, 0, n)?
            .with_axial_velocity((vel_max.as_slice(), n), (vel_min.as_slice(), n), 0)?
            .with_axial_acceleration((acc_max.as_slice(), n), (acc_min.as_slice(), n), 0)?
            .with_axial_jerk((jerk_max.as_slice(), n), (jerk_min.as_slice(), n), 0)?;

        let t1 = std::time::Instant::now();
        // 3) Build a reference a(s) profile for third-order linearization.
        // Jerk-level constraints are linearized around a speed-squared profile.
        // TOPP2-RA is a cheap and usually feasible initial guess.
        let idx_s_interval = (0, n - 1); // 0 <= k <= n-1
        let a_boundary = (0.0, 0.0); // a(0) = 0, a(1) = 0
        let a_ra0 = {
            let topp2_problem =
                Topp2ProblemBuilder::new(&robot, idx_s_interval, a_boundary).build()?;
            let options = ReachSet2OptionsBuilder::new().build()?;
            topp2_ra(&topp2_problem, &options)?
        };

        let t2 = std::time::Instant::now();
        // 4) Solve TOPP3-SOCP with the TOPP2-RA reference profile.
        // Optional: use the TOPP2-RA profile as the first-order upper bound for
        // the first linearized third-order solve. Skip this to keep the original
        // `amax` bounds.
        robot.constraints.amax_substitute(&a_ra0, 0)?;

        // FAST=1 selects the opt-in speed preset (changes the numerical result).
        let mut builder = ClarabelOptionsBuilder::new().allow_almost_solved(true);
        if std::env::var("FAST").is_ok_and(|v| v == "1") {
            builder = builder.fast_preset();
        }
        let options_socp = builder.build()?;

        let profile_qp1 = {
            // build_with_linearization() converts nonlinear jerk rows into cached
            // affine rows in `robot.constraints`, so the builder takes `&mut robot`.
            // Rebuild the problem whenever the linearization profile changes.
            let topp3_problem = Topp3ProblemBuilder::new(
                &mut robot,
                idx_s_interval.0,
                &a_ra0,
                (0.0, 0.0),
                (0.0, 0.0),
            )
            .build_with_linearization()?;
            let t = std::time::Instant::now();
            best[5] = best[5].min((t - t2).as_secs_f64());
            topp3_socp(&topp3_problem, &options_socp)?
        };
        let t3 = std::time::Instant::now();

        // 5) Post-process TOPP3-SOCP profile: (profile,s) -> t(s) -> s(t)
        // t_final is the traversal time of the path.
        // t_s[i] is the time at which the path parameter s_i is reached.
        let (t_final1, t_s1) = s_to_t_topp3(&s, profile_qp1.as_parts(), 0.0)?;
        // s_t is a uniform time grid of s(t) with dt = 1e-3s. This is useful for plotting and downstream control.
        let dt = 1e-3;
        let s_t1 = t_to_s_topp3(
            &s,
            profile_qp1.as_parts(),
            &t_s1,
            InterpolationMode::UniformTimeGrid(0.0, dt, true),
        )?;

        let t4 = std::time::Instant::now();
        for (i, d) in [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]
            .iter()
            .enumerate()
        {
            best[i] = best[i].min(d.as_secs_f64());
        }
        let mut h = 0xcbf29ce484222325u64;
        for x in profile_qp1
            .a
            .iter()
            .chain(profile_qp1.b.iter())
            .chain(t_s1.iter())
            .chain(s_t1.iter())
        {
            for b in x.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        fp = h;
        t_final = t_final1;
    }
    println!(
        "N={nn} robot={:.3} topp2={:.3} lin+socp={:.3} (lin={:.3}) post={:.3} total={:.3} ms t_final={t_final:.12} hash={fp:016x}",
        best[0] * 1e3,
        best[1] * 1e3,
        best[2] * 1e3,
        best[5] * 1e3,
        best[3] * 1e3,
        best[4] * 1e3
    );
    Ok(())
}
