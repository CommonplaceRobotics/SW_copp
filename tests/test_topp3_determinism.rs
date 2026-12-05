//! The TOPP3-SOCP result must not depend on how the work is scheduled:
//! solving on one thread, solving with helper threads, and solving the same
//! problem again (reusing cached symbolic data) must give bit-identical
//! profiles.

use copp::diag::CoppError;
use copp::path::{Jet3, Path, sin};
use copp::robot::Robot;
use copp::solver::topp2_ra::{ReachSet2OptionsBuilder, Topp2ProblemBuilder, topp2_ra};
use copp::solver::topp3_socp::{ClarabelOptionsBuilder, Topp3ProblemBuilder, topp3_socp};
use std::f64::consts::PI;

/// Solves the 3-axis Lissajous benchmark problem with `n` stations and
/// returns the raw bits of the profile `(a, b)`.
fn solve_bits(n: usize, max_threads: u32) -> Result<Vec<u64>, CoppError> {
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

    const DIM: usize = 3;
    let mut robot = Robot::with_capacity(DIM, n);
    let upper = vec![1.0; DIM];
    let lower = vec![-1.0; DIM];
    robot
        .with_s(s.as_slice())?
        .with_q_from_path_3rd(&path, 0, n)?
        .with_axial_velocity((upper.as_slice(), n), (lower.as_slice(), n), 0)?
        .with_axial_acceleration((upper.as_slice(), n), (lower.as_slice(), n), 0)?
        .with_axial_jerk((upper.as_slice(), n), (lower.as_slice(), n), 0)?;

    let a_ra0 = {
        let problem = Topp2ProblemBuilder::new(&robot, (0, n - 1), (0.0, 0.0)).build()?;
        let options = ReachSet2OptionsBuilder::new().build()?;
        topp2_ra(&problem, &options)?
    };
    robot.constraints.amax_substitute(&a_ra0, 0)?;

    let mut builder = ClarabelOptionsBuilder::new().allow_almost_solved(true);
    builder.clarabel_settings.max_threads = max_threads;
    let options = builder.build()?;

    let problem = Topp3ProblemBuilder::new(&mut robot, 0, &a_ra0, (0.0, 0.0), (0.0, 0.0))
        .build_with_linearization()?;
    let profile = topp3_socp(&problem, &options)?;

    Ok(profile
        .a
        .iter()
        .chain(profile.b.iter())
        .map(|x| x.to_bits())
        .collect())
}

#[test]
fn topp3_socp_is_bit_identical_across_threads_and_repeats() -> Result<(), CoppError> {
    // 301 stations give a KKT system large enough for the solver to hand
    // work to helper threads; 41 stations stay on the calling thread.
    for n in [41usize, 301] {
        let single = solve_bits(n, 1)?;
        let auto = solve_bits(n, 2)?;
        let auto_again = solve_bits(n, 2)?;
        let single_again = solve_bits(n, 1)?;

        assert!(!single.is_empty());
        assert_eq!(single, auto, "n = {n}: one thread vs. helper threads");
        assert_eq!(auto, auto_again, "n = {n}: repeated solve");
        assert_eq!(single, single_again, "n = {n}: repeated solve, one thread");
    }
    Ok(())
}
