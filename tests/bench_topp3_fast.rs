//! Benchmark and regression bench for the fast TOPP3 work.
//!
//! Run the heavy parts with
//! `cargo test --release --test bench_topp3_fast -- --ignored --nocapture --test-threads=1`.

mod common;

use common::*;

fn lim() -> Limits {
    Limits::default()
}

#[test]
fn exact_derivatives_match_finite_differences() {
    let pp = PathParams::default();
    for (seed, kind) in [
        (1, PathKind::Line),
        (2, PathKind::Arc),
        (3, PathKind::Bezier2),
        (4, PathKind::Bezier7),
        (5, PathKind::LineArcLine),
    ] {
        let case = make_case(seed, kind, 200.0, &pp, &lim());
        let n = case.n();
        // second-order accurate 3-point derivative of the exact lower-order data on the uneven grid
        let mut worst = [0.0_f64; 3];
        let row_max: Vec<[f64; 3]> = (0..N_JOINTS)
            .map(|j| {
                std::array::from_fn(|o| {
                    (0..n).map(|k| case.exact[o + 1][(j, k)].abs()).fold(0.0, f64::max)
                })
            })
            .collect();
        for k in 5..n - 5 {
            // skip segment joins where derivatives jump
            let sk = case.s[k];
            if case.segs.iter().any(|g| (g.s1 - sk).abs() < 2.5) {
                continue;
            }
            let h0 = case.s[k] - case.s[k - 1];
            let h1 = case.s[k + 1] - case.s[k];
            for j in 0..N_JOINTS {
                for order in 0..3 {
                    let m = &case.exact[order];
                    let fd = -h1 / (h0 * (h0 + h1)) * m[(j, k - 1)]
                        + (h1 - h0) / (h0 * h1) * m[(j, k)]
                        + h0 / (h1 * (h0 + h1)) * m[(j, k + 1)];
                    let ex = case.exact[order + 1][(j, k)];
                    worst[order] = worst[order].max((fd - ex).abs() / row_max[j][order].max(1e-12));
                }
            }
        }
        println!(
            "{:<28} worst deviation (rel. to row max) q'/q''/q''' vs FD: {:.2e} {:.2e} {:.2e}",
            case.name, worst[0], worst[1], worst[2]
        );
        assert!(worst[0] < 5e-3, "{}: dq deviates {}", case.name, worst[0]);
        assert!(worst[1] < 2e-2, "{}: ddq deviates {}", case.name, worst[1]);
        assert!(worst[2] < 5e-2, "{}: dddq deviates {}", case.name, worst[2]);
    }
}

/// Quantifies how noisy the production derivative pipeline is compared with the exact derivatives.
#[test]
#[ignore = "diagnostic"]
fn derivative_noise_of_user_pipeline() {
    let pp = PathParams::default();
    for (seed, kind, len) in [
        (11, PathKind::Line, 500.0),
        (12, PathKind::Arc, 500.0),
        (13, PathKind::Bezier2, 300.0),
    ] {
        let case = make_case(seed, kind, len, &pp, &lim());
        let qs = quantize_f32(&case.q_deg, 0.0, 1);
        let noisy = user_pipeline_derivs(&case.s, &qs);
        for (order, name) in [(1usize, "q'"), (2, "q''"), (3, "q'''")] {
            let mut max_ex = 0.0_f64;
            let mut max_err = 0.0_f64;
            let mut rms = 0.0_f64;
            for k in 0..case.n() {
                for j in 0..N_JOINTS {
                    let ex = case.exact[order][(j, k)];
                    let nz = noisy[order][(j, k)];
                    max_ex = max_ex.max(ex.abs());
                    max_err = max_err.max((nz - ex).abs());
                    rms += (nz - ex) * (nz - ex);
                }
            }
            rms = (rms / (case.n() * N_JOINTS) as f64).sqrt();
            println!(
                "{:<28} {name:<5} max|exact|={max_ex:.3e} max|err|={max_err:.3e} rms err={rms:.3e}",
                case.name
            );
        }
    }
}

fn cache_path(case: &Case, mode: DerivMode) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("copp_ref_cache");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{}_{:?}.txt", case.name, mode))
}

/// Reference result `(t_final, ms, topp2 time)` with an on-disk cache because the Clarabel solves are slow.
fn cached_reference(case: &Case, l: &Limits, mode: DerivMode) -> (f64, f64, f64) {
    let path = cache_path(case, mode);
    if let Ok(txt) = std::fs::read_to_string(&path) {
        let v: Vec<f64> = txt.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if v.len() == 3 {
            return (v[0], v[1], v[2]);
        }
    }
    let mut bundle = build_robot(case, l, mode, 0.0);
    let res = solve_reference(&mut bundle, &RefOptions::default());
    let out = (res.t_final, res.ms_total, res.t_final_topp2);
    std::fs::write(&path, format!("{} {} {}", out.0, out.1, out.2)).unwrap();
    out
}

/// Smoothing-spline derivatives (library `Path::from_waypoints_fitting`) from noisy joint samples.
#[test]
#[ignore = "diagnostic"]
fn derivative_fit_quality() {
    use copp::path::{Path, SmoothingConfig, SmoothingTolerance};
    use nalgebra::DMatrix;
    use std::time::Instant;
    let pp = PathParams::default();
    for (seed, kind, len) in [
        (11, PathKind::Line, 500.0),
        (12, PathKind::Arc, 500.0),
        (13, PathKind::Bezier2, 300.0),
        (14, PathKind::LineArcLine, 600.0),
    ] {
        let case = make_case(seed, kind, len, &pp, &lim());
        let n = case.n();
        let qs = quantize_f32(&case.q_deg, 0.0, 1);
        let wp = DMatrix::from_fn(N_JOINTS, n, |j, k| qs[k][j]);
        let max_exact: Vec<f64> = (1..4)
            .map(|o| case.exact[o].iter().fold(0.0_f64, |m, v| m.max(v.abs())))
            .collect();
        for tol in [1e-4, 3e-4, 1e-3, 3e-3] {
            let cfg = SmoothingConfig {
                tolerance: SmoothingTolerance::Uniform(tol),
                parameters: Some(case.s.clone()),
                ..Default::default()
            };
            let t0 = Instant::now();
            let path = match Path::from_waypoints_fitting(&wp, cfg) {
                Ok(p) => p,
                Err(e) => {
                    println!("{} tol={tol}: fit failed: {e}", case.name);
                    continue;
                }
            };
            let t_fit = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let ev = path.evaluate_up_to_3rd(&case.s).unwrap();
            let t_ev = t1.elapsed().as_secs_f64() * 1e3;
            let mats = [
                ev.dq.as_ref().unwrap(),
                ev.ddq.as_ref().unwrap(),
                ev.dddq.as_ref().unwrap(),
            ];
            let mut line = format!("{} tol={tol:.0e} fit {t_fit:.1} ms eval {t_ev:.1} ms |", case.name);
            for (i, m) in mats.iter().enumerate() {
                let mut max_err = 0.0_f64;
                for k in 0..n {
                    for j in 0..N_JOINTS {
                        max_err = max_err.max((m[(j, k)] - case.exact[i + 1][(j, k)]).abs());
                    }
                }
                line += &format!(" q^({}) max err {:.2e} ({:.1}% of max)", i + 1, max_err, 100.0 * max_err / max_exact[i]);
            }
            println!("{line}");
        }
    }
}

/// Local polynomial regression derivatives vs. the exact ones.
#[test]
#[ignore = "diagnostic"]
fn derivative_local_poly_quality() {
    use nalgebra::DMatrix;
    use std::time::Instant;
    let pp = PathParams::default();
    for (seed, kind, len) in [
        (11, PathKind::Line, 500.0),
        (12, PathKind::Arc, 500.0),
        (13, PathKind::Bezier2, 300.0),
        (14, PathKind::LineArcLine, 600.0),
    ] {
        let case = make_case(seed, kind, len, &pp, &lim());
        let n = case.n();
        let breaks: Vec<f64> = case.segs.iter().map(|g| g.s0).collect();
        let max_exact: Vec<f64> = (1..4)
            .map(|o| case.exact[o].iter().fold(0.0_f64, |m, v| m.max(v.abs())))
            .collect();
        for noise in [0.0, 1e-4] {
            let qs = quantize_f32(&case.q_deg, noise, 1);
            // the production pipeline for comparison
            let prod = user_pipeline_derivs(&case.s, &qs);
            let report = |m: &[DMatrix<f64>; 4], skip: usize| -> String {
                let mut s = String::new();
                for o in 1..4 {
                    let mut max_err = 0.0_f64;
                    for k in skip..n - skip {
                        for j in 0..N_JOINTS {
                            max_err = max_err.max((m[o][(j, k)] - case.exact[o][(j, k)]).abs());
                        }
                    }
                    s += &format!(" q{}:{:.1}%", o, 100.0 * max_err / max_exact[o - 1]);
                }
                s
            };
            println!("{} noise={noise:.0e} production pipeline:{}", case.name, report(&prod, 25));
            for (deg, hw, minp) in [(4, 6.0, 9), (5, 6.0, 12), (5, 10.0, 12), (5, 15.0, 16), (5, 25.0, 20)] {
                let params = LocalPolyParams { degree: deg, half_window: hw, min_points: minp, max_points: 400 };
                let t0 = Instant::now();
                let est = local_poly_derivs(&case.s, &qs, &breaks, &params);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                println!("    local poly deg {deg} hw {hw:>4} ({ms:.1} ms): interior{}  all{}", report(&est, 25), report(&est, 0));
            }
        }
    }
}

/// Many random cases: no failure, every profile feasible, deterministic runtime statistics.
#[test]
#[ignore = "stress"]
fn stress_random_cases() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    let n_cases: usize = std::env::var("N_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    let only: Option<u64> = std::env::var("ONLY").ok().and_then(|v| v.parse().ok());
    let _ = env_logger::builder().is_test(false).try_init();
    let mut rng = StdRng::seed_from_u64(2026);
    let kinds = [PathKind::Line, PathKind::Arc, PathKind::Bezier2, PathKind::Bezier7, PathKind::LineArcLine];
    let mut ms_all = Vec::new();
    let (mut n_failed, mut n_degraded, mut n_infeasible_exceed) = (0, 0, 0);
    let mut worst_exceed = 0.0_f64;
    for i in 0..n_cases {
        let kind = kinds[rng.random_range(0..kinds.len())];
        let len = rng.random_range(30.0..1000.0);
        let mut l = lim();
        // random limit scaling (0.3x .. 3x) per kind of limit
        l.joint_vel *= rng.random_range(0.3..3.0);
        l.joint_acc *= rng.random_range(0.3..3.0);
        l.joint_jerk *= rng.random_range(0.3..3.0);
        l.cart_vel *= rng.random_range(0.3..2.0);
        l.cart_acc *= rng.random_range(0.3..3.0);
        l.cart_jerk *= rng.random_range(0.3..3.0);
        let mut pp = PathParams::default();
        if rng.random_range(0.0..1.0) < 0.5 {
            pp.step_circle = 1.0;
            pp.step_spline2 = 1.0;
            pp.step_spline7 = 1.0;
        }
        let case_seed = 500 + i as u64;
        if only.is_some_and(|o| o != case_seed) {
            continue;
        }
        let case = make_case(case_seed, kind, len, &pp, &l);
        let bundle = build_robot(&case, &l, DerivMode::Exact, 0.0);
        let opts = fast_options_from_env();
        let run = solve_fast(&bundle, &opts, false);
        ms_all.push(run.ms_fast);
        if run.ms_fast > 40.0 || run.profile.is_none() {
            println!(
                "  slow/failed: {} len={len:.0} ms={:.1} passes={} ws={}/{} limits(jv {:.0} ja {:.0} jj {:.0} cv {:.0} ca {:.0} cj {:.0})",
                case.name, run.ms_fast, run.passes, run.ws_rows.0, run.ws_rows.1,
                l.joint_vel, l.joint_acc, l.joint_jerk, l.cart_vel, l.cart_acc, l.cart_jerk
            );
        }
        match &run.profile {
            None => {
                n_failed += 1;
                println!("FAILED {} len={len:.0}: {:?}", case.name, run.error);
            }
            Some(_) => {
                let e = run.exceed.0.max(run.exceed.1).max(run.exceed.2);
                worst_exceed = worst_exceed.max(e);
                if e > 1e-9 {
                    n_infeasible_exceed += 1;
                    println!("EXCEED {} {:?}", case.name, run.exceed);
                }
                if run.status_degraded {
                    n_degraded += 1;
                }
            }
        }
    }
    ms_all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{n_cases} cases: failed {n_failed}, degraded {n_degraded}, exceed>1e-9: {n_infeasible_exceed}, worst exceed {worst_exceed:.2e}; runtime median {:.1} ms, p90 {:.1} ms, max {:.1} ms",
        ms_all[ms_all.len() / 2],
        ms_all[ms_all.len() * 9 / 10],
        ms_all[ms_all.len() - 1]
    );
    assert_eq!(n_failed, 0);
    assert_eq!(n_infeasible_exceed, 0);
}

#[test]
#[ignore = "diagnostic"]
fn check_grid_resolution() {
    // How much of the time-grid jerk utilization is a finite-difference artifact of the 10 ms grid?
    let pp = PathParams::default();
    let l = lim();
    let opts = copp::solver::topp3_fast::Topp3FastOptions::default();
    for (seed, kind, len) in [(22, PathKind::Line, 1000.0), (21, PathKind::Line, 100.0)] {
        let case = make_case(seed, kind, len, &pp, &l);
        let bundle = build_robot(&case, &l, DerivMode::Exact, 0.0);
        let run = solve_fast(&bundle, &opts, false);
        let p = run.profile.as_ref().unwrap();
        for dt in [0.01, 0.005, 0.002, 0.001, 0.0005] {
            let (_, s_t) = sample_s_t(&case.s, p, dt);
            let rep = check_time_grid(&case, &l, &s_t, dt);
            println!(
                "{} dt={dt}: jv {:.4} (s={:.1}) ja {:.4} jj {:.4} (s={:.2} joint {} k={}) cv {:.4} ca {:.4} cj {:.4}",
                case.name, rep.joint_vel, rep.joint_vel_at.0, rep.joint_acc, rep.joint_jerk, rep.joint_jerk_at.0, rep.joint_jerk_at.1, rep.joint_jerk_at.2, rep.cart_vel, rep.cart_acc, rep.cart_jerk
            );
        }
    }
}

fn fast_options_from_env() -> copp::solver::topp3_fast::Topp3FastOptions {
    let mut opts = copp::solver::topp3_fast::Topp3FastOptions::default();
    let get = |k: &str| std::env::var(k).ok();
    if let Some(v) = get("MPOLY") {
        opts.max_poly_vertices = v.parse().unwrap();
    }
    if let Some(v) = get("WS_KEEP") {
        opts.working_set_keep = v.parse().unwrap();
    }
    if let Some(v) = get("WS_UTIL") {
        opts.working_set_utilization = v.parse().unwrap();
    }
    if let Some(v) = get("ROUNDS") {
        opts.max_rounds = v.parse().unwrap();
    }
    if let Some(v) = get("ANCHOR_SCALE") {
        opts.anchor_scale = v.parse().unwrap();
    }
    if let Some(v) = get("LIMIT_MARGIN") {
        opts.limit_margin = v.parse().unwrap();
    }
    opts
}

#[test]
#[ignore = "slow"]
fn fast_vs_reference() {
    let mut pp = PathParams::default();
    if let Some(v) = std::env::var("STEP").ok().and_then(|v| v.parse::<f64>().ok()) {
        pp.step_circle = v;
        pp.step_spline2 = v;
        pp.step_spline7 = v;
    }
    let l = lim();
    let opts = fast_options_from_env();
    let use_ra = std::env::var("USE_RA").is_ok();
    let sel: Option<Vec<usize>> = std::env::var("CASES")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    for (idx, (seed, kind, len)) in [
        (21, PathKind::Line, 100.0),
        (22, PathKind::Line, 1000.0),
        (23, PathKind::Arc, 300.0),
        (24, PathKind::Bezier2, 300.0),
        (25, PathKind::LineArcLine, 600.0),
    ]
    .into_iter()
    .enumerate()
    {
        if sel.as_ref().is_some_and(|s| !s.contains(&idx)) {
            continue;
        }
        let case = make_case(seed, kind, len, &pp, &l);
        let (t_ref, ms_ref, t_topp2) = cached_reference(&case, &l, DerivMode::Exact);
        let bundle = build_robot(&case, &l, DerivMode::Exact, 0.0);
        let reps: usize = std::env::var("REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let mut run = solve_fast(&bundle, &opts, use_ra);
        for _ in 1..reps {
            let r2 = solve_fast(&bundle, &opts, use_ra);
            if r2.ms_fast < run.ms_fast {
                run = r2;
            }
        }
        let status = match (&run.profile, &run.error) {
            (Some(p), _) => {
                let (_, s_t) = sample_s_t(&case.s, p, 0.01);
                let rep = check_time_grid(&case, &l, &s_t, 0.01);
                format!(
                    "t={:.4}s ratio={:.4} exceed=({:.1e},{:.1e},{:.1e}) util={:.4} [jv {:.3} ja {:.3} jj {:.3} cv {:.3} ca {:.3} cj {:.3}] rounds={:?}",
                    run.t_final,
                    run.t_final / t_ref,
                    run.exceed.0,
                    run.exceed.1,
                    run.exceed.2,
                    rep.worst(),
                    rep.joint_vel,
                    rep.joint_acc,
                    rep.joint_jerk,
                    rep.cart_vel,
                    rep.cart_acc,
                    rep.cart_jerk,
                    run.round_times.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>()
                )
            }
            (None, e) => format!("FAILED {:?}", e),
        };
        println!(
            "{:<26} n={:<5} ref t={:.4}s ({:.0} ms) topp2={:.4}s | fast {:.1} ms (topp2 {:.1}; setup {:.1} lin {:.1} bw {:.1} fw {:.1} ver {:.1}) ws={}/{} {}",
            case.name,
            case.n(),
            t_ref,
            ms_ref,
            t_topp2,
            run.ms_fast,
            run.ms_topp2,
            run.timing.as_ref().map_or(0.0, |t| t.setup_ms),
            run.timing.as_ref().map_or(0.0, |t| t.linearize_ms),
            run.timing.as_ref().map_or(0.0, |t| t.backward_ms),
            run.timing.as_ref().map_or(0.0, |t| t.forward_ms),
            0.0,
            run.ws_rows.0,
            run.ws_rows.1,
            status
        );
        if let Some(t) = &run.timing {
            let st = t.stats;
            let stages = st[0].max(1) as f64;
            println!(
                "    topp2 {:.2} ms | passes={} stages={} pairs/stage={:.0} clipped/stage={:.1} poly edges/stage={:.1} p/stage={:.1} q/stage={:.1}",
                t.topp2_ms,
                st[6],
                st[0],
                st[1] as f64 / stages,
                st[2] as f64 / stages,
                st[3] as f64 / stages,
                st[4] as f64 / stages,
                st[5] as f64 / stages
            );
        }
    }
}

#[test]
#[ignore = "slow"]
fn bench_reference() {
    let pp = PathParams::default();
    let l = lim();
    for (seed, kind, len) in [
        (21, PathKind::Line, 100.0),
        (22, PathKind::Line, 1000.0),
        (23, PathKind::Arc, 300.0),
        (24, PathKind::Bezier2, 300.0),
        (25, PathKind::LineArcLine, 600.0),
    ] {
        let case = make_case(seed, kind, len, &pp, &l);
        for mode in [DerivMode::Exact, DerivMode::UserPipeline] {
            let mut bundle = build_robot(&case, &l, mode, 0.0);
            let res = solve_reference(&mut bundle, &RefOptions::default());
            let status = match &res.profile {
                Some(p) => {
                    let (tf, s_t) = sample_s_t(&case.s, p, 0.01);
                    let rep = check_time_grid(&case, &l, &s_t, 0.01);
                    format!("t_final={tf:.4}s worst_util={:.4} (vel {:.3} acc {:.3} jerk {:.3} | cart v {:.3} a {:.3} j {:.3})",
                        rep.worst(), rep.joint_vel, rep.joint_acc, rep.joint_jerk, rep.cart_vel, rep.cart_acc, rep.cart_jerk)
                }
                None => "NO TOPP3 PROFILE".to_string(),
            };
            println!(
                "{:<28} {:?}: n={} topp2={:.3}s ref={:.0}ms (topp2 {:.2}ms, rounds {:?}) {}",
                case.name,
                mode,
                case.n(),
                res.t_final_topp2,
                res.ms_total,
                res.ms_topp2,
                res.ms_rounds.iter().map(|v| v.round() as i64).collect::<Vec<_>>(),
                status
            );
        }
    }
}
