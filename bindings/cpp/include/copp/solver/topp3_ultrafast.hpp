#pragma once

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "copp/core.hpp"
#include "copp/interpolation.hpp"
#include "copp/path.hpp"
#include "copp/robot.hpp"

namespace copp::solver::topp3_ultrafast
{

    /// Per-axis velocity, acceleration and jerk limits of `plan`.
    ///
    /// Every vector needs one finite entry per path axis (`path.dim()`); upper
    /// limits must be positive and lower limits negative.
    ///
    /// @code
    /// auto limits = copp::solver::topp3_ultrafast::AxisLimits::symmetric(
    ///     {1.0, 1.0}, {5.0, 5.0}, {50.0, 50.0});
    /// @endcode
    struct AxisLimits
    {
        /// Upper velocity limit of every axis (positive).
        std::vector<double> vel_max;
        /// Lower velocity limit of every axis (negative).
        std::vector<double> vel_min;
        /// Upper acceleration limit of every axis (positive).
        std::vector<double> acc_max;
        /// Lower acceleration limit of every axis (negative).
        std::vector<double> acc_min;
        /// Upper jerk limit of every axis (positive).
        std::vector<double> jerk_max;
        /// Lower jerk limit of every axis (negative).
        std::vector<double> jerk_min;

        /// Limits `-vel <= q_dot <= vel`, `-acc <= q_ddot <= acc`,
        /// `-jerk <= q_dddot <= jerk`.
        static AxisLimits symmetric(
            const std::vector<double> &vel,
            const std::vector<double> &acc,
            const std::vector<double> &jerk)
        {
            const auto negated = [](const std::vector<double> &values)
            {
                std::vector<double> out(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                {
                    out[i] = -values[i];
                }
                return out;
            };
            return AxisLimits{vel, negated(vel), acc, negated(acc), jerk, negated(jerk)};
        }
    };

    /// Options of the ultrafast TOPP3 solve.
    ///
    /// Defaults mirror Rust `Topp3UltrafastOptions`:
    ///
    /// - `max_iter = 60`
    /// - `tol_rel = 1e-4`
    /// - `num_stationary = {1, 1}`
    /// - `step_fraction = 0.99`
    /// - `gap_start = 10`
    /// - `centering_min = 0.3`
    /// - `portable_kernels = false`
    struct SolverOptions
    {
        /// Maximum number of interior-point iterations. With `0` the feasible
        /// starting profile is returned unchanged (status `MaxIterations`).
        std::size_t max_iter = 60;
        /// Relative optimality tolerance: the iteration stops once the
        /// complementarity gap is below this fraction of the traversal time.
        /// The profile is feasible at every iteration, so a looser value only
        /// costs traversal time, never limit compliance.
        double tol_rel = 1.0e-4;
        /// Stationary intervals at the start and at the end of the window
        /// (each at least 1; the window needs at least two more station
        /// intervals than their sum).
        std::pair<std::size_t, std::size_t> num_stationary{1, 1};
        /// Fraction of the distance to the nearest limit a step may cover
        /// (`0 < value < 1`).
        double step_fraction = 0.99;
        /// Complementarity gap of the starting point relative to its traversal
        /// time.
        double gap_start = 10.0;
        /// Lower bound of the centering parameter.
        double centering_min = 0.3;
        /// Use the baseline kernels even where wider registers are available.
        /// Both give identical results; this only exists for testing.
        bool portable_kernels = false;
    };

    /// Options of `plan`.
    ///
    /// Defaults mirror Rust `UltrafastPlanOptions`:
    ///
    /// - `stations = 201`
    /// - `subsamples = 2`
    /// - `limit_margin = 1e-3`
    /// - `time_grading = 0.8`
    /// - `correction_passes = 2`
    /// - `correction_threshold = 2e-3`
    /// - `solver = SolverOptions{}`
    struct PlanOptions
    {
        /// Number of stations spread over the path parameter (8 to 1 000 000).
        /// Ignored by `plan_with_stations`.
        std::size_t stations = 201;
        /// Limit checks per station interval after every solve (`0` is treated
        /// as 1). The solver enforces the limits at the stations; the check
        /// also covers the points in between, densely where a limit is nearly
        /// reached. The delivered motion is always checked once more with at
        /// least 8 subsamples per interval. Peaks between the samples are not
        /// seen: on coarse stations or with values below the default, re-check
        /// the plan with `limit_usage` and more subsamples.
        std::size_t subsamples = 2;
        /// Fraction of every limit that is held back, e.g. `0.01` plans against
        /// 99 % of the limits. Must lie in `[0, 1)`.
        double limit_margin = 1.0e-3;
        /// How strongly the stations follow time instead of the path
        /// parameter, from `0` (uniform in `s`) to `1` (uniform in the time of
        /// a second-order profile).
        double time_grading = 0.8;
        /// Extra solves after the first limit check. A correction pass hands
        /// the solver less of a limit only at the stations next to which the
        /// motion exceeded it. The fastest checked motion is returned. At most
        /// 64.
        std::size_t correction_passes = 2;
        /// A correction pass runs only if the time scale exceeds
        /// `1 + correction_threshold` (not negative).
        double correction_threshold = 2.0e-3;
        /// Options of the underlying ultrafast solve.
        SolverOptions solver;
    };

    /// Largest ratio of velocity, acceleration and jerk to their limits.
    ///
    /// A value of at most 1 means the limit is respected at every checked
    /// sample.
    struct LimitUsage
    {
        /// Largest `q_dot / limit` over all axes and samples.
        double velocity = 0.0;
        /// Largest `q_ddot / limit` over all axes and samples.
        double acceleration = 0.0;
        /// Largest `q_dddot / limit` over all axes and samples.
        double jerk = 0.0;

        /// Factor by which the motion must be stretched in time to bring every
        /// ratio to at most 1 (below 1 if the motion may be compressed).
        double time_scale() const noexcept
        {
            return std::fmax(velocity, std::fmax(std::sqrt(acceleration), std::cbrt(jerk)));
        }
    };

    /// Result of `plan`.
    ///
    /// `s` and `profile` work with `interpolation::s_to_t_topp3`,
    /// `interpolation::t_to_s_topp3_uniform` and
    /// `interpolation::t_to_s_topp3_samples`; `t_s` is the time map those
    /// helpers expect, already computed with `t0 = 0`.
    struct Plan
    {
        /// Stations of the path parameter.
        std::vector<double> s;
        /// Third-order profile on `s`.
        Profile3rd profile;
        /// Time at which each station is reached.
        std::vector<double> t_s;
        /// Traversal time.
        double duration = 0.0;
        /// Uniform time scale applied after the limit check (1 means the
        /// solver's profile was kept).
        double time_scale = 1.0;
        /// Limit ratios of the delivered motion at the samples the planner
        /// checked (each at most `1 - limit_margin` there). A finer
        /// `limit_usage` check can be slightly higher.
        LimitUsage usage;
        /// Interior-point iterations over all solves.
        std::size_t iterations = 0;
        /// Number of solves that were run (1 if no correction pass was
        /// needed).
        std::size_t passes = 0;
    };

    /// Outcome of the low-level `solve`.
    enum class SolveStatus
    {
        /// The optimality tolerance was reached.
        Converged,
        /// The iteration limit was reached first; the profile is feasible but
        /// may be slower than the optimum.
        MaxIterations,
    };

    /// Result of the low-level `solve`.
    struct Result
    {
        /// Feasible third-order profile on the solved station window.
        Profile3rd profile;
        /// Traversal time of the discrete model (the solver's objective).
        double time = 0.0;
        /// Interior-point iterations that were run.
        std::size_t iterations = 0;
        /// Final complementarity gap relative to the traversal time (the gap
        /// of the starting point if no iteration was run).
        double gap_rel = 0.0;
        /// Outcome.
        SolveStatus status = SolveStatus::Converged;

        bool converged() const noexcept { return status == SolveStatus::Converged; }
    };

    /// Plan a rest-to-rest motion along `path` that is as fast as the per-axis
    /// velocity, acceleration and jerk limits allow.
    ///
    /// The motion stays exactly on `path` (`q(t) = path(s(t))`). The planner
    /// samples the path on time-graded stations, solves the third-order
    /// problem with the ultrafast interior-point method (no conic solver),
    /// checks all three limits between the stations, corrects local excesses
    /// with up to `correction_passes` further solves and removes the rest with
    /// one uniform time scale. The limits are verified by sampling, not by a
    /// proof, so keep `limit_margin` above zero and re-check critical motions
    /// with `limit_usage`.
    ///
    /// @code
    /// namespace ultrafast = copp::solver::topp3_ultrafast;
    /// auto limits = ultrafast::AxisLimits::symmetric({1.0, 1.0}, {5.0, 5.0}, {50.0, 50.0});
    /// auto plan = ultrafast::plan(path, limits);
    /// auto s_t = copp::interpolation::t_to_s_topp3_uniform(plan.s, plan.profile, plan.t_s, 1.0e-3);
    /// auto q_t = path.evaluate_q(s_t);
    /// @endcode
    ///
    /// @param path Path that supports third-order evaluation.
    /// @param limits Per-axis limits with `path.dim()` entries each.
    /// @param options Planner and solver options.
    /// @throws copp::Error for invalid options or limits, or if a step fails.
    COPP_API Plan plan(const Path &path, const AxisLimits &limits, const PlanOptions &options = {});
    inline Expected<Plan> plan(
        const Path &path,
        const AxisLimits &limits,
        const PlanOptions &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return plan(path, limits, options); });
    }
    inline Expected<Plan> plan(const Path &path, const AxisLimits &limits, NoThrowTag tag)
    {
        return plan(path, limits, PlanOptions{}, tag);
    }

    /// `plan` on caller-chosen stations.
    ///
    /// @param path Path that supports third-order evaluation.
    /// @param limits Per-axis limits with `path.dim()` entries each.
    /// @param stations Strictly increasing path parameters inside the path
    /// range, at least 8. `options.stations` is ignored.
    /// @param options Planner and solver options.
    /// @throws copp::Error for invalid options, limits or stations, or if a
    /// step fails.
    COPP_API Plan plan_with_stations(
        const Path &path,
        const AxisLimits &limits,
        const std::vector<double> &stations,
        const PlanOptions &options = {});
    inline Expected<Plan> plan_with_stations(
        const Path &path,
        const AxisLimits &limits,
        const std::vector<double> &stations,
        const PlanOptions &options,
        NoThrowTag)
    {
        return detail::expected_from(
            [&] { return plan_with_stations(path, limits, stations, options); });
    }
    inline Expected<Plan> plan_with_stations(
        const Path &path,
        const AxisLimits &limits,
        const std::vector<double> &stations,
        NoThrowTag tag)
    {
        return plan_with_stations(path, limits, stations, PlanOptions{}, tag);
    }

    /// Evaluate the motion `q(s(t))` of a third-order profile against per-axis
    /// limits.
    ///
    /// Every station interval is sampled at `subsamples + 1` points including
    /// both ends (`subsamples = 0` is treated as 1). The path is evaluated
    /// exactly at every sample; nothing is interpolated. Use it as an
    /// independent check of a `Plan` with more subsamples than the planner
    /// used. Peaks between the samples are not seen.
    ///
    /// @param path Path that supports third-order evaluation.
    /// @param s Stations of the profile, finite and strictly increasing,
    /// `s.size() == profile.len()`.
    /// @param profile Finite third-order profile on `s`.
    /// @param limits Per-axis limits with `path.dim()` entries each.
    /// @param subsamples Samples per station interval. At most 2^22 samples
    /// in total (`(s.size() - 1) * (subsamples + 1)`).
    /// @throws copp::Error if the sizes disagree, `s` or the profile is not
    /// finite, `s` is not strictly increasing, too many samples are requested,
    /// or the path cannot be evaluated on `s`.
    COPP_API LimitUsage limit_usage(
        const Path &path,
        Span<const double> s,
        const Profile3rd &profile,
        const AxisLimits &limits,
        std::size_t subsamples);
    inline Expected<LimitUsage> limit_usage(
        const Path &path,
        Span<const double> s,
        const Profile3rd &profile,
        const AxisLimits &limits,
        std::size_t subsamples,
        NoThrowTag)
    {
        return detail::expected_from(
            [&] { return limit_usage(path, s, profile, limits, subsamples); });
    }

    /// Solve rest-to-rest TOPP3 on a closed station interval with the
    /// ultrafast interior-point method.
    ///
    /// This is the low-level entry point behind `plan`. It works on the
    /// first-, second- and third-order rows already stored in `constraints`
    /// (for example after `Robot::set_q_from_path_3rd` and the
    /// `add_*_limits` calls) and needs neither a linearization profile nor a
    /// conic solver. The motion starts and ends at rest (`a = b = 0`) with at
    /// least one stationary interval per end. The returned profile satisfies
    /// every row at every station; check it with
    /// `ConstraintsRef::exceed_topp3`.
    ///
    /// @code
    /// namespace topp2 = copp::solver::topp2_ra;
    /// namespace ultrafast = copp::solver::topp3_ultrafast;
    /// const copp::IndexInterval interval{0, s.size() - 1};
    /// auto a_ref = topp2::solve(topp2::Problem{robot.constraints(), interval});
    /// auto result = ultrafast::solve(robot.constraints(), interval, a_ref);
    /// auto time = copp::interpolation::s_to_t_topp3(s, result.profile);
    /// @endcode
    ///
    /// @param constraints Borrowed constraint buffer with at least one finite
    /// limit row on the interval. The owner must outlive this call.
    /// @param idx_s_interval Closed station interval to solve on.
    /// @param a_reference Any finite second-order profile on the same interval
    /// (normally the `topp2_ra::solve` result); only its shape is used to
    /// build the starting point.
    /// @param options Solver options.
    /// @throws copp::Error if the interval is too short or unavailable, the
    /// reference has the wrong length, the options are invalid, a row excludes
    /// the resting state, or no strictly feasible starting profile is found.
    COPP_API Result solve(
        ConstraintsRef constraints,
        IndexInterval idx_s_interval,
        Span<const double> a_reference,
        const SolverOptions &options = {});
    inline Expected<Result> solve(
        ConstraintsRef constraints,
        IndexInterval idx_s_interval,
        Span<const double> a_reference,
        const SolverOptions &options,
        NoThrowTag)
    {
        return detail::expected_from(
            [&] { return solve(constraints, idx_s_interval, a_reference, options); });
    }
    inline Expected<Result> solve(
        ConstraintsRef constraints,
        IndexInterval idx_s_interval,
        Span<const double> a_reference,
        NoThrowTag tag)
    {
        return solve(constraints, idx_s_interval, a_reference, SolverOptions{}, tag);
    }

} // namespace copp::solver::topp3_ultrafast
