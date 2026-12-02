#pragma once

#include <cstddef>
#include <vector>

#include "copp/core.hpp"
#include "copp/interpolation.hpp"
#include "copp/robot.hpp"

namespace copp::solver::topp3_fast
{

    /// Options of the fast TOPP3 solver.
    ///
    /// The defaults are a good starting point: two linearization rounds, no extra limit margin.
    /// Set `limit_margin` to about `0.005` if the continuous-time trajectory must stay below the
    /// nominal limits as well; the discretized model only enforces limits at the stations.
    struct Options
    {
        /// Number of linearization rounds (at least 1). One round is already within about
        /// one percent of the converged traversal time.
        std::size_t max_rounds = 2;
        /// Stop after the second round if the traversal time improved by less than this fraction.
        double rel_improvement_stop = 2.0e-3;
        /// Fraction by which every velocity, acceleration and jerk limit is tightened.
        double limit_margin = 0.0;
        /// Numerical inset of internal rows (scaled units).
        double margin = 1.0e-9;
        /// Lower floor of the linearization anchors relative to the largest anchor.
        double anchor_floor_rel = 1.0e-8;
        /// Rows whose utilization at the reference state exceeds this value enter the working set.
        double working_set_utilization = 0.6;
        /// Rows per station and side that bound the state most tightly and always enter the
        /// working set.
        std::size_t working_set_keep = 2;
        /// Maximum number of vertices of the controllable-set polygons.
        std::size_t max_poly_vertices = 12;
        /// First-round anchors are the internal light TOPP2 profile times this factor.
        double anchor_scale = 1.0;
    };

    /// Outcome of a solve.
    enum class Status
    {
        /// The last round improved the traversal time by less than the stop threshold.
        Converged,
        /// The round limit was reached while the traversal time was still improving.
        MaxRounds,
        /// No admissible profile was found for the nominal limits; the profile belongs to a
        /// problem with smaller limits. It is feasible but conservative.
        Degraded,
    };

    /// Result of a solve.
    struct Result
    {
        /// Third-order profile (`a`, `b`, stationary counts) usable with
        /// `s_to_t_topp3` / `t_to_s_topp3` and `Constraints::exceed_topp3`.
        Profile3rd profile;
        Status status = Status::Converged;
        /// Number of backward/forward passes that were run.
        std::size_t passes = 0;
        /// Estimated traversal time of each accepted round.
        std::vector<double> round_times;
        /// Time split in milliseconds: setup, light TOPP2, linearization, backward, forward.
        std::vector<double> timing_ms;
    };

    /// Solve TOPP3 for the stations `[idx_s_start, idx_s_start + s_len)`.
    ///
    /// The stored constraint rows are used as they are (including cartesian polygon rows);
    /// no linearization has to be prepared. Only rest-to-rest boundaries (`a = b = 0` at both
    /// ends) are supported at the moment.
    ///
    /// @param constraints Borrowed constraint buffer; the owner must outlive the call.
    /// @param idx_s_start Global station id of the first station.
    /// @param s_len Number of stations (at least 6).
    /// @param a_init Optional seed for the linearization anchors, for example a TOPP2-RA profile
    /// of length `s_len`. Empty selects the internal light TOPP2 estimate.
    /// @param boundary Endpoint values of `a` and `b`.
    /// @param options Solver options.
    /// @throws copp::Error for invalid input or if even the tightened problems are infeasible.
    COPP_API Result solve(
        ConstraintsRef constraints,
        std::size_t idx_s_start,
        std::size_t s_len,
        Span<const double> a_init = {},
        Boundary3 boundary = {},
        const Options &options = {});

    inline Expected<Result> solve(
        ConstraintsRef constraints,
        std::size_t idx_s_start,
        std::size_t s_len,
        Span<const double> a_init,
        Boundary3 boundary,
        const Options &options,
        NoThrowTag)
    {
        return detail::expected_from(
            [&] { return solve(constraints, idx_s_start, s_len, a_init, boundary, options); });
    }

} // namespace copp::solver::topp3_fast
