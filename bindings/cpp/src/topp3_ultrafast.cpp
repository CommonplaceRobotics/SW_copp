#include "copp/solver/topp3_ultrafast.hpp"

// Ultrafast TOPP3 facade.
//
// The planner entry points borrow a `copp::Path`, the low-level solve borrows
// a `ConstraintsRef`. This file checks that the referenced Rust handles exist,
// forwards limits and options to Rust, then copies the boxed results into STL
// containers. All validation of limits, stations and options happens in Rust.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rust/cxx.h"
#include "copp/src/ffi/cpp/mod.rs.h"

namespace
{

    namespace ultrafast = copp::solver::topp3_ultrafast;

    std::string to_std_string(const rust::Error &error)
    {
        return std::string(error.what());
    }

    [[noreturn]] void throw_bridge_error(const rust::Error &error)
    {
        throw copp::Error(copp::Status::invalid_input, to_std_string(error));
    }

    template <typename Fn>
    auto call_bridge(Fn &&fn) -> decltype(fn())
    {
        try
        {
            return fn();
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    const copp::bridge::PathHandle &checked_handle(const copp::Path &path)
    {
        const auto *handle = static_cast<const copp::bridge::PathHandle *>(
            copp::detail::path_handle(path));
        if (handle == nullptr)
        {
            throw copp::Error(copp::Status::invalid_input, "topp3_ultrafast received an empty Path");
        }
        return *handle;
    }

    const copp::bridge::RobotHandle &checked_handle(copp::ConstraintsRef constraints)
    {
        const auto *handle = static_cast<const copp::bridge::RobotHandle *>(
            copp::detail::constraints_handle(constraints));
        if (handle == nullptr)
        {
            throw copp::Error(
                copp::Status::invalid_input,
                "topp3_ultrafast received an empty ConstraintsRef");
        }
        return *handle;
    }

    rust::Slice<const double> to_rust_slice(const std::vector<double> &values) noexcept
    {
        return rust::Slice<const double>(values.data(), values.size());
    }

    rust::Slice<const double> to_rust_slice(copp::Span<const double> values) noexcept
    {
        return rust::Slice<const double>(values.data(), values.size());
    }

    std::vector<double> copy_vec(rust::Slice<const double> values)
    {
        return std::vector<double>(values.begin(), values.end());
    }

    copp::bridge::UltrafastSolverOptionsBridge to_bridge(const ultrafast::SolverOptions &options)
    {
        copp::bridge::UltrafastSolverOptionsBridge out{};
        out.max_iter = options.max_iter;
        out.tol_rel = options.tol_rel;
        out.num_stationary_start = options.num_stationary.first;
        out.num_stationary_end = options.num_stationary.second;
        out.step_fraction = options.step_fraction;
        out.gap_start = options.gap_start;
        out.centering_min = options.centering_min;
        out.portable_kernels = options.portable_kernels;
        return out;
    }

    copp::bridge::UltrafastPlanOptionsBridge to_bridge(const ultrafast::PlanOptions &options)
    {
        copp::bridge::UltrafastPlanOptionsBridge out{};
        out.stations = options.stations;
        out.subsamples = options.subsamples;
        out.limit_margin = options.limit_margin;
        out.time_grading = options.time_grading;
        out.correction_passes = options.correction_passes;
        out.correction_threshold = options.correction_threshold;
        out.solver = to_bridge(options.solver);
        return out;
    }

    ultrafast::LimitUsage from_bridge(const copp::bridge::LimitUsageBridge &usage)
    {
        ultrafast::LimitUsage out;
        out.velocity = usage.velocity;
        out.acceleration = usage.acceleration;
        out.jerk = usage.jerk;
        return out;
    }

    ultrafast::SolveStatus status_from_bridge(std::uint8_t status)
    {
        switch (status)
        {
        case 0:
            return ultrafast::SolveStatus::Converged;
        case 1:
            return ultrafast::SolveStatus::MaxIterations;
        }
        throw copp::Error(copp::Status::bridge_error, "unsupported topp3_ultrafast status");
    }

    ultrafast::Plan copy_plan(const copp::bridge::UltrafastPlanResult &plan)
    {
        ultrafast::Plan out;
        out.s = copy_vec(plan.s());
        out.profile = copp::Profile3rd(
            copy_vec(plan.profile_a()),
            copy_vec(plan.profile_b()),
            plan.profile_num_stationary_start(),
            plan.profile_num_stationary_end());
        out.t_s = copy_vec(plan.t_s());
        out.duration = plan.duration();
        out.time_scale = plan.time_scale();
        out.usage = from_bridge(plan.usage());
        out.iterations = plan.iterations();
        out.passes = plan.passes();
        return out;
    }

} // namespace

namespace copp::solver::topp3_ultrafast
{

    Plan plan(const Path &path, const AxisLimits &limits, const PlanOptions &options)
    {
        const auto &handle = checked_handle(path);
        auto result = call_bridge([&]
                                  { return handle.ultrafast_plan(
                                        to_rust_slice(limits.vel_max),
                                        to_rust_slice(limits.vel_min),
                                        to_rust_slice(limits.acc_max),
                                        to_rust_slice(limits.acc_min),
                                        to_rust_slice(limits.jerk_max),
                                        to_rust_slice(limits.jerk_min),
                                        to_bridge(options)); });
        return copy_plan(*result);
    }

    Plan plan_with_stations(
        const Path &path,
        const AxisLimits &limits,
        const std::vector<double> &stations,
        const PlanOptions &options)
    {
        const auto &handle = checked_handle(path);
        auto result = call_bridge([&]
                                  { return handle.ultrafast_plan_with_stations(
                                        to_rust_slice(limits.vel_max),
                                        to_rust_slice(limits.vel_min),
                                        to_rust_slice(limits.acc_max),
                                        to_rust_slice(limits.acc_min),
                                        to_rust_slice(limits.jerk_max),
                                        to_rust_slice(limits.jerk_min),
                                        to_rust_slice(stations),
                                        to_bridge(options)); });
        return copy_plan(*result);
    }

    LimitUsage limit_usage(
        const Path &path,
        Span<const double> s,
        const Profile3rd &profile,
        const AxisLimits &limits,
        std::size_t subsamples)
    {
        const auto &handle = checked_handle(path);
        const auto usage = call_bridge([&]
                                       { return handle.ultrafast_limit_usage(
                                             to_rust_slice(s),
                                             to_rust_slice(profile.a),
                                             to_rust_slice(profile.b),
                                             profile.num_stationary_start,
                                             profile.num_stationary_end,
                                             to_rust_slice(limits.vel_max),
                                             to_rust_slice(limits.vel_min),
                                             to_rust_slice(limits.acc_max),
                                             to_rust_slice(limits.acc_min),
                                             to_rust_slice(limits.jerk_max),
                                             to_rust_slice(limits.jerk_min),
                                             subsamples); });
        return from_bridge(usage);
    }

    Result solve(
        ConstraintsRef constraints,
        IndexInterval idx_s_interval,
        Span<const double> a_reference,
        const SolverOptions &options)
    {
        const auto &handle = checked_handle(constraints);
        auto solved = call_bridge([&]
                                  { return handle.topp3_ultrafast_solve(
                                        idx_s_interval.idx_s_start,
                                        idx_s_interval.idx_s_final,
                                        to_rust_slice(a_reference),
                                        to_bridge(options)); });
        Result out;
        out.profile = Profile3rd(
            copy_vec(solved->profile_a()),
            copy_vec(solved->profile_b()),
            solved->profile_num_stationary_start(),
            solved->profile_num_stationary_end());
        out.time = solved->time();
        out.iterations = solved->iterations();
        out.gap_rel = solved->gap_rel();
        out.status = status_from_bridge(solved->status());
        return out;
    }

} // namespace copp::solver::topp3_ultrafast
