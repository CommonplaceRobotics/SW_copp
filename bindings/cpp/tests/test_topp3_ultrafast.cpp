// Test purpose: exercise the ultrafast TOPP3 facade. Plan a multi-axis motion
// on a waypoint path, re-check all limits with an independent `limit_usage`
// call, plan on explicit stations, run the low-level solve on a `Robot`, and
// verify that invalid input becomes `copp::Error` / `Expected` diagnostics.

#include <cmath>
#include <cstddef>
#include <limits>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <copp/copp.hpp>

namespace
{
    namespace ultrafast = copp::solver::topp3_ultrafast;

    int fail(const std::string &message)
    {
        std::cerr << message << "\n";
        return 1;
    }

    std::vector<double> uniform_stations(std::size_t count)
    {
        std::vector<double> s(count);
        for (std::size_t k = 0; k < count; ++k)
        {
            s[k] = static_cast<double>(k) / static_cast<double>(count - 1);
        }
        return s;
    }

    template <typename Fn>
    bool throws_invalid_input(Fn &&fn)
    {
        try
        {
            fn();
        }
        catch (const copp::Error &error)
        {
            return error.status() == copp::Status::invalid_input &&
                   !std::string(error.what()).empty();
        }
        return false;
    }
} // namespace

int main()
{
    // Three-axis quintic spline through six waypoints over `[0, 1]`.
    const auto path = copp::Path::from_waypoints_interpolating({
        {0.0, 0.0, 0.0},
        {0.4, 0.3, -0.2},
        {0.9, 0.2, 0.1},
        {1.2, -0.4, 0.5},
        {1.0, -0.8, 0.3},
        {0.5, -0.5, 0.0},
    });
    const auto limits = ultrafast::AxisLimits::symmetric(
        {1.0, 1.5, 2.0},
        {4.0, 5.0, 6.0},
        {40.0, 50.0, 60.0});
    if (limits.vel_min != std::vector<double>{-1.0, -1.5, -2.0} ||
        limits.jerk_max != std::vector<double>{40.0, 50.0, 60.0})
    {
        return fail("unexpected symmetric limits");
    }

    // Defaults mirror the Rust option structs.
    const ultrafast::PlanOptions defaults;
    if (defaults.stations != 201 || defaults.subsamples != 2 ||
        defaults.limit_margin != 1.0e-3 || defaults.time_grading != 0.8 ||
        defaults.correction_passes != 2 || defaults.correction_threshold != 2.0e-3 ||
        defaults.solver.max_iter != 60 || defaults.solver.tol_rel != 1.0e-4 ||
        defaults.solver.num_stationary.first != 1 || defaults.solver.num_stationary.second != 1 ||
        defaults.solver.step_fraction != 0.99 || defaults.solver.gap_start != 10.0 ||
        defaults.solver.centering_min != 0.3 || defaults.solver.portable_kernels)
    {
        return fail("unexpected default options");
    }

    // 1. Plan on the planner's own stations.
    const auto plan = ultrafast::plan(path, limits);
    const std::size_t n = plan.s.size();
    if (n != defaults.stations || plan.profile.len() != n || plan.t_s.size() != n)
    {
        return fail("unexpected plan sizes");
    }
    if (plan.s.front() != 0.0 || plan.s.back() != 1.0)
    {
        return fail("plan stations do not span the path range");
    }
    if (!(plan.duration > 0.0) || !std::isfinite(plan.duration) ||
        std::abs(plan.t_s.back() - plan.duration) > 1.0e-12 * plan.duration)
    {
        return fail("unexpected plan duration");
    }
    if (!(plan.time_scale > 0.0) || plan.iterations == 0 || plan.passes == 0 ||
        plan.passes > defaults.correction_passes + 1)
    {
        return fail("unexpected plan diagnostics");
    }
    if (plan.profile.a.front() != 0.0 || plan.profile.a.back() != 0.0 ||
        plan.profile.num_stationary_start != 1 || plan.profile.num_stationary_end != 1)
    {
        return fail("plan is not rest-to-rest");
    }
    if (plan.usage.velocity > 1.0 || plan.usage.acceleration > 1.0 || plan.usage.jerk > 1.0)
    {
        return fail("plan reports a limit usage above 1");
    }

    // 2. Independent limit check, much finer than the planner's own sampling.
    const auto usage = ultrafast::limit_usage(path, plan.s, plan.profile, limits, 32);
    std::cout << "usage(32 subsamples): velocity = " << usage.velocity
              << ", acceleration = " << usage.acceleration
              << ", jerk = " << usage.jerk << "\n";
    if (!(usage.velocity <= 1.0) || !(usage.acceleration <= 1.0) || !(usage.jerk <= 1.0))
    {
        return fail("independent limit check found a usage above 1");
    }
    if (!(usage.time_scale() <= 1.0) || !(usage.time_scale() > 0.9))
    {
        return fail("the planned motion is not close to its limits");
    }

    // The time map of the plan matches the interpolation helpers, and the
    // sampled motion starts and ends on the path ends.
    const auto time = copp::interpolation::s_to_t_topp3(plan.s, plan.profile);
    if (std::abs(time.t_final - plan.duration) > 1.0e-9 * plan.duration)
    {
        return fail("plan duration disagrees with s_to_t_topp3");
    }
    const auto s_t = copp::interpolation::t_to_s_topp3_uniform(
        plan.s, plan.profile, plan.t_s, plan.duration / 50.0);
    if (s_t.empty() || std::abs(s_t.front()) > 1.0e-12 || std::abs(s_t.back() - 1.0) > 1.0e-9)
    {
        return fail("unexpected interpolated s(t)");
    }

    // 3. Plan on explicit stations.
    const auto stations = uniform_stations(81);
    const auto on_stations = ultrafast::plan_with_stations(path, limits, stations);
    if (on_stations.s != stations || on_stations.profile.len() != stations.size())
    {
        return fail("explicit stations were not kept");
    }
    const auto usage_stations =
        ultrafast::limit_usage(path, on_stations.s, on_stations.profile, limits, 32);
    if (!(usage_stations.velocity <= 1.0) || !(usage_stations.acceleration <= 1.0) ||
        !(usage_stations.jerk <= 1.0))
    {
        return fail("plan on explicit stations exceeds a limit");
    }
    if (!(on_stations.duration > 0.0) ||
        std::abs(on_stations.duration - plan.duration) > 0.1 * plan.duration)
    {
        return fail("plans on different stations disagree in duration");
    }

    // 4. Low-level solve on a robot's constraints.
    const auto s = uniform_stations(101);
    copp::Robot robot(path.dim(), s.size());
    robot.append_s(s)
        .set_q_from_path_3rd(path, 0, s.size())
        .add_velocity_limits(limits.vel_max, limits.vel_min, 0, s.size())
        .add_acceleration_limits(limits.acc_max, limits.acc_min, 0, s.size())
        .add_jerk_limits(limits.jerk_max, limits.jerk_min, 0, s.size());
    const copp::IndexInterval interval{0, s.size() - 1};
    const auto a_reference = copp::solver::topp2_ra::solve(
        copp::solver::topp2_ra::Problem{robot.constraints(), interval});

    const auto solved = ultrafast::solve(robot.constraints(), interval, a_reference);
    if (!solved.converged() || solved.status != ultrafast::SolveStatus::Converged)
    {
        return fail("low-level solve did not converge");
    }
    if (solved.profile.len() != s.size() || solved.iterations == 0 ||
        !(solved.time > 0.0) || !(solved.gap_rel <= 1.0e-4))
    {
        return fail("unexpected low-level solve result");
    }
    const auto exceed = robot.constraints().exceed_topp3(solved.profile);
    if (!(exceed[0] <= 0.0) || !(exceed[1] <= 0.0) || !(exceed[2] <= 0.0))
    {
        return fail("low-level profile violates the constraints");
    }
    const auto solved_time = copp::interpolation::s_to_t_topp3(s, solved.profile);
    if (!(solved_time.t_final > 0.0) || !std::isfinite(solved_time.t_final))
    {
        return fail("low-level profile cannot be interpolated in time");
    }

    ultrafast::SolverOptions few_iterations;
    few_iterations.max_iter = 3;
    const auto limited = ultrafast::solve(robot.constraints(), interval, a_reference, few_iterations);
    if (limited.converged() || limited.status != ultrafast::SolveStatus::MaxIterations ||
        limited.iterations > few_iterations.max_iter || !(limited.time > solved.time))
    {
        return fail("iteration limit was not reported");
    }
    const auto exceed_limited = robot.constraints().exceed_topp3(limited.profile);
    if (!(exceed_limited[0] <= 0.0) || !(exceed_limited[1] <= 0.0) || !(exceed_limited[2] <= 0.0))
    {
        return fail("early-stopped profile violates the constraints");
    }

    // Without iterations the feasible starting profile is returned.
    ultrafast::SolverOptions no_iterations;
    no_iterations.max_iter = 0;
    const auto start = ultrafast::solve(robot.constraints(), interval, a_reference, no_iterations);
    const auto exceed_start = robot.constraints().exceed_topp3(start.profile);
    if (start.converged() || start.iterations != 0 || !std::isfinite(start.gap_rel) ||
        !(start.time >= limited.time) || !(exceed_start[0] <= 0.0) ||
        !(exceed_start[1] <= 0.0) || !(exceed_start[2] <= 0.0))
    {
        return fail("unexpected result without iterations");
    }
    ultrafast::SolverOptions one_iteration;
    one_iteration.max_iter = 1;
    if (ultrafast::solve(robot.constraints(), interval, a_reference, one_iteration).iterations != 1)
    {
        return fail("max_iter = 1 did not run one iteration");
    }

    // A coarse plan with the smallest subsample count still passes a fine
    // re-check, because the planner checks the delivered motion once more.
    ultrafast::PlanOptions coarse;
    coarse.stations = 51;
    coarse.subsamples = 1;
    const auto coarse_plan = ultrafast::plan(path, limits, coarse);
    const auto coarse_usage =
        ultrafast::limit_usage(path, coarse_plan.s, coarse_plan.profile, limits, 64);
    if (!(coarse_usage.time_scale() <= 1.0 + 1.0e-3))
    {
        return fail("coarse plan exceeds a limit between its stations");
    }

    // 5. Invalid input raises `copp::Error`.
    auto short_limits = limits;
    short_limits.vel_max.pop_back();
    if (!throws_invalid_input([&] { (void)ultrafast::plan(path, short_limits); }))
    {
        return fail("expected an error for a wrong limit vector length");
    }
    auto wrong_sign = limits;
    wrong_sign.acc_min[1] = 5.0;
    if (!throws_invalid_input([&] { (void)ultrafast::plan(path, wrong_sign); }))
    {
        return fail("expected an error for a positive lower limit");
    }
    if (!throws_invalid_input([&] { (void)ultrafast::plan_with_stations(path, limits, uniform_stations(7)); }))
    {
        return fail("expected an error for too few explicit stations");
    }
    ultrafast::PlanOptions few_stations;
    few_stations.stations = 7;
    if (!throws_invalid_input([&] { (void)ultrafast::plan(path, limits, few_stations); }))
    {
        return fail("expected an error for too few planner stations");
    }
    auto unordered = stations;
    unordered[10] = unordered[12];
    if (!throws_invalid_input([&] { (void)ultrafast::plan_with_stations(path, limits, unordered); }))
    {
        return fail("expected an error for unordered stations");
    }
    if (!throws_invalid_input(
            [&] { (void)ultrafast::limit_usage(path, stations, plan.profile, limits, 32); }))
    {
        return fail("expected an error for a profile/station length mismatch");
    }
    if (!throws_invalid_input(
            [&] { (void)ultrafast::limit_usage(path, plan.s, plan.profile, short_limits, 32); }))
    {
        return fail("expected an error for short limits in limit_usage");
    }
    if (!throws_invalid_input(
            [&] { (void)ultrafast::solve(robot.constraints(), copp::IndexInterval{0, s.size()}, a_reference); }))
    {
        return fail("expected an error for an unavailable station interval");
    }
    const std::vector<double> short_reference(a_reference.begin(), a_reference.end() - 1);
    if (!throws_invalid_input(
            [&] { (void)ultrafast::solve(robot.constraints(), interval, short_reference); }))
    {
        return fail("expected an error for a short a_reference");
    }
    ultrafast::SolverOptions no_stationary;
    no_stationary.num_stationary = {0, 1};
    if (!throws_invalid_input(
            [&] { (void)ultrafast::solve(robot.constraints(), interval, a_reference, no_stationary); }))
    {
        return fail("expected an error for num_stationary = 0");
    }
    if (!throws_invalid_input(
            [&] { (void)ultrafast::solve(copp::ConstraintsRef{}, interval, a_reference); }))
    {
        return fail("expected an error for an empty ConstraintsRef");
    }

    // Sizes far out of range (for example a negative int converted to
    // `std::size_t`) are errors too, not crashes.
    const std::size_t huge = std::numeric_limits<std::size_t>::max();
    for (const auto &count : {std::pair<std::size_t, std::size_t>{huge, 1},
                              std::pair<std::size_t, std::size_t>{huge - 1, 2},
                              std::pair<std::size_t, std::size_t>{huge, huge}})
    {
        ultrafast::SolverOptions huge_stationary;
        huge_stationary.num_stationary = count;
        if (!throws_invalid_input(
                [&] { (void)ultrafast::solve(robot.constraints(), interval, a_reference, huge_stationary); }))
        {
            return fail("expected an error for a huge num_stationary in solve");
        }
        ultrafast::PlanOptions huge_plan;
        huge_plan.solver.num_stationary = count;
        if (!throws_invalid_input([&] { (void)ultrafast::plan(path, limits, huge_plan); }))
        {
            return fail("expected an error for a huge num_stationary in plan");
        }
        auto huge_profile = plan.profile;
        huge_profile.num_stationary_start = count.first;
        huge_profile.num_stationary_end = count.second;
        if (!throws_invalid_input(
                [&] { (void)ultrafast::limit_usage(path, plan.s, huge_profile, limits, 4); }))
        {
            return fail("expected an error for a huge num_stationary in limit_usage");
        }
    }
    for (const std::size_t subsamples : {huge, huge / 100})
    {
        if (!throws_invalid_input(
                [&] { (void)ultrafast::limit_usage(path, plan.s, plan.profile, limits, subsamples); }))
        {
            return fail("expected an error for huge subsamples in limit_usage");
        }
        ultrafast::PlanOptions huge_subsamples;
        huge_subsamples.subsamples = subsamples;
        if (!throws_invalid_input([&] { (void)ultrafast::plan(path, limits, huge_subsamples); }))
        {
            return fail("expected an error for huge subsamples in plan");
        }
    }
    for (const std::size_t count : {huge, huge / 8})
    {
        ultrafast::PlanOptions huge_stations;
        huge_stations.stations = count;
        if (!throws_invalid_input([&] { (void)ultrafast::plan(path, limits, huge_stations); }))
        {
            return fail("expected an error for a huge station count");
        }
    }
    ultrafast::PlanOptions endless;
    endless.correction_passes = huge;
    if (!throws_invalid_input([&] { (void)ultrafast::plan(path, limits, endless); }))
    {
        return fail("expected an error for a huge correction_passes");
    }
    endless.correction_passes = 2;
    endless.correction_threshold = -1.0;
    if (!throws_invalid_input([&] { (void)ultrafast::plan(path, limits, endless); }))
    {
        return fail("expected an error for a negative correction_threshold");
    }

    // `limit_usage` rejects input it cannot judge instead of reporting a
    // passing usage.
    auto nan_profile = plan.profile;
    nan_profile.a[30] = std::numeric_limits<double>::quiet_NaN();
    if (!throws_invalid_input(
            [&] { (void)ultrafast::limit_usage(path, plan.s, nan_profile, limits, 4); }))
    {
        return fail("expected an error for a NaN profile entry");
    }
    auto repeated = plan.s;
    repeated[50] = repeated[51];
    if (!throws_invalid_input(
            [&] { (void)ultrafast::limit_usage(path, repeated, plan.profile, limits, 4); }))
    {
        return fail("expected an error for repeated stations in limit_usage");
    }
    auto nan_reference = a_reference;
    nan_reference[20] = std::numeric_limits<double>::quiet_NaN();
    if (!throws_invalid_input(
            [&] { (void)ultrafast::solve(robot.constraints(), interval, nan_reference); }))
    {
        return fail("expected an error for a NaN a_reference entry");
    }
    copp::Robot unlimited(path.dim(), s.size());
    unlimited.append_s(s).set_q_from_path_3rd(path, 0, s.size());
    if (!throws_invalid_input(
            [&] { (void)ultrafast::solve(unlimited.constraints(), interval, a_reference); }))
    {
        return fail("expected an error for constraints without limit rows");
    }

    // 6. No-throw overloads return `Expected<T>`.
    auto ok_plan = ultrafast::plan(path, limits, copp::no_throw);
    if (!ok_plan || ok_plan.value().duration != plan.duration)
    {
        return fail("unexpected no_throw plan result");
    }
    auto bad_plan = ultrafast::plan(path, short_limits, copp::no_throw);
    if (bad_plan || bad_plan.error().status != copp::Status::invalid_input ||
        bad_plan.error().message.empty())
    {
        return fail("unexpected no_throw plan error payload");
    }
    auto bad_stations = ultrafast::plan_with_stations(path, limits, uniform_stations(7), copp::no_throw);
    if (bad_stations)
    {
        return fail("expected no_throw plan on too few stations to fail");
    }
    auto ok_usage = ultrafast::limit_usage(path, plan.s, plan.profile, limits, 32, copp::no_throw);
    if (!ok_usage || ok_usage.value().jerk != usage.jerk)
    {
        return fail("unexpected no_throw limit_usage result");
    }
    auto ok_solve = ultrafast::solve(robot.constraints(), interval, a_reference, copp::no_throw);
    if (!ok_solve || ok_solve.value().profile.a != solved.profile.a)
    {
        return fail("unexpected no_throw solve result");
    }
    auto bad_solve = ultrafast::solve(robot.constraints(), interval, short_reference, copp::no_throw);
    if (bad_solve)
    {
        return fail("expected no_throw solve with a short reference to fail");
    }

    return 0;
}
