// Tutorial example: plan a jerk-limited rest-to-rest motion with the ultrafast
// third-order method.
//
// `topp3_ultrafast::plan` needs only a path and per-axis velocity,
// acceleration and jerk limits. It samples the path, solves the third-order
// problem with its own interior-point method (no conic solver, no
// linearization profile) and returns a profile that the usual TOPP3
// interpolation helpers turn into `q(t)`.

#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

int main()
{
    namespace ultrafast = copp::solver::topp3_ultrafast;

    // Step 1: Build a three-axis quintic spline through a few waypoints over
    // the default range `[0, 1]`.
    auto path = copp::Path::from_waypoints_interpolating({
        {0.0, 0.0, 0.0},
        {0.4, 0.3, -0.2},
        {0.9, 0.2, 0.1},
        {1.2, -0.4, 0.5},
        {1.0, -0.8, 0.3},
        {0.5, -0.5, 0.0},
    });

    // Step 2: Per-axis limits. `symmetric` uses `-limit` as the lower bound.
    const auto limits = ultrafast::AxisLimits::symmetric(
        {1.0, 1.5, 2.0},     // velocity
        {4.0, 5.0, 6.0},     // acceleration
        {40.0, 50.0, 60.0}); // jerk

    // Step 3: Plan. The defaults use 201 stations and hold back 0.1 % of every
    // limit; all fields of `PlanOptions` can be changed.
    ultrafast::PlanOptions options;
    options.stations = 201;
    const auto plan = ultrafast::plan(path, limits, options);

    std::cout << std::setprecision(6);
    std::cout << "TOPP3-ultrafast plan done.\n";
    std::cout << "stations   = " << plan.s.size() << "\n";
    std::cout << "duration   = " << plan.duration << " s\n";
    std::cout << "time scale = " << plan.time_scale << "\n";
    std::cout << "usage      = velocity " << plan.usage.velocity
              << ", acceleration " << plan.usage.acceleration
              << ", jerk " << plan.usage.jerk << "\n";
    std::cout << "iterations = " << plan.iterations << " in " << plan.passes << " solve(s)\n";

    // Step 4: Check the limits again on a much finer sampling than the planner
    // used. Every ratio should stay at or below 1.
    const auto usage = ultrafast::limit_usage(path, plan.s, plan.profile, limits, 32);
    std::cout << "re-check   = velocity " << usage.velocity
              << ", acceleration " << usage.acceleration
              << ", jerk " << usage.jerk << " (32 subsamples)\n";

    // Step 5: Sample q(t) at a few times. `plan.t_s` is the time of every
    // station, so `t_to_s_topp3_samples` maps times to path parameters and the
    // path gives the joint positions.
    std::vector<double> t_sample;
    const std::size_t samples = 6;
    for (std::size_t k = 0; k < samples; ++k)
    {
        t_sample.push_back(plan.duration * static_cast<double>(k) / static_cast<double>(samples - 1));
    }
    const auto s_sample =
        copp::interpolation::t_to_s_topp3_samples(plan.s, plan.profile, plan.t_s, t_sample);
    const auto q = path.evaluate_q(s_sample).q;

    std::cout << std::fixed << std::setprecision(4);
    for (std::size_t k = 0; k < samples; ++k)
    {
        std::cout << "t = " << t_sample[k] << " s, s = " << s_sample[k] << ", q = [";
        for (std::size_t axis = 0; axis < path.dim(); ++axis)
        {
            std::cout << (axis == 0 ? "" : ", ") << q(axis, k);
        }
        std::cout << "]\n";
    }

    return 0;
}
