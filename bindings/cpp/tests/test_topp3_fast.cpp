// Test purpose: solve a small TOPP3 problem with the fast solver and verify the
// profile shape, boundary values, constraint feasibility, determinism, and the
// error and status reporting of the C++ facade.

#include <cmath>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

namespace
{

    int fail(const char *message)
    {
        std::cerr << message << "\n";
        return 1;
    }

} // namespace

int main()
{
    const std::size_t n = 61;
    std::vector<double> grid(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        grid[k] = static_cast<double>(k) / static_cast<double>(n - 1);
    }
    const std::vector<double> upper{1.0, 1.0};
    const std::vector<double> lower{-1.0, -1.0};
    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{x, 2.0 * x * x};
        },
        0.0,
        1.0);
    copp::Robot robot(2, n);
    robot.append_s(grid)
        .set_q_from_path_3rd(path, 0, n)
        .add_velocity_limits(upper, lower, 0, n)
        .add_acceleration_limits(upper, lower, 0, n)
        .add_jerk_limits(upper, lower, 0, n);

    copp::solver::topp3_fast::Options options;
    options.limit_margin = 0.005;
    const auto result = copp::solver::topp3_fast::solve(
        robot.constraints(), 0, n, {}, copp::Boundary3{}, options);

    if (result.profile.a.size() != n || result.profile.b.size() != n)
    {
        return fail("unexpected fast TOPP3 profile length");
    }
    if (result.profile.num_stationary_start != 1 || result.profile.num_stationary_end != 1)
    {
        return fail("unexpected fast TOPP3 stationary counts");
    }
    if (result.status == copp::solver::topp3_fast::Status::Degraded)
    {
        return fail("fast TOPP3 should not degrade on a benign problem");
    }
    if (result.passes == 0 || result.round_times.empty() || result.timing_ms.size() != 5)
    {
        return fail("fast TOPP3 diagnostics are incomplete");
    }
    if (!(result.profile.a[n / 2] > 0.0))
    {
        return fail("fast TOPP3 profile should move in the middle of the path");
    }

    const auto exceed = robot.constraints().exceed_topp3(result.profile);
    for (double value : exceed)
    {
        if (!(value <= 1.0e-6))
        {
            std::cerr << "exceed_topp3 = {" << exceed[0] << ", " << exceed[1] << ", " << exceed[2] << "}\n";
            return fail("fast TOPP3 profile violates its constraints");
        }
    }

    const auto again = copp::solver::topp3_fast::solve(
        robot.constraints(), 0, n, {}, copp::Boundary3{}, options);
    if (again.profile.a != result.profile.a || again.profile.b != result.profile.b)
    {
        return fail("fast TOPP3 must be deterministic");
    }

    copp::Boundary3 moving{};
    moving.a_start = 0.1;
    const auto rejected = copp::solver::topp3_fast::solve(
        robot.constraints(), 0, n, {}, moving, options, copp::no_throw);
    if (rejected.has_value())
    {
        return fail("non-rest boundaries should be rejected");
    }

    const auto too_short = copp::solver::topp3_fast::solve(
        robot.constraints(), 0, 3, {}, copp::Boundary3{}, options, copp::no_throw);
    if (too_short.has_value())
    {
        return fail("fewer than six stations should be rejected");
    }

    return 0;
}
