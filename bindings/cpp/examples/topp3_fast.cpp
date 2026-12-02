// Tutorial example: solve a rest-to-rest TOPP3 problem with the fast solver.
//
// `topp3_fast` needs no linearization profile. It reads the stored second- and
// third-order constraint rows (here from a `Robot` with velocity, acceleration
// and jerk limits) and returns a node profile `a = dot{s}^2`, `b = ddot{s}`.

#include <iostream>
#include <vector>

#include <copp/copp.hpp>

int main()
{
    // Step 1: A two-axis path on a station grid, with symmetric limits.
    const std::size_t n = 61;
    std::vector<double> s(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        s[k] = static_cast<double>(k) / static_cast<double>(n - 1);
    }
    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{x, 2.0 * x * x};
        },
        0.0,
        1.0);
    const std::vector<double> upper{1.0, 1.0};
    const std::vector<double> lower{-1.0, -1.0};

    copp::Robot robot(2, n);
    robot.append_s(s)
        .set_q_from_path_3rd(path, 0, n)
        .add_velocity_limits(upper, lower, 0, n)
        .add_acceleration_limits(upper, lower, 0, n)
        .add_jerk_limits(upper, lower, 0, n);

    // Step 2: Solve. One round is the fastest setting; `limit_margin` tightens all
    // limits by a fraction so the continuous motion also stays inside them.
    copp::solver::topp3_fast::Options options;
    options.max_rounds = 1;
    options.limit_margin = 0.005;
    auto result = copp::solver::topp3_fast::solve(
        robot.constraints(), 0, n, {}, copp::Boundary3{}, options);

    // Step 3: Convert to time and check the profile against the original constraints.
    auto time = copp::interpolation::s_to_t_topp3(s, result.profile, 0.0);
    auto exceed = robot.constraints().exceed_topp3(result.profile);

    std::cout << "TOPP3-Fast done.\n";
    std::cout << "profile length = " << result.profile.len() << "\n";
    std::cout << "t_final = " << time.t_final << "\n";
    std::cout << "exceed (<= 0 is feasible) = " << exceed[0] << " " << exceed[1] << " " << exceed[2] << "\n";

    return 0;
}
