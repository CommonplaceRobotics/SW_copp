// Benchmark: fast TOPP3 solver on a synthetic six-axis problem of the size used by the robot controller.
//
// The problem mimics the controller: six joint limits (velocity, acceleration, jerk) on a smooth joint
// path, plus the cartesian speed cap, 16 cartesian acceleration directions and 32 cartesian jerk directions.
// Run it on the target machine to measure the solver time:
//
//   bench_topp3_fast [stations=1000] [rounds=1] [repetitions=20] [limit_margin=0.005] [reference]
//
// The optional `reference` argument additionally runs the Clarabel based TOPP3-SOCP once (slow, use
// about 100 stations).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <copp/copp.hpp>

namespace
{

    using Vec3 = std::array<double, 3>;

    double dot(const Vec3 &a, const Vec3 &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    double norm(const Vec3 &a) { return std::sqrt(dot(a, a)); }

    std::vector<Vec3> sphere_net(std::size_t count)
    {
        const double pi = 3.14159265358979323846;
        const double golden = pi * (3.0 - std::sqrt(5.0));
        std::vector<Vec3> net;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(count);
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = golden * static_cast<double>(i);
            net.push_back({r * std::cos(phi), r * std::sin(phi), z});
        }
        return net;
    }

    double covering_angle(const std::vector<Vec3> &net)
    {
        double worst = 0.0;
        for (const Vec3 &t : sphere_net(2000))
        {
            double best = -1.0;
            for (const Vec3 &u : net)
            {
                best = std::max(best, dot(t, u));
            }
            worst = std::max(worst, std::acos(std::min(1.0, best)));
        }
        return worst;
    }

    double seconds_since(std::chrono::steady_clock::time_point start)
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

} // namespace

int main(int argc, char **argv)
{
    const std::size_t n = argc > 1 ? static_cast<std::size_t>(std::atoi(argv[1])) : 1000;
    const std::size_t rounds = argc > 2 ? static_cast<std::size_t>(std::atoi(argv[2])) : 1;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 20;
    const double margin = argc > 4 ? std::atof(argv[4]) : 0.005;
    const bool run_reference = argc > 5 && std::string(argv[5]) == "reference";
    const std::size_t poly_vertices = argc > 6 ? static_cast<std::size_t>(std::atoi(argv[6])) : 12;
    const double ws_util = argc > 7 ? std::atof(argv[7]) : 0.6;
    const std::size_t ws_keep = argc > 8 ? static_cast<std::size_t>(std::atoi(argv[8])) : 2;
    const double pi = 3.14159265358979323846;
    const std::size_t dof = 6;
    const double length = 1000.0; // mm

    std::vector<double> s(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        s[k] = length * static_cast<double>(k) / static_cast<double>(n - 1);
    }

    // Joint path in degrees, cartesian path in mm (arc length is approximately s).
    auto joint_path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            std::vector<copp::Jet3> q;
            for (int i = 0; i < 6; ++i)
            {
                q.push_back(copp::sin(x / (90.0 + 15.0 * i) + copp::Jet3::constant(0.4 * i)) * (25.0 + 5.0 * i));
            }
            return q;
        },
        0.0,
        length);
    auto cart_path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{
                x * 0.95,
                copp::sin(x / 150.0) * 60.0,
                copp::cos(x / 110.0) * 40.0,
            };
        },
        0.0,
        length);

    copp::Robot robot(dof, n);
    const std::vector<double> vmax(dof, 45.0), vmin(dof, -45.0);
    const std::vector<double> amax(dof, 300.0), amin(dof, -300.0);
    const double jerk_safety = 0.9;
    const std::vector<double> jmax(dof, 3000.0 * jerk_safety), jmin(dof, -3000.0 * jerk_safety);
    robot.append_s(s)
        .set_q_from_path_3rd(joint_path, 0, n)
        .add_velocity_limits(vmax, vmin, 0, n)
        .add_acceleration_limits(amax, amin, 0, n)
        .add_jerk_limits(jmax, jmin, 0, n);

    const std::size_t acc_dirs = 16, jerk_dirs = 32;
    const auto cd = cart_path.evaluate_up_to_3rd(s);
    copp::Matrix acc_a(acc_dirs, n), acc_b(acc_dirs, n), acc_max(acc_dirs, n);
    copp::Matrix jrk_a(jerk_dirs, n), jrk_b(jerk_dirs, n), jrk_c(jerk_dirs, n), jrk_d(jerk_dirs, n), jrk_max(jerk_dirs, n);
    const auto net = sphere_net(jerk_dirs);
    const double max_acc = 1000.0 * std::cos(pi / static_cast<double>(acc_dirs));
    const double max_jerk = 10000.0 * jerk_safety * std::cos(covering_angle(net));
    std::vector<double> vcap(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        const Vec3 x1{cd.dq.value()(0, k), cd.dq.value()(1, k), cd.dq.value()(2, k)};
        const Vec3 x2{cd.ddq.value()(0, k), cd.ddq.value()(1, k), cd.ddq.value()(2, k)};
        const Vec3 x3{cd.dddq.value()(0, k), cd.dddq.value()(1, k), cd.dddq.value()(2, k)};
        const double len1 = norm(x1);
        vcap[k] = 250.0 * 250.0 / dot(x1, x1);
        const Vec3 e1{x1[0] / len1, x1[1] / len1, x1[2] / len1};
        const double along = dot(x2, e1);
        Vec3 perp{x2[0] - along * e1[0], x2[1] - along * e1[1], x2[2] - along * e1[2]};
        const double len2 = std::max(norm(perp), 1e-12);
        const Vec3 e2{perp[0] / len2, perp[1] / len2, perp[2] / len2};
        for (std::size_t r = 0; r < acc_dirs; ++r)
        {
            const double phi = 2.0 * pi * static_cast<double>(r) / static_cast<double>(acc_dirs);
            const Vec3 u{std::cos(phi) * e1[0] + std::sin(phi) * e2[0], std::cos(phi) * e1[1] + std::sin(phi) * e2[1],
                         std::cos(phi) * e1[2] + std::sin(phi) * e2[2]};
            acc_a(r, k) = dot(u, x2);
            acc_b(r, k) = dot(u, x1);
            acc_max(r, k) = max_acc;
        }
        for (std::size_t r = 0; r < jerk_dirs; ++r)
        {
            jrk_a(r, k) = dot(net[r], x3);
            jrk_b(r, k) = 3.0 * dot(net[r], x2);
            jrk_c(r, k) = dot(net[r], x1);
            jrk_d(r, k) = 0.0;
            jrk_max(r, k) = max_jerk;
        }
    }
    const auto t_add = std::chrono::steady_clock::now();
    robot.constraints().add_constraint_1st(vcap, 0);
    const double ms_add1 = 1000.0 * seconds_since(t_add);
    const auto t_add2 = std::chrono::steady_clock::now();
    robot.constraints().add_constraint_2nd(acc_a.view(), acc_b.view(), acc_max.view(), 0);
    const double ms_add2 = 1000.0 * seconds_since(t_add2);
    const auto t_add3 = std::chrono::steady_clock::now();
    robot.constraints().add_constraint_3rd(jrk_a.view(), jrk_b.view(), jrk_c.view(), jrk_d.view(), jrk_max.view(), 0);
    const double ms_add3 = 1000.0 * seconds_since(t_add3);
    std::cout << "adding constraints [ms]: 1st " << ms_add1 << ", 2nd " << ms_add2 << ", 3rd " << ms_add3 << "\n";

    copp::solver::topp3_fast::Options options;
    options.max_rounds = rounds;
    options.limit_margin = margin;
    options.max_poly_vertices = poly_vertices;
    options.working_set_utilization = ws_util;
    options.working_set_keep = ws_keep;

    std::vector<double> times_ms;
    copp::solver::topp3_fast::Result best;
    double best_ms = 1e30;
    for (int rep = 0; rep < std::max(reps, 1); ++rep)
    {
        const auto t0 = std::chrono::steady_clock::now();
        auto result = copp::solver::topp3_fast::solve(robot.constraints(), 0, n, {}, copp::Boundary3{}, options);
        const double ms = 1000.0 * seconds_since(t0);
        times_ms.push_back(ms);
        if (ms < best_ms)
        {
            best_ms = ms;
            best = std::move(result);
        }
    }
    std::sort(times_ms.begin(), times_ms.end());

    const auto time3 = copp::interpolation::s_to_t_topp3(s, best.profile, 0.0);
    const auto exceed = robot.constraints().exceed_topp3(best.profile);
    std::cout << "stations=" << n << " rounds=" << rounds << " limit_margin=" << margin << " repetitions=" << times_ms.size() << "\n";
    std::cout << "solve time [ms]: min " << times_ms.front() << "  median " << times_ms[times_ms.size() / 2] << "  max " << times_ms.back() << "\n";
    std::cout << "split of the fastest run [ms]: setup " << best.timing_ms[0] << ", initial profile " << best.timing_ms[1]
              << ", linearization " << best.timing_ms[2] << ", backward " << best.timing_ms[3] << ", forward " << best.timing_ms[4] << "\n";
    std::cout << "passes=" << best.passes << " status="
              << (best.status == copp::solver::topp3_fast::Status::Converged
                      ? "converged"
                      : (best.status == copp::solver::topp3_fast::Status::MaxRounds ? "max rounds" : "degraded"))
              << " traversal time=" << time3.t_final << " s\n";
    std::cout << "constraint exceedance (<= 0 means satisfied): " << exceed[0] << " " << exceed[1] << " " << exceed[2] << "\n";

    if (run_reference)
    {
        const auto t0 = std::chrono::steady_clock::now();
        copp::solver::topp2_ra::Problem problem2{robot.constraints(), copp::IndexInterval{0, n - 1}, copp::Boundary2{0.0, 0.0}};
        auto a = copp::solver::topp2_ra::solve(problem2);
        copp::solver::topp3::Problem problem3{robot.constraints(), a, 0, copp::Boundary3{}};
        copp::clarabel::Options clarabel_options;
        clarabel_options.allow_almost_solved = true;
        auto profile = copp::solver::topp3_socp::solve(problem3, clarabel_options);
        const double ms = 1000.0 * seconds_since(t0);
        const auto ref_time = copp::interpolation::s_to_t_topp3(s, profile, 0.0);
        std::cout << "reference TOPP2-RA + one TOPP3-SOCP round: " << ms << " ms, traversal time=" << ref_time.t_final << " s\n";
    }
    return 0;
}
