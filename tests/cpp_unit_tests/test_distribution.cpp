#include "openmc/distribution.h"
#include "openmc/distribution_spatial.h"
#include "openmc/hdf5_interface.h"
#include "openmc/position.h"
#include "openmc/random_lcg.h"
#include "openmc/secondary_correlated.h"
#include "openmc/tensor.h"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstring>
#include <memory>
#include <pugixml.hpp>

TEST_CASE("Test alias method sampling of a discrete distribution")
{
  constexpr int n_samples = 1000000;
  double x[5] = {-1.6, 1.1, 20.3, 4.7, 0.9};
  double p[5] = {0.2, 0.1, 0.65, 0.02, 0.03};

  // Initialize distribution
  openmc::Discrete dist(x, p, 5);
  uint64_t seed = openmc::init_seed(0, 0);

  // Calculate expected distribution mean
  double mean = 0.0;
  for (size_t i = 0; i < 5; i++) {
    mean += x[i] * p[i];
  }

  // Sample distribution and calculate mean, standard deviation, and number of
  // x[0] sampled
  double dist_mean = 0.0;
  double std = 0.0;
  int counter = 0;

  for (size_t i = 0; i < n_samples; i++) {
    auto sample = dist.sample(&seed).first;
    std += sample * sample / n_samples;
    dist_mean += sample;

    if (sample == x[0])
      counter++;
  }

  dist_mean /= n_samples;
  std -= dist_mean * dist_mean;

  // Require sampled distribution mean is within 4 standard deviations of the
  // expected mean
  REQUIRE(std::abs(dist_mean - mean) < 4 * std);

  // Require counter of number of x[0] is within the 95% confidence interval
  // assuming a Poisson distribution of 200,000
  REQUIRE(std::abs((double)counter / n_samples - p[0]) <
          1.96 * std::sqrt(p[0] / n_samples));
}

TEST_CASE("Test alias sampling method for pugixml constructor")
{
  // XML doc node for Discrete contructor
  pugi::xml_document doc;
  pugi::xml_node energy = doc.append_child("energy");
  pugi::xml_node parameters = energy.append_child("parameters");
  parameters.append_child(pugi::node_pcdata)
    .set_value("800 500000 30000 0.1 0.6 0.3");

  // Initialize discrete distribution and seed
  openmc::Discrete dist(energy);
  uint64_t seed = openmc::init_seed(0, 0);
  dist.sample(&seed);

  // Assertions
  REQUIRE(dist.x().size() == 3);
  REQUIRE(dist.prob().size() == 3);
  REQUIRE(dist.alias().size() == 3);

  openmc::vector<double> correct_x = {800, 500000, 30000};
  openmc::vector<double> correct_prob = {0.3, 1.0, 0.9};
  openmc::vector<size_t> correct_alias = {1, 0, 1};

  for (size_t i = 0; i < 3; i++) {
    REQUIRE(dist.x()[i] == correct_x[i]);
    REQUIRE_THAT(
      dist.prob()[i], Catch::Matchers::WithinAbs(correct_prob[i], 1e-12));
    REQUIRE(dist.alias()[i] == correct_alias[i]);
  }
}

TEST_CASE("Test sampling a large linear-linear tabular distribution")
{
  constexpr int n_points = 10001;
  constexpr int n_samples = 200000;
  openmc::vector<double> x(n_points);
  openmc::vector<double> p(n_points);
  for (int i = 0; i < n_points; ++i) {
    x[i] = static_cast<double>(i) / (n_points - 1);
    p[i] = 2.0 * x[i];
  }

  openmc::Tabular dist(
    x.data(), p.data(), n_points, openmc::Interpolation::lin_lin);
  uint64_t seed = openmc::init_seed(0, 0);

  double mean = 0.0;
  for (int i = 0; i < n_samples; ++i) {
    mean += dist.sample(&seed).first;
  }
  mean /= n_samples;

  // The normalized PDF is 2x on [0, 1], which has a mean of 2/3.
  REQUIRE_THAT(mean, Catch::Matchers::WithinAbs(2.0 / 3.0, 0.003));
}

TEST_CASE("Test sampling nearly flat linear-linear tabular distributions")
{
  // Adjacent densities that differ only by rounding, e.g. 0.3 and 0.1 + 0.2,
  // plus ordinary, flat and zero-endpoint cases.
  double heights[][2] = {{0.3, 0.1 + 0.2}, {0.1 + 0.2, 0.3},
    {1.0, 1.0 + std::ldexp(1.0, -50)}, {1.0, 1.0 - std::ldexp(1.0, -50)},
    {1.0, 1.0 + 1e-13}, {1.0, 1.0}, {0.0, 2.0}, {2.0, 0.0}, {0.3, 0.6}};

  for (const auto& h : heights) {
    double a = h[0];
    double b = h[1];
    double x[] = {0.0, 1.0};
    openmc::Tabular dist(x, h, 2, openmc::Interpolation::lin_lin);

    uint64_t seed = openmc::init_seed(0, 0);
    for (int k = 0; k < 1000; ++k) {
      // Draw the same uniform variate the sampler will use
      uint64_t seed_copy = seed;
      double xi = openmc::prn(&seed_copy);
      double v = dist.sample(&seed).first;

      // Integrating the linear PDF up to the sample recovers the variate
      REQUIRE(v >= 0.0);
      REQUIRE(v <= 1.0);
      double cdf = (2.0 * a * v + (b - a) * v * v) / (a + b);
      REQUIRE_THAT(cdf, Catch::Matchers::WithinAbs(xi, 1e-12));
    }
  }
}

TEST_CASE("Test linear-linear tabular sampling with an inconsistent CDF")
{
  // Angular tables from nuclear data pass their own CDF. If p and c are
  // rounded independently, c can exceed the area under the PDF up to where it
  // reaches zero. Sampled cosines must then stay at the end of the bin.
  {
    // Area under p is 0.5 but the CDF reaches 1
    double x[] = {-1.0, 1.0};
    double p[] = {0.5, 0.0};
    double c[] = {0.0, 1.0};
    openmc::Tabular dist(x, p, 2, openmc::Interpolation::lin_lin, c);

    uint64_t seed = openmc::init_seed(0, 0);
    for (int k = 0; k < 1000; ++k) {
      uint64_t seed_copy = seed;
      double xi = openmc::prn(&seed_copy);
      double mu = dist.sample(&seed).first;
      REQUIRE(mu >= -1.0);
      REQUIRE(mu <= 1.0);
      if (xi > 0.5) {
        REQUIRE(mu == 1.0);
      }
    }
  }
  {
    // Cosine table with p and c each rounded to 4 digits; the last bin's area
    // is 0.42855 while c increases by 0.4286
    double x[] = {-1.0, 0.0, 1.0};
    double p[] = {0.2857, 0.8571, 0.0};
    double c[] = {0.0, 0.5714, 1.0};
    openmc::Tabular dist(x, p, 3, openmc::Interpolation::lin_lin, c);

    uint64_t seed = openmc::init_seed(0, 0);
    int n_clamped = 0;
    for (int k = 0; k < 1000000; ++k) {
      uint64_t seed_copy = seed;
      double xi = openmc::prn(&seed_copy);
      double mu = dist.sample(&seed).first;
      REQUIRE(std::abs(mu) <= 1.0);
      if (xi > 0.5714 + 0.42855) {
        ++n_clamped;
      }
    }
    // Make sure the inconsistent region was actually sampled
    REQUIRE(n_clamped > 0);
  }
}

TEST_CASE("Test linear-linear tabular sampling at a zero variate")
{
  // A variate of exactly zero gives a zero or NaN discriminant (NaN when the
  // slope overflows on a very narrow bin). The result must stay finite and
  // equal, bit for bit, the previous sqrt(max(0, disc)) expression.
  uint64_t zero_seed = 11066951453180645397ull;
  uint64_t seed_copy = zero_seed;
  REQUIRE(openmc::prn(&seed_copy) == 0.0);

  double cases[][4] = {{-0.0, 1.0, 0.0, 2.0}, {0.0, 1.0, 0.0, 2.0},
    {0.0, 1e-160, 2.0, 0.0}, {0.0, 1e-160, 0.0, 2.0}};
  for (const auto& t : cases) {
    double x[] = {t[0], t[1]};
    double p[] = {t[2], t[3]};
    openmc::Tabular dist(x, p, 2, openmc::Interpolation::lin_lin);

    uint64_t seed = zero_seed;
    double v = dist.sample(&seed).first;

    // Previous expression with the normalized densities and c - c_i = 0
    const auto& xs = dist.x();
    const auto& ps = dist.p();
    double m = (ps[1] - ps[0]) / (xs[1] - xs[0]);
    double c = 0.0;
    double c_i = 0.0;
    double expected =
      xs[0] +
      (std::sqrt(std::max(0.0, ps[0] * ps[0] + 2 * m * (c - c_i))) - ps[0]) / m;

    REQUIRE(std::isfinite(v));
    uint64_t v_bits;
    uint64_t expected_bits;
    std::memcpy(&v_bits, &v, sizeof(double));
    std::memcpy(&expected_bits, &expected, sizeof(double));
    REQUIRE(v_bits == expected_bits);
  }
}

TEST_CASE("Test linear-linear tabular sampling on a very wide bin")
{
  // On a triangle this wide the normalized slope rounds to the smallest
  // subnormal, and so does the discriminant. Samples must still stay inside
  // the bin.
  double w = 0x1.7p+537;
  double x[] = {0.0, w};
  double p[] = {0.0, 2.0};
  openmc::Tabular dist(x, p, 2, openmc::Interpolation::lin_lin);

  // This seed gives a variate of exactly 47/64
  uint64_t seed = 15626367225273641246ull;
  uint64_t seed_copy = seed;
  REQUIRE(openmc::prn(&seed_copy) == 47.0 / 64.0);
  double v = dist.sample(&seed).first;
  REQUIRE((v >= 0.0 && v <= w));

  seed = openmc::init_seed(0, 0);
  for (int k = 0; k < 100000; ++k) {
    v = dist.sample(&seed).first;
    REQUIRE((v >= 0.0 && v <= w));
  }
}

namespace {

// Build a CorrelatedAngleEnergy from an HDF5 file held in memory, so nothing
// is written to disk. Incident energies 1 and 2 each have two outgoing
// energies, and every outgoing energy uses the angular table (x, p, c).
std::unique_ptr<openmc::CorrelatedAngleEnergy> correlated_with_table(
  const openmc::vector<double>& x, const openmc::vector<double>& p,
  const openmc::vector<double>& c)
{
  using namespace openmc;
  std::size_t n = x.size();
  tensor::Tensor<double> mu({3, 4 * n});
  tensor::Tensor<double> eout({5, 4});
  for (int k = 0; k < 4; ++k) {
    for (std::size_t j = 0; j < n; ++j) {
      mu(0, k * n + j) = x[j];
      mu(1, k * n + j) = p[j];
      mu(2, k * n + j) = c[j];
    }
    // Outgoing energy, flat PDF, CDF, linear-linear angle table, offset
    eout(0, k) = k % 2;
    eout(1, k) = 1.0;
    eout(2, k) = k % 2;
    eout(3, k) = 2.0;
    eout(4, k) = k * n;
  }

  hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
  H5Pset_fapl_core(fapl, 1 << 16, false);
  hid_t file_id =
    H5Fcreate("correlated_in_memory.h5", H5F_ACC_EXCL, H5P_DEFAULT, fapl);
  H5Pclose(fapl);
  REQUIRE(file_id >= 0);

  write_dataset(file_id, "energy", vector<double> {1.0, 2.0});
  hid_t dset = open_dataset(file_id, "energy");
  // One region: breakpoint 2, linear-linear interpolation
  int interp[] = {2, 2};
  hsize_t dims[] = {2, 1};
  write_attr(dset, 2, dims, "interpolation", H5T_NATIVE_INT, interp);
  close_dataset(dset);
  write_dataset(file_id, "energy_out", eout);
  dset = open_dataset(file_id, "energy_out");
  write_attribute(dset, "offsets", vector<int> {0, 2});
  write_attribute(dset, "interpolation", vector<int> {2, 2});
  write_attribute(dset, "n_discrete_lines", vector<int> {0, 0});
  close_dataset(dset);
  write_dataset(file_id, "mu", mu);

  auto dist = std::make_unique<CorrelatedAngleEnergy>(file_id);
  file_close(file_id);
  return dist;
}

} // namespace

TEST_CASE("Test correlated angle-energy cosines with an inconsistent CDF")
{
  // The stored CDF of an angular table can increase by more than the area
  // under its PDF in the last bin. A variate in that excess must give a
  // cosine of exactly 1, and no cosine may leave [-1, 1]. The first two
  // tables are nearly flat; in the third the discriminant becomes negative
  // and the Tabular result itself lies past 1, so only the bound in
  // CorrelatedAngleEnergy::sample returns 1.
  using namespace openmc;
  double p_up = std::nextafter(0.499999, 1.0);

  struct Witness {
    openmc::vector<double> x, p, c;
    uint64_t seed; // a draw from init_seed(0, 0) in the excess
  };
  Witness witnesses[] = {
    {{-1.0, 1.0}, {0.499999, p_up}, {0.0, 1.0}, 13069486369485514252ull},
    {{-1.0, 0.0, 1.0}, {0.500003, 0.499999, p_up}, {0.0, 0.5, 1.0},
      8589392309364234086ull},
    {{-1.0, 1.0}, {0.5, 0.01}, {0.0, 1.0}, 11960119808228829710ull}};

  for (const auto& w : witnesses) {
    auto dist = correlated_with_table(w.x, w.p, w.c);
    double E_out;
    double mu_out;

    // The witness variate exceeds the area under the last bin's PDF
    std::size_t n = w.x.size();
    double last_area =
      0.5 * (w.p[n - 2] + w.p[n - 1]) * (w.x[n - 1] - w.x[n - 2]);
    uint64_t seed_copy = w.seed;
    dist->sample_dist(1.5, E_out, &seed_copy);
    double xi = prn(&seed_copy);
    REQUIRE(xi - w.c[n - 2] > last_area);

    uint64_t seed = w.seed;
    dist->sample(1.5, E_out, mu_out, &seed);
    REQUIRE(mu_out == 1.0);

    // Ordinary draws stay in range; this predicate is false for NaN
    seed = init_seed(0, 0);
    for (int k = 0; k < 100000; ++k) {
      dist->sample(1.5, E_out, mu_out, &seed);
      REQUIRE((mu_out >= -1.0 && mu_out <= 1.0));
    }
  }
}

TEST_CASE("Test construction of SpatialBox with parameters")
{
  openmc::Position ll {-1, -2, -3};
  openmc::Position ur {30, 15, 5};
  openmc::SpatialBox box(ll, ur);

  REQUIRE(box.lower_left() == openmc::Position {-1, -2, -3});
  REQUIRE(box.upper_right() == openmc::Position {30, 15, 5});
  REQUIRE_FALSE(box.only_fissionable());
}

TEST_CASE("Test Normal distribution")
{
  // Test untruncated normal distribution
  openmc::Normal normal_unbounded(0.0, 1.0);

  // Check PDF at mean (should be 1/sqrt(2*pi) ≈ 0.3989)
  REQUIRE_THAT(
    normal_unbounded.evaluate(0.0), Catch::Matchers::WithinRel(0.3989, 0.001));

  // Check that it's not truncated
  REQUIRE_FALSE(normal_unbounded.is_truncated());

  // Check accessors
  REQUIRE(normal_unbounded.mean_value() == 0.0);
  REQUIRE(normal_unbounded.std_dev() == 1.0);
  REQUIRE(normal_unbounded.lower() == -openmc::INFTY);
  REQUIRE(normal_unbounded.upper() == openmc::INFTY);
}

TEST_CASE("Test truncated Normal distribution")
{
  // Create a truncated normal: mean=0, std=1, bounds=[-1, 1]
  openmc::Normal normal_truncated(0.0, 1.0, -1.0, 1.0);

  // Check that it's truncated
  REQUIRE(normal_truncated.is_truncated());

  // Check accessors
  REQUIRE(normal_truncated.lower() == -1.0);
  REQUIRE(normal_truncated.upper() == 1.0);

  // PDF should be zero outside bounds
  REQUIRE(normal_truncated.evaluate(-2.0) == 0.0);
  REQUIRE(normal_truncated.evaluate(2.0) == 0.0);

  // PDF inside bounds should be higher than untruncated (due to
  // renormalization)
  openmc::Normal normal_unbounded(0.0, 1.0);
  REQUIRE(normal_truncated.evaluate(0.0) > normal_unbounded.evaluate(0.0));

  // The truncated PDF at mean should be approximately 0.3989 / 0.6827 ≈ 0.584
  // (0.6827 is the probability mass of N(0,1) in [-1,1])
  REQUIRE_THAT(
    normal_truncated.evaluate(0.0), Catch::Matchers::WithinRel(0.584, 0.01));
}

TEST_CASE("Test truncated Normal sampling")
{
  constexpr int n_samples = 10000;
  openmc::Normal normal_truncated(0.0, 1.0, -1.0, 1.0);
  uint64_t seed = openmc::init_seed(0, 0);

  // Sample and verify all samples are within bounds
  for (int i = 0; i < n_samples; ++i) {
    auto [x, w] = normal_truncated.sample(&seed);
    REQUIRE(x >= -1.0);
    REQUIRE(x <= 1.0);
    REQUIRE(w == 1.0); // Unbiased sampling should have weight 1
  }
}

TEST_CASE("Test one-sided truncated Normal")
{
  // Test lower-bounded only (positive half-normal)
  openmc::Normal lower_bounded(0.0, 1.0, 0.0, openmc::INFTY);
  REQUIRE(lower_bounded.is_truncated());
  REQUIRE(lower_bounded.evaluate(-1.0) == 0.0);
  REQUIRE(lower_bounded.evaluate(1.0) > 0.0);

  // PDF at 0 should be approximately 2 * 0.3989 ≈ 0.798 (half-normal)
  REQUIRE_THAT(
    lower_bounded.evaluate(0.0), Catch::Matchers::WithinRel(0.798, 0.01));

  // Test upper-bounded only
  openmc::Normal upper_bounded(0.0, 1.0, -openmc::INFTY, 0.0);
  REQUIRE(upper_bounded.is_truncated());
  REQUIRE(upper_bounded.evaluate(1.0) == 0.0);
  REQUIRE(upper_bounded.evaluate(-1.0) > 0.0);
}

TEST_CASE("Test Normal XML constructor with truncation")
{
  // XML doc node for truncated Normal
  pugi::xml_document doc;
  pugi::xml_node energy = doc.append_child("energy");
  energy.append_child("type")
    .append_child(pugi::node_pcdata)
    .set_value("normal");
  energy.append_child("parameters")
    .append_child(pugi::node_pcdata)
    .set_value("1.0e6 1.0e5 0.8e6 1.2e6");

  openmc::Normal dist(energy);
  REQUIRE(dist.mean_value() == 1.0e6);
  REQUIRE(dist.std_dev() == 1.0e5);
  REQUIRE(dist.lower() == 0.8e6);
  REQUIRE(dist.upper() == 1.2e6);
  REQUIRE(dist.is_truncated());
}
