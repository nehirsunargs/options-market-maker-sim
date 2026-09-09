// Batch Black-Scholes Greeks computation — the C++ port of the hot path
// identified by profiling src/market_making/risk.py's aggregate_greeks().
//
// Mirrors src/options/black_scholes.py's math exactly (same d1/d2, same
// formulas per Greek), but takes flat arrays of primitives instead of
// Python OptionInstrument objects and returns flat arrays instead of a
// list of dicts.
//
// Build with:
//     python3 setup.py build_ext --inplace
// (see setup.py in this directory)

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <vector>

namespace py = pybind11;

namespace {

inline double norm_cdf(double x) {
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

inline double norm_pdf(double x) {
    static const double INV_SQRT_2PI = 0.3989422804014327;  // 1/sqrt(2*pi)
    return INV_SQRT_2PI * std::exp(-0.5 * x * x);
}

} // namespace

// Computes delta/gamma/vega/theta for N options in one call, given flat
// arrays of spot (broadcast if a single value repeated by caller), strike,
// expiry, sigma, and a bool array for is_call. r and q are scalars (same
// for every instrument in one book — matches how risk.py calls it today).
//
// Returns a tuple of 4 numpy arrays: (delta, gamma, vega, theta).
py::tuple batch_greeks(
    py::array_t<double> spot,
    py::array_t<double> strike,
    py::array_t<double> expiry,
    py::array_t<double> sigma,
    py::array_t<bool> is_call,
    double r,
    double q
) {
    auto S = spot.unchecked<1>();
    auto K = strike.unchecked<1>();
    auto T = expiry.unchecked<1>();
    auto V = sigma.unchecked<1>();
    auto C = is_call.unchecked<1>();

    ssize_t n = S.shape(0);
    if (K.shape(0) != n || T.shape(0) != n || V.shape(0) != n || C.shape(0) != n) {
        throw std::runtime_error("batch_greeks: all input arrays must have the same length");
    }

    auto delta_out = py::array_t<double>(n);
    auto gamma_out = py::array_t<double>(n);
    auto vega_out  = py::array_t<double>(n);
    auto theta_out = py::array_t<double>(n);
    auto delta = delta_out.mutable_unchecked<1>();
    auto gamma = gamma_out.mutable_unchecked<1>();
    auto vega  = vega_out.mutable_unchecked<1>();
    auto theta = theta_out.mutable_unchecked<1>();

    for (ssize_t i = 0; i < n; ++i) {
        double s = S(i), k = K(i), t = T(i), sig = V(i);
        bool call = C(i);

        if (t <= 0.0 || sig <= 0.0) {
            // expired / degenerate — match black_scholes.py's expired-option behavior
            double intrinsic_delta;
            if (call) intrinsic_delta = (s > k) ? 1.0 : 0.0;
            else      intrinsic_delta = (s < k) ? -1.0 : 0.0;
            delta(i) = intrinsic_delta;
            gamma(i) = 0.0;
            vega(i)  = 0.0;
            theta(i) = 0.0;
            continue;
        }

        double sqrt_t = std::sqrt(t);
        double d1 = (std::log(s / k) + (r - q + 0.5 * sig * sig) * t) / (sig * sqrt_t);
        double d2 = d1 - sig * sqrt_t;

        double disc_q = std::exp(-q * t);
        double disc_r = std::exp(-r * t);
        double pdf_d1 = norm_pdf(d1);

        gamma(i) = disc_q * pdf_d1 / (s * sig * sqrt_t);
        vega(i)  = s * disc_q * pdf_d1 * sqrt_t;

        if (call) {
            delta(i) = disc_q * norm_cdf(d1);
            theta(i) = -(s * disc_q * pdf_d1 * sig) / (2.0 * sqrt_t)
                       - r * k * disc_r * norm_cdf(d2)
                       + q * s * disc_q * norm_cdf(d1);
        } else {
            delta(i) = -disc_q * norm_cdf(-d1);
            theta(i) = -(s * disc_q * pdf_d1 * sig) / (2.0 * sqrt_t)
                       + r * k * disc_r * norm_cdf(-d2)
                       - q * s * disc_q * norm_cdf(-d1);
        }
    }

    return py::make_tuple(delta_out, gamma_out, vega_out, theta_out);
}

PYBIND11_MODULE(greeks_hot_path, m) {
    m.doc() = "Batch Black-Scholes Greeks — C++ port of options/black_scholes.py's hot path";
    m.def("batch_greeks", &batch_greeks,
          py::arg("spot"), py::arg("strike"), py::arg("expiry"), py::arg("sigma"),
          py::arg("is_call"), py::arg("r"), py::arg("q") = 0.0,
          "Compute delta/gamma/vega/theta for N options in one call. "
          "Returns (delta, gamma, vega, theta) as numpy arrays.");
}
