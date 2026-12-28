// Independent normal projection onto bilinear quadrilaterals or triangles.
// No FEBio includes. Natural coordinates on [0,1]^2. Only the penetrated
// branch of the friction-independent normal traction is integrated.
#include <algorithm>
#include <cmath>
#include <vector>

struct V {
    double x, y, z;
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    V operator*(double s) const { return {s * x, s * y, s * z}; }
    double dot(V b) const { return x * b.x + y * b.y + z * b.z; }
    V cross(V b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
    double norm() const { return std::sqrt(dot(*this)); }
    V lo(V b) const { return {std::min(x, b.x), std::min(y, b.y), std::min(z, b.z)}; }
    V hi(V b) const { return {std::max(x, b.x), std::max(y, b.y), std::max(z, b.z)}; }
    bool outside(V b) const { return x > b.x || y > b.y || z > b.z; }
};
struct Face {
    V a, b, c, d, min, max;
    explicit Face(const double *p, int nn) {
        auto get = [&](int i) { return V{p[3 * i], p[3 * i + 1], p[3 * i + 2]}; };
        a = min = max = get(0);
        b = get(1) - a;
        c = get(nn - 1) - a;
        d = nn == 4 ? get(2) - a - b - c : V{};
        for (int k = 1; k < nn; ++k) {
            min = min.lo(get(k));
            max = max.hi(get(k));
        }
    }
    V normal(double u, double v) const { return (b + d * v).cross(c + d * u); }
    V xyz(double u, double v) const { return a + b * u + (c + d * u) * v; }
    double gap(V p, V n, int nn, double tolerance) const {
        // Eliminate v and the normal offset by a scalar triple product.
        // At the root with opposing normals, d/du of this quadratic < 0.
        V r = a - p, cn = c.cross(n), dn = d.cross(n);
        double A = b.dot(dn), B = b.dot(cn) + r.dot(dn), C = r.dot(cn);
        double disc = B * B - 4 * A * C;
        if (!(disc > 0))
            return 0;
        double root = std::sqrt(disc);
        if (B >= 0 && A == 0)
            return 0;
        double u = B < 0 ? 2 * C / (root - B) : -(root + B) / (2 * A);
        const double tol = nn == 4 ? tolerance * 0.5 : tolerance;
        if (!(u >= -tol && u <= 1 + tol))
            return 0;
        V h = r + b * u, w = c + d * u, t = w.cross(n);
        if (t.dot(t) == 0)
            return 0;
        double v = -h.cross(n).dot(t) / t.dot(t);
        if (!(v >= -tol && v <= 1 + tol) || (nn == 3 && u + v > 1 + tol))
            return 0;
        return -(h + w * v).dot(n);
    }
};
extern "C" void integrate(int nf, const double *primary, int ns, const double *secondary, int nn,
                          int nq, const double *rule, double radius, double tolerance, double *out,
                          double *samples) {
    std::vector<Face> targets;
    for (int j = 0; j < ns; ++j)
        targets.emplace_back(secondary + 3 * nn * j, nn);
    std::vector<const Face *> candidates;
    // Extend boxes by the search tolerance at the boundary of a patch.
    V pad = {radius, radius, radius}, tol = {0.0005, 0.0005, 0.0005};
    for (int i = 0; i < nf; ++i) {
        Face f(primary + 12 * i, 4);
        candidates.clear();
        V lo = f.min - pad - tol, hi = f.max + pad + tol;
        for (const auto &t : targets)
            if (!(lo.outside(t.max) || t.min.outside(hi)))
                candidates.push_back(&t);
        if (candidates.empty())
            continue;
        // Area, integral of gap over the active area, peak gap and active point count.
        double *r = out + i * 4;
        for (int k = 0; k < nq; ++k) {
            double u = rule[3 * k], v = rule[3 * k + 1], wt = rule[3 * k + 2];
            V p = f.xyz(u, v), m = f.normal(u, v);
            double jac = m.norm();
            V n = m * (1.0 / jac);
            V end = p - n * radius;
            V low = p.lo(end) - tol, high = p.hi(end) + tol;
            double gap = 0;
            for (auto t : candidates) {
                if (low.outside(t->max) || t->min.outside(high))
                    continue;
                double candidate = t->gap(p, n, nn, tolerance);
                if (candidate <= radius)
                    gap = std::max(gap, candidate);
            }
            if (gap > 1e-12) {
                if (samples)
                    samples[i * nq + k] = gap;
                r[0] += wt * jac;
                r[1] += wt * jac * gap;
                r[2] = std::max(gap, r[2]);
                r[3] += 1;
            }
        }
    }
}

#include "pip-gap-bounds.hpp"
