// Included by pip-reintegrate.cpp. Bounds on primary-normal penetration over
// the *continuous* saved bilinear contact faces, independent of quadrature.
// A bound is conditional on the supplied coordinates (not a bound in time).
#include <array>
#include <numeric>

namespace gap_bound {
using Corners = std::array<V, 4>;

struct Region {
    Corners p, m;
    double u0, u1, v0, v1;

    Region(const Face &f, double l = 0, double r = 1, double b = 0, double t = 1, int nn = 4)
        : u0(l), u1(r), v0(b), v1(t) {
        p = {f.xyz(l, b), f.xyz(r, b), f.xyz(r, t), f.xyz(l, t)};
        m = {f.normal(l, b), f.normal(r, b), f.normal(r, t), f.normal(l, t)};
        if (nn == 3)
            p[2] = p[3]; // the convex hull must be just the triangle
    }
    V mean_m() const { return (m[0] + m[2]) * 0.5; }
    V du() const { return (p[1] - p[0] + p[2] - p[3]) * 0.5; }
    V dv() const { return (p[3] - p[0] + p[2] - p[1]) * 0.5; }
    double warp() const { return (p[2] - p[3] - (p[1] - p[0])).norm(); }
    // For a bilinear contact face P, m = P_u x P_v is affine in u,v.
    // Therefore min_i m_i.e <= |m| <= max_i |m_i| for a unit e.
    bool swept(double lo, double hi, Corners &near, Corners &far) const {
        V mid = mean_m();
        double low = mid.norm(), high = 0;
        if (!(low > 0))
            return false;
        V e = mid * (1. / low);
        for (auto a : m) {
            low = std::min(low, e.dot(a));
            high = std::max(high, a.norm());
        }
        if (!(low > high * 1.e-8))
            return false;
        // P - g m/|m|, lo<=g<=hi, belongs to the convex hull of these 8 points:
        // use common bilinear weights on P and m, and linear weights on g/|m|.
        for (int i = 0; i < 4; ++i) {
            near[i] = p[i] - m[i] * (lo / high);
            far[i] = p[i] - m[i] * (hi / low);
        }
        return true;
    }
};

// AABB tree over the original target geometry. Leaves refer to XML face IDs.
struct Node {
    V min, max;
    int left, right, first, last;
};

struct Tree {
    std::vector<Face> faces;
    std::vector<int> order;
    std::vector<Node> nodes;
    int build(int first, int last) {
        int id = int(nodes.size());
        const auto &f = faces[order[first]];
        V lo = f.min, hi = f.max;
        for (int j = first+1; j < last; ++j) {
            lo = lo.lo(faces[order[j]].min);
            hi = hi.hi(faces[order[j]].max);
        }
        nodes.push_back({lo, hi, -1, -1, first, last});
        if (last - first > 6) {
            V d = hi - lo;
            auto center = [&](int j) {
                V c = faces[j].min + faces[j].max;
                return d.x >= d.y && d.x >= d.z ? c.x : d.y >= d.z ? c.y : c.z;
            };
            int mid = (first + last) / 2;
            std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + last,
                             [&](int a, int b) { return center(a) < center(b); });
            int a = build(first, mid), b = build(mid, last);
            nodes[id].left = a;
            nodes[id].right = b;
        }
        return id;
    }
    Tree(const double *p, int n, int nn) : order(n) {
        for (int i = 0; i < n; ++i)
            faces.emplace_back(p + i * nn * 3, nn);
        std::iota(order.begin(), order.end(), 0);
        if (n) build(0, n);
    }
    void query(int k, V lo, V hi, std::vector<int> &found) const {
        const auto &node = nodes[k];
        if (lo.outside(node.max) || node.min.outside(hi))
            return;
        if (node.left >= 0) {
            query(node.left, lo, hi, found);
            query(node.right, lo, hi, found);
        } else {
            for (int p = node.first; p < node.last; ++p) {
                int j = order[p];
                if (!lo.outside(faces[j].max) && !faces[j].min.outside(hi))
                    found.push_back(j);
            }
        }
    }
};

constexpr double pad = 2.e-10; // mm, outward guard in the separation tests

struct Audit {
    const Tree &tree;
    const double eps, limit, radius;
    const int nn, depth;
    double peak = 0, u = 0, v = 0;
    int primary = 0, secondary = 0;
    long pairs = 0, boxes = 0, unresolved = 0, attempts = 0;

    void sample(const Face &f, int i, const Face &g, int j, double a, double b) {
        V m = f.normal(a, b);
        if (!(m.norm() > 0))
            return;
        double h = g.gap(f.xyz(a,b), m * (1./m.norm()), nn, 1.e-12);
        if (h > peak && h <= radius) {
            peak = h;
            primary = i + 1;
            secondary = j + 1;
            u = a;
            v = b;
        }
    }

    double ceiling() const {
        // Never straddle the acceptance threshold merely because a coarse
        // bound would suffice for reporting the peak.
        return std::min(radius, peak > limit ? peak + eps : std::min(limit, peak + eps));
    }

    bool excluded(const Region &a, const Region &b) const {
        bool possible = false;
        for (auto x : a.m)
            for (auto y : b.m)
                possible |= x.dot(y) <= 1.e-13 * x.norm() * y.norm();
        if (!possible)
            return true;
        Corners p, q;
        if (!a.swept(ceiling(), radius, p, q))
            return false;
        // One separating direction suffices for exclusion. Failure to find
        // one is *never* used as evidence of penetration.
        auto separate = [&](V e) {
            V origin = b.p[0];
            double a0 = 1.e100, a1 = -1.e100, b0 = 0, b1 = 0;
            for (int k = 0; k < 4; ++k) {
                double r = e.dot(p[k]-origin), s = e.dot(q[k]-origin), t = e.dot(b.p[k]-origin);
                a0 = std::min(a0, std::min(r,s));
                a1 = std::max(a1, std::max(r,s));
                b0 = std::min(b0, t);
                b1 = std::max(b1, t);
            }
            double margin = pad * e.norm();
            return a0 > b1 + margin || b0 > a1 + margin;
        };
        V am = a.mean_m(), au = a.du(), av = a.dv(), bu = b.du(), bv = b.dv();
        if (separate(b.mean_m()) || separate(am) || separate(am.cross(au)) || separate(am.cross(av)) ||
            separate(am.cross(bu)) || separate(am.cross(bv)) || separate(au.cross(bv)) ||
            separate(av.cross(bu)) || separate(au.cross(bu)) || separate(av.cross(bv)))
            return true;
        for (int k = 0; k < 4; ++k) {
            V e = b.p[(k + 1) % 4] - b.p[k];
            if (separate(e.cross(am)) || separate(e.cross(au)) || separate(e.cross(av)))
                return true;
        }
        return false;
    }

    void inspect(const Face &f, int i, const Region &a, const Face &g, int j, const Region &b, int level) {
        ++boxes;
        if (excluded(a,b))
            return;
        if (level >= depth || ++attempts > 50000) {
            ++unresolved;
            return;
        }
        double u = (a.u0 + a.u1)*0.5, v = (a.v0 + a.v1)*0.5;
        // Allow the target hull to approach its bilinear surface too. A
        // triangle is already exact. Distortion of a quad's hull is bounded
        // by a quarter of its mixed difference.
        const double scale = a.mean_m().norm();
        const double spread = scale > 0 ? radius * ((a.m[2]-a.m[0]).norm() + (a.m[1]-a.m[3]).norm()) / scale : radius;
        double margin = std::max(1.e-10, ceiling()-peak);
        if (nn == 4 && b.warp() > std::max(margin, a.warp() + 0.05*spread)) {
            double s = (b.u0 + b.u1)*0.5, t = (b.v0 + b.v1)*0.5;
            bool width = b.du().norm() >= b.dv().norm();
            inspect(f,i,a,g,j,Region(g,b.u0,width?s:b.u1,b.v0,width?b.v1:t),level+1);
            inspect(f,i,a,g,j,Region(g,width?s:b.u0,b.u1,width?b.v0:t,b.v1),level+1);
        } else {
            sample(f, i, g, j, u, v);
            if (a.du().norm() >= a.dv().norm()) {
                sample(f, i, g, j, u, a.v0);
                sample(f, i, g, j, u, a.v1);
                inspect(f,i,Region(f,a.u0,u,a.v0,a.v1),g,j,b,level+1);
                inspect(f,i,Region(f,u,a.u1,a.v0,a.v1),g,j,b,level+1);
            } else {
                sample(f, i, g, j, a.u0, v);
                sample(f, i, g, j, a.u1, v);
                inspect(f,i,Region(f,a.u0,a.u1,a.v0,v),g,j,b,level+1);
                inspect(f,i,Region(f,a.u0,a.u1,v,a.v1),g,j,b,level+1);
            }
        }
    }

    void run(const double *input, int count) {
        std::vector<int> candidates;
        for (int i = 0; i < count && !tree.nodes.empty(); ++i) {
            Face f(input + i*12, 4);
            Region a(f);
            Corners p, q;
            if (!a.swept(0, radius, p, q)) {
                ++unresolved;
                continue;
            }
            V lo = p[0], hi = lo, guard = {pad,pad,pad};
            for (int k = 0; k < 4; ++k) {
                lo = lo.lo(p[k]).lo(q[k]);
                hi = hi.hi(p[k]).hi(q[k]);
            }
            candidates.clear();
            tree.query(0,lo-guard,hi+guard,candidates);
            for (int j : candidates) {
                ++pairs;
                const auto &g = tree.faces[j];
                Region b(g,0,1,0,1,nn);
                if (excluded(a,b))
                    continue;
                attempts = 0;
                for (double u : {0., 0.5, 1.})
                    for (double v : {0., 0.5, 1.})
                        sample(f,i,g,j,u,v);
                inspect(f,i,a,g,j,b,0);
            }
        }
    }
};
} // namespace gap_bound

extern "C" void check_gap(int nf, const double *p, int ns, const double *s, int nn, double accuracy,
                          double limit, double radius, int depth, double *out) {
    using namespace gap_bound;
    Tree targets(s,ns,nn);
    Audit audit{targets,accuracy,limit,radius,nn,depth};
    audit.run(p,nf);
    // A patch visited early may have run out of subdivisions when the
    // incumbent was small. A greater *observed* peak found later can make
    // its exclusion provable. Re-audit the entire surface, including that
    // patch, with the same limit, tolerance and depth. The peak can only
    // grow; the new ceiling is still capped at limit until a violation is
    // witnessed. Any remaining unresolved region retains the radius bound.
    if (audit.unresolved && audit.peak > 0 && depth > 0) {
        audit.unresolved = 0;
        audit.run(p,nf);
    }
    out[0] = audit.peak;
    out[1] = audit.unresolved ? radius : audit.ceiling();
    out[2] = audit.primary;
    out[3] = audit.secondary;
    out[4] = audit.u;
    out[5] = audit.v;
    out[6] = double(audit.pairs);
    out[7] = double(audit.boxes);
    out[8] = double(audit.unresolved);
}

// The longest projected distance can be a second intersection when the
// primary face is severely tilted. Require the witness to be inside the
// *closed* opposing body, and its first exit to be the reported crossing.
// Signed counts are computed on the actual bilinear patches, including
// the cut ends and side walls. A disagreement between rays is inconclusive.
extern "C" void check_witness(int ns, const double *closed, int nn, const double *point,
                              const double *normal, double *result) {
    V p{point[0], point[1], point[2]}, m{normal[0], normal[1], normal[2]};
    std::array<V, 3> trace{{{1.,.381966011,-.478246}, {-.70710678,1.,.313213}, {.299313,-.831937,1.}}};
    for (auto &v : trace)
        v = v * (1. / v.norm());
    double leave = 1.e100, enter = 1.e100;
    for (int i = 0; i < ns; ++i) {
        Face f(closed + 3 * nn * i, nn);
        for (int k = 0; k < 3; ++k) {
            V v = trace[k];
            // A ray pointing out of the body is positive, a ray entering negative.
            if (f.gap(p, v * (-1.), nn, 0) > 1.e-10) result[k] += 1.;
            if (f.gap(p, v, nn, 0) < -1.e-10) result[k] -= 1.;
        }
        double a = f.gap(p, m, nn, 1.e-12);
        double b = -f.gap(p, m * (-1.), nn, 1.e-12);
        if (a > 1.e-10) leave = std::min(leave, a);
        if (b > 1.e-10) enter = std::min(enter, b);
    }
    result[3] = leave == 1.e100 ? 0 : leave;
    result[4] = enter == 1.e100 ? 0 : enter;
}
