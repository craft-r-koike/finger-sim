// Diagnostic for one closed, outward, rigid TRI3 secondary.
// Test the actual primary point. The length to an exit along a grazing
// normal is not indentation when the point is outside the solid.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace fs_visibility {
using V = std::array<double, 3>;
using Face = std::array<int, 3>;
using Triangle = std::array<V, 3>;

inline V sub(const V& a, const V& b) { return {{a[0]-b[0], a[1]-b[1], a[2]-b[2]}}; }
inline double dot(const V& a, const V& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline V cross(const V& a, const V& b) {
    return {{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}};
}

// Reject open surfaces, mixed orientation, multiple components, and degenerate
// triangles. Rigid ownership is checked by the caller before projection.
inline bool closed(const std::vector<Face>& faces, const std::vector<Triangle>& mesh) {
    if (faces.size() < 4 || mesh.size() != faces.size()) return false;
    std::map<std::pair<int,int>, size_t> edges;
    double volume = 0;
    const V& origin = mesh[0][0];
    for (size_t i = 0; i < faces.size(); ++i) {
        const auto& f = faces[i];
        const auto& t = mesh[i];
        for (int k=0; k<3; ++k)
            if (!edges.emplace(std::make_pair(f[k],f[(k+1)%3]),i).second) return false;
        V n = cross(sub(t[1],t[0]),sub(t[2],t[0]));
        if (!(dot(n,n) > 0)) return false;
        volume += dot(sub(t[0],origin),n);
    }
    if (!(std::isfinite(volume) && volume > 0)) return false;
    std::vector<size_t> stack(1,0);
    std::vector<bool> seen(faces.size(),false);
    while (!stack.empty()) {
        size_t i = stack.back();
        stack.pop_back();
        if (seen[i]) continue;
        seen[i] = true;
        const auto& f = faces[i];
        for (int k=0; k<3; ++k) {
            auto e = edges.find({f[(k+1)%3],f[k]});
            if (e == edges.end()) return false;
            stack.push_back(e->second);
        }
    }
    return std::find(seen.begin(),seen.end(),false) == seen.end();
}

// A nonzero winding on a generic +x ray is enough to retain a load. Treat
// near-edge hits and ill-conditioned tests as inconclusive and fall back to
// a solid-angle sum. Never suppress a load on the strength of the ray alone.
inline bool interior_ray(const V& x, const std::vector<Triangle>& mesh) {
    int winding = 0;
    for (const auto& t : mesh) {
        if ((t[0][1]<x[1] && t[1][1]<x[1] && t[2][1]<x[1]) ||
            (t[0][1]>x[1] && t[1][1]>x[1] && t[2][1]>x[1]) ||
            (t[0][2]<x[2] && t[1][2]<x[2] && t[2][2]<x[2]) ||
            (t[0][2]>x[2] && t[1][2]>x[2] && t[2][2]>x[2])) continue;
        V a=sub(t[0],x), b=sub(t[1],x), c=sub(t[2],x);
        double u=cross(b,c)[0], v=cross(c,a)[0], w=cross(a,b)[0];
        double tol=128*std::numeric_limits<double>::epsilon()*std::max({dot(a,a),dot(b,b),dot(c,c)});
        double lo=std::min({u,v,w}), hi=std::max({u,v,w});
        if (lo < -tol && hi > tol) continue;
        if (lo <= tol && hi >= -tol) return false;
        double d=u*a[0]+v*b[0]+w*c[0];
        if ((lo>0 && d>0) || (hi<0 && d<0)) winding += lo>0 ? 1 : -1;
    }
    return winding == 1;
}

inline bool exterior(const V& x, const std::vector<Triangle>& mesh) {
    if (mesh.empty() || interior_ray(x,mesh)) return false;
    double total = 0, correction = 0;
    for (const auto& t : mesh) {
        V a=sub(t[0],x), b=sub(t[1],x), c=sub(t[2],x);
        double A=std::sqrt(dot(a,a)), B=std::sqrt(dot(b,b)), C=std::sqrt(dot(c,c));
        if (!(A>0 && B>0 && C>0)) return false;
        double det=dot(a,cross(b,c));
        double den=A*B*C+dot(a,b)*C+dot(b,c)*A+dot(c,a)*B;
        // Preserve the unmodified law for an ambiguous point on the boundary.
        if (den <= 0 && std::abs(det) <= 128*std::numeric_limits<double>::epsilon()*A*B*C) return false;
        double y=2*std::atan2(det,den)-correction;
        double sum=total+y;
        correction=(sum-total)-y;
        total=sum;
    }
    return std::abs(total) < 1e-8; // steradians, not a gap or pressure tolerance
}
} // namespace fs_visibility
