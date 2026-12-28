// Diagnostic only. Remove a common distance from every projected penetration.
// Keep the original face numbering, geometry and signs of the section kernel.
#include "febio-4.13-section.hpp"

namespace {
using namespace FSSection;

// First split at unshifted face boundary events. Resolve sign changes inside
// each interval by bracketing, using the actual projection throughout. A finite
// scan can miss an even number of roots. Its density varies with refinement.
void shifted_cuts(const Face& f, const vector<const Face*>& other, double radius,
                  int axis, double fixed, double offset, int density, vector<double>& cuts)
{
    const Line line(f, axis, fixed);
    for (auto t : other) line.events(*t, radius, cuts);
    if (offset == 0.) return;
    combine(cuts);
    auto active = [&](double x) {
        return project(f, axis ? fixed : x, axis ? x : fixed, other, radius).gap > offset;
    };
    const int original = int(cuts.size());
    for (int j = 1; j < original; ++j) {
        const double a = cuts[j-1], b = cuts[j], step = (b-a)/density;
        // A boundary can project exactly on a different adjacent face.
        const double pad = std::min(step/8., 4*tol);
        double l = a + pad;
        bool on = active(l);
        for (int k = 1; k <= density; ++k) {
            const double r = k == density ? b - pad : a + k*step;
            const bool next = active(r);
            if (on != next) {
                double lo = l, hi = r;
                for (int it = 0; it < 50 && hi-lo > 1.e-14; ++it) {
                    const double mid = (lo+hi)/2;
                    if (active(mid) == on) lo = mid;
                    else hi = mid;
                }
                split(cuts, (lo+hi)/2);
            }
            l = r;
            on = next;
        }
    }
}

template<class Emit>
void visit(const Face& f, const Targets& tree, int order, double radius,
           double offset, int n, const Emit& emit)
{
    if (n == 1 && offset == 0.) {
        integrate(f, tree, order, radius, emit);
        return;
    }
    vector<const Face*> other;
    tree.candidates(f, radius, other);
    if (other.empty()) return;
    vector<double> outer[2], cuts;
    for (auto& x : outer) x = {0., .5, 1.};
    for (auto t : other) corners(f, *t, radius, outer);
    for (int axis : {0,1}) {
        auto& x = outer[axis];
        for (double s : {0., .5, 1.})
            shifted_cuts(f, other, radius, 1-axis, s, offset, 2*n, x);
        combine(x);
        for (size_t j = 1; j < x.size(); ++j) {
            const double step = (x[j]-x[j-1])/n;
            for (int h = 0; h < n; ++h)
                gauss(order, x[j-1]+h*step, x[j-1]+(h+1)*step, [&](double y, double wy) {
                    cuts = {0., 1.};
                    shifted_cuts(f, other, radius, axis, y, offset, 2*n, cuts);
                    combine(cuts);
                    for (size_t k = 1; k < cuts.size(); ++k)
                        gauss(order, cuts[k-1], cuts[k], [&](double z, double wz) {
                            auto p = project(f, axis ? y : z, axis ? z : y, other, radius);
                            if (p.target >= 0 && p.gap > offset) {
                                p.weight = .5*wy*wz;
                                emit(p);
                            }
                        });
                });
        }
    }
}
}

extern "C" int shifted(const double* a, int count, const double* b, int number, int sides,
                       int order, int n, int reverse, double fraction, double radius,
                       const double* kn, double offset, double* out)
{
    using namespace FSSection;
    if (count <= 0 || number <= 0 || (sides != 3 && sides != 4) ||
        (order != 4 && order != 8) || n < 1 || n > 16 ||
        (reverse && sides != 4) || !(offset >= 0. && radius > 0.)) return 1;
    auto shape = [](const double* x, int id, int size) {
        V pt[4];
        for (int i=0; i<size; ++i, x+=3) pt[i]={x[0],x[1],x[2]};
        return Face(id,pt,size);
    };
    vector<Face> target;
    target.reserve(number);
    for (int j=0; j<number; ++j) target.push_back(shape(b+3*sides*j,j,sides));
    Targets tree(target);
    for (int i=0; i<count; ++i) {
        const Face f=shape(a+12*i,i,4);
        visit(f,tree,order,radius,offset,n,[&](const Sample& s) {
            int id=reverse ? s.target : i;
            double* r=out+5*id;
            const double g=s.gap-offset;
            const double w=fraction*s.weight*f.normal(s.u,s.v).norm();
            const double p=kn[id]*g;
            r[0]+=w;
            r[1]+=w*p;
            r[2]=std::max(r[2],g);
            r[3]+=.5*w*p*g;
            r[4]+=w*p*p;
        });
    }
    return 0;
}
