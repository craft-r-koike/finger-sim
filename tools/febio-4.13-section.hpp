// Stateless contact on a primary quad4. Coordinates on [0,1]^2.
// The integration domains are rebuilt for every configuration. Neither
// pressures nor history variables are interpolated between quadrature points.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace FSSection {
using std::vector;

struct V {
    double x, y, z;
    V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
    V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    V operator*(double s) const { return {x*s,y*s,z*s}; }
    double dot(V b) const { return x*b.x+y*b.y+z*b.z; }
    V cross(V b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    double square() const { return dot(*this); }
    double norm() const { return std::sqrt(square()); }
    V lo(V b) const { return {std::min(x,b.x),std::min(y,b.y),std::min(z,b.z)}; }
    V hi(V b) const { return {std::max(x,b.x),std::max(y,b.y),std::max(z,b.z)}; }
    bool outside(V b) const { return x>b.x || y>b.y || z>b.z; }
    double at(int j) const { return j==0 ? x : j==1 ? y : z; }
};

constexpr double tol = 2.e-11; // natural coordinates only; not a pressure threshold
inline bool inside(double u) { return u>=-tol && u<=1+tol; }
inline void split(vector<double>& x, double u) {
    if (u>tol && u<1-tol) x.push_back(u);
}
inline void combine(vector<double>& x) {
    std::sort(x.begin(),x.end());
    x.erase(std::unique(x.begin(),x.end(),[](double a, double b){return b-a<tol;}),x.end());
}

// Stable real roots of A u^2 + B u + C. Ignore identically zero polynomials
// (a line lying on a face or edge); the transverse direction is also swept.
template<class Emit> inline void roots(double A,double B,double C,const Emit& emit) {
    if (A==0) {
        if (B!=0) emit(-C/B);
        return;
    }
    const double disc=B*B-4*A*C;
    if (disc<0) return;
    const double s=-0.5*(B+std::copysign(std::sqrt(disc),B));
    if (s==0) emit(0.);
    else {
        emit(s/A);
        if (disc>0) emit(C/s);
    }
}

struct Face {
    int id, nodes;
    V p[4],a,b,c,d,lower,upper;
    Face(int id_,const V* pts,int size):id(id_),nodes(size) {
        a=lower=upper=pts[0];
        for (int i=0;i<size;++i) {
            p[i]=pts[i];
            lower=lower.lo(p[i]);
            upper=upper.hi(p[i]);
        }
        if (size==3) p[3]=p[2];
        b=p[1]-a;
        c=p[size-1]-a;
        d=size==4 ? p[2]-a-b-c : V{};
    }
    V pos(double u,double v) const { return a+b*u+(c+d*u)*v; }
    V normal(double u,double v) const { return (b+d*v).cross(c+d*u); }

    // Intersection with a straight line r + t h. The sign of the
    // derivative of this quadratic is the orientation of the target.
    template<class Emit> void hit(V r,V h,const Emit& emit) const {
        const V w=a-r, a0=c.cross(h),a1=d.cross(h);
        const double A=b.dot(a1), B=b.dot(a0)+w.dot(a1), C=w.dot(a0);
        roots(A,B,C,[&](double u) {
            if (!inside(u)) return;
            const V l=w+b*u, m=c+d*u, e=m.cross(h);
            if (e.square()==0) return;
            const double v=-l.cross(h).dot(e)/e.square();
            if (inside(v) && (nodes==4 || u+v<=1+tol))
                emit(u,v,(l+m*v).dot(h)/h.square(),2*A*u+B);
        });
    }
};

struct Box {
    V low,high;
    void include(const Face& f) { low=low.lo(f.lower); high=high.hi(f.upper); }
    bool excludes(const V& a,const V& b) const { return low.outside(b) || a.outside(high); }
};

class Targets {
    struct Node { Box box; int first,end,l=-1,r=-1; };
    vector<Node> tree;
    vector<const Face*> faces;
    int make(int first,int end) {
        const int idx=int(tree.size());
        Box box{faces[first]->lower,faces[first]->upper};
        for (int i=first+1;i<end;++i) box.include(*faces[i]);
        tree.push_back(Node{box,first,end});
        if (end-first>8) {
            const V span=box.high-box.low;
            int j=span.x>span.y ? 0 : 1;
            if (span.z>span.at(j)) j=2;
            int mid=(first+end)/2;
            std::nth_element(faces.begin()+first,faces.begin()+mid,faces.begin()+end,[&](const Face* x,const Face* y) {
                return (x->lower+x->upper).at(j)<(y->lower+y->upper).at(j);
            });
            int left=make(first,mid),right=make(mid,end);
            tree[idx].l=left;
            tree[idx].r=right;
        }
        return idx;
    }
    template<class Emit> void visit(int i, const Box& b,const Emit& emit) const {
        const Node& n=tree[i];
        if (b.excludes(n.box.low,n.box.high)) return;
        if (n.l<0) {
            for (int k=n.first;k<n.end;++k)
                if (!b.excludes(faces[k]->lower,faces[k]->upper)) emit(*faces[k]);
        } else {
            visit(n.l,b,emit);
            visit(n.r,b,emit);
        }
    }
public:
    explicit Targets(const vector<Face>& t) {
        for (const auto& f:t) faces.push_back(&f);
        if (!faces.empty()) make(0,int(faces.size()));
    }
    // The unnormalised normal is affine on a quad4. The swept positions
    // are inside the hull of the corners translated by the four extremes.
    void candidates(const Face& f, double radius, vector<const Face*>& out) const {
        if (tree.empty()) return;
        V m[4]={f.normal(0,0),f.normal(1,0),f.normal(1,1),f.normal(0,1)};
        V e=(m[0]+m[2])*0.5;
        double lower=e.norm();
        if (!(lower>0)) return;
        e=e*(1/lower);
        for (auto a:m) lower=std::min(lower,e.dot(a));
        V pad{radius,radius,radius};
        Box box{f.lower-pad,f.upper+pad};
        if (lower>0) {
            V lo{}, hi{};
            for (auto a:m) { lo=lo.lo(a); hi=hi.hi(a); }
            const V roundoff{1.e-9,1.e-9,1.e-9};
            box.low=f.lower-hi*(radius/lower)-roundoff;
            box.high=f.upper-lo*(radius/lower)+roundoff;
        }
        visit(0,box,[&](const Face& t) {
            // Reject strictly separated pairs along all possible normals.
            for (V n:m) {
                double y=-std::numeric_limits<double>::infinity();
                for (V p:f.p) y=std::max(y,n.dot(p));
                for (int k=0;k<t.nodes;++k)
                    if (y>=n.dot(t.p[k])-1.e-11) {
                        out.push_back(&t);
                        return;
                    }
            }
        });
        std::sort(out.begin(),out.end(),[](const Face* a,const Face* b){return a->id<b->id;});
    }
};

struct Line {
    V p,h,n,dn;
    // Primary isoparametric segment and its affine outward normal.
    Line(const Face& f,int axis,double fixed) {
        p=axis==0 ? f.pos(0,fixed) : f.pos(fixed,0);
        h=(axis==0 ? f.b : f.c)+f.d*fixed;
        n=axis==0 ? f.normal(0,fixed) : f.normal(fixed,0);
        dn=(axis==0 ? f.normal(1,fixed) : f.normal(fixed,1))-n;
    }
    void events(const Face& t,double radius,vector<double>& cuts) const {
        // Zero gap on the interior of the opposing face.
        t.hit(p,h,[&](double,double,double x,double){ split(cuts,x); });
        // A projection changes target across an edge. Coplanarity of the
        // primary normal ray with an edge is also a scalar quadratic.
        for (int k=0;k<t.nodes;++k) {
            V a=t.p[k],b=t.p[(k+1)%t.nodes]-a,r=p-a;
            V w=b.cross(n),dw=b.cross(dn);
            roots(h.dot(dw),r.dot(dw)+h.dot(w),r.dot(w),[&](double x){
                if (!inside(x)) return;
                V l=n+dn*x,m=r+h*x,cross=w+dw*x;
                double det=cross.square();
                if (det==0 || !inside(m.cross(l).dot(cross)/det)) return;
                double range=b.cross(m).dot(cross)/det*l.norm();
                if (range>=-1.e-10 && range<=radius+1.e-10) split(cuts,x);
            });
        }
    }
};

// Additional outer splits at projected vertices and crossings of a
// secondary edge with the primary. A failed Newton step can only discard
// a proposed split. Every integration point still needs an actual hit.
inline void corners(const Face& f,const Face& t,double radius,vector<double> (&xs)[2]) {
    auto add=[&](double u,double v){ split(xs[0],v); split(xs[1],u); };
    for (int i=0;i<t.nodes;++i) {
        V a=t.p[i],edge=t.p[(i+1)%t.nodes]-a;
        f.hit(a,edge,[&](double u,double v,double s,double){ if (inside(s)) add(u,v); });
        double u=.5,v=.5;
        for (int iter=0;iter<12;++iter) {
            V r=f.pos(u,v)-a, x=f.b+f.d*v,y=f.c+f.d*u;
            double ab=x.dot(y)+r.dot(f.d), aa=x.square(),bb=y.square(),det=aa*bb-ab*ab;
            if (!(det>0)) break;
            double du=(r.dot(x)*bb-r.dot(y)*ab)/det;
            double dv=(r.dot(y)*aa-r.dot(x)*ab)/det;
            u-=du;v-=dv;
            if (std::abs(du)+std::abs(dv)<1.e-12) {
                if (inside(u) && inside(v) && r.dot(x.cross(y))>=-1.e-12 && r.norm()<=radius+1.e-10) add(u,v);
                break;
            }
            if (std::abs(u) + std::abs(v)>8.) break;
        }
    }
}

struct Sample {
    int target=-1;
    double u=0,v=0,weight=0,r=0,s=0,gap=0;
    V normal{};
};

inline Sample project(const Face& f,double u,double v,const vector<const Face*>& candidates,double radius) {
    Sample hit;
    hit.u=u;hit.v=v;
    const auto p=f.pos(u,v),m=f.normal(u,v);
    const double j=m.norm();
    if (!(j>0)) return hit;
    const auto n=m*(1/j);
    hit.normal=n;
    const auto q=p-n*radius;
    const V pad{1.e-9,1.e-9,1.e-9};
    const Box ray{p.lo(q)-pad,p.hi(q)+pad};
    for (auto t:candidates) {
        if (ray.excludes(t->lower,t->upper)) continue;
        t->hit(p,n,[&](double r,double s,double l,double side){
            // Outward primary normal, opposite secondary normal.
            if (side>=0 || -l<=hit.gap || -l>radius) return;
            // Same roundoff guard as R5, with no positive load floor.
            if (-l<=64*std::numeric_limits<double>::epsilon()*(p.norm()+t->pos(r,s).norm())) return;
            hit.target=t->id;
            hit.r=t->nodes==3 ? r : 2*r-1;
            hit.s=t->nodes==3 ? s : 2*s-1;
            hit.gap=-l;
        });
    }
    return hit;
}

template<class F> inline void gauss(int order,double a,double b,const F& sample) {
    // Positive abscissae on [-1,1], with their mirrored partners.
    static constexpr double x[]={
        0.577350269189625765,
        0.339981043584856265,0.861136311594052575,
        0.183434642495649805,0.525532409916328986,0.796666477413626740,0.960289856497536232
    };
    static constexpr double w[]={
        1.,
        0.652145154862546143,0.347854845137453857,
        0.362683783378361983,0.313706645877887287,0.222381034453374471,0.101228536290376259
    };
    double mid=.5*(a+b),half=.5*(b-a);
    for(int j=order/2-1;j<order-1;++j) {
        sample(mid-half*x[j],w[j]*half);
        sample(mid+half*x[j],w[j]*half);
    }
}

template<class Emit> void integrate(const Face& f,const Targets& targets,int order,double radius,const Emit& emit) {
    vector<const Face*> candidates;
    targets.candidates(f,radius,candidates);
    if (candidates.empty() || !(order==2 || order==4 || order==8)) return;
    vector<double> outer[2],cuts;
    for (auto& x:outer) x={0.,.5,1.};
    for (auto t:candidates) {
        corners(f,*t,radius,outer);
        for (int axis:{0,1})
            for (double s:{0.,.5,1.}) Line(f,1-axis,s).events(*t,radius,outer[axis]);
    }
    // Average two order-reversed integrations. This makes the rule
    // invariant under 90 degree relabelling of a primary quad.
    for (int axis:{0,1}) {
        auto& x=outer[axis];
        combine(x);
        for (size_t j=1;j<x.size();++j)
            gauss(order,x[j-1],x[j],[&](double y,double wy){
                const Line path(f,axis,y);
                cuts={0.,1.};
                for (auto t:candidates) path.events(*t,radius,cuts);
                combine(cuts);
                for (size_t k=1;k<cuts.size();++k)
                    gauss(order,cuts[k-1],cuts[k],[&](double z,double wz) {
                        Sample p=project(f,axis==0?z:y,axis==0?y:z,candidates,radius);
                        if (p.target>=0) {
                            p.weight=0.5*wy*wz;
                            emit(p);
                        }
                    });
            });
    }
}
} // namespace FSSection
