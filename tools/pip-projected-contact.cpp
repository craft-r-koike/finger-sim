// Displacement and a continuous Q1 multiplier. The applied traction is the
// positive part of (lambda + c*g) at each integration point, not a nodal clamp.
// lambda is signed. The projection residual integrates (lambda - pressure).
#include "pip-signed-gap.hpp"

namespace {
using namespace FSSection;

double value(const double* a, int degree, double x) {
    double y = a[degree];
    for (int i = degree - 1; i >= 0; --i) y = y*x+a[i];
    return y;
}

// Subdivide the interval into monotone pieces using roots of the derivative.
// Tangencies need not change an active interval. A repeated root of the
// squared equation is covered separately by the original gap/linear splits.
void sign_changes(const double* a, int degree, vector<double>& breaks) {
    while (degree > 0 && a[degree] == 0.) --degree;
    if (degree == 0) return;
    if (degree <= 2) {
        roots(degree==1 ? 0.:a[2],a[1],a[0],[&](double z){split(breaks,z);});
        return;
    }
    double derivative[4];
    for (int i=0;i<degree;i++) derivative[i]=(i+1)*a[i+1];
    vector<double> limits{0.,1.};
    sign_changes(derivative,degree-1,limits);
    combine(limits);
    for (size_t i=1; i<limits.size(); i++) {
        double l=limits[i-1],r=limits[i],fl=value(a,degree,l),fr=value(a,degree,r);
        if (fl==0.) split(breaks,l);
        if (fr==0.) split(breaks,r);
        if ((fl<0)==(fr<0) || fl==0. || fr==0.) continue;
        for (int j=0;j<46;j++) {
            double m=(l+r)/2;
            if ((fl<0)==(value(a,degree,m)<0)) l=m;
            else r=m;
        }
        split(breaks,(l+r)*0.5);
    }
}

struct Boundary {
    // Length units. The multiplier field along one isoparametric line is affine.
    double a[4];
    double at(double u,double v) const {
        return (a[0]*(1-u)+a[1]*u)*(1-v)+(a[3]*(1-u)+a[2]*u)*v;
    }
    void operator()(const Line& path,const Face& tri,int axis,double fixed,vector<double>& cuts) const {
        const double l0=axis==0?at(0,fixed):at(fixed,0);
        const double l1=(axis==0?at(1,fixed):at(fixed,1))-l0;
        if (l0==0. && l1==0.) return;
        if (l1!=0.) split(cuts,-l0/l1);
        V m=tri.normal(0,0);
        const double n0=path.n.dot(m), n1=path.dn.dot(m);
        if (n0>=0. && n0+n1>=0.) return;
        const double g0=(path.p-tri.a).dot(m),g1=path.h.dot(m);
        // |distance to the plane| bounds the normal-ray gap from below.
        if ((g0>0)==(g0+g1>0) &&
            std::min(std::abs(g0),std::abs(g0+g1)) > m.norm()*std::max(std::abs(l0),std::abs(l0+l1))) return;
        // The zero is lambda/c * (C dot m) + (x-a) dot m * |C| = 0.
        // The other sign may add extra splits. No root is itself used to
        // select a pressure or a triangle: both are tested at each sample.
        const double A[3]={l0*n0,l1*n0+l0*n1,l1*n1};
        const double B[3]={g0*g0,2*g0*g1,g1*g1};
        const double C[3]={path.n.square(),2*path.n.dot(path.dn),path.dn.square()};
        double p[5]={};
        for (int i=0;i<3;i++) for (int j=0;j<3;j++) p[i+j]+=A[i]*A[j]-B[i]*C[j];
        sign_changes(p,4,cuts);
    }
};

void projected(const Face& f, const Sample& s,const vector<Face>& triangles,const double* lambda,
               double c,bool lump,double* out,double* tangent) {
    const double u=s.u,v=s.v,g=s.gap;
    const double N[4]={(1-u)*(1-v),u*(1-v),u*v,(1-u)*v};
    const double du[4]={v-1,1-v,v,-v},dv[4]={u-1,-u,u,1-u};
    const V xu=f.b+f.d*v,xv=f.c+f.d*u,C=xu.cross(xv);
    const V axes[3]={{1,0,0},{0,1,0},{0,0,1}};
    const V n=s.normal;
    const double J=C.norm(),da=J*s.weight;
    double q=0.;
    for (int a=0;a<4;a++) q+=N[a]*lambda[a];
    const double p=s.target>=0?std::max(0.,q+c*g):0.;
    const bool active=p>0;
    if (active) {
        out[0]+=da;
        out[1]+=da*p;
        out[2]=std::max(out[2],g);
        out[3]+=da*p*p;
        out[4]+=da*p*std::abs(g);
        if (g<0) out[5]+=da*p;
        out[6]=std::max(out[6],p);
        out[7]=std::max(out[7],-g);
        out[28]+=da*g*p;
        out[29]+=da*q*p;
    }
    out[30]+=da*q*q;
    out[31]+=da*q;
    for (int a=0;a<4;a++) {
        const double w=da*N[a];
        out[8+a]+=w;
        out[12+a]+=w*((lump?lambda[a]:q)-p);
        for (int j=0;j<3;j++) out[16+3*a+j]+=w*p*n.at(j);
    }
    if (!tangent) return;
    V h{};
    if (active) {
        V m=triangles[s.target].normal(0,0);
        h=m*(1/m.dot(n));
    }
    for (int b=0;b<4;b++) for (int j=0;j<3;j++) {
        const V dC=axes[j].cross(xv)*du[b]+xu.cross(axes[j])*dv[b];
        const double dp=active?c*(h.at(j)*N[b]-g*(h-n).dot(dC)/J):0.;
        for (int a=0;a<4;a++) {
            auto* d=tangent+(4*a+b)*16;
            const double w=s.weight*N[a];
            if (active) {
                for (int i=0;i<3;i++) d[3*i+j]+=w*(p*dC.at(i)+dp*C.at(i));
                d[9+j]+=w*N[b]*C.at(j);
            }
            d[12+j]+=w*(((lump?lambda[a]:q)-p)*n.dot(dC)-dp*J);
            if (j==0) d[15]+=w*J*((lump?double(a==b):N[b])-(active?N[b]:0.));
        }
    }
}
} // namespace

// c is in MPa/mm. The same degree and orientation are used on all surfaces.
extern "C" void patch_projected(int count,const int* nodes,const double* x,
                                int nt,const double* tri,int order,double radius,
                                const double* p,double c,int lump,double* out,double* K) {
    using namespace FSSection;
    vector<Face> targets;
    targets.reserve(nt);
    for (int i=0;i<nt;i++,tri+=9) {
        V v[3]={read3(tri),read3(tri+3),read3(tri+6)};
        targets.emplace_back(i,v,3);
    }
    Targets tree(targets);
    for (int i=0;i<count;i++,nodes+=4,out+=32) {
        V v[4]; double q[4]; Boundary extra;
        double reach=0.;
        for (int a=0;a<4;a++) {
            v[a]=read3(x+3*nodes[a]);
            q[a]=p[nodes[a]];
            extra.a[a]=q[a]/c;
            reach=std::max(reach,extra.a[a]);
        }
        Face face(i,v,4);
        vector<const Face*> candidates;
        tree.candidates(face,radius,candidates);
        // A hit on the open side cannot carry traction farther than max(lambda)/c.
        if (reach>0.) {
            V r[4]={v[3],v[2],v[1],v[0]};
            tree.candidates(Face(i,r,4),std::min(radius,reach+1.e-10),candidates);
        }
        auto add=[&](const Sample& s){
            projected(face,s,targets,q,c,lump!=0,out,K?K+256*i:nullptr);
        };
        if (!candidates.empty()) {
            both_sides(face,candidates,tree,order,radius,add,extra,0.);
        }
        else {
            // Even a completely separated face contributes to the multiplier mass matrix.
            gauss(order,0,1,[&](double u,double wu){
                gauss(order,0,1,[&](double w,double wv){
                    Sample s;
                    s.u=u; s.v=w; s.weight=wu*wv;
                    V C=face.normal(u,w);
                    s.normal=C*(1/C.norm());
                    s.gap=-radius;
                    add(s);
                });
            });
        }
    }
}
