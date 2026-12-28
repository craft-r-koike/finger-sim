// Additional outer splits where a contact contour turns inside a quad4.
// The equations, projection, search radius and area measure are unchanged.
#pragma once
#ifdef FS_TURNS_STANDALONE
#include "febio-4.13-section.hpp"
#else
#include "FSSection.hpp"
#endif

namespace FSTurns {
using namespace FSSection;
struct Polynomial {
    double c[5]{};
    double value(int n,double x) const {
        double v=c[n];
        while (n>0) v=v*x+c[--n];
        return v;
    }
    // Separate roots on monotone intervals. The square-root endpoints of
    // interest change the sign of the discriminant. A stationary zero is
    // harmless as an extra split.
    int zeros(int n,double* result) const {
        while (n>0 && c[n]==0) --n;
        if (n==0) return 0;
        if (n==1) {
            result[0]=-c[0]/c[1];
            return inside(result[0]) ? 1:0;
        }
        Polynomial deriv;
        double magnitude=std::abs(c[0]),cuts[6]={};
        for (int i=1;i<=n;++i) {
            magnitude+=std::abs(c[i]);
            deriv.c[i-1]=i*c[i];
        }
        const int m=deriv.zeros(n-1,cuts+1)+1;
        cuts[m]=1;
        int count=0;
        double fa=value(n,0);
        for (int i=1;i<=m && count<n;++i) {
            double a=cuts[i-1],b=cuts[i];
            const double fb=value(n,b);
            if ((fa<0 && fb>0) || (fa>0 && fb<0)) {
                for (int k=0;k<52;++k) {
                    const double mid=(a+b)*.5,v=value(n,mid);
                    if (v==0) { a=b=mid; break; }
                    if ((v<0)==(fa<0)) a=mid; else b=mid;
                }
                result[count++]=(a+b)*.5;
            } else if (i<m && std::abs(fb)<=16*std::numeric_limits<double>::epsilon()*magnitude)
                result[count++]=b;
            fa=fb;
        }
        return count;
    }
};

// The inner variable z solves A z^2+B z+C=0. Each coefficient has
// degree at most two in the outer variable y (A at most one). A turn
// requires a repeated root z in [0,1]. The Bernstein range of 2Az+B
// first rules out strictly monotone functions on the entire square.
template<class Emit> inline void turns(const Polynomial& A,const Polynomial& B,const Polynomial& C,
                                       const Emit& emit) {
    if (A.c[0]==0 && A.c[1]==0) return;
    const double B0=B.c[0],B1=B0+.5*B.c[1],B2=B0+B.c[1]+B.c[2];
    const double D0=B0+2*A.c[0],D1=B1+2*A.c[0]+A.c[1],D2=B2+2*(A.c[0]+A.c[1]);
    if (std::min({B0,B1,B2,D0,D1,D2})>0 || std::max({B0,B1,B2,D0,D1,D2})<0) return;
    Polynomial disc;
    for (int i=0;i<3;++i) for (int j=0;j<3;++j)
        disc.c[i+j]+=B.c[i]*B.c[j]-4*A.c[i]*C.c[j];
    double ys[4];
    const int n=disc.zeros(4,ys);
    for (int j=0;j<n;++j) {
        const double y=ys[j],a=A.value(1,y);
        if (a==0 || !inside(y)) continue;
        const double z=-.5*B.value(2,y)/a;
        if (inside(z)) emit(y,z);
    }
}

inline void critical(const Face& f,const Face& t,int axis,double radius,vector<double>& xs) {
    const V h=axis==0?f.b:f.c, k=axis==0?f.c:f.b, d=f.d;
    const V n=f.b.cross(f.c),nu=f.b.cross(d),nv=d.cross(f.c);
    const V nz=axis==0?nu:nv,ny=axis==0?nv:nu;
    // Coplanarity of an edge and the primary normal ray.
    for (int j=0;j<t.nodes;++j) {
        const V a=t.p[j],b=t.p[(j+1)%t.nodes]-a,r=f.a-a;
        const V w=b.cross(n),wz=b.cross(nz),wy=b.cross(ny);
        const Polynomial A{{h.dot(wz),d.dot(wz)}};
        const Polynomial B{{h.dot(w)+r.dot(wz),h.dot(wy)+d.dot(w)+k.dot(wz),d.dot(wy)}};
        const Polynomial C{{r.dot(w),k.dot(w)+r.dot(wy),k.dot(wy)}};
        turns(A,B,C,[&](double y,double z){
            const V N=n+nz*z+ny*y,q=b.cross(N),s=r+k*y+(h+d*y)*z;
            const double det=q.square();
            if (!(det>0) || !inside(s.cross(N).dot(q)/det)) return;
            const double g=b.cross(s).dot(q)/det*N.norm();
            if (g>=-1.e-10 && g<=radius+1.e-10) split(xs,y);
        });
    }
    // Intersection with the secondary face, now solving for its first
    // natural coordinate. A repeated root marks a zero-gap turn.
    if (t.nodes==3) return;
    const V a=t.a-f.a,w=t.c.cross(h),v=t.d.cross(h),wy=t.c.cross(d),vy=t.d.cross(d);
    const Polynomial A{{t.b.dot(v),t.b.dot(vy)}};
    const Polynomial B{{t.b.dot(w)+a.dot(v),t.b.dot(wy)+a.dot(vy)-k.dot(v),-k.dot(vy)}};
    const Polynomial C{{a.dot(w),a.dot(wy)-k.dot(w),-k.dot(wy)}};
    turns(A,B,C,[&](double y,double r){
        const V l=a-k*y+t.b*r,m=t.c+t.d*r,dir=h+d*y,e=m.cross(dir);
        if (!(e.square()>0) || !(dir.square()>0)) return;
        const double s=-l.cross(dir).dot(e)/e.square();
        if (inside(s) && inside((l+m*s).dot(dir)/dir.square())) split(xs,y);
    });
}

// A pair of inner roots can appear with separation proportional to
// sqrt(|y-y*|). Map y=y* +/- L*t^2 on intervals adjacent to y*.
template<class F> void outerRule(int order,double a,double b,bool left,bool right,const F& sample) {
    if (!left && !right) { gauss(order,a,b,sample); return; }
    const double length=(b-a)*(left && right ? .5:1.);
    gauss(order,0,1,[&](double t,double dt){
        if (left) sample(a+length*t*t,2*length*t*dt);
        if (right) sample(b-length*t*t,2*length*t*dt);
    });
}

template<class Emit> void integrate(const Face& f,const Targets& targets,int order,double radius,const Emit& emit) {
    vector<const Face*> candidates;
    targets.candidates(f,radius,candidates);
    if (candidates.empty() || !(order==2 || order==4 || order==8)) return;
    vector<double> outer[2],special[2],cuts;
    for (auto& x:outer) x={0.,.5,1.};
    for (auto t:candidates) {
        corners(f,*t,radius,outer);
        for (int axis:{0,1}) {
            for (double s:{0.,.5,1.}) Line(f,1-axis,s).events(*t,radius,outer[axis]);
            critical(f,*t,axis,radius,special[axis]);
        }
    }
    for (int axis:{0,1}) {
        auto& x=outer[axis];
        auto& tangent=special[axis];
        x.insert(x.end(),tangent.begin(),tangent.end());
        combine(x);
        auto turn=[&](double q){
            for(double v:tangent) if (std::abs(q-v)<=tol) return true;
            return false;
        };
        for (size_t j=1;j<x.size();++j)
            outerRule(order,x[j-1],x[j],turn(x[j-1]),turn(x[j]),[&](double y,double wy){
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
} // namespace FSTurns
