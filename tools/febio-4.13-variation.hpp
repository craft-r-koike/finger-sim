// Directional derivative of current-area contact on pairs of quad4s.
// Coordinates on both faces are in [0,1]^2. No alternate residual, pressure,
// time increment, gap threshold or friction law is introduced here.
#pragma once
#include <map>
#include <utility>
#ifdef FS_VARIATION_STANDALONE
#include "febio-4.13-section.hpp"
#else
#include "FSSection.hpp"
#endif

namespace FSVariation {
using namespace FSSection;

// Open material edges of an active target patch. At a common edge the
// positions, displacement increments and assembled test functions agree.
// The opposite orientations cancel in the boundary integral.
class Rim {
    using Key=std::pair<int,int>;
    std::map<Key,std::pair<int,int>> first;
    vector<unsigned> mask;
public:
    explicit Rim(int n) : mask(n,0) {}
    void add(int i,const int* p) {
        for (int k=0;k<4;++k) {
            Key pair=std::minmax(p[k],p[(k+1)%4]);
            auto entry=first.emplace(pair,std::make_pair(i,k));
            if (entry.second) mask[i]|=1u<<k;
            else {
                auto prev=entry.first->second;
                mask[prev.first]&=~(1u<<prev.second);
            }
        }
    }
    bool free(int i,int k) const { return mask[i] & (1u<<k); }
};

inline void crossing(const Line& l,V a,V e,vector<double>& cuts) {
    const V r=l.p-a,w=e.cross(l.n),dw=e.cross(l.dn);
    roots(l.h.dot(dw),r.dot(dw)+l.h.dot(w),r.dot(w),[&](double x){
        if (!inside(x)) return;
        const V n=l.n+l.dn*x, z=w+dw*x;
        if (!(z.square()>0)) return;
        split(cuts,(r+l.h*x).cross(n).dot(z)/z.square());
    });
}

// Find y along the ray x(u,v)-g*n(u,v), by inverting the two
// orthogonality equations. Only locally regular, interior hits contribute.
inline bool foot(const Face& f,V y,double& u,double& v) {
    u=v=.5;
    for (int it=0;it<20;++it) {
        const V r=f.pos(u,v)-y, x=f.b+f.d*v, z=f.c+f.d*u;
        const double xx=x.square(),zz=z.square(),xz=x.dot(z)+r.dot(f.d);
        const double det=xx*zz-xz*xz;
        if (!(det>0)) return false;
        const double du=(r.dot(x)*zz-r.dot(z)*xz)/det;
        const double dv=(r.dot(z)*xx-r.dot(x)*xz)/det;
        u-=du; v-=dv;
        if (std::abs(du)+std::abs(dv)<1.e-13)
            return inside(u) && inside(v);
        if (std::abs(u)+std::abs(v)>8.) return false;
    }
    return false;
}

// Change of the projected domain. A target edge y(t)=a+t*e bounds the
// domain on the side (e cross n).delta(x-y-g*n)>0. With X=x-g*n at fixed
// g the line measure divided by the level-set gradient is
// dt / |n.(X_u cross X_v)|. In particular it is finite along either
// coordinate direction. The zero-pressure boundary contributes nothing.
template<class Emit> void boundary(const Face& f,const Targets& group,const Rim& rim,
                                   int order,double radius,const Emit& emit) {
    vector<const Face*> candidates;
    group.candidates(f,radius,candidates);
    vector<double> cuts;
    for (auto t:candidates) for (int k=0;k<4;++k) {
        if (!rim.free(t->id,k)) continue;
        const V a=t->p[k], e=t->p[(k+1)%4]-a;
        cuts={0.,1.};
        f.hit(a,e,[&](double,double,double w,double){split(cuts,w);});
        for (int axis:{0,1}) for (double side:{0.,1.})
            crossing(Line(f,axis,side),a,e,cuts);
        combine(cuts);
        for (size_t i=1;i<cuts.size();++i) gauss(order,cuts[i-1],cuts[i],[&](double z,double dz){
            const V y=a+e*z;
            double u,v;
            if (!foot(f,y,u,v)) return;
            const double r=k==0?z:k==1?1:k==2?1-z:0;
            const double s=k==0?0:k==1?z:k==2?1:1-z;
            const V gu=f.b+f.d*v,gv=f.c+f.d*u,N=gu.cross(gv);
            const double J=N.norm();
            if (!(J>0)) return;
            const V n=N*(1/J),p=f.pos(u,v);
            const double g=n.dot(p-y);
            if (g<=64*std::numeric_limits<double>::epsilon()*(p.norm()+y.norm())
                || g>radius || t->normal(r,s).dot(n)>=0) return;
            const Sample visible=project(f,u,v,candidates,radius);
            if (visible.target!=t->id && visible.gap>g+1.e-10) return;
            const V xu=gu-gu.cross(f.d)*(g/J),xv=gv-f.d.cross(gv)*(g/J);
            const double det=std::abs(n.dot(xu.cross(xv)));
            if (!(det>0)) return;
            Sample q;
            q.target=t->id; q.normal=n; q.u=u; q.v=v; q.gap=g;
            q.r=2*r-1; q.s=2*s-1;
            // The two sweep orders describe the same domain. Integrate
            // the line once, then apply any pair weight to both measures.
            q.weight=dz/det;
            emit(q,e.cross(n));
        });
    }
}

struct Shape {
    double N[4],U[4],Vv[4];
    Shape(double u,double v):
        N{(1-u)*(1-v),u*(1-v),u*v,(1-u)*v},
        U{v-1,1-v,v,-v},Vv{u-1,-u,u,1-u} {}
};

struct State {
    V x,a,b,dx,da,db;
    State(const V* p,const V* prev,const Shape& H) {
        x=a=b=dx=da=db=V{};
        for (int k=0;k<4;++k) {
            const V d=p[k]-prev[k];
            x=x+p[k]*H.N[k]; a=a+p[k]*H.U[k]; b=b+p[k]*H.Vv[k];
            dx=dx+d*H.N[k]; da=da+d*H.U[k]; db=db+d*H.Vv[k];
        }
    }
};

// Derivative of minus the nodal contact force (FEBio stiffness sign).
// For the interior, use the test function of the *moving* opposing
// material point. For the rim use only its unperturbed value. The slip is
// projected after the normal rotation correction as in SlipTangent.
template<class Put> void stiffness(const V* p,const V* prev,double u,double v,double r,double s,
                                    double g,double weight,double kn,double mu,double reg,
                                    V rim,const Put& put) {
    const Shape A(u,v),B(r,s);
    const State f(p,prev,A),t(p+4,prev+4,B);
    const V N=f.a.cross(f.b),m=t.a.cross(t.b);
    const double J=N.norm();
    const V n=N*(1/J);
    const double inv=1/n.dot(m);
    const V gr=t.b.cross(n)*inv,gs=n.cross(t.a)*inv;
    const V c=(f.da.cross(f.b)+f.a.cross(f.db))*(1/J);
    const V diff=f.dx-t.dx-c*g;
    const V slip=diff-n*n.dot(diff);
    const double dh=std::hypot(slip.norm(),reg);
    const V h=slip*(1/dh),direction=n+h*mu;
    const double factor=kn*J*weight;
    const V unit[]={{1,0,0},{0,1,0},{0,0,1}};
    const bool edge=rim.square()>0;
    for (int j=0;j<24;++j) {
        const int l=j/3;
        const V e=unit[j%3],du=l<4?e*A.U[l]:V{},dv=l<4?e*A.Vv[l]:V{};
        const V dN=du.cross(f.b)+f.a.cross(dv);
        const double dJ=n.dot(dN);
        const V dn=(dN-n*dJ)*(1/J);
        const V rel=e*(l<4?A.N[l]:-B.N[l-4]);
        const V ray=rel-dn*g;
        double dr=0,ds=0;
        V dforce;
        if (edge) dforce=direction*(factor*g*rim.dot(ray));
        else {
            const double dg=m.dot(ray)*inv;
            dr=gr.dot(ray); ds=gs.dot(ray);
            const V dc=(du.cross(f.b+f.db)+(f.a+f.da).cross(dv)-c*dJ)*(1/J);
            const V dd=rel-t.da*dr-t.db*ds-c*dg-dc*g;
            const V dw=dd-dn*n.dot(diff)-n*(dn.dot(diff)+n.dot(dd));
            const V dhat=(dw-h*h.dot(dw))*(1/dh);
            dforce=(direction*(dg+g*dJ/J)+(dn+dhat*mu)*g)*factor;
        }
        for (int k=0;k<4;++k) {
            put(k,j,dforce*A.N[k]);
            put(k+4,j,dforce*(-B.N[k])-direction*(factor*g*(B.U[k]*dr+B.Vv[k]*ds)));
        }
    }
}
} // namespace FSVariation
