// Frictionless incomplete Nitsche contact on a deformable HEX8 surface.
// The signed Cauchy normal traction is evaluated inside the residual.
// Rigid triangles and surface partitioning are shared with the other controls.
#include "pip-signed-gap.hpp"

namespace {
using namespace FSSection;

struct Law {
    double mu,lambda,ksi,scale,k;
    V a;
};

struct Kinematics {
    const Face& face;
    const Face& inner;
    V du(double v) const { return face.b+face.d*v; }
    V dv(double u) const { return face.c+face.d*u; }
    V dw(double u,double v) const { return face.pos(u,v)-inner.pos(u,v); }
    double det(double u,double v) const { return face.normal(u,v).dot(dw(u,v)); }
};

// Components of the fibre, and the reference cofactor along w.
struct Reference {
    V H;
    double D,R,S,T;
    Reference(const Kinematics& ref,double u,double v,V axis) {
        const V U=ref.du(v),V0=ref.dv(u),W=ref.dw(u,v);
        H=U.cross(V0);
        D=H.dot(W);
        R=V0.cross(W).dot(axis)/D;
        S=W.cross(U).dot(axis)/D;
        T=H.dot(axis)/D;
    }
};

struct Surface {
    const Law& law;
    Reference ref;
    V xu,xv,w,C,f;
    double J,jac,t,B,dq;
    Surface(const Law& material,const Kinematics& base,const Kinematics& now,double u,double v)
        : law(material),ref(base,u,v,law.a) {
        xu=now.du(v); xv=now.dv(u); w=now.dw(u,v); C=xu.cross(xv);
        jac=C.norm();
        J=C.dot(w)/ref.D;
        f=xu*ref.R+xv*ref.S+w*ref.T;
        const double h=std::max(f.square()-1.,0.),q=h*h*h;
        const double expq=std::exp(q);
        // F^T n = H J / |C|. Use the same fibre potential as in the volume residual.
        const double factor=(J/jac)*(J/jac);
        const double normal=ref.H.dot(law.a);
        const double fiber=2*law.ksi*normal*normal*expq*factor;
        B=law.mu*ref.H.square()*factor+fiber*h*h;
        dq=fiber*h*(2.+3.*q);
        t=-(B-law.mu+law.lambda*std::log(J))/J;
    }
    bool good() const {
        return J>0. && ref.D>0. && jac>0. && std::isfinite(t) && std::isfinite(dq);
    }
    // Variation at fixed natural coordinates, including both changes of normal.
    double dt(V da,V db,V dc,V dC) const {
        const double logJ=(dC.dot(w)+C.dot(dc))/(J*ref.D);
        const double logA=C.dot(dC)/C.square();
        const V df=da*ref.R+db*ref.S+dc*ref.T;
        return -(2*B*(logJ-logA)+law.lambda*logJ+2*dq*f.dot(df))/J-t*logJ;
    }
};

// Lower bound on J on the exposed face. Each oriented determinant is
// biquadratic. A nonpositive reference coefficient disables pruning.
double lower_J(const Kinematics& ref,const Kinematics& now) {
    double ratio=std::numeric_limits<double>::infinity();
    double b[2][3][3];
    for(int k=0;k<2;++k) {
        const auto& g=k?now:ref;
        for(int j=0;j<3;++j)for(int i=0;i<3;++i)b[k][i][j]=g.det(.5*i,.5*j);
        for(int j=0;j<3;++j)b[k][1][j]=2*b[k][1][j]-.5*(b[k][0][j]+b[k][2][j]);
        for(int i=0;i<3;++i)b[k][i][1]=2*b[k][i][1]-.5*(b[k][i][0]+b[k][i][2]);
    }
    for(int j=0;j<3;++j)for(int i=0;i<3;++i){
        if(!(b[0][i][j]>0))return 0.;
        ratio=std::min(ratio,b[1][i][j]/b[0][i][j]);
    }
    return ratio;
}

struct Boundary {
    const Kinematics& ref;
    const Kinematics& now;
    const Law& law;
    int samples;
    double reach;
    // Additional cuts for [t + k g]_+. Stress is not polynomial. Search
    // for changes of sign on a sampled line, then bracket each crossing.
    void operator()(const Line& line,const Face& target,int axis,double y,vector<double>& cuts) const {
        if(!law.scale)return;
        const V m=target.normal(0,0);
        const double dot=line.n.dot(m), dd=line.dn.dot(m);
        if(dot>=0.&&dot+dd>=0.)return;
        const double h=(line.p-target.a).dot(m),dh=line.h.dot(m);
        if(std::min(h,h+dh)>reach*m.norm())return;
        // Multiply by -C·m. At fixed u or v this denominator is affine.
        auto value=[&](double x) {
            Surface skin(law,ref,now,axis==0?x:y,axis==0?y:x);
            return -law.scale*skin.t*(dot+x*dd)-law.k*(h+x*dh)*skin.jac;
        };
        double l=0.,fl=value(l);
        for(int i=1;i<=samples;++i) {
            const double r=double(i)/samples,fr=value(r);
            if(fl==0.)split(cuts,l);
            if(fr==0.)split(cuts,r);
            if((fl<0.)!=(fr<0.) && fl!=0. && fr!=0.) {
                double a=l,b=r;
                for(int j=0;j<38;++j) {
                    double x=(a+b)*.5;
                    if((value(x)<0.)==(fl<0.))a=x;
                    else b=x;
                }
                split(cuts,(a+b)*.5);
            }
            l=r;fl=fr;
        }
    }
};

bool integrate_point(const Kinematics& ref,const Kinematics& now,const Law& law,
                     const Sample& p,const vector<Face>& targets,const int* nodes,
                     const int* entries,double* forces,double* tangent,double* metrics) {
    if(p.target<0)return true;
    const double u=p.u,v=p.v,g=p.gap;
    Surface skin(law,ref,now,u,v);
    if(!skin.good())return false;
    const double N[4]={(1-u)*(1-v),u*(1-v),u*v,(1-u)*v};
    const double U[4]={v-1,1-v,v,-v},V0[4]={u-1,-u,u,1-u};
    const V C=skin.C, n=p.normal;
    const double pressure=std::max(0.,skin.t*law.scale+law.k*g),da=p.weight*skin.jac;
    metrics[2]=std::max(metrics[2],g);
    if(!pressure) {
        if(g>0.)metrics[11]+=da;
        return true;
    }
    const double load=pressure*da;
    metrics[0]+=da;
    metrics[1]+=load;
    metrics[3]+=g*load;
    metrics[4]+=pressure*load;
    metrics[5]+=std::abs(g)*load;
    if(g<0.)metrics[6]+=load;
    metrics[7]=std::max(metrics[7],-g);
    metrics[8]+=da*skin.t;
    metrics[9]+=da*(pressure-skin.t)*(pressure-skin.t);
    metrics[10]=std::max(metrics[10],pressure);
    for(int a=0;a<4;++a)for(int j=0;j<3;++j)
        forces[nodes[a]*3+j]+=N[a]*load*n.at(j);
    if(!tangent)return true;
    V m=targets[p.target].normal(0,0);
    const V h=m*(1./m.dot(n));
    const V unit[3]={{1,0,0},{0,1,0},{0,0,1}};
    for(int b=0;b<8;++b)for(int j=0;j<3;++j) {
        const V dx=unit[j];
        const V da0=dx*(b<4?U[b]:0.),db0=dx*(b<4?V0[b]:0.);
        const V dc0=dx*(b<4?N[b]:-N[b-4]);
        const V dC=da0.cross(skin.xv)+skin.xu.cross(db0);
        const double dt=skin.dt(da0,db0,dc0,dC);
        const double dg=b<4?h.at(j)*N[b]-g*(h-n).dot(dC)/skin.jac:0.;
        const V df=dC*pressure+C*(law.scale*dt+law.k*dg);
        for(int a=0;a<4;++a){
            int pos=entries[a*8+b];
            if(pos<0)continue;
            for(int k=0;k<3;++k)tangent[pos*9+k*3+j]+=p.weight*N[a]*df.at(k);
        }
    }
    return true;
}
}

extern "C" int patch_trace(int count,const int* nodes,const double* X,const double* x,
                           const int* entries,int ntri,const double* triangles,int order,
                           double radius,const double* coeff,const double* axis,
                           double mu,double lambda,double ksi,double scale,int segments,int prune,
                           double* forces,double* tangent,double* metrics) {
    using namespace FSSection;
    if(segments<1||!(order==2||order==4||order==8))return 2;
    vector<Face> targets;
    targets.reserve(ntri);
    for(int i=0;i<ntri;++i,triangles+=9){
        const V t[3]={read3(triangles),read3(triangles+3),read3(triangles+6)};
        targets.emplace_back(i,t,3);
    }
    Targets tree(targets);
    for(int i=0;i<count;++i,nodes+=8,entries+=64,axis+=3,metrics+=12) {
        V a[8],b[8];
        for(int j=0;j<8;++j){a[j]=read3(X+3*nodes[j]);b[j]=read3(x+3*nodes[j]);}
        const Face top(i,a,4),base(i,a+4,4),face(i,b,4),bottom(i,b+4,4);
        const Kinematics ref{top,base},now{face,bottom};
        const Law law{mu,lambda,ksi,scale,coeff[i],read3(axis)};
        double reach=radius;
        if(prune) {
            const double J=lower_J(ref,now);
            if(J>0.)reach=std::min(radius,scale*std::max(0.,mu-lambda*std::log(J))/(J*law.k)+1e-10);
        }
        // Keep both sides of the nearest projection even if an open-side
        // candidate by itself cannot be loaded.
        vector<const Face*> candidates;
        tree.candidates(face,radius,candidates);
        const V r[4]={b[3],b[2],b[1],b[0]};
        const Face rev(i,r,4);
        if(candidates.empty()) {
            tree.candidates(rev,reach,candidates);
            if(candidates.empty())continue;
        }
        bool ok=true;
        Boundary extra{ref,now,law,segments,reach};
        both_sides(face,candidates,tree,order,radius,[&](const Sample& p){
            if(!integrate_point(ref,now,law,p,targets,nodes,entries,forces,tangent,metrics))ok=false;
        },extra,radius);
        if(!ok)return 1;
    }
    return 0;
}
