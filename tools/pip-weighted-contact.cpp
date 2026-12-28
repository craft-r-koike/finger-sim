// Signed gap integrals for an independent Q1 multiplier contact calculation.
// The target is a fixed, closed, outward-oriented triangle mesh. A reversed
// primary supplies candidates on the open side of the physical surface.
#include "pip-signed-gap.hpp"

namespace {
using namespace FSSection;

void accumulate(const Face& f, const Sample& s, const vector<Face>& triangles,
                const int* nodes, const double* multipliers, double* out, double* tangent) {
    const double u=s.u, v=s.v, g=s.gap;
    const double N[4]={(1-u)*(1-v),u*(1-v),u*v,(1-u)*v};
    const double du[4]={v-1,1-v,v,-v}, dv[4]={u-1,-u,u,1-u};
    const V xu=f.b+f.d*v, xv=f.c+f.d*u,C=xu.cross(xv);
    const V axes[3]={{1,0,0},{0,1,0},{0,0,1}};
    const V n=s.normal;
    double J=C.norm(), da=J*s.weight, pressure=0;
    for (int a=0;a<4;a++) pressure+=N[a]*multipliers[nodes[a]];
    const double force=pressure*da;
    // 0..7 metrics, 8..11 nodal areas, 12..15 integrated gaps,
    // 16..27 nodal normal tractions, 28..31 integral of uncovered area.
    // Signed pressure is retained on trial Newton iterates.
    if (pressure>0) {
        out[0]+=da; out[1]+=force;
        out[2]=std::max(out[2],g);
        out[3]+=force*pressure; out[4]+=std::abs(g)*force;
        if (g<0) out[5]+=force;
        if (s.target<0) out[6]+=da;
        out[7]=std::max(out[7],-g);
    }
    V h{};
    if (s.target>=0 && tangent) {
        V m=triangles[s.target].normal(0,0);
        h=m*(1/m.dot(n));
    }
    for (int a=0;a<4;a++) {
        const double w=da*N[a];
        out[8+a]+=w;
        out[12+a]+=w*g;
        if (s.target<0) out[28+a]+=w;
        for (int b=0;b<3;b++) out[16+a*3+b]+=force*N[a]*n.at(b);
    }
    if (!tangent) return;
    for (int b=0;b<4;b++) for (int j=0;j<3;j++) {
        const V dC=axes[j].cross(xv)*du[b]+xu.cross(axes[j])*dv[b];
        const double dg=s.target<0 ? 0.: h.at(j)*N[b]-g*(h-n).dot(dC)/J;
        for (int a=0;a<4;a++) {
            auto* d=tangent+(4*a+b)*15;
            const double w=s.weight*N[a];
            for (int i=0;i<3;i++) d[3*i+j]+=w*pressure*dC.at(i);
            d[9+j]+=w*N[b]*C.at(j);
            d[12+j]+=w*(dg*J+g*n.dot(dC));
        }
    }
}
}

extern "C" void patch_weighted(int count, int nnode, const int* nodes,const double* x,
                               int nt, const double* tri,int order,double radius,
                               const double* multipliers,double* out,double* tangent,double* flags) {
    using namespace FSSection;
    vector<Face> targets;
    targets.reserve(nt);
    for (int i=0;i<nt;i++,tri+=9) {
        V v[3]={read3(tri),read3(tri+3),read3(tri+6)};
        targets.emplace_back(i,v,3);
    }
    Targets tree(targets);
    vector<Face> primary;
    vector<vector<const Face*>> candidates(count);
    vector<int> needed(nnode,0);
    primary.reserve(count);
    for (int i=0;i<count;i++) {
        V v[4];
        for (int a=0;a<4;a++) v[a]=read3(x+3*nodes[i*4+a]);
        primary.emplace_back(i,v,4);
        tree.candidates(primary.back(),radius,candidates[i]);
        for (int a=0;a<4;a++) {
            int j=nodes[4*i+a];
            if (!candidates[i].empty() || multipliers[j]!=0) needed[j]=1;
        }
    }
    for (int i=0;i<count;i++,nodes+=4,out+=32) {
        bool near=false;
        for (int a=0;a<4;a++) if (needed[nodes[a]]) near=true;
        if (near) both_sides(primary[i],candidates[i],tree,order,radius,[&](const Sample& s){
            accumulate(primary[i],s,targets,nodes,multipliers,out,tangent ? tangent+240*i : nullptr);
        });
    }
    for (int j=0;j<nnode;j++) flags[j]=needed[j];
}
