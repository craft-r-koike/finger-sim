// Shared integration of signed gaps for the local solid contact studies.
#pragma once
#include "febio-4.13-section.hpp"

namespace {
using namespace FSSection;
V read3(const double* x) { return {x[0],x[1],x[2]}; }

Sample signed_gap(const Face& f, double u, double v,
                  const vector<const Face*>& targets, double radius) {
    Sample p;
    p.u=u; p.v=v;
    const V x=f.pos(u,v), C=f.normal(u,v);
    p.normal=C*(1/C.norm());
    p.gap=-radius;
    V a=x+p.normal*radius, b=x-p.normal*radius, pad{1.e-9,1.e-9,1.e-9};
    const Box bounds{a.lo(b)-pad,a.hi(b)+pad};
    for (const auto* t:targets) {
        if (bounds.excludes(t->lower,t->upper)) continue;
        t->hit(x,p.normal,[&](double r,double s,double l,double side){
            if (side>=0 || std::abs(l)>std::abs(p.gap)) return;
            p.gap=-l;
            p.r=r; p.s=s;
            p.target=t->id;
        });
    }
    return p;
}

// A normal may hit the target on either side of the primary. Split at
// changes of triangle and at zero gap so the sign diagnostics use true areas.
template<class Emit,class Extra> void both_sides(const Face& f, vector<const Face*> targets, const Targets& tree,
                                     int order,double radius,const Emit& emit,const Extra& extra,double reverseRadius) {
    const V r[4]={f.p[3],f.p[2],f.p[1],f.p[0]};
    const Face rev(f.id,r,4);
    if (reverseRadius>0) tree.candidates(rev,reverseRadius,targets);
    std::sort(targets.begin(),targets.end(),[](auto* a,auto* b){ return a->id<b->id; });
    targets.erase(std::unique(targets.begin(),targets.end()),targets.end());
    vector<double> outer[2],cuts;
    for (auto& x:outer) x={0.,.5,1.};
    for (auto* t:targets) {
        corners(f,*t,radius,outer);
        vector<double> more[2];
        corners(rev,*t,radius,more);
        for (double v:more[0]) split(outer[0],1-v);
        for (double u:more[1]) split(outer[1],u);
        for (int axis=0;axis<2;axis++) {
            for (double y:{0.,.5,1.}) {
                Line path(f,1-axis,y);
                extra(path,*t,1-axis,y,outer[axis]);
                path.events(*t,radius,outer[axis]);
                path.n=path.n*(-1); path.dn=path.dn*(-1);
                path.events(*t,radius,outer[axis]);
            }
        }
    }
    for (int axis:{0,1}) {
        auto& x=outer[axis]; combine(x);
        for (size_t j=1;j<x.size();j++)
            gauss(order,x[j-1],x[j],[&](double y,double wy) {
                Line path(f,axis,y);
                cuts={0.,1.};
                for (auto* t:targets) {
                    extra(path,*t,axis,y,cuts);
                    path.events(*t,radius,cuts);
                }
                path.n=path.n*(-1); path.dn=path.dn*(-1);
                for (auto* t:targets) path.events(*t,radius,cuts);
                combine(cuts);
                for (size_t k=1;k<cuts.size();k++)
                    gauss(order,cuts[k-1],cuts[k],[&](double z,double wz) {
                        auto p=signed_gap(f,axis==0?z:y,axis==0?y:z,targets,radius);
                        p.weight=wy*wz*0.5;
                        emit(p);
                    });
            });
    }
}

template<class Emit> void both_sides(const Face& f,const vector<const Face*>& targets,const Targets& tree,
                                     int order,double radius,const Emit& emit) {
    both_sides(f,targets,tree,order,radius,emit,
               [](const Line&,const Face&,int,double,vector<double>&){},radius);
}
}
