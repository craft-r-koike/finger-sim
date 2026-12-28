// The unmodified section rule supplies the area coordinates. Compare the
// two terms of its continuum tangent with finite differences of the residual.
#define FS_VARIATION_STANDALONE
#include "febio-4.13-variation.hpp"
#define FS_TURNS_STANDALONE
#include "febio-4.13-turns.hpp"
using namespace FSVariation;
extern "C" int variations(int na,const int* a,int nb,const int* b,
                          const double* x,const double* prev,const double* dx,
                          int order,double radius,double kn,double mu,double reg,
                          double* bulk,double* edge,double* stats,int turns) {
    auto at=[](const double* y,int i){return V{y[3*i],y[3*i+1],y[3*i+2]};};
    auto face=[&](int i,const int* nodes){
        V p[4]; for (int k=0;k<4;++k) p[k]=at(x,nodes[4*i+k]);
        return Face(i,p,4);
    };
    vector<Face> other;
    Rim rim(nb);
    for (int i=0;i<nb;++i) {
        other.push_back(face(i,b));
        rim.add(i,b+4*i);
    }
    Targets targets(other);
    int lines=0;
    for (int i=0;i<na;++i) {
        Face q=face(i,a);
        auto apply=[&](const Sample& s,V w,double* block){
            int id[8]; V p[8],old[8];
            for (int k=0;k<8;++k) {
                id[k]=k<4?a[4*i+k]:b[4*s.target+k-4];
                p[k]=at(x,id[k]); old[k]=at(prev,id[k]);
            }
            stiffness(p,old,s.u,s.v,(s.r+1)/2,(s.s+1)/2,s.gap,s.weight,kn,mu,reg,w,
                [&](int k,int j,V v){
                    const double val=dx[3*id[j/3]+j%3];
                    for (int d=0;d<3;++d) block[3*id[k]+d]+=v.at(d)*val;
                });
        };
        auto record=[&](const Sample& s){apply(s,V{},bulk);};
        if (turns) FSTurns::integrate(q,targets,order,radius,record);
        else integrate(q,targets,order,radius,record);
        boundary(q,targets,rim,order,radius,[&](const Sample& s,V e){
            apply(s,e,edge);
            ++lines;
            // Reconstruct the integrated edge length in the target (for
            // checking interval splits independently of stiffness terms).
            auto& t=other[s.target];
            const double r=(s.r+1)*.5,v=(s.s+1)*.5;
            const V gu=q.b+q.d*s.v,gv=q.c+q.d*s.u;
            const double J=gu.cross(gv).norm();
            const V xu=gu-gu.cross(q.d)*(s.gap/J),xv=gv-q.d.cross(gv)*(s.gap/J);
            const double dt=std::abs(s.normal.dot(xu.cross(xv)))*s.weight;
            const double ds=dt*(r==0||r==1?(t.c+t.d*r).norm():(t.b+t.d*v).norm());
            stats[0]+=ds;
            stats[1]+=ds*s.gap*kn;
            stats[2]=std::max(stats[2],s.gap*kn);
        });
    }
    return lines;
}
