// Shared contact integration for a driven A3 and the coupled A3 / FDP model.
// The local and fully coupled models use identical pressures and friction.
#include <array>
#include <unordered_map>
#include <cstdint>
#define FS_VARIATION_STANDALONE
#include "febio-4.13-variation.hpp"

using namespace FSVariation;

template<class Put> static void assemble(
    int na,const int* a,int nb,const int* b,
    const double* x,const double* prev,const double* y,const double* yprev,
    int order,double radius,const double* kn,double mu,double reg,
    double* residual,double* reaction,bool tangent,double* metrics,const Put& put,double* paths=nullptr,
    double* peer=nullptr,double* peerPaths=nullptr) {
    const double fraction = peer ? .5 : 1.;
    auto at=[](const double* z,int i){return V{z[3*i],z[3*i+1],z[3*i+2]};};
    vector<Face> other;
    other.reserve(nb);
    Rim rim(nb);
    for (int i=0;i<nb;++i) {
        V p[4];
        for (int k=0;k<4;++k) p[k]=at(y,b[4*i+k]);
        other.emplace_back(i,p,4);
        rim.add(i,b+4*i);
    }
    Targets targets(other);
    for (int i=0;i<na;++i,metrics+=7) {
        const int* f=a+4*i;
        V p[8],old[8];
        for (int k=0;k<4;++k) {
            p[k]=at(x,f[k]); old[k]=at(prev,f[k]);
        }
        Face primary(i,p,4);
        auto apply=[&](const Sample& s,V edge){
            const int* g=b+4*s.target;
            for (int k=0;k<4;++k) {
                p[k+4]=at(y,g[k]); old[k+4]=at(yprev,g[k]);
            }
            const double r=(s.r+1)*.5, t=(s.s+1)*.5;
            if (!(edge.square()>0)) {
                const Shape A(s.u,s.v),B(r,t);
                const State src(p,old,A),dst(p+4,old+4,B);
                const double J=src.a.cross(src.b).norm();
                const V n=s.normal;
                const V rel=src.dx-dst.dx-(src.da.cross(src.b)+src.a.cross(src.db))*(s.gap/J);
                const V slip=rel-n*n.dot(rel);
                const double length=slip.norm(),factor=mu/std::hypot(length,reg);
                const double area=fraction*s.weight*J,pressure=kn[i]*s.gap,load=area*pressure;
                const V force=(n+slip*factor)*load;
                // Each sample contributes its force only once. Record the
                // same weighted integral on its receiving face as well.
                auto record=[&](double* m,double* path,double sign) {
                    m[0]+=area;
                    m[1]+=load;
                    m[2]=std::max(m[2],s.gap);
                    m[3]+=.5*load*s.gap;
                    m[4]+=load*pressure;
                    m[5]+=load*factor*length;
                    m[6]+=load*factor*slip.square();
                    if (path) {
                        path[0]+=load*length;
                        path[1]-=sign*load*slip.x;
                    }
                };
                record(metrics,paths ? paths+2*i : nullptr,1.);
                if (peer) record(peer+7*s.target,peerPaths+2*s.target,-1.);
                for (int k=0;k<4;++k) for(int d=0;d<3;++d) {
                    residual[3*f[k]+d]+=A.N[k]*force.at(d);
                    reaction[3*g[k]+d]-=B.N[k]*force.at(d);
                }
            }
            if (!tangent) return;
            stiffness(p,old,s.u,s.v,r,t,s.gap,fraction*s.weight,kn[i],mu,reg,edge,
                [&](int k,int j,V v){
                    put(i,f,g,k,j,v);
                });
        };
        integrate(primary,targets,order,radius,[&](const Sample& s){apply(s,V{});});
        if (tangent) boundary(primary,targets,rim,order,radius,apply);
    }
}

extern "C" void pulley_contact(
    int na,const int* a,int nb,const int* b,
    const double* x,const double* prev,const double* y,const double* yprev,
    int order,double radius,const double* kn,double mu,double reg,
    const int* entries,double* residual,double* reaction,double* K,double* metrics) {
    assemble(na,a,nb,b,x,prev,y,yprev,order,radius,kn,mu,reg,residual,reaction,K!=nullptr,metrics,
        [&](int i,const int*,const int*,int k,int j,V v) {
            if (k>=4 || j>=12) return;
            const int index=entries[i*16+4*k+j/3];
            if (index>=0)
                for (int d=0;d<3;++d) K[9*index+3*d+j%3]+=v.at(d);
        });
}

// Write the four tangent blocks in free node coordinates. A prescribed
// node keeps its reaction, but has no row or column in the linear system.
// The number of participating targets changes on sliding. Return the size
// needed even when the client's block buffer is too small.
static int coupled_blocks(
    int na,const int* a,int nb,const int* b,const double* x,const double* prev,
    int order,double radius,const double* kn,double mu,double reg,
    const int* free_id,double* residual,double* metrics,int capacity,int* indices,double* K,double* paths,
    const double* otherKn,double* otherMetrics,double* otherPaths) {
    std::unordered_map<std::uint64_t,int> blocks;
    auto put=[&](int,const int* f,const int* g,int k,int j,V v) {
            const auto row=[&](int q){return free_id[q<4?f[q]:g[q-4]];};
            const int r=row(k), c=row(j/3);
            if (r<0 || c<0) return;
            auto key=(std::uint64_t(r)<<32)|std::uint32_t(c);
            auto result=blocks.try_emplace(key,int(blocks.size()));
            const int index=result.first->second;
            if (index>=capacity) return;
            if (result.second) {
                indices[2*index]=r;indices[2*index+1]=c;
                std::fill_n(K+9*index,9,0.);
            }
            for (int d=0;d<3;++d) K[9*index+3*d+j%3]+=v.at(d);
        };
    assemble(na,a,nb,b,x,prev,x,prev,order,radius,kn,mu,reg,residual,residual,K!=nullptr,metrics,
             put,paths,otherMetrics,otherPaths);
    if (otherKn)
        assemble(nb,b,na,a,x,prev,x,prev,order,radius,otherKn,mu,reg,residual,residual,K!=nullptr,otherMetrics,
                 put,otherPaths,metrics,paths);
    return int(blocks.size());
}

extern "C" int coupled_contact(
    int na,const int* a,int nb,const int* b,const double* x,const double* prev,
    int order,double radius,const double* kn,double mu,double reg,
    const int* free_id,double* residual,double* metrics,int capacity,int* indices,double* K,double* paths) {
    return coupled_blocks(na,a,nb,b,x,prev,order,radius,kn,mu,reg,free_id,residual,metrics,
                          capacity,indices,K,paths,nullptr,nullptr,nullptr);
}

extern "C" int paired_coupled_contact(
    int na,const int* a,int nb,const int* b,const double* x,const double* prev,
    int order,double radius,const double* kn,double mu,double reg,
    const int* free_id,double* residual,double* metrics,int capacity,int* indices,double* K,double* paths,
    const double* otherKn,double* otherMetrics,double* otherPaths) {
    return coupled_blocks(na,a,nb,b,x,prev,order,radius,kn,mu,reg,free_id,residual,metrics,
                          capacity,indices,K,paths,otherKn,otherMetrics,otherPaths);
}
