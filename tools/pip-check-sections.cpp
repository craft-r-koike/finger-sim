// Python interface for a fixed-geometry check of the section integrals.
// No FEBio library or contact state is used.
#define FS_TURNS_STANDALONE
#include "febio-4.13-turns.hpp"

extern "C" void section_integrals(int n, const double* p, int count, const double* q, int nn, int order,
                                  double radius, double* out, int capacity, int columns, double* locations, int turns) {
    using namespace FSSection;
    auto face = [](int i, int nodes, const double* x) {
        V v[4];
        for (int k=0;k<nodes;++k, x+=3) v[k]={x[0],x[1],x[2]};
        return Face(i,v,nodes);
    };
    vector<Face> targets;
    targets.reserve(count);
    for (int i=0;i<count;++i) targets.push_back(face(i,nn,q+i*nn*3));
    Targets tree(targets);
    int stored=0;
    for (int i=0;i<n;++i) {
        const Face a=face(i,4,p+12*i);
        double* r=out+i*8;
        auto record=[&](const Sample& s){
            double area=s.weight*a.normal(s.u,s.v).norm();
            if (stored<capacity) {
                double* z=locations+columns*stored++;
                z[0]=s.u; z[1]=s.v; z[2]=area; z[3]=s.gap;
                if (columns==8) {
                    z[4]=i; z[5]=s.target;
                    z[6]=nn==3 ? s.r : (s.r+1)*.5;
                    z[7]=nn==3 ? s.s : (s.s+1)*.5;
                }
            }
            r[0]+=area;
            r[1]+=area*s.gap;
            r[2]=std::max(r[2],s.gap);
            r[3]+=1;
            r[4]+=area*s.u;
            r[5]+=area*s.v;
            r[6]+=area*s.gap*s.u;
            r[7]+=area*s.gap*s.v;
        };
        if (turns) FSTurns::integrate(a,tree,order,radius,record);
        else integrate(a,tree,order,radius,record);
    }
}
