// Independent check of both sides using saved positions and increments.
// Integrate in the same order without retaining one record per quadrature
// point. Output forces are per face corner. Python assembles shared nodes.
#include "febio-4.13-section.hpp"
#include <cstdint>

namespace {
using namespace FSSection;

V value(const double* p, int i) {
    return {p[3*i], p[3*i+1], p[3*i+2]};
}

Face face(const double* xyz, int i, int n) {
    V v[4];
    for (int k=0; k<n; ++k) v[k]=value(xyz, i*n+k);
    return Face(i,v,n);
}

void add(double* f, const V& force, const double* w, int n) {
    for (int k=0; k<n; ++k)
        for (int j=0; j<3; ++j)
            f[3*k+j]+=w[k]*force.at(j);
}

void collect(double* m, double a, double p, double g, double fraction, double speed, double sx) {
    const double load=a*p;
    m[0]+=a;
    m[1]+=load;
    m[2]=std::max(m[2],g);
    m[3]=std::max(m[3],p);
    m[4]+=load*fraction;
    m[5]+=load*speed;
    m[6]+=load*sx;
    m[7]+=load*speed*fraction;
}

void shape(double u, double v, double* w) {
    w[0]=(1-u)*(1-v);
    w[1]=u*(1-v);
    w[2]=u*v;
    w[3]=(1-u)*v;
}

V interpolate(const double* data, const double* w, int n) {
    V r{};
    for (int j=0; j<n; ++j) r=r+value(data,j)*w[j];
    return r;
}
}

// As in project() in check-pip-paired.py, the velocity regularization here
// is already multiplied by the actual time increment.
extern "C" std::int64_t paired_audit(int n, int m, int nodes, int order, int paired,
    double radius, double friction, double reg, double stiffness,
    const double* x, const double* y, const double* dx, const double* dy,
    double* primary, double* opposite, double* f, double* h, double* error) {
    using namespace FSSection;
    try {
        vector<Face> target;
        target.reserve(m);
        for (int j=0;j<m;++j) target.push_back(face(y,j,nodes));
        Targets tree(target);
        std::int64_t total=0;
        for (int i=0;i<n;++i) {
            const Face a=face(x,i,4);
            const Face da=face(dx,i,4);
            integrate(a,tree,order,radius,[&](const Sample& s){
                const int j=s.target;
                if (j<0 || j>=m) throw 1;
                double A[4], B[4]={1-s.r-s.s,s.r,s.s,0};
                shape(s.u,s.v,A);
                if (nodes==4) shape((1+s.r)*.5,(1+s.s)*.5,B);
                if (*std::min_element(A,A+4)<-1e-10 || *std::min_element(B,B+nodes)<-1e-10) throw 2;
                auto relative=[&](const double* p,const double* q) {
                    return interpolate(p+i*12,A,4)-interpolate(q+j*nodes*3,B,nodes);
                };
                const V gu=a.b+a.d*s.v, gv=a.c+a.d*s.u;
                const V du=da.b+da.d*s.v, dv=da.c+da.d*s.u;
                const V normal=gu.cross(gv);
                const double det=normal.norm();
                const double area=s.weight*det*(paired?.5:1.);
                if (!(det>0 && s.gap>0 && area>0)) throw 3;
                const V axis=normal*(1/det);
                const double mismatch=(relative(x,y)-axis*s.gap).norm();
                if (!(mismatch<=1.e-8)) throw 4;
                *error=std::max(*error,mismatch);
                const V rotation=(du.cross(gv)+gu.cross(dv))*(1/det);
                const V rel=relative(dx,dy)-rotation*s.gap;
                const V slip=rel-axis*axis.dot(rel);
                const double speed=slip.norm(), scale=friction/std::hypot(speed,reg);
                const double p=stiffness*s.gap;
                const V push=(axis+slip*scale)*(area*p);
                collect(primary+8*i,area,p,s.gap,scale*speed,speed,slip.x);
                if (paired) collect(opposite+8*j,area,p,s.gap,scale*speed,speed,-slip.x);
                add(f+i*12,push*(-1),A,4);
                add(h+3*nodes*j,push,B,nodes);
                ++total;
            });
        }
        return total;
    } catch (int condition) {
        return -condition;
    } catch (...) {
        return -5;
    }
}
