// Independent total-Lagrangian Newton residual for a frictionless HEX8 strip.
// Only the geometric partition of the quad/triangle contact integral is shared
// with the section solver. The volume law is the derivative of constitutive.py.
#include "febio-4.13-section.hpp"

using FSSection::V;

namespace {
V vector3(const double* x) { return {x[0], x[1], x[2]}; }
void add(double* f, V x) { f[0]+=x.x; f[1]+=x.y; f[2]+=x.z; }
V apply(const V* columns, V x) {
    return columns[0]*x.x + columns[1]*x.y + columns[2]*x.z;
}

// Pressure residual k g n dA. Include the change in both projected gap
// and oriented area, with a fixed rigid secondary triangle.
V contribution(const FSSection::Face& face, const FSSection::Sample& s, V m, double k,
                  const int* nodes, const int* entries, double* f, double* K, double* metrics) {
    const double u=s.u, v=s.v;
    const double shape[4]={(1-u)*(1-v),u*(1-v),u*v,(1-u)*v};
    const double du[4]={v-1,1-v,v,-v}, dv[4]={u-1,-u,u,1-u};
    const V xu=face.b+face.d*v, xv=face.c+face.d*u, area=xu.cross(xv);
    const double jac=area.norm(), g=s.gap;
    const double weight=k*s.weight, normal=weight*g*jac;
    metrics[0]+=jac*s.weight;
    metrics[1]+=normal;
    metrics[2]=std::max(metrics[2],g);
    metrics[3]+=normal*g*0.5;
    metrics[4]+=normal*g*k;
    const V n=s.normal;
    for (int i=0;i<4;i++) add(f+3*nodes[i], n*(normal*shape[i]));
    if (!K) return n*normal;
    const V h=m*(1.0/m.dot(n));  // h.n = 1
    const V axes[3]={{1,0,0},{0,1,0},{0,0,1}};
    for (int j=0;j<4;j++) {
        for (int b=0;b<3;b++) {
            const V dA=axes[b].cross(xv)*du[j]+xu.cross(axes[b])*dv[j];
            // m dot (x - g n - x_target) = 0 on each smooth piece.
            const double dg=h.at(b)*shape[j] - (g/jac)*(h-n).dot(dA);
            const V column=(area*dg+dA*g)*weight;
            for (int i=0;i<4;i++) {
                const int pos=entries[4*i+j];
                if (pos<0) continue;
                double* t=K+9*pos+b;
                t[0]+=shape[i]*column.x;
                t[3]+=shape[i]*column.y;
                t[6]+=shape[i]*column.z;
            }
        }
    }
    return n*normal;
}
}

// Optional triangle node indices distribute the opposite reaction on a
// prescribed rigid body. The target displacement enters its external work.
extern "C" void patch_rigid(int count, const int* nodes, const double* x, const int* entries,
                             int nt, const double* triangles, int order, double radius,
                             const double* stiffness, double* f, double* K, double* metrics, const int* target_nodes) {
    using namespace FSSection;
    vector<Face> targets;
    targets.reserve(nt);
    for (int i=0;i<nt;i++,triangles+=9) {
        const V v[3]={vector3(triangles),vector3(triangles+3),vector3(triangles+6)};
        targets.emplace_back(i,v,3);
    }
    Targets tree(targets);
    for (int i=0;i<count;i++,nodes+=4,entries+=16,metrics+=5) {
        V quad[4];
        for (int a=0;a<4;a++) quad[a]=vector3(x+3*nodes[a]);
        Face face(i,quad,4);
        integrate(face,tree,order,radius,[&](const Sample& s){
            const V force=contribution(face,s,targets[s.target].normal(0,0),stiffness[i],nodes,entries,f,K,metrics);
            if (target_nodes) {
                const int* tri=target_nodes+3*s.target;
                add(f+3*tri[0],force*(s.r+s.s-1));
                add(f+3*tri[1],force*(-s.r));
                add(f+3*tri[2],force*(-s.s));
            }
        });
    }
}

extern "C" void patch_surface(int count, const int* nodes, const double* x, const int* entries,
                             int nt, const double* triangles, int order, double radius,
                             const double* stiffness, double* f, double* K, double* metrics) {
    patch_rigid(count,nodes,x,entries,nt,triangles,order,radius,stiffness,f,K,metrics,nullptr);
}

// Output one row per cell: minimum det F, integrated W, maximum det F.
// entries are block positions of free-free pairs or -1 at prescribed nodes.
template<bool point_axes>
static int patch_matrix(int count, int points, const int* nodes, const double* x, const int* entries,
                          const double* gradient, const double* volume, const double* axis,
                          double mu, double lam, double ksi, double power, double shape, double* f, double* K, double* metrics) {
    if (points<1 || !(power>=0 && power<=8) || !(shape>=0 && shape<=8)
        || ((power>0 || shape>0) && ksi!=0)) return 3;
    for (int e=0;e<count;e++,nodes+=8,entries+=64,axis+=point_axes?3*points:3,metrics+=3) {
        V point[8];
        for (int i=0;i<8;i++) point[i]=vector3(x+3*nodes[i]);
        metrics[0]=std::numeric_limits<double>::infinity();
        for (int gp=0;gp<points;gp++,gradient+=24,volume++) {
            const V a=vector3(axis+(point_axes?3*gp:0));
            V G[8],h[8],F[3]={};
            double m[8];
            for (int i=0;i<8;i++) {
                G[i]=vector3(gradient+3*i);
                m[i]=G[i].dot(a);
                for (int b=0;b<3;b++) F[b]=F[b]+(point[i]-point[0])*G[i].at(b);
            }
            V cofactor[3]={F[1].cross(F[2]),F[2].cross(F[0]),F[0].cross(F[1])};
            const double J=cofactor[0].dot(F[0]);
            if (!(J>0) || !std::isfinite(J)) return 1;
            metrics[0]=std::min(metrics[0],J);
            metrics[2]=std::max(metrics[2],J);
            const double logJ=std::log(J);
            // U(log J), dU/d(log J) - mu, d²U/d(log J)². For compression only.
            double volumetric=0.5*lam*logJ*logJ, beta=lam*logJ-mu, tangent=lam;
            if (power>0 && logJ<0) {
                const double t=-power*logJ, increase=std::expm1(t);
                volumetric=lam*(increase-t)/(power*power);
                beta=-lam*increase/power-mu;
                tangent=lam*(increase+1);
                if (!std::isfinite(tangent)) return 2;
            }
            const V n=apply(F,a);
            const double q=ksi ? std::max(0.,n.square()-1) : 0, q3=q*q*q, expq=std::exp(q3);
            const double D=2*ksi*q*q*expq, D2=4*ksi*q*(2+3*q3)*expq;
            if (!std::isfinite(D2)) return 2;
            const double dv=*volume;
            const double I=F[0].square()+F[1].square()+F[2].square();
            metrics[1]+=dv*(mu*((I-3)*0.5-logJ)+volumetric+ksi*std::expm1(q3)/3);
            // Add mu * shape / 4 * (J^(-2/3) I1 - 3)^2, keeping the small strain tangent.
            // v_i is the derivative of J^(-2/3) I1 divided by 2 J^(-2/3).
            V v[8];
            double c=0, d=0;
            if (shape>0) {
                const double scale=std::exp(-2*logJ/3), z=scale*I-3;
                c=mu*shape*z*scale;
                d=2*mu*shape*scale*scale;
                metrics[1]+=dv*(.25*mu*shape*z*z);
                if (!std::isfinite(metrics[1])) return 2;
            }
            for (int i=0;i<8;i++) {
                h[i]=apply(cofactor,G[i])*(1/J);
                if (shape>0) {
                    v[i]=apply(F,G[i])-h[i]*(I/3);
                    add(f+3*nodes[i],v[i]*(dv*c));
                }
                add(f+3*nodes[i],(apply(F,G[i])*mu+h[i]*beta+n*(D*m[i]))*dv);
            }
            if (!K) continue;
            for (int i=0;i<8;i++) for (int j=0;j<8;j++) {
                const int pos=entries[8*i+j];
                if (pos<0) continue;
                double* k=K+9*pos;
                const double iso=mu*G[i].dot(G[j])+D*m[i]*m[j], dir=D2*m[i]*m[j];
                for (int r=0;r<3;r++) for (int s=0;s<3;s++)
                    k[3*r+s]+=dv*((r==s?iso:0)+tangent*h[i].at(r)*h[j].at(s)
                                  -beta*h[j].at(r)*h[i].at(s)+dir*n.at(r)*n.at(s));
                if (shape>0) {
                    const double diag=c*G[i].dot(G[j]);
                    for (int r=0;r<3;r++) for (int s=0;s<3;s++) {
                        const double hi=h[i].at(r),hj=h[j].at(s),vi=v[i].at(r),vj=v[j].at(s);
                        k[3*r+s]+=dv*((r==s?diag:0)+d*vi*vj
                            +c*((I/3)*h[j].at(r)*h[i].at(s)
                                -(2./3)*(hi*vj+vi*hj+I/3*hi*hj)));
                    }
                }
            }
        }
    }
    return 0;
}

extern "C" int patch_matrix_rule(int count, int points, const int* nodes, const double* x, const int* entries,
                          const double* gradient, const double* volume, const double* axis,
                          double mu, double lam, double ksi, double power, double shape, double* f, double* K, double* metrics) {
    return patch_matrix<false>(count,points,nodes,x,entries,gradient,volume,axis,mu,lam,ksi,power,shape,f,K,metrics);
}

// Material directions sampled at each of the eight HEX8 Gauss points.
// They are defined in the reference configuration and held fixed during Newton updates.
extern "C" int patch_solid_points(int count, const int* nodes, const double* x, const int* entries,
                          const double* gradient, const double* volume, const double* axis,
                          double mu, double lam, double ksi, double* f, double* K, double* metrics) {
    return patch_matrix<true>(count,8,nodes,x,entries,gradient,volume,axis,mu,lam,ksi,0,0,f,K,metrics);
}

extern "C" int patch_compression_rule(int count, int points, const int* nodes, const double* x, const int* entries,
                          const double* gradient, const double* volume, const double* axis,
                          double mu, double lam, double ksi, double power, double* f, double* K, double* metrics) {
    return patch_matrix_rule(count,points,nodes,x,entries,gradient,volume,axis,mu,lam,ksi,power,0,f,K,metrics);
}

extern "C" int patch_solid_rule(int count, int points, const int* nodes, const double* x, const int* entries,
                          const double* gradient, const double* volume, const double* axis,
                          double mu, double lam, double ksi, double* f, double* K, double* metrics) {
    return patch_compression_rule(count,points,nodes,x,entries,gradient,volume,axis,mu,lam,ksi,0,f,K,metrics);
}

extern "C" int patch_solid(int count, const int* nodes, const double* x, const int* entries,
                          const double* gradient, const double* volume, const double* axis,
                          double mu, double lam, double ksi, double* f, double* K, double* metrics) {
    return patch_solid_rule(count,8,nodes,x,entries,gradient,volume,axis,mu,lam,ksi,f,K,metrics);
}
