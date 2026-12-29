// Separating axes for the actual moving bilinear faces of HEX8 elements.
// Each point is multi-affine in the two surface coordinates and time.
// A positive projection of all 2*4*4 differences, with time shared by the
// two faces, therefore gives a lower bound throughout the parameter box.
// Heuristic directions and subdivision order affect cost, not acceptance.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using V = Eigen::Vector3d;
using Quad = std::array<V,4>; // (0,0),(1,0),(1,1),(0,1)
using Patch = std::array<Quad,2>;
using Params = std::array<double,5>;
namespace {
constexpr double tolerance = 1e-9; // mm, well above roundoff for the input bounds
constexpr int max_depth = 44;
struct Box {
    V lo, hi;
    explicit Box(const Patch& p) {
        lo=hi=p[0][0];
        for (const auto& q:p) for (const auto& v:q) {
            lo=lo.cwiseMin(v);
            hi=hi.cwiseMax(v);
        }
    }
};

struct Search {
    double margin;
    long long boxes=0, pairs=0, depth=0, pending=0, visits=0;
    double lower=1e30;
    Params witness{};
    int ia=-1,ib=-1;

    bool bound(double g) {
        if (g<=margin+tolerance || !std::isfinite(g)) return false;
        lower=std::min(lower,g);
        return true;
    }
    bool box(const Box& a,const Box& b) {
        for (int j=0;j<3;j++)
            if (bound(std::max(b.lo[j]-a.hi[j],a.lo[j]-b.hi[j]))) return true;
        return false;
    }

    bool axis(const Patch& a,const Patch& b,const V& dir,V* pt=nullptr) {
        double len=dir.norm();
        if (!(len>1e-22)) return false;
        const V n=dir/len;
        double gap=1e30, reverse=1e30;
        for (int t=0;t<2;t++) {
            double va[4],vb[4];
            for (int i=0;i<4;i++) {
                va[i]=a[t][i].dot(n);
                vb[i]=b[t][i].dot(n);
            }
            int j=int(std::max_element(va,va+4)-va);
            int k=int(std::min_element(vb,vb+4)-vb);
            if (vb[k]-va[j]<gap) {
                gap=vb[k]-va[j];
                if (pt) *pt=b[t][k]-a[t][j];
            }
            reverse=std::min(reverse,*std::min_element(va,va+4)-*std::max_element(vb,vb+4));
        }
        return bound(std::max(gap,reverse));
    }

    static V reduce(V* p,int& n) {
        // Find the closest point on any vertex, edge or triangle of the
        // current simplex. Degenerate candidates can be skipped safely.
        V best=p[0];
        double dist=best.squaredNorm();
        int mask=1;
        auto consider=[&](const V& x,int bits){
            if (x.squaredNorm()<dist) {
                best=x;
                dist=x.squaredNorm();
                mask=bits;
            }
        };
        for (int i=0;i<n;i++) {
            consider(p[i],1<<i);
            for (int j=0;j<i;j++) {
                const V u=p[j]-p[i];
                double along=-u.dot(p[i]);
                if (along>0 && along<u.squaredNorm())
                    consider(p[i]+u*(along/u.squaredNorm()),(1<<i)|(1<<j));
                for (int k=0;k<j;k++) {
                    const V v=p[k]-p[i], normal=u.cross(v);
                    double det=normal.squaredNorm();
                    if (det<1e-35) continue;
                    double alpha=-p[i].cross(v).dot(normal);
                    double beta=-u.cross(p[i]).dot(normal);
                    if (alpha>0 && beta>0 && alpha+beta<det)
                        consider(normal*(normal.dot(p[i])/det),(1<<i)|(1<<j)|(1<<k));
                }
            }
        }
        int count=0;
        for (int i=0;i<n;i++) if (mask&(1<<i)) p[count++]=p[i];
        n=count;
        return best;
    }

    bool separate(const Patch& a,const Patch& b) {
        V u[2][2],v[2][2],center=V::Zero();
        for (int j=0;j<2;j++) {
            const Patch& z=j?b:a;
            for (int t=0;t<2;t++) {
                const Quad& q=z[t];
                u[j][t]=q[1]-q[3];
                v[j][t]=q[2]-q[0];
                if (axis(a,b,u[j][t].cross(v[j][t]))) return true;
                for (int k=0;k<4;k++) center+=(j?1.:-1.)*q[k];
            }
            if (axis(a,b,(u[j][0]+u[j][1]).cross(v[j][0]+v[j][1]))) return true;
        }
        V p[4],d=center;
        int n=0;
        for (int k=0;k<16;k++) {
            if (d.squaredNorm()<1e-35) break;
            V s=V::Zero();
            if (axis(a,b,d,&s)) return true;
            for (int i=0;i<n;i++) if ((p[i]-s).squaredNorm()<1e-34) return false;
            p[n++]=s;
            d=reduce(p,n);
        }
        return false;
    }

    static void split(Patch& left,Patch& right,int dim) {
        constexpr int edges[2][4]={{0,1,3,2},{0,3,1,2}};
        for (int t=0;t<2;t++) for (int j=0;j<4;j+=2) {
            const int i0=edges[dim][j],i1=edges[dim][j+1];
            left[t][i1]=right[t][i0]=.5*(left[t][i0]+left[t][i1]);
        }
    }
    static void split_time(Patch& l,Patch& r) {
        for (int j=0;j<4;j++) l[1][j]=r[0][j]=.5*(l[0][j]+l[1][j]);
    }
    bool prove(const Patch& a,const Patch& b,Params mid,Params radius,int level) {
        boxes++;
        depth=std::max(depth,(long long)level);
        if ((level && box(Box(a),Box(b))) || separate(a,b)) return true;
        // Subdivide a coordinate involved in the largest mixed difference.
        Params cost{};
        int j=1;
        for (const auto* z : {&a,&b}) {
            auto& a0=(*z)[0];
            auto& a1=(*z)[1];
            V q0=a0[0]+a0[2]-a0[1]-a0[3],q1=a1[0]+a1[2]-a1[1]-a1[3];
            double uv=std::max(q0.norm(),q1.norm());
            V s[4];
            for(int i=0;i<4;i++) s[i]=a1[i]-a0[i];
            double ut=std::max((s[0]-s[1]).norm(),(s[3]-s[2]).norm());
            double vt=std::max((s[0]-s[3]).norm(),(s[1]-s[2]).norm());
            cost[0]+=ut+vt;
            cost[j]=uv+ut;
            cost[j+1]=uv+vt;
            j+=2;
        }
        for(int i=0;i<5;i++) cost[i]*=1.+radius[i]*1e-5;
        int dim=int(std::max_element(cost.begin(),cost.end())-cost.begin());
        if (level>=max_depth || ++visits>50000 || cost[dim]<1.e-14) {
            witness=mid;
            return false;
        }
        radius[dim]*=.5;
        Params ml=mid,mr=mid;
        ml[dim]-=radius[dim];
        mr[dim]+=radius[dim];
        if (dim==0) {
            Patch al=a,ar=a,bl=b,br=b;
            split_time(al,ar);
            split_time(bl,br);
            return prove(al,bl,ml,radius,level+1)&&prove(ar,br,mr,radius,level+1);
        }
        if (dim<=2) {
            Patch l=a,r=a;
            split(l,r,dim-1);
            return prove(l,b,ml,radius,level+1)&&prove(r,b,mr,radius,level+1);
        }
        Patch l=b,r=b;
        split(l,r,dim-3);
        return prove(a,l,ml,radius,level+1)&&prove(a,r,mr,radius,level+1);
    }
};
} // namespace

extern "C" int bounds(int na,int nb,const double* first,const double* second,double* out,double margin) {
    std::vector<Patch> a(na),b(nb);
    auto load=[](std::vector<Patch>& patches,const double* data){
        for (auto& p:patches) for(auto& q:p) for(auto& point:q) {
            point=Eigen::Map<const V>(data);
            data+=3;
        }
    };
    load(a,first);
    load(b,second);
    Search r;
    r.margin=margin;
    std::vector<Box> bb;
    for (int j=0;j<nb;j++) bb.emplace_back(b[j]);
    for (int i=0;i<na;i++) {
        Box aa(a[i]);
        for (int j=0;j<nb;j++) {
            if (r.box(aa,bb[j])) continue;
            r.pairs++;
            r.visits=0;
            const Params half={.5,.5,.5,.5,.5};
            if (!r.prove(a[i],b[j],half,half,0)) {
                if (!r.pending) {
                    r.ia=i;
                    r.ib=j;
                    for (int k=0;k<5;k++) out[6+k]=r.witness[k];
                }
                r.pending++;
                if (r.pending==10) break;
            }
        }
        if (r.pending==10) break;
    }
    out[0]=r.lower;
    out[1]=r.pairs;
    out[2]=r.boxes;
    out[3]=r.depth;
    out[4]=r.ia;
    out[5]=r.ib;
    return int(r.pending);
}
