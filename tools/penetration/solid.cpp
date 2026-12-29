// 共通の参照 HEX8、8点積分、圧縮可能な neo-Hookean 基質と2方向の fiber-exp-pow。
// Newton 法の探索行列だけを半正定値に近似し、力とひずみエネルギーには元の材料則を使う。
#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
using namespace Eigen;
using X3=Matrix<double,Dynamic,3,RowMajor>;
using V3=Vector3d;
using Mat=Matrix3d;
using Grad=Matrix<double,8,3,RowMajor>;
using Elem=Matrix<double,3,8>;
using Weights=Matrix<double,8,1>;
using Tangent=Matrix<double,24,24>;
using Vel=Matrix<double,3,8>;

using LocalMat=Matrix<double,3,3,RowMajor>;

static double assemble(int n,int nn,const int* conn,const int* offsets,
 const double *g,const double *vol,const double *properties,const double* position,
 double* force,double* h,double* state,bool project){
 Map<const X3> x(position,nn,3);
 Map<X3> R(force,nn,3);
 double total=0;
 bool newton=(h!=nullptr);
 for(int e=0;e<n;e++){
    const int *ids=conn+8*e;
    const double *param=properties+10*e;
    double mu=param[0],lam=param[1];
    Elem U;
    for(int a=0;a<8;a++) U.col(a)=x.row(ids[a]);
    Vel deriv=Vel::Zero();
    Tangent H;
    if(newton) H.setZero();
    double energy=0, minJ=1e60;
    for(int p=0;p<8;p++){
        int gp=8*e+p;
        const Map<const Grad> G(g+gp*24);
        double w=vol[gp];
        Mat F=U*G;
        double J=F.determinant();
        if(!(J>1e-9)) return INFINITY;
        minJ=std::min(minJ,J);
        double l=std::log(J),r=mu-lam*l;
        double W=.5*mu*(F.squaredNorm()-3)-mu*l+.5*lam*l*l;
        Mat FT=F.inverse().transpose();
        Mat P=mu*F-r*FT;
        if(newton){
            Vel A=FT*G.transpose();
            // Consistent matrix term, with negative rotational curvature removed below.
            for(int i=0;i<8;i++)for(int j=0;j<=i;j++){
                auto sub=H.block<3,3>(3*i,3*j);
                sub.noalias()+=w*lam*A.col(i)*A.col(j).transpose();
                sub.noalias()+=w*r*A.col(j)*A.col(i).transpose();
                sub.diagonal().array()+=w*mu*G.row(i).dot(G.row(j));
            }
            if(project){
            JacobiSVD<Mat> svd(F,ComputeFullU|ComputeFullV);
            const auto& sigma=svd.singularValues();
            const auto& L=svd.matrixU();
            const auto& B=svd.matrixV();
            for(int a=0;a<3;a++)for(int b=0;b<=a;b++){
                if(a==b && r>=0) continue;
                double neg=std::abs(r)/(sigma[a]*sigma[b])-mu;
                if(neg<=0) continue;
                Mat D=L.col(a)*B.col(b).transpose();
                if(a!=b){
                  D.noalias()+=(r>=0?-1.:1.)*L.col(b)*B.col(a).transpose();
                  neg*=.5;
                }
                Vel T=D*G.transpose();
                for(int i=0;i<8;i++)for(int j=0;j<=i;j++)
                    H.block<3,3>(3*i,3*j).noalias()+=w*neg*T.col(i)*T.col(j).transpose();
            }
            }
        }
        for(int m=0;m<2;m++){
            double k=param[2+4*m];
            if(k<=0)continue;
            Map<const V3> dir(param+3+4*m);
            V3 y=F*dir;
            double q=y.squaredNorm()-1.;
            if(q<=0)continue;
            if(q>5)return INFINITY;
            double z=q*q*q;
            double mult=k*exp(z);
            W+=(k/3.)*std::expm1(z);
            double val=2*mult*q*q;
            P.noalias()+=val*y*dir.transpose();
            if(newton){
                Mat M=4*mult*q*(2+3*z)*y*y.transpose();
                M.diagonal().array()+=val;
                Weights b=G*dir;
                for(int i=0;i<8;i++)for(int j=0;j<=i;j++)
                    H.block<3,3>(3*i,3*j).noalias()+=w*b[i]*b[j]*M;
            }
        }
        deriv.noalias()+=w*P*G.transpose();
        energy+=w*W;
    }
    state[2*e]=energy; state[2*e+1]=minJ;
    total+=energy;
    for(int i=0;i<8;i++){
        R.row(ids[i])+=deriv.col(i).transpose();
        if(newton)for(int j=0;j<=i;j++){
            auto b=H.block<3,3>(3*i,3*j);
            Map<LocalMat>(h+9*offsets[64*e+8*i+j])+=b;
            if(i!=j)Map<LocalMat>(h+9*offsets[64*e+8*j+i])+=b.transpose();
        }
    }
 }
 return total;
}

// Keep the original diagnostic solver's ABI and projected tangent.
extern "C" double internal(int n,int nn,const int* conn,const int* offsets,
 const double *g,const double *vol,const double *properties,const double* position,
 double* force,double* h,double* state){
 return assemble(n,nn,conn,offsets,g,vol,properties,position,force,h,state,true);
}
extern "C" void pardiso(void*,int*,int*,int*,int*,int*,double*,int*,int*,int*,int*,int*,int*,double*,double*,int*);
static int factor_solve(int n,int* rows,int* cols,double* m,double* b,double* ans,int mt){
 void* pt[64]={}; int opt[64]={};
 int one=1,phase=13,level=0,err=0,tmp=0;
 opt[0]=1; opt[1]=2; opt[7]=1; opt[9]=13;opt[34]=1;
 pardiso(pt,&one,&one,&mt,&phase,&n,m,rows,cols,&tmp,&one,opt,&level,b,ans,&err);
 int res=err;phase=-1;
 pardiso(pt,&one,&one,&mt,&phase,&n,m,rows,cols,&tmp,&one,opt,&level,b,ans,&err);
 return res;
}

extern "C" int solve(int n,int* rows,int* cols,double* m,double* b,double* ans){
 return factor_solve(n,rows,cols,m,b,ans,2);
}
