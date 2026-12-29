// 元と同じ8点材料積分。Newton 法用には回転曲率を残した接線も選べる。
#include "../penetration/solid.cpp"

extern "C" int indefinite(int n,int* rows,int* cols,double* m,double* b,double* ans) {
    return factor_solve(n, rows, cols, m, b, ans, -2);
}

// 表面近くで積分点の外側だけが反転するのを防ぐ体積障壁。
// 角の体積比 J が onset 以上ならエネルギー、勾配、接線はすべて 0。
// J は各角から出る3辺の行列式の比。参照体積の重みは各角に1/8。
extern "C" double safe_internal(int n, int nn, const int *conn, const int *offsets,
 const double *g, const double *vol, const double *prop, const double *xyz,
 double *force, double *h, double *state, bool project,
 const double *initial, double *corner, double onset, double stiffness) {
    const Map<const X3> x(xyz, nn, 3);
    Map<X3> R(force, nn, 3);
    double total = assemble(n,nn,conn,offsets,g,vol,prop,xyz,force,h,state,project);
    if (!std::isfinite(total)) return INFINITY;
    for (int e=0; e<n; e++) {
        const int *ids = conn+8*e;
        const int *indices = offsets+64*e;
        Elem U;
        for (int i=0; i<8; i++) U.col(i) = x.row(ids[i]);
        double energy = 0, minJ = INFINITY;
        for (int a=0; a<8; a++) {
            // HEX8: 0,1,2,3 は周回順なので y 方向の隣は XOR 3。
            const int id[4] = {a, a^1, a^3, a^4};
            Mat F;
            for (int j=0; j<3; j++) F.col(j) = U.col(id[j+1])-U.col(a);
            const double J = F.determinant()/initial[8*e+a];
            minJ = std::min(minJ,J);
            if (!(J>0)) return INFINITY;
            if (J>=onset) continue;
            const double k = stiffness * Map<const Weights>(vol+8*e).sum()/8;
            const double z = J-onset, l = std::log(J/onset);
            const double first = -k * (2*z*l+z*z/J);
            const double second = -k * (2*l+4*z/J-z*z/(J*J));
            energy -= k*z*z*l;
            Matrix<double,3,4> A;
            A.rightCols<3>()=F.inverse().transpose();
            A.col(0)=-A.rightCols<3>().rowwise().sum();
            for (int i=0; i<4; i++) {
                R.row(ids[id[i]]) += (J*first)*A.col(i).transpose();
                if (h) for (int j=0; j<4; j++) {
                    auto H = Map<LocalMat>(h+9*indices[8*id[i]+id[j]]);
                    H.noalias() += (second*J*J)*A.col(i)*A.col(j).transpose();
                    if (!project) H.noalias() += J*first*(
                        A.col(i)*A.col(j).transpose()-A.col(j)*A.col(i).transpose());
                }
            }
        }
        corner[2*e]=minJ;
        corner[2*e+1]=energy;
        total+=energy;
    }
    return total;
}
