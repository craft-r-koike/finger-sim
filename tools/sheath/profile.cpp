// FEBio 4.13 R5. Extend only the sparse matrix profile, not the contact law.
// Include independent DOFs of hanging nodes when sliding contact crosses a
// coarse/fine interface. FELinearConstraintManager covers volume elements.
#include <FECore/FECoreKernel.h>
#include <FECore/FEGlobalMatrix.h>
#include <FECore/FELinearConstraintManager.h>
#include <FECore/FEModel.h>
#include <FECore/FEMesh.h>
#include <FECore/version.h>
#include <FEBioMech/FESlidingElasticInterface.h>
#include <unordered_map>

class RefinedSlidingElastic : public FESlidingElasticInterface {
public:
    explicit RefinedSlidingElastic(FEModel* m) : FESlidingElasticInterface(m) {}

    void BuildMatrixProfile(FEGlobalMatrix& K) override {
        FESlidingElasticInterface::BuildMatrixProfile(K);
        auto& fem = *GetFEModel();
        auto& mesh = fem.GetMesh();
        auto& constraints = fem.GetLinearConstraintManager();
        if (!constraints.LinearConstraints()) return;
        std::unordered_map<int, std::vector<int>> refs;
        for (int i=0; i<constraints.LinearConstraints(); ++i) {
            const auto& c = constraints.LinearConstraint(i);
            for (int j=0; j<c.Size(); ++j) {
                const auto& dof = c.GetChildDof(j);
                refs[c.GetParentNode()].push_back(mesh.Node(dof.node).m_ID[dof.dof]);
            }
        }
        int dof[3] = {fem.GetDOFIndex("x"),fem.GetDOFIndex("y"),fem.GetDOFIndex("z")};
        std::vector<int> eq;
        auto add = [&](FESurfaceElement& el) {
            bool extra=false;
            for (int j=0; j<el.Nodes(); ++j) {
                const int id = el.m_node[j];
                const auto& ids=mesh.Node(id).m_ID;
                for (int k : dof) eq.push_back(ids[k]);
                auto it=refs.find(id);
                if (it!=refs.end()) {
                    eq.insert(eq.end(),it->second.begin(),it->second.end());
                    extra=true;
                }
            }
            return extra;
        };
        for (int side=0; side<(m_btwo_pass ? 2 : 1); ++side) {
            auto& surf=side ? m_ms : m_ss;
            for (int i=0; i<surf.Elements(); ++i) {
                auto& a=surf.Element(i);
                for (int j=0; j<a.GaussPoints(); ++j) {
                    auto* b=static_cast<FESlidingElasticSurface::Data&>(*a.GetMaterialPoint(j)).m_pme;
                    if (!b) continue;
                    eq.clear();
                    bool extra=add(a);
                    if (add(*b) || extra) K.build_add(eq);
                }
            }
        }
    }
};

extern "C" unsigned int GetSDKVersion() { return FE_SDK_VERSION; }
extern "C" void PluginInitialize(FECoreKernel& k) {
    FECoreKernel::SetInstance(&k);
    k.SetActiveModule("solid");
    REGISTER_FECORE_CLASS(RefinedSlidingElastic, "refined-sliding-elastic");
    k.SetActiveModule(0);
}
