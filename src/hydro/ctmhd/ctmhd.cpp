// This file was made in part with generative AI
//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD
// code. Copyright (c) 2020-2021, Athena-Parthenon Collaboration. All rights
// reserved. Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <iomanip>
#include <sstream>

// Parthenon headers
#include <parthenon/package.hpp>
#include "interface/meshblock_data.hpp"
#include "interface/update.hpp"


// AthenaPK headers
#include "../../eos/adiabatic_ctmhd.hpp"
#include "../../eos/adiabatic_glmmhd.hpp"
#include "../../main.hpp"
#include "../rsolvers/rsolvers.hpp"
#include "ctmhd.hpp"
#include "ct_update_helpers.hpp"
#include "ct_fofc_helper.hpp"

// Kokkos headers
#include <Kokkos_MathematicalFunctions.hpp>


using namespace parthenon::package::prelude;
using TE = parthenon::TopologicalElement;

namespace Hydro::CTMHD {

TaskStatus Assemble_Corner_EMF(MeshData<Real> *md) {
  auto pmb = md->GetBlockData(0)->GetBlockPointer();
  const int ndim = pmb->pmy_mesh->ndim;

  auto cons_pack = md->PackVariablesAndFluxes(std::vector<std::string>{"cons"});
  // the edge EMFs will be stored in the fluxes of Bface
  auto Bface_pack = md->PackVariablesAndFluxes(std::vector<std::string>{"Bface"});

  const auto &prim_pack = md->PackVariables(std::vector<std::string>{"prim"});

  IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);

  // all steps and naming are exactly valid when z is the normal direction
  // which by itself is valid for 2D CT.
  // When doing 3D CT, follow the same rules but permute cyclically x->y->z->x
  //  ------------------- Step 1 ---------------------
  // |    Extract face EMFs from fluxes               |
  // |    EMFx_face = -Fx(By) = -Fx(6)                |
  // |    EMFy_face =  Fy(Bx) =  Fy(5)                |
  //  ------------------------------------------------

  //  ------------------- Step 2 ---------------------
  // | Create cell-centered EMF needed for updating   |
  // | (need prim for this)                           |
  // | ux = w(1), uy = w(2),                          |
  // | Bx = w(5), By = w(6)                           |
  // | EMFcc = uy*Bx - ux*By (E = -v x B)             |
  //  ------------------------------------------------

  //  ------------------- Step 3 ---------------------
  // | get rho_ux at faces from the flux              |
  // | rho_ux_face = Fx(0)                            |
  // | rho_uy_face = Fy(0)                            |
  //  ------------------------------------------------

  //  ------------------ Step 4 ----------------------
  // |    interpolate EMF_face to cell corners via    |
  // |    Gardiner and Stone (2005) upwind scheme     |
  // |    need the following:                         |
  // |        EMFx_face, EMFy_face                    |
  // |        EMF_cc                                  |
  // |        rho_ux = Fx(0)                          |
  // |        rho_uy = Fy(0)                          |
  //  ------------------------------------------------

  // loops need to run over the interior domain + 1 so
  // they reach the end of the mesh
  // for z-normal direction (Ez_edges)
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "Assemble Ez_edges", parthenon::DevExecSpace(), 0,
      cons_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e + 1, ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &cons = cons_pack(b);
        auto &Bface = Bface_pack(b);
        const auto &prim = prim_pack(b);
        const auto &coords = prim_pack.GetCoords(b);
        const Real dx = coords.Dxc<1>(k, j, i); // cell-spacing 'width' in x
        const Real dy = coords.Dxc<2>(k, j, i);

        // |----------- Step 1 -----------|
        // the edge EMFs will be stored in the flux of Bface, Artemis-style (mhd.cpp)
        //                                     x-flux, By-var
        const Real emfx_face_j_i = -cons.flux(X1DIR, IB2, k, j, i);
        const Real emfx_face_jm1_i = -cons.flux(X1DIR, IB2, k, j - 1, i);
        //                                     y-flux, Bx-var
        const Real emfy_face_j_i = cons.flux(X2DIR, IB1, k, j, i);
        const Real emfy_face_j_im1 = cons.flux(X2DIR, IB1, k, j, i - 1);
        //  |------------------------------|

        // |----------- Step 2 -----------|
        // const Real &ux = prim(IV1, k, j, i);
        // const Real &uy = prim(IV2, k, j, i);
        // const Real &bx = prim(IB1, k, j, i);
        // const Real &by = prim(IB2, k, j, i);

        // emfz_cell_center = uy*bx - ux*by
        const Real emfz_cell_j_i = prim(IV2, k, j, i) * prim(IB1, k, j, i) -
                                   prim(IV1, k, j, i) * prim(IB2, k, j, i);
        const Real emfz_cell_jm1_i = prim(IV2, k, j - 1, i) * prim(IB1, k, j - 1, i) -
                                     prim(IV1, k, j - 1, i) * prim(IB2, k, j - 1, i);
        const Real emfz_cell_jm1_im1 =
            prim(IV2, k, j - 1, i - 1) * prim(IB1, k, j - 1, i - 1) -
            prim(IV1, k, j - 1, i - 1) * prim(IB2, k, j - 1, i - 1);
        const Real emfz_cell_j_im1 = prim(IV2, k, j, i - 1) * prim(IB1, k, j, i - 1) -
                                     prim(IV1, k, j, i - 1) * prim(IB2, k, j, i - 1);
        // |------------------------------|

        // |----------- Step 3 -----------|
        const Real rho_ux_face_j_i = cons.flux(X1DIR, IDN, k, j, i);
        const Real rho_ux_face_jm1_i = cons.flux(X1DIR, IDN, k, j - 1, i);

        const Real rho_uy_face_j_i = cons.flux(X2DIR, IDN, k, j, i);
        const Real rho_uy_face_j_im1 = cons.flux(X2DIR, IDN, k, j, i - 1);
        // NOTE! what the upwinded scheme really calls for is the sign of ux and uy
        // at the face, but since rho is (should be) positive, using
        // rho_ux and rho_uy should be fine
        // |------------------------------|

        // |----------- Step 4 -----------|
        // Store the edge electric field in the face variable's flux array.
        Real &emfz_corner =
            Bface.template flux<parthenon::TopologicalType::Edge>(X3DIR, 0, k, j, i);
        Real dEz_dy_xp_quarter = 0;
        Real dEz_dy_xp_three_quarter = 0;
        Real dEz_dx_yp_quarter = 0;
        Real dEz_dx_yp_three_quarter = 0;

        // upwinded corner emfs, following GS05
        if (rho_ux_face_jm1_i > 0) {
          dEz_dy_xp_quarter = 2.0 * (emfy_face_j_im1 - emfz_cell_jm1_im1) / dy;
        } else if (rho_ux_face_jm1_i < 0) {
          dEz_dy_xp_quarter = 2.0 * (emfy_face_j_i - emfz_cell_jm1_i) / dy;
        } else {
          dEz_dy_xp_quarter = 0.5 * (2.0 * (emfy_face_j_im1 - emfz_cell_jm1_im1) / dy +
                                     2.0 * (emfy_face_j_i - emfz_cell_jm1_i) / dy);
        }

        if (rho_ux_face_j_i > 0) {
          dEz_dy_xp_three_quarter = 2.0 * (emfz_cell_j_im1 - emfy_face_j_im1) / dy;
        } else if (rho_ux_face_j_i < 0) {
          dEz_dy_xp_three_quarter = 2.0 * (emfz_cell_j_i - emfy_face_j_i) / dy;
        } else {
          dEz_dy_xp_three_quarter =
              0.5 * (2.0 * (emfz_cell_j_im1 - emfy_face_j_im1) / dy +
                     2.0 * (emfz_cell_j_i - emfy_face_j_i) / dy);
        }

        if (rho_uy_face_j_im1 > 0) {
          dEz_dx_yp_quarter = 2.0 * (emfx_face_jm1_i - emfz_cell_jm1_im1) / dx;
        } else if (rho_uy_face_j_im1 < 0) {
          dEz_dx_yp_quarter = 2.0 * (emfx_face_j_i - emfz_cell_j_im1) / dx;
        } else {
          dEz_dx_yp_quarter = 0.5 * (2.0 * (emfx_face_jm1_i - emfz_cell_jm1_im1) / dx +
                                     2.0 * (emfx_face_j_i - emfz_cell_j_im1) / dx);
        }

        if (rho_uy_face_j_i > 0) {
          dEz_dx_yp_three_quarter = 2.0 * (emfz_cell_jm1_i - emfx_face_jm1_i) / dx;
        } else if (rho_uy_face_j_i < 0) {
          dEz_dx_yp_three_quarter = 2.0 * (emfz_cell_j_i - emfx_face_j_i) / dx;
        } else {
          dEz_dx_yp_three_quarter =
              0.5 * (2.0 * (emfz_cell_jm1_i - emfx_face_jm1_i) / dx +
                     2.0 * (emfz_cell_j_i - emfx_face_j_i) / dx);
        }

        // finally
        emfz_corner =
            (0.25 * (emfx_face_jm1_i + emfx_face_j_i + emfy_face_j_im1 + emfy_face_j_i) +
             dy / 8.0 * (dEz_dy_xp_quarter - dEz_dy_xp_three_quarter) +
             dx / 8.0 * (dEz_dx_yp_quarter - dEz_dx_yp_three_quarter));
      });

  // for y-normal direction (Ey_edges)
  if (ndim >= 3) {
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "Assemble Ey_edges", parthenon::DevExecSpace(), 0,
        cons_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e, ib.s, ib.e + 1,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          auto &cons = cons_pack(b);
          auto &Bface = Bface_pack(b);
          const auto &prim = prim_pack(b);
          const auto &coords = prim_pack.GetCoords(b);
          const Real dx = coords.Dxc<1>(k, j, i); // cell-spacing 'width' in x
          const Real dz = coords.Dxc<3>(k, j, i);

          // |----------- Step 1 -----------|
          // the edge EMFs will be stored in the flux of Bface, Artemis-style (mhd.cpp)
          //                                     x-flux, Bz-var
          const Real emfx_face_k_i = cons.flux(X1DIR, IB3, k, j, i);
          const Real emfx_face_km1_i = cons.flux(X1DIR, IB3, k - 1, j, i);
          //                                     z-flux, Bx-var
          const Real emfz_face_k_i = -cons.flux(X3DIR, IB1, k, j, i);
          const Real emfz_face_k_im1 = -cons.flux(X3DIR, IB1, k, j, i - 1);
          //  |------------------------------|

          // |----------- Step 2 -----------|

          // emfy_cell_center = uxBz - vzBx
          const Real emfy_cell_k_i = -prim(IV3, k, j, i) * prim(IB1, k, j, i) +
                                     prim(IV1, k, j, i) * prim(IB3, k, j, i);
          const Real emfy_cell_km1_i = -prim(IV3, k - 1, j, i) * prim(IB1, k - 1, j, i) +
                                       prim(IV1, k - 1, j, i) * prim(IB3, k - 1, j, i);
          const Real emfy_cell_km1_im1 =
              -prim(IV3, k - 1, j, i - 1) * prim(IB1, k - 1, j, i - 1) +
              prim(IV1, k - 1, j, i - 1) * prim(IB3, k - 1, j, i - 1);
          const Real emfy_cell_k_im1 = -prim(IV3, k, j, i - 1) * prim(IB1, k, j, i - 1) +
                                       prim(IV1, k, j, i - 1) * prim(IB3, k, j, i - 1);
          // |------------------------------|

          // |----------- Step 3 -----------|
          const Real rho_ux_face_k_i = cons.flux(X1DIR, IDN, k, j, i);
          const Real rho_ux_face_km1_i = cons.flux(X1DIR, IDN, k - 1, j, i);

          const Real rho_uz_face_k_i = cons.flux(X3DIR, IDN, k, j, i);
          const Real rho_uz_face_k_im1 = cons.flux(X3DIR, IDN, k, j, i - 1);
          // NOTE! what the upwinded scheme really calls for is the sign of ux and uy
          // at the face, but since rho is (should be) positive, using
          // rho_ux and rho_uy should be fine
          // |------------------------------|

          // |----------- Step 4 -----------|
          // Store the edge electric field in the face variable's flux array.
          Real &emfy_corner =
              Bface.template flux<parthenon::TopologicalType::Edge>(X2DIR, 0, k, j, i);
          Real dEy_dz_xp_quarter = 0;
          Real dEy_dz_xp_three_quarter = 0;
          Real dEy_dx_zp_quarter = 0;
          Real dEy_dx_zp_three_quarter = 0;

          // upwinded corner emfs, following GS05
          if (rho_ux_face_km1_i > 0) {
            dEy_dz_xp_quarter = 2.0 * (emfz_face_k_im1 - emfy_cell_km1_im1) / dz;
          } else if (rho_ux_face_km1_i < 0) {
            dEy_dz_xp_quarter = 2.0 * (emfz_face_k_i - emfy_cell_km1_i) / dz;
          } else {
            dEy_dz_xp_quarter = 0.5 * (2.0 * (emfz_face_k_im1 - emfy_cell_km1_im1) / dz +
                                       2.0 * (emfz_face_k_i - emfy_cell_km1_i) / dz);
          }

          if (rho_ux_face_k_i > 0) {
            dEy_dz_xp_three_quarter = 2.0 * (emfy_cell_k_im1 - emfz_face_k_im1) / dz;
          } else if (rho_ux_face_k_i < 0) {
            dEy_dz_xp_three_quarter = 2.0 * (emfy_cell_k_i - emfz_face_k_i) / dz;
          } else {
            dEy_dz_xp_three_quarter =
                0.5 * (2.0 * (emfy_cell_k_im1 - emfz_face_k_im1) / dz +
                       2.0 * (emfy_cell_k_i - emfz_face_k_i) / dz);
          }

          if (rho_uz_face_k_im1 > 0) {
            dEy_dx_zp_quarter = 2.0 * (emfx_face_km1_i - emfy_cell_km1_im1) / dx;
          } else if (rho_uz_face_k_im1 < 0) {
            dEy_dx_zp_quarter = 2.0 * (emfx_face_k_i - emfy_cell_k_im1) / dx;
          } else {
            dEy_dx_zp_quarter = 0.5 * (2.0 * (emfx_face_km1_i - emfy_cell_km1_im1) / dx +
                                       2.0 * (emfx_face_k_i - emfy_cell_k_im1) / dx);
          }

          if (rho_uz_face_k_i > 0) {
            dEy_dx_zp_three_quarter = 2.0 * (emfy_cell_km1_i - emfx_face_km1_i) / dx;
          } else if (rho_uz_face_k_i < 0) {
            dEy_dx_zp_three_quarter = 2.0 * (emfy_cell_k_i - emfx_face_k_i) / dx;
          } else {
            dEy_dx_zp_three_quarter =
                0.5 * (2.0 * (emfy_cell_km1_i - emfx_face_km1_i) / dx +
                       2.0 * (emfy_cell_k_i - emfx_face_k_i) / dx);
          }

          // finally
          emfy_corner = (0.25 * (emfx_face_km1_i + emfx_face_k_i + emfz_face_k_im1 +
                                 emfz_face_k_i) +
                         dz / 8.0 * (dEy_dz_xp_quarter - dEy_dz_xp_three_quarter) +
                         dx / 8.0 * (dEy_dx_zp_quarter - dEy_dx_zp_three_quarter));
        });

    // for x- normal direction (Ex_edges)
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "Assemble Ex_edges", parthenon::DevExecSpace(), 0,
        cons_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e + 1, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          auto &cons = cons_pack(b);
          auto &Bface = Bface_pack(b);
          const auto &prim = prim_pack(b);
          const auto &coords = prim_pack.GetCoords(b);
          const Real dy = coords.Dxc<2>(k, j, i);
          const Real dz = coords.Dxc<3>(k, j, i);

          // |----------- Step 1 -----------|
          // the edge EMFs will be stored in the flux of Bface, Artemis-style (mhd.cpp)
          //                                     y-flux, Bz-var
          const Real emfy_face_k_j = -cons.flux(X2DIR, IB3, k, j, i);
          const Real emfy_face_km1_j = -cons.flux(X2DIR, IB3, k - 1, j, i);
          //                                     z-flux, By-var
          const Real emfz_face_k_j = cons.flux(X3DIR, IB2, k, j, i);
          const Real emfz_face_k_jm1 = cons.flux(X3DIR, IB2, k, j - 1, i);
          //  |------------------------------|

          // |----------- Step 2 -----------|

          // emfy_cell_center = uzBy - vyBz
          const Real emfx_cell_k_j = prim(IV3, k, j, i) * prim(IB2, k, j, i) -
                                     prim(IV2, k, j, i) * prim(IB3, k, j, i);
          const Real emfx_cell_km1_j = prim(IV3, k - 1, j, i) * prim(IB2, k - 1, j, i) -
                                       prim(IV2, k - 1, j, i) * prim(IB3, k - 1, j, i);
          const Real emfx_cell_km1_jm1 =
              prim(IV3, k - 1, j - 1, i) * prim(IB2, k - 1, j - 1, i) -
              prim(IV2, k - 1, j - 1, i) * prim(IB3, k - 1, j - 1, i);
          const Real emfx_cell_k_jm1 = prim(IV3, k, j - 1, i) * prim(IB2, k, j - 1, i) -
                                       prim(IV2, k, j - 1, i) * prim(IB3, k, j - 1, i);
          // |------------------------------|

          // |----------- Step 3 -----------|
          const Real rho_uy_face_k_j = cons.flux(X2DIR, IDN, k, j, i);
          const Real rho_uy_face_km1_j = cons.flux(X2DIR, IDN, k - 1, j, i);

          const Real rho_uz_face_k_j = cons.flux(X3DIR, IDN, k, j, i);
          const Real rho_uz_face_k_jm1 = cons.flux(X3DIR, IDN, k, j - 1, i);
          // NOTE! what the upwinded scheme really calls for is the sign of ux and uy
          // at the face, but since rho is (should be) positive, using
          // rho_ux and rho_uy should be fine
          // |------------------------------|

          // |----------- Step 4 -----------|
          // Store the edge electric field in the face variable's flux array.
          Real &emfx_corner =
              Bface.template flux<parthenon::TopologicalType::Edge>(X1DIR, 0, k, j, i);
          Real dEx_dz_yp_quarter = 0;
          Real dEx_dz_yp_three_quarter = 0;
          Real dEx_dy_zp_quarter = 0;
          Real dEx_dy_zp_three_quarter = 0;

          // upwinded corner emfs, following GS05
          if (rho_uy_face_km1_j > 0) {
            dEx_dz_yp_quarter = 2.0 * (emfz_face_k_jm1 - emfx_cell_km1_jm1) / dz;
          } else if (rho_uy_face_km1_j < 0) {
            dEx_dz_yp_quarter = 2.0 * (emfz_face_k_j - emfx_cell_km1_j) / dz;
          } else {
            dEx_dz_yp_quarter = 0.5 * (2.0 * (emfz_face_k_jm1 - emfx_cell_km1_jm1) / dz +
                                       2.0 * (emfz_face_k_j - emfx_cell_km1_j) / dz);
          }

          if (rho_uy_face_k_j > 0) {
            dEx_dz_yp_three_quarter = 2.0 * (emfx_cell_k_jm1 - emfz_face_k_jm1) / dz;
          } else if (rho_uy_face_k_j < 0) {
            dEx_dz_yp_three_quarter = 2.0 * (emfx_cell_k_j - emfz_face_k_j) / dz;
          } else {
            dEx_dz_yp_three_quarter =
                0.5 * (2.0 * (emfx_cell_k_jm1 - emfz_face_k_jm1) / dz +
                       2.0 * (emfx_cell_k_j - emfz_face_k_j) / dz);
          }

          if (rho_uz_face_k_jm1 > 0) {
            dEx_dy_zp_quarter = 2.0 * (emfy_face_km1_j - emfx_cell_km1_jm1) / dy;
          } else if (rho_uz_face_k_jm1 < 0) {
            dEx_dy_zp_quarter = 2.0 * (emfy_face_k_j - emfx_cell_k_jm1) / dy;
          } else {
            dEx_dy_zp_quarter = 0.5 * (2.0 * (emfy_face_km1_j - emfx_cell_km1_jm1) / dy +
                                       2.0 * (emfy_face_k_j - emfx_cell_k_jm1) / dy);
          }

          if (rho_uz_face_k_j > 0) {
            dEx_dy_zp_three_quarter = 2.0 * (emfx_cell_km1_j - emfy_face_km1_j) / dy;
          } else if (rho_uz_face_k_j < 0) {
            dEx_dy_zp_three_quarter = 2.0 * (emfx_cell_k_j - emfy_face_k_j) / dy;
          } else {
            dEx_dy_zp_three_quarter =
                0.5 * (2.0 * (emfx_cell_km1_j - emfy_face_km1_j) / dy +
                       2.0 * (emfx_cell_k_j - emfy_face_k_j) / dy);
          }

          // finally
          emfx_corner = (0.25 * (emfy_face_km1_j + emfy_face_k_j + emfz_face_k_jm1 +
                                 emfz_face_k_j) +
                         dz / 8.0 * (dEx_dz_yp_quarter - dEx_dz_yp_three_quarter) +
                         dy / 8.0 * (dEx_dy_zp_quarter - dEx_dy_zp_three_quarter));
        });
  }

  return TaskStatus::complete;
}

TaskStatus UpdateWithFluxEmfCurl(MeshData<Real> *mu0, MeshData<Real> *mu1,
                                 const Real gam0, const Real gam1, const Real beta_dt) {
  auto pmb = mu0->GetBlockData(0)->GetBlockPointer();
  const int ndim = pmb->pmy_mesh->ndim;

  // the edge EMFs will be stored in the fluxes of Bface
  auto B0_pack = mu0->PackVariablesAndFluxes(std::vector<std::string>{"Bface"});
  auto B1_pack = mu1->PackVariablesAndFluxes(std::vector<std::string>{"Bface"});

  IndexRange ib = mu0->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  IndexRange jb = mu0->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = mu0->GetBlockData(0)->GetBoundsK(IndexDomain::interior);

  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "ApplyFaceUpdate::X1", parthenon::DevExecSpace(), 0,
      B0_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const auto &coords = B0_pack.GetCoords(b);

        auto &B0 = B0_pack(b);
        auto &B1 = B1_pack(b);

        B0(TE::F1, 0, k, j, i) = 
          Hydro::CTMHD::StageB1FaceValue(
            B0, B1, coords, ndim, k, j, i,
            gam0, gam1, beta_dt);

      });
  if (ndim >= 2) {
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "ApplyFaceUpdate::X2", parthenon::DevExecSpace(), 0,
        B0_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e + 1, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto &coords = B0_pack.GetCoords(b);

          auto &B0 = B0_pack(b);
          auto &B1 = B1_pack(b);

          B0(TE::F2, 0, k, j, i) = 
            Hydro::CTMHD::StageB2FaceValue(
              B0, B1, coords, ndim, k, j, i,
              gam0, gam1, beta_dt);

        });
  }
  if (ndim >= 3) {
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "ApplyFaceUpdate::X3", parthenon::DevExecSpace(), 0,
        B0_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto &coords = B0_pack.GetCoords(b);

          auto &B0 = B0_pack(b);
          auto &B1 = B1_pack(b);

          B0(TE::F3, 0, k, j, i) = 
            Hydro::CTMHD::StageB3FaceValue(
              B0, B1, coords, ndim, k, j, i,
              gam0, gam1, beta_dt);

        });
  }
  return TaskStatus::complete;
}

void center_Mag_Field(MeshData<Real> *md) {
  auto pmb = md->GetBlockData(0)->GetBlockPointer();
  auto hydro_pkg = pmb->packages.Get("Hydro");
  const bool correct_ct_energy = hydro_pkg->Param<bool>("ct_energy_correction");
  const int ndim = pmb->pmy_mesh->ndim;

  auto cons_pack = md->PackVariables(std::vector<std::string>{"cons"});
  // the edge EMFs will be stored in the fluxes of Bface
  auto Bface_pack = md->PackVariables(std::vector<std::string>{"Bface"});

  IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::entire);
  IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::entire);
  IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::entire);

  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "center_Mag_field", parthenon::DevExecSpace(), 0,
      cons_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &cons = cons_pack(b);
        const auto &Bface = Bface_pack(b);

        const Real b1_god = cons(IB1, k, j, i);
        const Real b2_god = cons(IB2, k, j, i);
        const Real b3_god = cons(IB3, k, j, i);

        const Real b1_ct =
            0.5 * (Bface(TE::F1, 0, k, j, i + 1) + Bface(TE::F1, 0, k, j, i));
        const Real b2_ct =
            (ndim >= 2)
                ? 0.5 * (Bface(TE::F2, 0, k, j + 1, i) + Bface(TE::F2, 0, k, j, i))
                : b2_god;
        const Real b3_ct =
            (ndim >= 3)
                ? 0.5 * (Bface(TE::F3, 0, k + 1, j, i) + Bface(TE::F3, 0, k, j, i))
                : b3_god;

        // Mignone/Del Zanna (2021) "Systematic Construction of Upwind CT schemes for MHD"
        // mention that this may be needed to avoid negative pressures (paragraph under
        // eq. 61), but I believe that it removes energy conservation, so it's implemented
        // as a user option for now...
        if (correct_ct_energy) {
          const Real emag_god = 0.5 * (SQR(b1_god) + SQR(b2_god) + SQR(b3_god));
          const Real emag_ct = 0.5 * (SQR(b1_ct) + SQR(b2_ct) + SQR(b3_ct));
          cons(IEN, k, j, i) += emag_ct - emag_god;
        }

        cons(IB1, k, j, i) = b1_ct;
        cons(IB2, k, j, i) = b2_ct;
        cons(IB3, k, j, i) = b3_ct;
      });
}

TaskStatus FirstOrderFluxCorrectCT(
    MeshData<Real> *mu0, MeshData<Real> *mu1,
    const Real gam0, const Real gam1, const Real beta_dt)
{
  // Diagnostic only: predict the source-free FV/CT stage without modifying
  // conserved variables, staggered fields, face fluxes or edge EMFs.
  auto pmb = mu0->GetBlockData(0)->GetBlockPointer();
  IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
  IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
  IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);

  const auto &mu0_cons_pack =
      mu0->PackVariablesAndFluxes(std::vector<std::string>{"cons"});
  const auto &mu1_cons_pack = mu1->PackVariables(std::vector<std::string>{"cons"});

  const auto &mu0_Bface_pack =
      mu0->PackVariablesAndFluxes(std::vector<std::string>{"Bface"});
  const auto &mu1_Bface_pack =
      mu1->PackVariablesAndFluxes(std::vector<std::string>{"Bface"});
  auto pkg = pmb->packages.Get("Hydro");

  const auto &trial_pack =
      mu0->PackVariables(std::vector<std::string>{"ct_fofc_trial"});

  const bool correct_ct_energy = pkg->Param<bool>("ct_energy_correction");

  const int ndim = pmb->pmy_mesh->ndim;

  constexpr int NVAR = IB3 + 1; // Eight physical CT-MHD components, no GLM psi.
  std::int64_t num_bad = 0;

    Kokkos::parallel_reduce(
        "DiagnoseCTTrialState",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
            DevExecSpace(), {0, kb.s, jb.s, ib.s},
            {mu0_cons_pack.GetDim(5), kb.e + 1, jb.e + 1, ib.e + 1},
            {1, 1, 1, ib.e + 1 - ib.s}),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                      std::int64_t &lnum_bad) {
          const auto &coords = mu0_cons_pack.GetCoords(b);
          const auto &mu0_cons = mu0_cons_pack(b);
          Real new_cons[NVAR];
          for (auto v = 0; v < NVAR; v++) {
            new_cons[v] =
                gam0 * mu0_cons(v, k, j, i) + gam1 * mu1_cons_pack(b, v, k, j, i) +
                beta_dt *
                    parthenon::Update::FluxDivHelper(v, k, j, i, ndim, coords, mu0_cons);
          }

          // Update magnetic field and put it in new_cons[IB1:IB3]
          Hydro::CTMHD::PredictCTStageConserved(
            mu0_Bface_pack(b), mu1_Bface_pack(b),
            coords, ndim,
            k, j, i,
            gam0, gam1,
            beta_dt,
            correct_ct_energy,
            new_cons);

          for (int v = 0; v < NVAR; ++v){
            trial_pack(b, v, k, j, i) = new_cons[v];
          }

          // helper to check dens or thermal energy
          // is negative or nan
          if (!IsCTStateAdmissible(new_cons)) {
            ++lnum_bad;
          }
          

        },
        Kokkos::Sum<std::int64_t>(num_bad));

  const std::int64_t num_cells =
      static_cast<std::int64_t>(mu0_cons_pack.GetDim(5)) * (kb.e - kb.s + 1) *
      (jb.e - jb.s + 1) * (ib.e - ib.s + 1);
  std::cout << "[CT trial diagnostic] rank=" << parthenon::Globals::my_rank
            << " local_pack_cells=" << num_cells << " invalid_trial_cells=" << num_bad
            << std::endl;

  return TaskStatus::complete;

}

// This function generates low order flux candidates
// on all blocks in the MeshData pack. When a cell is tagged as
// troubled, we will replace its face fluxes with the ones
// already stored in here
TaskStatus CalculateLowOrderFluxesCT(MeshData<Real> *md)
{
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  auto hydro_pkg = pmb->packages.Get("Hydro");
  const auto eos = hydro_pkg->Param<AdiabaticCTMHDEOS>("eos");
  const int ndim = pmb->pmy_mesh->ndim;


  auto prim_pack =
      md->PackVariables(std::vector<std::string>{"prim"});

  auto Bface_pack =
      md->PackVariables(std::vector<std::string>{"Bface"});

  auto low_flux_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_low_flux"});



  IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);



  const int j_pad = (ndim >= 2) ? 1 : 0;
  const int k_pad = (ndim >= 3) ? 1 : 0;

  const int ibs = ib.s;
  const int ibe = ib.e + 1;
  const int jbs = jb.s - j_pad;
  const int jbe = jb.e + j_pad;
  const int kbs = kb.s - k_pad;
  const int kbe = kb.e + k_pad;


  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "CT first order flux correction on X1 face", parthenon::DevExecSpace(), 0,
      low_flux_pack.GetDim(5) - 1, kbs, kbe, jbs, jbe, ibs, ibe,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const auto &prim = prim_pack(b);
        const auto &Bface = Bface_pack(b);
        CTFaceFluxOutput output{low_flux_pack(b)};

        const Real b_normal = Bface(TE::F1, 0, k, j, i);

        ::Riemann<Fluid::ctmhd, RiemannSolver::llf>::Solve(
            eos, k, j, i, IV1, prim, output, b_normal);
      });

  if (ndim >=2){

    const int ibs = ib.s - 1;
    const int ibe = ib.e + 1;
    const int jbs = jb.s;
    const int jbe = jb.e + 1;
    const int kbs = kb.s - k_pad;
    const int kbe = kb.e + k_pad;
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT first order flux correction on X2 face", parthenon::DevExecSpace(), 0,
        low_flux_pack.GetDim(5) - 1, kbs, kbe, jbs, jbe, ibs, ibe,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto &prim = prim_pack(b);
          const auto &Bface = Bface_pack(b);
          CTFaceFluxOutput output{low_flux_pack(b)};

          const Real b_normal = Bface(TE::F2, 0, k, j, i);

          ::Riemann<Fluid::ctmhd, RiemannSolver::llf>::Solve(
              eos, k, j, i, IV2, prim, output, b_normal);
        });
      }

  if (ndim >2){

    const int ibs = ib.s - 1;
    const int ibe = ib.e + 1;
    const int jbs = jb.s - 1;
    const int jbe = jb.e + 1;
    const int kbs = kb.s;
    const int kbe = kb.e + 1;
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT first order flux correction on X3 face", parthenon::DevExecSpace(), 0,
        low_flux_pack.GetDim(5) - 1, kbs, kbe, jbs, jbe, ibs, ibe,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto &prim = prim_pack(b);
          const auto &Bface = Bface_pack(b);
          CTFaceFluxOutput output{low_flux_pack(b)};

          const Real b_normal = Bface(TE::F3, 0, k, j, i);

          ::Riemann<Fluid::ctmhd, RiemannSolver::llf>::Solve(
              eos, k, j, i, IV3, prim, output, b_normal);
        });
      }
  return TaskStatus::complete;

}

TaskStatus DiagnoseLowOrderFluxesCT(MeshData<Real> *md, const int stage) {
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  auto pkg = pmb->packages.Get("Hydro");
  PARTHENON_REQUIRE(pkg->Param<Fluid>("fluid") == Fluid::ctmhd &&
                        pmb->pmy_mesh->nbtotal == 1 && md->NumBlocks() == 1 &&
                        !pmb->pmy_mesh->multilevel,
                    "CT candidate diagnostic currently requires single-block "
                    "uniform CT-contact.");
  const int ndim = pmb->pmy_mesh->ndim;
  const auto eos = pkg->Param<AdiabaticCTMHDEOS>("eos");
  const auto ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
  const auto jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
  const auto kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);
  const int nx = ib.e - ib.s + 1;
  const int ny = jb.e - jb.s + 1;
  const int nz = kb.e - kb.s + 1;
  auto cons = md->GetBlockData(0)->PackVariablesAndFluxes(
      std::vector<std::string>{"cons"});
  auto prim = md->GetBlockData(0)->PackVariables(std::vector<std::string>{"prim"});
  auto magnetic = md->GetBlockData(0)->PackVariablesAndFluxes(
      std::vector<std::string>{"Bface"});
  auto candidate = md->GetBlockData(0)->PackVariables(
      std::vector<std::string>{"ct_fofc_low_flux"});
  const int nvar = cons.GetDim(4);
  PARTHENON_REQUIRE(candidate.GetDim(4) == nvar && prim.GetDim(4) == nvar,
                    "CT candidate diagnostic requires matching variable counts.");

  // Only initialized physical regions: interior cons/prim, active physical faces,
  // and physical edges on which production EMFs were assembled. No inactive Bface
  // components, 1D EMFs, ghost padding, or low-order EMFs are inspected.
  const Kokkos::Array<std::int64_t, 3> faces = {
      static_cast<std::int64_t>(nx + 1) * ny * nz,
      (ndim >= 2) ? static_cast<std::int64_t>(nx) * (ny + 1) * nz : 0,
      (ndim >= 3) ? static_cast<std::int64_t>(nx) * ny * (nz + 1) : 0};
  const Kokkos::Array<std::int64_t, 3> edges = {
      (ndim == 3) ? static_cast<std::int64_t>(nx) * (ny + 1) * (nz + 1) : 0,
      (ndim == 3) ? static_cast<std::int64_t>(nx + 1) * ny * (nz + 1) : 0,
      (ndim >= 2) ? static_cast<std::int64_t>(nx + 1) * (ny + 1) * nz : 0};
  const std::int64_t cell_entries =
      static_cast<std::int64_t>(nx) * ny * nz * 2 * nvar;
  const std::int64_t face_entries = (faces[0] + faces[1] + faces[2]) * (nvar + 1);
  const std::int64_t entries =
      cell_entries + face_entries + edges[0] + edges[1] + edges[2];
  Kokkos::View<Real *, parthenon::DevMemSpace> snapshot("ct_candidate_snapshot", entries);

  // Snapshot and comparison traverse exactly the same initialized entries.
  // Independent storage is essential: OneCopy stage aliases are not snapshots.
  auto snapshot_or_check = [&](const bool save) {
    std::int64_t changed_or_nonfinite = 0;
    Kokkos::parallel_reduce(
        "CTCandidateProductionSnapshot",
        Kokkos::RangePolicy<parthenon::DevExecSpace, Kokkos::IndexType<std::int64_t>>(
            0, entries),
        KOKKOS_LAMBDA(const std::int64_t entry, std::int64_t &bad) {
          Real value;
          if (entry < cell_entries) {
            const int v = entry % (2 * nvar);
            const std::int64_t cell = entry / (2 * nvar);
            const int i = ib.s + cell % nx;
            const int j = jb.s + (cell / nx) % ny;
            const int k = kb.s + cell / (static_cast<std::int64_t>(nx) * ny);
            value = (v < nvar) ? cons(v, k, j, i) : prim(v - nvar, k, j, i);
          } else if (entry < cell_entries + face_entries) {
            const int v = (entry - cell_entries) % (nvar + 1);
            std::int64_t face = (entry - cell_entries) / (nvar + 1);
            int d = 0;
            while (d < 2 && face >= faces[d]) {
              face -= faces[d];
              ++d;
            }
            const int ni = nx + (d == 0);
            const int nj = ny + (d == 1);
            const int i = ib.s + face % ni;
            const int j = jb.s + (face / ni) % nj;
            const int k = kb.s + face / (static_cast<std::int64_t>(ni) * nj);
            const auto el = (d == 0) ? TE::F1 : ((d == 1) ? TE::F2 : TE::F3);
            value = (v < nvar) ? cons.flux(d + 1, v, k, j, i)
                               : magnetic(el, 0, k, j, i);
          } else {
            std::int64_t edge = entry - cell_entries - face_entries;
            int d = 0;
            while (d < 2 && edge >= edges[d]) {
              edge -= edges[d];
              ++d;
            }
            const int ni = nx + (d != 0);
            const int nj = ny + (d != 1);
            const int i = ib.s + edge % ni;
            const int j = jb.s + (edge / ni) % nj;
            const int k = kb.s + edge / (static_cast<std::int64_t>(ni) * nj);
            value = magnetic.template flux<parthenon::TopologicalType::Edge>(
                d + 1, 0, k, j, i);
          }
          if (save) {
            snapshot(entry) = value;
            if (!Kokkos::isfinite(value)) ++bad;
          } else if (!Kokkos::isfinite(value) || value != snapshot(entry)) {
            ++bad;
          }
        },
        Kokkos::Sum<std::int64_t>(changed_or_nonfinite));
    return changed_or_nonfinite;
  };
  const auto initial_nonfinite = snapshot_or_check(true);

  // Build the expected stencil independently of the generator's local bounds.
  // Normal direction: physical faces. Active transverse directions: one halo.
  const Real nan_value = std::numeric_limits<Real>::quiet_NaN();
  for (int d = 0; d < ndim; ++d) {
    const int il = ib.s - (d != 0);
    const int iu = ib.e + 1;
    const int jl = jb.s - ((ndim >= 2) && (d != 1));
    const int ju = jb.e + (ndim >= 2);
    const int kl = kb.s - ((ndim == 3) && (d != 2));
    const int ku = kb.e + (ndim == 3);
    const auto el = (d == 0) ? TE::F1 : ((d == 1) ? TE::F2 : TE::F3);
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "PoisonCTFluxCandidates", parthenon::DevExecSpace(),
        kl, ku, jl, ju, il, iu,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
          for (int v = 0; v < nvar; ++v) candidate(el, v, k, j, i) = nan_value;
        });
  }
  Kokkos::fence();
  CalculateLowOrderFluxesCT(md);
  Kokkos::fence();

  // Fresh per-block allocation, including independent flux arrays. The reference
  // uses the current inputs but writes only scratch cons.flux, never live fluxes.
  parthenon::MeshBlockData<Real> reference_data("ct_candidate_reference");
  reference_data.Initialize(pmb, std::vector<std::string>{"cons"});
  auto reference_flux = reference_data.PackVariablesAndFluxes(
      std::vector<std::string>{"cons"});
  const Real tolerance = 1.0e-12;
  bool all_passed = initial_nonfinite == 0;
  for (int d = 0; d < ndim; ++d) {
    const int il = ib.s - (d != 0);
    const int iu = ib.e + 1;
    const int jl = jb.s - ((ndim >= 2) && (d != 1));
    const int ju = jb.e + (ndim >= 2);
    const int kl = kb.s - ((ndim == 3) && (d != 2));
    const int ku = kb.e + (ndim == 3);
    const auto el = (d == 0) ? TE::F1 : ((d == 1) ? TE::F2 : TE::F3);
    Real max_scaled_error = 0.0;
    std::int64_t nonfinite = 0;
    std::int64_t nonzero_normal = 0;
    Kokkos::parallel_reduce(
        "CheckCTFluxCandidates",
        Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<3>>(
            {kl, jl, il}, {ku + 1, ju + 1, iu + 1}),
        KOKKOS_LAMBDA(const int k, const int j, const int i, Real &max_error,
                      std::int64_t &bad, std::int64_t &normal_bad) {
          auto output = reference_flux;
          for (int v = 0; v < nvar; ++v) output.flux(d + 1, v, k, j, i) = nan_value;
          ::Riemann<Fluid::ctmhd, RiemannSolver::llf>::Solve(
              eos, k, j, i, d + 1, prim, output, magnetic(el, 0, k, j, i));
          for (int v = 0; v < nvar; ++v) {
            const Real actual = candidate(el, v, k, j, i);
            const Real expected = output.flux(d + 1, v, k, j, i);
            if (!Kokkos::isfinite(actual) || !Kokkos::isfinite(expected)) {
              ++bad;
              continue;
            }
            if (v == IB1 + d && actual != 0.0) ++normal_bad;
            const Real error = Kokkos::fabs(actual - expected) /
                Kokkos::fmax(1.0, Kokkos::fmax(Kokkos::fabs(actual),
                                              Kokkos::fabs(expected)));
            if (!Kokkos::isfinite(error)) ++bad;
            else max_error = Kokkos::fmax(max_error, error);
          }
        },
        Kokkos::Max<Real>(max_scaled_error), Kokkos::Sum<std::int64_t>(nonfinite),
        Kokkos::Sum<std::int64_t>(nonzero_normal));
    const std::int64_t count =
        static_cast<std::int64_t>(iu - il + 1) * (ju - jl + 1) * (ku - kl + 1);
    const bool passed = nonfinite == 0 && nonzero_normal == 0 &&
                        max_scaled_error <= tolerance;
    all_passed = all_passed && passed;
    std::ostringstream message;
    message << std::scientific << std::setprecision(16)
            << "[CT candidate diagnostic] rank=" << parthenon::Globals::my_rank
            << " stage=" << stage << " ndim=" << ndim << " direction=" << d + 1
            << " faces_checked=" << count << " components=" << nvar
            << " max_scaled_error=" << max_scaled_error << " tolerance=" << tolerance
            << " nonfinite=" << nonfinite << " nonzero_normal_fluxes=" << nonzero_normal
            << " status=" << (passed ? "PASS" : "FAIL");
    std::cout << message.str() << std::endl;
  }
  const auto changed = snapshot_or_check(false);
  all_passed = all_passed && changed == 0;
  std::cout << "[CT candidate preservation] rank=" << parthenon::Globals::my_rank
            << " stage=" << stage << " entries_checked=" << entries
            << " initial_nonfinite=" << initial_nonfinite
            << " changed_or_nonfinite=" << changed
            << " status=" << ((initial_nonfinite == 0 && changed == 0) ? "PASS" : "FAIL")
            << std::endl;
  PARTHENON_REQUIRE(all_passed, "CT low-order candidate diagnostic failed.");
  return TaskStatus::complete;
}

// diagnostic only -- checking if predicted stage update
// is actually equal to the real stage update value
TaskStatus CompareCTTrialState(MeshData<Real> *mu0, const int stage)
{
  auto pmb = mu0->GetBlockData(0)->GetBlockPointer();
  IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
  IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
  IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);

  const auto &mu0_cons_pack = mu0->PackVariables(std::vector<std::string>{"cons"});
  const auto &mu0_trial_cons_pack = mu0->PackVariables(std::vector<std::string>{"ct_fofc_trial"});


  constexpr int NVAR = IB3 + 1; // Eight physical CT-MHD components, no GLM psi.
  Real max_abs_error;
  Real max_scaled_error;
  std::int64_t num_nonfinite = 0;

    Kokkos::parallel_reduce(
        "CompareCTTrialState",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
            DevExecSpace(), {0, kb.s, jb.s, ib.s},
            {mu0_cons_pack.GetDim(5), kb.e + 1, jb.e + 1, ib.e + 1},
            {1, 1, 1, ib.e + 1 - ib.s}),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                      Real &lmax_abs_error, Real &lmax_scaled_error, std::int64_t &lnum_nonfinite) {
          const auto &cons = mu0_cons_pack(b);
          const auto &trial_cons = mu0_trial_cons_pack(b);
          for (int v = 0; v < NVAR; ++v){
            const Real predicted = trial_cons(v, k, j, i);
            const Real actual = cons(v, k, j, i);

            if (!Kokkos::isfinite(predicted) || !Kokkos::isfinite(actual)) {
              ++lnum_nonfinite;
              continue;
            }

            const Real d = Kokkos::fabs(predicted - actual);

            if (!Kokkos::isfinite(d)) {
              ++lnum_nonfinite;
              continue;
            }

            const Real s = Kokkos::fmax(
                1.0, Kokkos::fmax(Kokkos::fabs(predicted), Kokkos::fabs(actual)));
            const Real r = d / s;

            lmax_abs_error = Kokkos::fmax(lmax_abs_error, d);
            lmax_scaled_error = Kokkos::fmax(lmax_scaled_error, r);
          }
        },
        Kokkos::Max<Real>(max_abs_error),
        Kokkos::Max<Real>(max_scaled_error),
        Kokkos::Sum<std::int64_t>(num_nonfinite));

  const std::int64_t num_cells =
      static_cast<std::int64_t>(mu0_cons_pack.GetDim(5)) * (kb.e - kb.s + 1) *
      (jb.e - jb.s + 1) * (ib.e - ib.s + 1);
  const bool agrees =
      num_nonfinite == 0 && max_scaled_error <= 1.0e-12;

  std::ostringstream message;
  message << std::scientific << std::setprecision(16)
          << "[CT trial comparison] rank=" << parthenon::Globals::my_rank
          << " stage=" << stage
          << " local_pack_cells=" << num_cells
          << " max_abs_error=" << max_abs_error
          << " max_scaled_error=" << max_scaled_error
          << " nonfinite_comparisons=" << num_nonfinite
          << " status=" << (agrees ? "PASS" : "FAIL");

  std::cout << message.str() << std::endl;

  return TaskStatus::complete;

}

namespace {

// Independent host reference in normal/tangent coordinates, used only by the
// synthetic LLF diagnostic. Do not reuse the solver's flux or wave-speed formulas.
void CTLLFReferenceState(const Real *q, const Real b_normal, const Real gamma,
                         Real *u, Real *flux, Real &signal_speed) {
  const Real rho = q[IDN];
  const Real pressure = q[IPR];
  const Real velocity[3] = {q[IV1], q[IV2], q[IV3]};
  const Real magnetic[3] = {b_normal, q[IB2], q[IB3]};
  Real velocity_squared = 0.0;
  Real magnetic_squared = 0.0;
  Real velocity_dot_magnetic = 0.0;
  for (int d = 0; d < 3; ++d) {
    velocity_squared += velocity[d] * velocity[d];
    magnetic_squared += magnetic[d] * magnetic[d];
    velocity_dot_magnetic += velocity[d] * magnetic[d];
  }

  const Real energy = pressure / (gamma - 1.0) +
                      0.5 * rho * velocity_squared + 0.5 * magnetic_squared;
  const Real total_pressure = pressure + 0.5 * magnetic_squared;
  u[IDN] = rho;
  u[IEN] = energy;
  flux[IDN] = rho * velocity[0];
  flux[IEN] = (energy + total_pressure) * velocity[0] -
              b_normal * velocity_dot_magnetic;
  for (int d = 0; d < 3; ++d) {
    u[IM1 + d] = rho * velocity[d];
    u[IB1 + d] = magnetic[d];
    flux[IM1 + d] = rho * velocity[0] * velocity[d] - b_normal * magnetic[d];
    if (d == 0) flux[IM1 + d] += total_pressure;
    flux[IB1 + d] = velocity[0] * magnetic[d] - b_normal * velocity[d];
  }

  // Characteristic speed evaluated independently of eos.FastMagnetosonicSpeed.
  const Real sound_squared = gamma * pressure / rho;
  const Real alfven_squared = magnetic_squared / rho;
  const Real normal_alfven_squared = b_normal * b_normal / rho;
  const Real sum = sound_squared + alfven_squared;
  const Real discriminant =
      std::max(0.0, sum * sum - 4.0 * sound_squared * normal_alfven_squared);
  signal_speed = std::abs(velocity[0]) +
                 std::sqrt(0.5 * (sum + std::sqrt(discriminant)));
}

} // namespace

TaskStatus TestCTLLFFluxes(MeshData<Real> *md) {
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  auto hydro_pkg = pmb->packages.Get("Hydro");
  PARTHENON_REQUIRE(hydro_pkg->Param<Fluid>("fluid") == Fluid::ctmhd,
                    "CT LLF self-test requires fluid=ctmhd.");
  PARTHENON_REQUIRE(pmb->pmy_mesh->ndim == 3,
                    "CT LLF self-test requires a 3D mesh to test all face directions.");
  const auto eos = hydro_pkg->Param<AdiabaticCTMHDEOS>("eos");
  const Real gamma = eos.GetGamma();
  PARTHENON_REQUIRE(std::isfinite(gamma) && gamma > 1.0,
                    "CT LLF self-test requires a finite gamma greater than one.");

  // Initialize from the MeshBlock, not its live MeshBlockData: even a non-shallow
  // copy of MeshBlockData shares OneCopy fields. This allocates independent prim,
  // cons, associated cons fluxes, and candidate face storage without registering
  // another live stage or touching the live candidate field.
  parthenon::MeshBlockData<Real> scratch("ct_llf_test");
  scratch.Initialize(pmb, std::vector<std::string>{"prim", "cons", "ct_fofc_low_flux"});

  auto prim = scratch.PackVariables(std::vector<std::string>{"prim"});
  auto cons = scratch.PackVariablesAndFluxes(std::vector<std::string>{"cons"});
  auto low_flux =
      scratch.PackVariables(std::vector<std::string>{"ct_fofc_low_flux"});
  const int num_vars = cons.GetDim(4);
  PARTHENON_REQUIRE(prim.GetDim(4) == num_vars && low_flux.GetDim(4) == num_vars &&
                        num_vars >= IB3 + 1,
                    "CT LLF self-test requires matching physical/scalar variable packs.");

  const auto ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
  const auto jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
  const auto kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);
  const int i = ib.s;
  const int j = jb.s;
  const int k = kb.s;
  PARTHENON_REQUIRE(i > 0 && j > 0 && k > 0,
                    "CT LLF self-test requires one lower ghost cell in each direction.");

  constexpr int NUM_CASES = 6;
  const char *case_names[NUM_CASES] = {
      "uniform_positive", "uniform_negative", "uniform_normal_override",
      "jump_positive", "jump_negative", "jump_normal_override"};
  const Real b_normal = 0.5;
  const Real tolerance = 1.0e-12;
  const Real nan_value = std::numeric_limits<Real>::quiet_NaN();

  // States are stored in normal/tangent coordinates, independently of direction.
  // Include configured passive scalars without adding fields to the live package.
  Kokkos::View<Real ***, parthenon::DevMemSpace> states(
      "ct_llf_test_states", NUM_CASES, 2, num_vars);
  auto states_host = Kokkos::create_mirror_view(states);
  const std::array<Real, IB3 + 1> left =
      {1.2, 0.35, -0.2, 0.15, 0.9, b_normal, 0.4, -0.3};
  const std::array<Real, IB3 + 1> right =
      {0.7, -0.1, 0.25, -0.3, 1.1, b_normal, -0.2, 0.6};
  for (int c = 0; c < NUM_CASES; ++c) {
    for (int v = 0; v < num_vars; ++v) {
      states_host(c, 0, v) = (v <= IB3) ? left[v] : 0.25;
      states_host(c, 1, v) = (v <= IB3) ? ((c < 3) ? left[v] : right[v])
                                       : ((c < 3) ? 0.25 : 0.75);
    }
    if (c == 1) {
      states_host(c, 0, IV1) = -0.35;
      states_host(c, 1, IV1) = -0.35;
    } else if (c == 4) {
      // Equal densities keep this mass flux negative for any valid gamma,
      // while pressure, velocity, transverse B, and scalar concentrations jump.
      states_host(c, 1, IDN) = left[IDN];
      states_host(c, 0, IV1) = -0.9;
      states_host(c, 1, IV1) = -0.55;
    }
    if (c == 2 || c == 5) {
      // Must not affect fluxes: the supplied normal field overrides both inputs.
      states_host(c, 0, IB1) = -1.7;
      states_host(c, 1, IB1) = 2.3;
    }
  }
  Kokkos::deep_copy(states, states_host);

  Kokkos::View<Real ***, parthenon::DevMemSpace> measured(
      "ct_llf_test_fluxes", NUM_CASES, 3, num_vars);
  Kokkos::View<Real ***, parthenon::DevMemSpace> adapter_measured(
      "ct_llf_test_adapter_fluxes", NUM_CASES, 3, num_vars);
  // One device work item intentionally reuses the same two scratch cells. Running
  // cases concurrently would race on these packs. No live simulation data is used.
  Kokkos::parallel_for(
      "TestCTLLFFluxes", Kokkos::RangePolicy<parthenon::DevExecSpace>(0, 1),
      KOKKOS_LAMBDA(const int /*unused*/) {
        auto test_cons = cons;
        CTFaceFluxOutput face_output{low_flux};
        for (int c = 0; c < NUM_CASES; ++c) {
          for (int d = 0; d < 3; ++d) {
            const int ivx = IV1 + d;
            const auto face_element = (d == 0) ? TE::F1 : ((d == 1) ? TE::F2 : TE::F3);
            const int kl = k - (d == 2);
            const int jl = j - (d == 1);
            const int il = i - (d == 0);
            for (int v = 0; v < num_vars; ++v) {
              prim(v, kl, jl, il) = states(c, 0, v);
              prim(v, k, j, i) = states(c, 1, v);
              test_cons.flux(ivx, v, k, j, i) = nan_value;
              low_flux(face_element, v, k, j, i) = nan_value;
            }
            for (int t = 0; t < 3; ++t) {
              const int global_component = (d + t) % 3;
              prim(IV1 + global_component, kl, jl, il) = states(c, 0, IV1 + t);
              prim(IV1 + global_component, k, j, i) = states(c, 1, IV1 + t);
              prim(IB1 + global_component, kl, jl, il) = states(c, 0, IB1 + t);
              prim(IB1 + global_component, k, j, i) = states(c, 1, IB1 + t);
            }

            ::Riemann<Fluid::ctmhd, RiemannSolver::llf>::Solve(
                eos, k, j, i, ivx, prim, test_cons, b_normal);
            ::Riemann<Fluid::ctmhd, RiemannSolver::llf>::Solve(
                eos, k, j, i, ivx, prim, face_output, b_normal);

            // Return fluxes to normal/tangent ordering for reference and cyclic checks.
            for (int v = 0; v < num_vars; ++v) {
              int global_v = v;
              if (v >= IM1 && v <= IM3) global_v = IM1 + (d + v - IM1) % 3;
              if (v >= IB1 && v <= IB3) global_v = IB1 + (d + v - IB1) % 3;
              measured(c, d, v) = test_cons.flux(ivx, global_v, k, j, i);
              // Read the actual face field, not the adapter: otherwise the same
              // wrong direction mapping in writing and reading could cancel out.
              adapter_measured(c, d, v) = low_flux(face_element, global_v, k, j, i);
            }
          }
        }
      });
  // A host mirror may alias host-accessible device storage, so fence explicitly
  // before inspection and before the scratch container can be destroyed.
  Kokkos::fence();
  const auto measured_host =
      Kokkos::create_mirror_view_and_copy(parthenon::HostMemSpace(), measured);
  const auto adapter_measured_host =
      Kokkos::create_mirror_view_and_copy(parthenon::HostMemSpace(), adapter_measured);

  bool all_passed = true;
  for (int c = 0; c < NUM_CASES; ++c) {
    Real ul[IB3 + 1], ur[IB3 + 1], fl[IB3 + 1], fr[IB3 + 1];
    Real ql[IB3 + 1], qr[IB3 + 1];
    for (int v = 0; v <= IB3; ++v) {
      ql[v] = states_host(c, 0, v);
      qr[v] = states_host(c, 1, v);
    }
    Real speed_left, speed_right;
    CTLLFReferenceState(ql, b_normal, gamma, ul, fl, speed_left);
    CTLLFReferenceState(qr, b_normal, gamma, ur, fr, speed_right);
    const Real speed = std::max(speed_left, speed_right);
    const Real reference_mass_flux =
        (c < 3) ? fl[IDN] : 0.5 * (fl[IDN] + fr[IDN] - speed * (ur[IDN] - ul[IDN]));
    const bool negative_case = c == 1 || c == 4;
    bool passed = std::isfinite(reference_mass_flux) &&
                  (negative_case ? reference_mass_flux < 0.0 : reference_mass_flux > 0.0);
    Real max_abs_error = 0.0;
    Real max_scaled_error = 0.0;
    Real max_cyclic_error = 0.0;
    Real max_override_error = 0.0;
    Real max_adapter_error = 0.0;
    int nonfinite = 0;
    int adapter_nonfinite = 0;
    int nonzero_normal_fluxes = 0;
    int adapter_nonzero_normal_fluxes = 0;

    for (int d = 0; d < 3; ++d) {
      for (int v = 0; v < num_vars; ++v) {
        Real expected;
        if (v <= IB3) {
          // Identical states are checked directly against physical flux, not LLF.
          expected = (c < 3) ? fl[v] : 0.5 * (fl[v] + fr[v] - speed * (ur[v] - ul[v]));
        } else {
          // Native FOFC uses mass-flux upwinding for scalar concentrations.
          expected = reference_mass_flux * states_host(c, negative_case ? 1 : 0, v);
        }
        const Real actual = measured_host(c, d, v);
        const Real adapted = adapter_measured_host(c, d, v);
        if (!std::isfinite(adapted)) {
          ++adapter_nonfinite;
        } else {
          if (v == IB1 && adapted != 0.0) ++adapter_nonzero_normal_fluxes;
          if (std::isfinite(actual)) {
            const Real adapter_scale =
                std::max(1.0, std::max(std::abs(actual), std::abs(adapted)));
            max_adapter_error = std::max(
                max_adapter_error, std::abs(adapted - actual) / adapter_scale);
          }
        }
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
          ++nonfinite;
          continue;
        }
        const Real scale = std::max(1.0, std::max(std::abs(actual), std::abs(expected)));
        const Real error = std::abs(actual - expected);
        max_abs_error = std::max(max_abs_error, error);
        max_scaled_error = std::max(max_scaled_error, error / scale);
        if (v == IB1 && actual != 0.0) ++nonzero_normal_fluxes;

        const Real x1_flux = measured_host(c, 0, v);
        if (!std::isfinite(x1_flux)) {
          passed = false;
        } else {
          const Real cyclic_scale =
              std::max(1.0, std::max(std::abs(actual), std::abs(x1_flux)));
          max_cyclic_error =
              std::max(max_cyclic_error, std::abs(actual - x1_flux) / cyclic_scale);
        }
        if (c == 2 || c == 5) {
          const Real baseline = measured_host((c == 2) ? 0 : 3, d, v);
          if (!std::isfinite(baseline)) {
            passed = false;
          } else {
            const Real override_scale =
                std::max(1.0, std::max(std::abs(actual), std::abs(baseline)));
            max_override_error = std::max(
                max_override_error, std::abs(actual - baseline) / override_scale);
          }
        }
      }
    }
    passed = passed && nonfinite == 0 && nonzero_normal_fluxes == 0 &&
             adapter_nonfinite == 0 && adapter_nonzero_normal_fluxes == 0 &&
             max_adapter_error <= tolerance &&
             max_scaled_error <= tolerance && max_cyclic_error <= tolerance &&
             max_override_error <= tolerance;
    all_passed = all_passed && passed;
    std::ostringstream message;
    message << std::scientific << std::setprecision(16)
            << "[CT LLF self-test] rank=" << parthenon::Globals::my_rank
            << " case=" << case_names[c] << " directions=3"
            << " components=" << num_vars << " max_abs_error=" << max_abs_error
            << " max_scaled_error=" << max_scaled_error
            << " max_cyclic_scaled_error=" << max_cyclic_error
            << " max_override_scaled_error=" << max_override_error
            << " max_adapter_scaled_error=" << max_adapter_error
            << " reference_mass_flux=" << reference_mass_flux
            << " nonfinite=" << nonfinite
            << " adapter_nonfinite=" << adapter_nonfinite
            << " nonzero_normal_fluxes=" << nonzero_normal_fluxes
            << " adapter_nonzero_normal_fluxes=" << adapter_nonzero_normal_fluxes
            << " tolerance=" << tolerance << " status=" << (passed ? "PASS" : "FAIL");
    std::cout << message.str() << std::endl;
  }
  PARTHENON_REQUIRE(all_passed, "CT LLF self-test failed a synthetic flux check.");
  return TaskStatus::complete;
}

TaskStatus TestCTStateAdmissibility() {
  // Synthetic local states only: no mesh data or simulation fields are touched.
  constexpr int NVAR = IB3 + 1;
  constexpr int NUM_CASES = 28;
  const Real nan_value = std::numeric_limits<Real>::quiet_NaN();
  const Real inf_value = std::numeric_limits<Real>::infinity();
  const Real max_value = std::numeric_limits<Real>::max();
  std::int64_t num_mismatches = 0;

  Kokkos::parallel_reduce(
      "TestCTStateAdmissibility",
      Kokkos::RangePolicy<parthenon::DevExecSpace>(0, NUM_CASES),
      KOKKOS_LAMBDA(const int case_id, std::int64_t &local_mismatches) {
        // Valid reference: rho=1, momentum=0, E=3, B=(1,0,0), e_th=2.5.
        Real state[NVAR] = {};
        state[IDN] = 1.0;
        state[IEN] = 3.0;
        state[IB1] = 1.0;

        if (case_id == 1) {
          state[IDN] = 0.0;
        } else if (case_id == 2) {
          state[IDN] = -1.0;
        } else if (case_id == 3) {
          state[IEN] = 0.5; // Exactly zero thermal energy.
        } else if (case_id == 4) {
          state[IEN] = 0.25; // Negative thermal energy despite positive total E.
        } else if (case_id >= 5 && case_id <= 7) {
          state[IM1 + case_id - 5] = 3.0; // Excess kinetic energy, each component.
        } else if (case_id >= 8 && case_id <= 10) {
          state[IB1 + case_id - 8] = 3.0; // Excess magnetic energy, each component.
        } else if (case_id >= 11 && case_id <= 18) {
          state[case_id - 11] = nan_value; // NaN in each conserved component.
        } else if (case_id >= 19 && case_id <= 26) {
          state[case_id - 19] = inf_value; // Infinity in each component.
        } else if (case_id == 27) {
          state[IM1] = max_value; // Finite input whose kinetic energy overflows.
        }

        const bool expected = (case_id == 0);
        const bool actual = IsCTStateAdmissible(state);
        if (actual != expected) {
          ++local_mismatches;
        }
      },
      Kokkos::Sum<std::int64_t>(num_mismatches));

  std::cout << "[CT admissibility self-test] rank=" << parthenon::Globals::my_rank
            << " cases=" << NUM_CASES << " mismatches=" << num_mismatches
            << " status=" << (num_mismatches == 0 ? "PASS" : "FAIL") << std::endl;
  PARTHENON_REQUIRE(num_mismatches == 0,
                    "CT admissibility self-test classified a synthetic state incorrectly.");

  return TaskStatus::complete;
}

} // namespace Hydro::CTMHD
