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
#include "ct_contact_emf_helpers.hpp"

// Kokkos headers
#include <Kokkos_MathematicalFunctions.hpp>


using namespace parthenon::package::prelude;
using TE = parthenon::TopologicalElement;

namespace Hydro::CTMHD {
TaskStatus Assemble_Corner_EMF(MeshData<Real> *md)
{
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

        Real &emfz_corner =
            Bface.template flux<parthenon::TopologicalType::Edge>(X3DIR, 0, k, j, i);

        emfz_corner = Hydro::CTMHD::CTContactEzValue(cons, prim, coords, k, j, i);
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

          Real &emfy_corner =
              Bface.template flux<parthenon::TopologicalType::Edge>(X2DIR, 0, k, j, i);

          emfy_corner = Hydro::CTMHD::CTContactEyValue(cons, prim, coords, k, j, i);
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

          Real &emfx_corner =
              Bface.template flux<parthenon::TopologicalType::Edge>(X1DIR, 0, k, j, i);

          emfx_corner = Hydro::CTMHD::CTContactExValue(cons, prim, coords, k, j, i);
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

TaskStatus ResetCTTroubledFlags(MeshData<Real> *md)
{
  // This native utility fills cell-centered pack entries, including ghosts.
  return parthenon::Update::SetDataToConstant(
      std::vector<std::string>{"ct_fofc_troubled"}, md, Real(0.0));
}

TaskStatus ResetCTSelectionMasks(MeshData<Real> *md)
{
  // Fill the complete allocated fields: all stored orientations, ghosts, and
  // padding. Unlike cell-pack indexing, this also covers staggered endpoints.
  // These dense workspace arrays exist even for inactive physical orientations.
  for (int b = 0; b < md->NumBlocks(); ++b) {
    auto &block = md->GetBlockData(b);
    Kokkos::deep_copy(block->Get("ct_fofc_face_selected").data, Real(0.0));
    Kokkos::deep_copy(block->Get("ct_fofc_edge_selected").data, Real(0.0));
  }
  return TaskStatus::complete;
}

TaskStatus FillSelfPeriodicCTTroubledFlags(MeshData<Real> *md)
{
  PARTHENON_REQUIRE(md->NumBlocks() == 1,
                    "CT self-periodic flag halo requires a single-block MeshData.");
  auto pmb = md->GetBlockData(0)->GetBlockPointer();
  PARTHENON_REQUIRE(pmb->pmy_mesh->nbtotal == 1 && !pmb->pmy_mesh->multilevel,
                    "CT self-periodic flag halo requires a single uniform mesh block.");
  const int ndim = pmb->pmy_mesh->ndim;
  for (int d = 0; d < ndim; ++d) {
    PARTHENON_REQUIRE(
        pmb->boundary_flag[2 * d] == parthenon::BoundaryFlag::periodic &&
            pmb->boundary_flag[2 * d + 1] == parthenon::BoundaryFlag::periodic,
        "CT self-periodic flag halo requires periodic active directions.");
  }

  auto flags = md->PackVariables(std::vector<std::string>{"ct_fofc_troubled"});
  const auto ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);
  const int j_pad = (ndim >= 2) ? 1 : 0;
  const int k_pad = (ndim >= 3) ? 1 : 0;

  // All sources are interior cells, so face/edge/corner ghosts can be populated
  // in one pass without reading another ghost or modifying an interior flag.
  // Only the one-cell shell required by selection is filled; deeper ghosts stay
  // untouched. Refresh this shell after each detection pass, not just once/stage.
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "Fill self-periodic CT troubled flags",
      parthenon::DevExecSpace(), 0, flags.GetDim(5) - 1,
      kb.s - k_pad, kb.e + k_pad, jb.s - j_pad, jb.e + j_pad, ib.s - 1, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        if (i >= ib.s && i <= ib.e && j >= jb.s && j <= jb.e &&
            k >= kb.s && k <= kb.e) {
          return;
        }
        const int ii = (i < ib.s) ? ib.e : ((i > ib.e) ? ib.s : i);
        const int jj = (j < jb.s) ? jb.e : ((j > jb.e) ? jb.s : j);
        const int kk = (k < kb.s) ? kb.e : ((k > kb.e) ? kb.s : k);
        flags(b, 0, k, j, i) = flags(b, 0, kk, jj, ii);
      });
  return TaskStatus::complete;
}

TaskStatus TestCTTroubledFlags(MeshData<Real> *md, const int stage)
{
  auto flags = md->PackVariables(std::vector<std::string>{"ct_fofc_troubled"});
  const auto ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);
  const auto ie = md->GetBlockData(0)->GetBoundsI(IndexDomain::entire);
  const auto je = md->GetBlockData(0)->GetBoundsJ(IndexDomain::entire);
  const auto ke = md->GetBlockData(0)->GetBoundsK(IndexDomain::entire);
  const int nx = ib.e - ib.s + 1;
  const int ny = jb.e - jb.s + 1;
  const int nz = kb.e - kb.s + 1;
  const int nblocks = flags.GetDim(5);
  const std::int64_t cells = static_cast<std::int64_t>(nblocks) * nx * ny * nz;
  PARTHENON_REQUIRE(cells >= 4,
                    "CT flag self-test requires at least four interior cells.");
  const Real nan_value = std::numeric_limits<Real>::quiet_NaN();

  // Check all allocated logical cells, including ghosts. mode=0 expects all zero;
  // mode=1 expects the initial bad-cell pattern; mode=2 expects all interiors set.
  // Ghost flags must remain zero after the initial reset in every marking phase.
  auto count_mismatches = [&](const int mode) {
    std::int64_t mismatches = 0;
    Kokkos::parallel_reduce(
        "CheckCTTroubledFlags",
        Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<4>>(
            {0, ke.s, je.s, ie.s}, {nblocks, ke.e + 1, je.e + 1, ie.e + 1}),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                      std::int64_t &bad) {
          const bool interior = i >= ib.s && i <= ib.e && j >= jb.s && j <= jb.e &&
                                k >= kb.s && k <= kb.e;
          Real expected = 0.0;
          if (interior) {
            const std::int64_t cell = i - ib.s + static_cast<std::int64_t>(nx) *
                (j - jb.s + static_cast<std::int64_t>(ny) * (k - kb.s + nz * b));
            if (mode == 2 || (mode == 1 && cell % 4 != 0)) expected = 1.0;
          }
          if (!Kokkos::isfinite(flags(b, 0, k, j, i)) ||
              flags(b, 0, k, j, i) != expected) ++bad;
        },
        Kokkos::Sum<std::int64_t>(mismatches));
    return mismatches;
  };

  // Poison the whole flag workspace so an incomplete reset cannot silently pass.
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "SeedCTTroubledFlags", parthenon::DevExecSpace(),
      0, nblocks - 1, ke.s, ke.e, je.s, je.e, ie.s, ie.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        flags(b, 0, k, j, i) = 7.0;
      });
  Kokkos::fence();
  ResetCTTroubledFlags(md);
  Kokkos::fence();
  const auto reset_mismatches = count_mismatches(0);

  // Synthetic states are thread-local arrays, never simulation cons/prim. The
  // same marking helper is used below in the real coupled-trial detector.
  auto mark_synthetic_states = [&](const int phase) {
    std::int64_t classification_mismatches = 0;
    Kokkos::parallel_reduce(
        "MarkSyntheticCTTroubledStates",
        Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<4>>(
            {0, kb.s, jb.s, ib.s}, {nblocks, kb.e + 1, jb.e + 1, ib.e + 1}),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                      std::int64_t &bad) {
          const std::int64_t cell = i - ib.s + static_cast<std::int64_t>(nx) *
              (j - jb.s + static_cast<std::int64_t>(ny) * (k - kb.s + nz * b));
          const int variant = cell % 4;
          Real state[IB3 + 1] = {};
          state[IDN] = 1.0;
          state[IEN] = 3.0;
          state[IB1] = 1.0;
          if (phase == 0) {
            if (variant == 1) state[IDN] = 0.0;
            if (variant == 2) state[IEN] = 0.5; // Exactly zero thermal energy.
            if (variant == 3) state[IM2] = nan_value;
          } else if (phase == 2) {
            state[IDN] = 0.0; // Newly mark cells that were initially admissible too.
          }
          const bool expected_bad = phase == 2 || (phase == 0 && variant != 0);
          const bool actual_bad = MarkCTTroubledState(state, flags(b, 0, k, j, i));
          if (actual_bad != expected_bad) ++bad;
        },
        Kokkos::Sum<std::int64_t>(classification_mismatches));
    return classification_mismatches;
  };
  std::int64_t classification_mismatches = mark_synthetic_states(0);
  const auto marking_mismatches = count_mismatches(1);
  classification_mismatches += mark_synthetic_states(1); // All admissible recheck.
  const auto persistence_mismatches = count_mismatches(1);
  classification_mismatches += mark_synthetic_states(2);
  const auto expansion_mismatches = count_mismatches(2);

  // Emulate the next stage reset, and leave clean workspace for real detection.
  ResetCTTroubledFlags(md);
  Kokkos::fence();
  const auto next_reset_mismatches = count_mismatches(0);
  const bool passed = reset_mismatches == 0 && marking_mismatches == 0 &&
                      persistence_mismatches == 0 && expansion_mismatches == 0 &&
                      next_reset_mismatches == 0 && classification_mismatches == 0;
  std::cout << "[CT flag lifecycle] rank=" << parthenon::Globals::my_rank
            << " stage=" << stage << " interior_cells=" << cells
            << " reset_mismatches=" << reset_mismatches
            << " marking_mismatches=" << marking_mismatches
            << " persistence_mismatches=" << persistence_mismatches
            << " expansion_mismatches=" << expansion_mismatches
            << " next_reset_mismatches=" << next_reset_mismatches
            << " classification_mismatches=" << classification_mismatches
            << " status=" << (passed ? "PASS" : "FAIL") << std::endl;
  PARTHENON_REQUIRE(passed, "CT troubled-flag lifecycle self-test failed.");
  return TaskStatus::complete;
}

TaskStatus SelectCTFallbackFaces(MeshData<Real> *md)
{
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  const int ndim = pmb->pmy_mesh->ndim;

  auto troubled_cell_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_troubled"});

  auto selected_face_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_face_selected"});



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
      DEFAULT_LOOP_PATTERN, "CT fofc face selection F1", parthenon::DevExecSpace(), 0,
      selected_face_pack.GetDim(5) - 1, kbs, kbe, jbs, jbe, ibs, ibe,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const bool needs_fallback =
            troubled_cell_pack(b, 0, k, j, i - 1) != 0.0 ||
            troubled_cell_pack(b, 0, k, j, i) != 0.0;

        if (needs_fallback) {
          selected_face_pack(b, TE::F1, 0, k, j, i) = 1.0;
        }
      });

  if (ndim >=2){

    const int ibs = ib.s - 1;
    const int ibe = ib.e + 1;
    const int jbs = jb.s;
    const int jbe = jb.e + 1;
    const int kbs = kb.s - k_pad;
    const int kbe = kb.e + k_pad;
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT fofc face selection F2", parthenon::DevExecSpace(), 0,
        selected_face_pack.GetDim(5) - 1, kbs, kbe, jbs, jbe, ibs, ibe,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const bool needs_fallback =
              troubled_cell_pack(b, 0, k, j - 1, i) != 0.0 ||
              troubled_cell_pack(b, 0, k, j, i) != 0.0;

          if (needs_fallback) {
            selected_face_pack(b, TE::F2, 0, k, j, i) = 1.0;
          }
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
        DEFAULT_LOOP_PATTERN, "CT fofc face selection F3", parthenon::DevExecSpace(), 0,
        selected_face_pack.GetDim(5) - 1, kbs, kbe, jbs, jbe, ibs, ibe,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const bool needs_fallback =
              troubled_cell_pack(b, 0, k - 1, j, i) != 0.0 ||
              troubled_cell_pack(b, 0, k, j, i) != 0.0;

          if (needs_fallback) {
            selected_face_pack(b, TE::F3, 0, k, j, i) = 1.0;
          }
        });
      }
  return TaskStatus::complete;

}

TaskStatus SelectCTFallbackEdges(MeshData<Real> *md)
{
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  const int ndim = pmb->pmy_mesh->ndim;
  if (ndim == 1) return TaskStatus::complete;

  auto selected_face_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_face_selected"});

  auto selected_edge_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_edge_selected"});



  IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);


  // Ez edge
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "CT fofc edge selection Ez - TE::E3", parthenon::DevExecSpace(), 0,
      selected_face_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e + 1, ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const bool needs_fallback =
            selected_face_pack(b, TE::F1, 0, k, j - 1, i) != 0.0 ||
            selected_face_pack(b, TE::F1, 0, k, j,     i) != 0.0 ||
            selected_face_pack(b, TE::F2, 0, k, j, i - 1) != 0.0 ||
            selected_face_pack(b, TE::F2, 0, k, j, i    ) != 0.0;

        if (needs_fallback) {
          selected_edge_pack(b, TE::E3, 0, k, j, i) = 1.0;
        }
      });

  if (ndim > 2){
    // Ey edge
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT fofc edge selection Ey - TE::E2", parthenon::DevExecSpace(), 0,
        selected_face_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e, ib.s, ib.e + 1,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const bool needs_fallback =
              selected_face_pack(b, TE::F1, 0, k - 1, j, i) != 0.0 ||
              selected_face_pack(b, TE::F1, 0, k, j,     i) != 0.0 ||
              selected_face_pack(b, TE::F3, 0, k, j, i - 1) != 0.0 ||
              selected_face_pack(b, TE::F3, 0, k, j, i    ) != 0.0;

          if (needs_fallback) {
            selected_edge_pack(b, TE::E2, 0, k, j, i) = 1.0;
          }
        });
    // Ex edge
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT fofc edge selection Ex - TE::E1", parthenon::DevExecSpace(), 0,
        selected_face_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e + 1, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const bool needs_fallback =
              selected_face_pack(b, TE::F2, 0, k - 1, j, i) != 0.0 ||
              selected_face_pack(b, TE::F2, 0, k, j,     i) != 0.0 ||
              selected_face_pack(b, TE::F3, 0, k, j - 1, i) != 0.0 ||
              selected_face_pack(b, TE::F3, 0, k, j, i    ) != 0.0;

          if (needs_fallback) {
            selected_edge_pack(b, TE::E1, 0, k, j, i) = 1.0;
          }
        });
      }
  return TaskStatus::complete;

}

TaskStatus ApplySelectedCTFallback(MeshData<Real> *md)
{
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  const int ndim = pmb->pmy_mesh->ndim;


  auto cons_pack =
      md->PackVariablesAndFluxes(std::vector<std::string>{"cons"});

  auto low_flux_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_low_flux"});

  auto selected_face_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_face_selected"});



  IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);

  const int nvar = cons_pack.GetDim(4);

  // Face replacement

  // F1 face
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "CT fofc face replacement F1", parthenon::DevExecSpace(), 0,
      selected_face_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        if (selected_face_pack(b, TE::F1, 0, k, j, i) != 0.0) {
          auto &cons = cons_pack(b);
          const auto &low_flux = low_flux_pack(b);

          for (int n = 0; n < nvar; ++n) {
            cons.flux(X1DIR, n, k, j, i) =
                low_flux(TE::F1, n, k, j, i);
          }
        }
      });

  if (ndim >=2){
    // F2 face
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT fofc face replacement F2", parthenon::DevExecSpace(), 0,
        selected_face_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e + 1, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          if (selected_face_pack(b, TE::F2, 0, k, j, i) != 0.0) {
            auto &cons = cons_pack(b);
            const auto &low_flux = low_flux_pack(b);

            for (int n = 0; n < nvar; ++n) {
              cons.flux(X2DIR, n, k, j, i) =
                  low_flux(TE::F2, n, k, j, i);
            }
          }
        });
      }

  if (ndim > 2){
    // F3 face
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT fofc face replacement F3", parthenon::DevExecSpace(), 0,
        selected_face_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          if (selected_face_pack(b, TE::F3, 0, k, j, i) != 0.0) {
            auto &cons = cons_pack(b);
            const auto &low_flux = low_flux_pack(b);

            for (int n = 0; n < nvar; ++n) {
              cons.flux(X3DIR, n, k, j, i) =
                  low_flux(TE::F3, n, k, j, i);
            }
          }
        });
      }
  // ----------------------------------------------------------------------------------------------
  // Edge replacement
  if (ndim == 1) return TaskStatus::complete;

  auto Bface_pack =
      md->PackVariablesAndFluxes(std::vector<std::string>{"Bface"});
  auto low_emf_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_low_emf"});
  auto selected_edge_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_edge_selected"});

  // Ez edge
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "CT fofc edge replacement Ez - TE::E3", parthenon::DevExecSpace(), 0,
      selected_face_pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e + 1, ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        if (selected_edge_pack(b, TE::E3, 0, k, j, i) != 0.0) {
          auto &Bface = Bface_pack(b);
          const auto &low_emf = low_emf_pack(b);

          Bface.template flux<parthenon::TopologicalType::Edge>(
              X3DIR, 0, k, j, i) =
              low_emf(TE::E3, 0, k, j, i);
        }
      });

  if (ndim > 2){
        // Ey edge
        parthenon::par_for(
            DEFAULT_LOOP_PATTERN, "CT fofc edge replacement Ey - TE::E2", parthenon::DevExecSpace(), 0,
            selected_face_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e, ib.s, ib.e + 1,
            KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
              if (selected_edge_pack(b, TE::E2, 0, k, j, i) != 0.0) {
                auto &Bface = Bface_pack(b);
                const auto &low_emf = low_emf_pack(b);

                Bface.template flux<parthenon::TopologicalType::Edge>(
                    X2DIR, 0, k, j, i) =
                    low_emf(TE::E2, 0, k, j, i);
              }
            });
        // Ex edge
        parthenon::par_for(
            DEFAULT_LOOP_PATTERN, "CT fofc edge replacement Ex - TE::E1", parthenon::DevExecSpace(), 0,
            selected_face_pack.GetDim(5) - 1, kb.s, kb.e + 1, jb.s, jb.e + 1, ib.s, ib.e,
            KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
              if (selected_edge_pack(b, TE::E1, 0, k, j, i) != 0.0) {
                auto &Bface = Bface_pack(b);
                const auto &low_emf = low_emf_pack(b);

                Bface.template flux<parthenon::TopologicalType::Edge>(
                    X1DIR, 0, k, j, i) =
                    low_emf(TE::E1, 0, k, j, i);
              }
            });
      }


  return TaskStatus::complete;

}

CTTrialCounts EvaluateCTTrialState(
    MeshData<Real> *mu0, MeshData<Real> *mu1,
    const Real gam0, const Real gam1, const Real beta_dt)
{
  // Predict the source-free FV/CT stage without modifying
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

  const bool ct_fofc_diagnostics = pkg->Param<bool>("ct_fofc_diagnostics");
  parthenon::MeshBlockPack<parthenon::VariablePack<Real>> trial_pack;
  if (ct_fofc_diagnostics) {
    trial_pack =
        mu0->PackVariables(std::vector<std::string>{"ct_fofc_trial"});
  }

  const auto &troubled_pack =
      mu0->PackVariables(std::vector<std::string>{"ct_fofc_troubled"});

  const bool correct_ct_energy = pkg->Param<bool>("ct_energy_correction");

  const int ndim = pmb->pmy_mesh->ndim;

  constexpr int NVAR = IB3 + 1; // Eight physical CT-MHD components, no GLM psi.
  CTTrialCounts counts;

    Kokkos::parallel_reduce(
        "DiagnoseCTTrialState",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
            DevExecSpace(), {0, kb.s, jb.s, ib.s},
            {mu0_cons_pack.GetDim(5), kb.e + 1, jb.e + 1, ib.e + 1},
            {1, 1, 1, ib.e + 1 - ib.s}),
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                      std::int64_t &llocal_invalid, std::int64_t &llocal_newly_troubled) {
          const auto &coords = mu0_cons_pack.GetCoords(b);
          const auto &mu0_cons = mu0_cons_pack(b);
          Real new_cons[NVAR];
          // Update all variables
          for (auto v = 0; v < NVAR; v++) {
            new_cons[v] =
                gam0 * mu0_cons(v, k, j, i) + gam1 * mu1_cons_pack(b, v, k, j, i) +
                beta_dt *
                    parthenon::Update::FluxDivHelper(v, k, j, i, ndim, coords, mu0_cons);
          }

          // Update magnetic field (CT-Contact) and put it in new_cons[IB1:IB3]
          Hydro::CTMHD::PredictCTStageConserved(
            mu0_Bface_pack(b), mu1_Bface_pack(b),
            coords, ndim,
            k, j, i,
            gam0, gam1,
            beta_dt,
            correct_ct_energy,
            new_cons);
          if (ct_fofc_diagnostics){
            for (int v = 0; v < NVAR; ++v){
              trial_pack(b, v, k, j, i) = new_cons[v];
            }
          }

          const bool was_troubled =
              troubled_pack(b, 0, k, j, i) != 0.0;

          const bool invalid =
              MarkCTTroubledState(new_cons,
                                  troubled_pack(b, 0, k, j, i));

          if (invalid) {
            ++llocal_invalid;
            if (!was_troubled) {
              ++llocal_newly_troubled;
            }
          }

        },
        Kokkos::Sum<std::int64_t>(counts.invalid_cells),
        Kokkos::Sum<std::int64_t>(counts.newly_troubled_cells));

  return counts;
}

namespace {

// Independent analytic reference: modulo wrapping, not reads of generated ghosts
// or selections. Keep this diagnostic object device-copyable (no string members).
struct CTFaceSelectionPattern {
  int is, js, ks, nx, ny, nz;
  int si, sj, sk;
  int mode = 0;       // 0: empty, 1: single cell, 2: checkerboard, 3: all cells.
  bool extra = false; // Union with the upper-corner cell for expansion checks.

  KOKKOS_INLINE_FUNCTION
  bool operator()(int k, int j, int i) const {
    i = is + ((i - is) % nx + nx) % nx;
    j = js + ((j - js) % ny + ny) % ny;
    k = ks + ((k - ks) % nz + nz) % nz;
    const bool base = mode == 3 || (mode == 1 && i == si && j == sj && k == sk) ||
                      (mode == 2 && (i - is + j - js + k - ks) % 2 == 0);
    return base || (extra && i == is + nx - 1 && j == js + ny - 1 && k == ks + nz - 1);
  }
};

} // namespace

TaskStatus TestCTFaceSelections(MeshData<Real> *md, const int stage) {
  PARTHENON_REQUIRE(md->NumBlocks() == 1,
                    "CT face-selection diagnostic requires single-block MeshData.");
  auto pmb = md->GetBlockData(0)->GetBlockPointer();
  PARTHENON_REQUIRE(pmb->pmy_mesh->nbtotal == 1 && !pmb->pmy_mesh->multilevel,
                    "CT face-selection diagnostic requires a uniform single block.");
  const int ndim = pmb->pmy_mesh->ndim;
  for (int d = 0; d < ndim; ++d) {
    PARTHENON_REQUIRE(
        pmb->boundary_flag[2 * d] == parthenon::BoundaryFlag::periodic &&
            pmb->boundary_flag[2 * d + 1] == parthenon::BoundaryFlag::periodic,
        "CT face-selection diagnostic requires periodic active directions.");
  }
  auto block = md->GetBlockData(0);
  auto flags = block->PackVariables(std::vector<std::string>{"ct_fofc_troubled"});
  auto faces = block->PackVariables(std::vector<std::string>{"ct_fofc_face_selected"});
  auto edges = block->PackVariables(std::vector<std::string>{"ct_fofc_edge_selected"});
  const auto ib = block->GetBoundsI(IndexDomain::interior);
  const auto jb = block->GetBoundsJ(IndexDomain::interior);
  const auto kb = block->GetBoundsK(IndexDomain::interior);
  const auto ie = block->GetBoundsI(IndexDomain::entire);
  const auto je = block->GetBoundsJ(IndexDomain::entire);
  const auto ke = block->GetBoundsK(IndexDomain::entire);
  const int jp = ndim >= 2 ? 1 : 0;
  const int kp = ndim >= 3 ? 1 : 0;
  CTFaceSelectionPattern base{ib.s,
                              jb.s,
                              kb.s,
                              ib.e - ib.s + 1,
                              jb.e - jb.s + 1,
                              kb.e - kb.s + 1,
                              (ib.s + ib.e) / 2,
                              (jb.s + jb.e) / 2,
                              (kb.s + kb.e) / 2};

  // Check every logical entry of a field, including stored inactive orientations
  // and padding. Decode indices instead of assuming a contiguous spatial layout.
  using SelectionArray = decltype(block->Get("ct_fofc_face_selected").data);
  auto count_nonzero = [&](const SelectionArray data) {
    Kokkos::Array<int, 7> dims;
    for (int q = 0; q < 7; ++q)
      dims[q] = data.GetDim(q + 1);
    std::int64_t bad = 0;
    Kokkos::parallel_reduce(
        "CheckResetCTSelectionAllocation",
        Kokkos::RangePolicy<parthenon::DevExecSpace, Kokkos::IndexType<std::int64_t>>(
            0, data.size()),
        KOKKOS_LAMBDA(std::int64_t linear, std::int64_t &mismatches) {
          int index[7];
          for (int q = 0; q < 7; ++q) {
            index[q] = linear % dims[q];
            linear /= dims[q];
          }
          const Real value =
              data(index[6], index[5], index[4], index[3], index[2], index[1], index[0]);
          if (!Kokkos::isfinite(value) || value != 0.0) ++mismatches;
        },
        Kokkos::Sum<std::int64_t>(bad));
    return bad;
  };

  auto seed_flags = [&](const CTFaceSelectionPattern pattern) {
    // Sentinel 7 in deeper ghosts must survive the one-layer halo fill unchanged.
    Kokkos::deep_copy(block->Get("ct_fofc_troubled").data, Real(7.0));
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "SeedCTPeriodicSelectionPattern", parthenon::DevExecSpace(),
        kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
          flags(0, k, j, i) = pattern(k, j, i) ? 1.0 : 0.0;
        });
    Kokkos::fence();
    FillSelfPeriodicCTTroubledFlags(md);
    Kokkos::fence();
  };
  auto check_halo = [&](const CTFaceSelectionPattern pattern) {
    std::int64_t bad = 0;
    Kokkos::parallel_reduce(
        "CheckCTPeriodicSelectionHalo",
        Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<3>>(
            {ke.s, je.s, ie.s}, {ke.e + 1, je.e + 1, ie.e + 1}),
        KOKKOS_LAMBDA(const int k, const int j, const int i, std::int64_t &mismatches) {
          const bool shell = i >= ib.s - 1 && i <= ib.e + 1 && j >= jb.s - jp &&
                             j <= jb.e + jp && k >= kb.s - kp && k <= kb.e + kp;
          const Real expected = shell ? (pattern(k, j, i) ? 1.0 : 0.0) : 7.0;
          if (!Kokkos::isfinite(flags(0, k, j, i)) || flags(0, k, j, i) != expected)
            ++mismatches;
        },
        Kokkos::Sum<std::int64_t>(bad));
    return bad;
  };
  auto check_faces = [&](const CTFaceSelectionPattern pattern) {
    std::int64_t total = 0;
    for (int d = 0; d < ndim; ++d) {
      const auto el = d == 0 ? TE::F1 : (d == 1 ? TE::F2 : TE::F3);
      const auto fi = block->GetBoundsI(IndexDomain::entire, el);
      const auto fj = block->GetBoundsJ(IndexDomain::entire, el);
      const auto fk = block->GetBoundsK(IndexDomain::entire, el);
      std::int64_t bad = 0;
      Kokkos::parallel_reduce(
          "CheckCTPeriodicFaceSelections",
          Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<3>>(
              {fk.s, fj.s, fi.s}, {fk.e + 1, fj.e + 1, fi.e + 1}),
          KOKKOS_LAMBDA(const int k, const int j, const int i, std::int64_t &mismatches) {
            const bool covered = i >= ib.s - (d != 0) && i <= ib.e + 1 &&
                                 j >= jb.s - ((ndim >= 2) && d != 1) && j <= jb.e + jp &&
                                 k >= kb.s - ((ndim >= 3) && d != 2) && k <= kb.e + kp;
            const bool selected =
                covered &&
                (pattern(k, j, i) || pattern(k - (d == 2), j - (d == 1), i - (d == 0)));
            const Real expected = selected ? 1.0 : 0.0;
            if (!Kokkos::isfinite(faces(el, 0, k, j, i)) ||
                faces(el, 0, k, j, i) != expected)
              ++mismatches;
          },
          Kokkos::Sum<std::int64_t>(bad));
      total += bad;
    }
    return total;
  };

  // Independent reference: cell incidence for generated face patterns, or the
  // geometric boundary of one isolated face. Do not read the generated masks
  // to decide which edges should be selected.
  auto check_edges = [&](const CTFaceSelectionPattern pattern, const int face_dir,
                         const int si, const int sj, const int sk) {
    if (ndim == 1) return count_nonzero(block->Get("ct_fofc_edge_selected").data);
    std::int64_t total = 0;
    for (int d = 0; d < 3; ++d) {
      const auto el = d == 0 ? TE::E1 : (d == 1 ? TE::E2 : TE::E3);
      const auto ei = block->GetBoundsI(IndexDomain::entire, el);
      const auto ej = block->GetBoundsJ(IndexDomain::entire, el);
      const auto ek = block->GetBoundsK(IndexDomain::entire, el);
      std::int64_t bad = 0;
      Kokkos::parallel_reduce(
          "CheckCTEdgeSelections",
          Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<3>>(
              {ek.s, ej.s, ei.s}, {ek.e + 1, ej.e + 1, ei.e + 1}),
          KOKKOS_LAMBDA(const int k, const int j, const int i, std::int64_t &mismatches) {
            const bool active = ndim == 3 || d == 2;
            const bool physical = active && i >= ib.s && i <= ib.e + (d != 0) &&
                                  j >= jb.s && j <= jb.e + (d != 1) && k >= kb.s &&
                                  k <= kb.e + (ndim == 3 && d != 2);
            bool selected = false;
            if (physical && face_dir < 0) {
              // The four cells in the plane perpendicular to this edge.
              const int a = (d + 1) % 3;
              const int c = (d + 2) % 3;
              for (int u = 0; u <= 1; ++u)
                for (int v = 0; v <= 1; ++v)
                  selected = selected || pattern(k - u * (a == 2) - v * (c == 2),
                                                 j - u * (a == 1) - v * (c == 1),
                                                 i - u * (a == 0) - v * (c == 0));
            } else if (physical && face_dir != d) {
              // An edge bounding this face has fixed normal coordinate,
              // fixed edge-parallel cell index, and either transverse endpoint.
              const int t = 3 - d - face_dir;
              const int pos[3] = {i, j, k};
              const int seed[3] = {si, sj, sk};
              selected = pos[face_dir] == seed[face_dir] && pos[d] == seed[d] &&
                         (pos[t] == seed[t] || pos[t] == seed[t] + 1);
            }
            const Real expected = selected ? 1.0 : 0.0;
            if (!Kokkos::isfinite(edges(el, 0, k, j, i)) ||
                edges(el, 0, k, j, i) != expected)
              ++mismatches;
          },
          Kokkos::Sum<std::int64_t>(bad));
      total += bad;
    }
    return total;
  };

  std::vector<CTFaceSelectionPattern> patterns;
  std::vector<std::string> names;
  auto add = [&](const std::string &name, const CTFaceSelectionPattern pattern) {
    names.push_back(name);
    patterns.push_back(pattern);
  };
  add("empty", base);
  base.mode = 1;
  add("interior", base);
  for (int d = 0; d < ndim; ++d) {
    auto low = base;
    auto high = base;
    if (d == 0) {
      low.si = ib.s;
      high.si = ib.e;
    }
    if (d == 1) {
      low.sj = jb.s;
      high.sj = jb.e;
    }
    if (d == 2) {
      low.sk = kb.s;
      high.sk = kb.e;
    }
    add("lower_x" + std::to_string(d + 1), low);
    add("upper_x" + std::to_string(d + 1), high);
  }
  auto corner = base;
  corner.si = ib.s;
  corner.sj = jb.s;
  corner.sk = kb.s;
  add("lower_corner", corner);
  corner.si = ib.e;
  corner.sj = jb.e;
  corner.sk = kb.e;
  add("upper_corner", corner);
  corner.si = ib.s;
  add("mixed_corner", corner);
  base.mode = 2;
  add("checkerboard", base);
  base.mode = 3;
  add("all", base);

  bool all_passed = true;
  for (std::size_t c = 0; c < patterns.size(); ++c) {
    const auto pattern = patterns[c];
    Kokkos::deep_copy(block->Get("ct_fofc_face_selected").data, Real(7.0));
    Kokkos::deep_copy(block->Get("ct_fofc_edge_selected").data, Real(7.0));
    ResetCTSelectionMasks(md);
    const auto reset_bad = count_nonzero(block->Get("ct_fofc_face_selected").data) +
                           count_nonzero(block->Get("ct_fofc_edge_selected").data);
    seed_flags(pattern);
    auto halo_bad = check_halo(pattern);
    SelectCTFallbackFaces(md);
    Kokkos::fence();
    const auto face_bad = check_faces(pattern);
    SelectCTFallbackFaces(md);
    Kokkos::fence();
    const auto repeat_bad = check_faces(pattern);

    // Deliberately clear input flags to test that selection has no clearing else.
    // This synthetic stress check is stronger than the monotonic real flag flow.
    auto empty = pattern;
    empty.mode = 0;
    empty.extra = false;
    seed_flags(empty);
    halo_bad += check_halo(empty);
    SelectCTFallbackFaces(md);
    Kokkos::fence();
    const auto persistence_bad = check_faces(pattern);

    auto extra_only = empty;
    extra_only.extra = true;
    seed_flags(extra_only);
    halo_bad += check_halo(extra_only);
    SelectCTFallbackFaces(md);
    Kokkos::fence();
    auto expanded = pattern;
    expanded.extra = true;
    const auto expansion_bad = check_faces(expanded);
    const auto edge_bad = count_nonzero(block->Get("ct_fofc_edge_selected").data);

    // Restore the original pattern for an independent edge lifecycle test.
    ResetCTSelectionMasks(md);
    seed_flags(pattern);
    SelectCTFallbackFaces(md);
    Kokkos::fence();
    SelectCTFallbackEdges(md);
    Kokkos::fence();
    const auto edge_selection_bad = check_edges(pattern, -1, 0, 0, 0);
    auto edge_face_bad = check_faces(pattern);
    SelectCTFallbackEdges(md);
    Kokkos::fence();
    const auto edge_repeat_bad = check_edges(pattern, -1, 0, 0, 0);

    // Clear faces, not merely cell flags: retained faces could otherwise hide
    // an erroneous clearing else in the edge-selection kernel.
    Kokkos::deep_copy(block->Get("ct_fofc_face_selected").data, Real(0.0));
    SelectCTFallbackEdges(md);
    Kokkos::fence();
    const auto edge_persistence_bad = check_edges(pattern, -1, 0, 0, 0);
    edge_face_bad += count_nonzero(block->Get("ct_fofc_face_selected").data);
    seed_flags(expanded);
    SelectCTFallbackFaces(md);
    Kokkos::fence();
    SelectCTFallbackEdges(md);
    Kokkos::fence();
    const auto edge_expansion_bad = check_edges(expanded, -1, 0, 0, 0);
    edge_face_bad += check_faces(expanded);
    ResetCTSelectionMasks(md);
    const auto final_reset_bad = count_nonzero(block->Get("ct_fofc_face_selected").data) +
                                 count_nonzero(block->Get("ct_fofc_edge_selected").data);
    const bool passed =
        reset_bad == 0 && halo_bad == 0 && face_bad == 0 && repeat_bad == 0 &&
        persistence_bad == 0 && expansion_bad == 0 && edge_bad == 0 &&
        edge_selection_bad == 0 && edge_repeat_bad == 0 && edge_persistence_bad == 0 &&
        edge_expansion_bad == 0 && edge_face_bad == 0 && final_reset_bad == 0;
    all_passed = all_passed && passed;
    std::cout << "[CT face selection] rank=" << parthenon::Globals::my_rank
              << " stage=" << stage << " ndim=" << ndim << " case=" << names[c]
              << " reset_mismatches=" << reset_bad << " halo_mismatches=" << halo_bad
              << " face_mismatches=" << face_bad << " repeat_mismatches=" << repeat_bad
              << " persistence_mismatches=" << persistence_bad
              << " expansion_mismatches=" << expansion_bad << " edge_changes=" << edge_bad
              << " edge_mismatches=" << edge_selection_bad
              << " edge_repeat_mismatches=" << edge_repeat_bad
              << " edge_persistence_mismatches=" << edge_persistence_bad
              << " edge_expansion_mismatches=" << edge_expansion_bad
              << " face_preservation_mismatches=" << edge_face_bad
              << " final_reset_mismatches=" << final_reset_bad
              << " status=" << (passed ? "PASS" : "FAIL") << std::endl;
  }

  // A cell pattern selects two faces incident on each bounding edge. Test each
  // face separately as well, so a missing term in a four-face OR cannot hide.
  for (int d = 0; d < ndim; ++d) {
    const auto el = d == 0 ? TE::F1 : (d == 1 ? TE::F2 : TE::F3);
    for (int location = 0; location < 3 + 2 * (ndim - 1); ++location) {
      int seed[3] = {(ib.s + ib.e) / 2, (jb.s + jb.e) / 2, (kb.s + kb.e) / 2};
      const int lower[3] = {ib.s, jb.s, kb.s};
      const int upper[3] = {ib.e, jb.e, kb.e};
      if (location == 1) seed[d] = lower[d];
      if (location == 2) seed[d] = upper[d] + 1;
      if (location >= 3) {
        int t = (location - 3) / 2;
        if (t >= d) ++t;
        seed[t] = (location - 3) % 2 == 0 ? lower[t] - 1 : upper[t] + 1;
      }
      const int si = seed[0], sj = seed[1], sk = seed[2];
      ResetCTSelectionMasks(md);
      parthenon::par_for(
          DEFAULT_LOOP_PATTERN, "SeedCTIsolatedFace", parthenon::DevExecSpace(), sk, sk,
          sj, sj, si, si, KOKKOS_LAMBDA(const int k, const int j, const int i) {
            faces(el, 0, k, j, i) = 1.0;
          });
      Kokkos::fence();
      SelectCTFallbackEdges(md);
      Kokkos::fence();
      const auto edge_bad = check_edges(base, d, si, sj, sk);
      // Only the one deliberately seeded face may remain nonzero.
      int seed_bad = 0;
      Kokkos::parallel_reduce(
          "CheckCTIsolatedFacePreserved",
          Kokkos::RangePolicy<parthenon::DevExecSpace>(0, 1),
          KOKKOS_LAMBDA(const int unused, int &mismatches) {
            if (faces(el, 0, sk, sj, si) != 1.0) ++mismatches;
          },
          Kokkos::Sum<int>(seed_bad));
      const auto face_bad =
          seed_bad + (count_nonzero(block->Get("ct_fofc_face_selected").data) != 1);
      ResetCTSelectionMasks(md);
      const auto reset_bad = count_nonzero(block->Get("ct_fofc_face_selected").data) +
                             count_nonzero(block->Get("ct_fofc_edge_selected").data);
      const bool passed = edge_bad == 0 && face_bad == 0 && reset_bad == 0;
      all_passed = all_passed && passed;
      std::cout << "[CT isolated face selection] rank=" << parthenon::Globals::my_rank
                << " stage=" << stage << " ndim=" << ndim << " direction=" << d + 1
                << " location=" << location << " edge_mismatches=" << edge_bad
                << " face_preservation_mismatches=" << face_bad
                << " reset_mismatches=" << reset_bad
                << " status=" << (passed ? "PASS" : "FAIL") << std::endl;
    }
  }
  ResetCTTroubledFlags(md);
  ResetCTSelectionMasks(md);
  Kokkos::fence();
  PARTHENON_REQUIRE(all_passed,
                    "CT periodic halo/face/edge-selection diagnostic failed.");
  return TaskStatus::complete;
}

namespace {

// Independent analytic inputs for the replacement diagnostic, not the selector.
struct CTReplacementPattern {
  int ndim, is, ie, js, je, ks, ke;
  int mode = 0; // Empty, single face, single edge, checkerboard, all, halo only.
  int direction = 0, si = 0, sj = 0, sk = 0;

  KOKKOS_INLINE_FUNCTION
  bool Physical(bool edge, int d, int k, int j, int i) const {
    const bool active = edge ? (ndim == 3 || (ndim == 2 && d == 2)) : d < ndim;
    return active && i >= is && i <= ie + (edge ? d != 0 : d == 0) && j >= js &&
           j <= je + (ndim >= 2 && (edge ? d != 1 : d == 1)) && k >= ks &&
           k <= ke + (ndim == 3 && (edge ? d != 2 : d == 2));
  }

  KOKKOS_INLINE_FUNCTION
  bool Selected(bool edge, int d, int k, int j, int i) const {
    if (mode == 0) return false;
    if (mode == 1 || mode == 2)
      return edge == (mode == 2) && d == direction && i == si && j == sj && k == sk;
    if (mode == 3) return (i + j + k + d) % 2 == 0;
    if (mode == 4) return true; // Deliberately select inactive/padding entries too.
    const bool active = edge ? (ndim == 3 || (ndim == 2 && d == 2)) : d < ndim;
    return active && !Physical(edge, d, k, j, i);
  }
};

KOKKOS_INLINE_FUNCTION
Real CTReplacementExpected(const CTReplacementPattern &pattern, int role,
                           std::int64_t linear, const int *index, bool after,
                           const Kokkos::Array<int, 7> &candidate_dims) {
  // Roles: cons, Bface, production flux/EMF, candidate flux/EMF, face/edge masks.
  const int d = index[6], k = index[2], j = index[1], i = index[0];
  if (role >= 6) return pattern.Selected(role == 7, d, k, j, i) ? 1.0 : 0.0;
  if (after && (role == 2 || role == 3)) {
    const bool edge = role == 3;
    if (pattern.Physical(edge, d, k, j, i) && pattern.Selected(edge, d, k, j, i)) {
      role += 2;
      // cons.flux uses CellMemAligned storage; candidates can have an extra
      // outer padding entry. Match logical coordinates, not flattened offsets.
      linear = 0;
      std::int64_t stride = 1;
      for (int q = 0; q < 7; ++q) {
        linear += stride * index[q];
        stride *= candidate_dims[q];
      }
    }
  }
  // Exact integer-valued doubles, unique by field and logical entry (including
  // direction, component, and position).
  return Real(role + 1) * 1000000000.0 + Real(linear);
}

} // namespace

TaskStatus TestCTFallbackReplacement(MeshData<Real> *md, const int stage) {
  PARTHENON_REQUIRE(md->NumBlocks() == 1,
                    "CT replacement diagnostic requires single-block MeshData.");
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  PARTHENON_REQUIRE(pmb->pmy_mesh->nbtotal == 1 && !pmb->pmy_mesh->multilevel,
                    "CT replacement diagnostic requires a uniform single block.");
  const int ndim = pmb->pmy_mesh->ndim;
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  // Initialize from MeshBlock, NOT MeshBlockData: even non-shallow copies of
  // MeshBlockData alias OneCopy fields. Reuse a private scratch stage between
  // calls, overwriting every logical entry before each case.
  const std::string scratch_name = "ct_fofc_replacement_test";
  const std::vector<std::string> fields = {"cons",
                                           "Bface",
                                           "ct_fofc_low_flux",
                                           "ct_fofc_low_emf",
                                           "ct_fofc_face_selected",
                                           "ct_fofc_edge_selected"};
  auto block = pmb->meshblock_data.Add(scratch_name, pmb, fields);
  MeshData<Real> scratch(scratch_name);
  scratch.Initialize(parthenon::BlockList_t{pmb}, pmb->pmy_mesh);
  PARTHENON_REQUIRE(scratch.GetBlockData(0) == block,
                    "CT replacement scratch container mismatch.");
  const auto flux_name = block->Get("cons").metadata().GetFluxName();
  const auto emf_name = block->Get("Bface").metadata().GetFluxName();
  const std::vector<std::string> arrays = {"cons",
                                           "Bface",
                                           flux_name,
                                           emf_name,
                                           "ct_fofc_low_flux",
                                           "ct_fofc_low_emf",
                                           "ct_fofc_face_selected",
                                           "ct_fofc_edge_selected"};
  for (const auto &name : arrays)
    PARTHENON_REQUIRE(block->Get(name).data.data() !=
                          md->GetBlockData(0)->Get(name).data.data(),
                      "CT replacement diagnostic aliases live storage.");
  // Candidate spatial padding may be larger (CellMemAligned production fluxes),
  // but logical components/orientations must match and all destinations fit.
  for (int role = 2; role <= 3; ++role)
    for (int q = 1; q <= 7; ++q)
      PARTHENON_REQUIRE(q <= 3 ? block->Get(arrays[role]).data.GetDim(q) <=
                                     block->Get(arrays[role + 2]).data.GetDim(q)
                               : block->Get(arrays[role]).data.GetDim(q) ==
                                     block->Get(arrays[role + 2]).data.GetDim(q),
                        "CT replacement candidate/destination layouts differ.");

  // Concrete array type avoids CUDA generic enclosing-lambda restrictions.
  using TestArray = decltype(block->Get("cons").data);
  auto seed_array = [&](const TestArray data, const int role,
                        const CTReplacementPattern pattern) {
    Kokkos::Array<int, 7> dims;
    for (int q = 0; q < 7; ++q)
      dims[q] = data.GetDim(q + 1);
    PARTHENON_REQUIRE(data.size() < 1000000000LL,
                      "CT replacement synthetic values require small arrays.");
    Kokkos::parallel_for(
        "SeedCTReplacementArray",
        Kokkos::RangePolicy<DevExecSpace, Kokkos::IndexType<std::int64_t>>(0,
                                                                           data.size()),
        KOKKOS_LAMBDA(const std::int64_t linear) {
          auto remaining = linear;
          int index[7];
          for (int q = 0; q < 7; ++q) {
            index[q] = remaining % dims[q];
            remaining /= dims[q];
          }
          data(index[6], index[5], index[4], index[3], index[2], index[1], index[0]) =
              CTReplacementExpected(pattern, role, linear, index, false, dims);
        });
  };
  auto check_array = [&](const TestArray data, const int role,
                         const CTReplacementPattern pattern) {
    Kokkos::Array<int, 7> dims;
    Kokkos::Array<int, 7> candidate_dims;
    for (int q = 0; q < 7; ++q)
      dims[q] = data.GetDim(q + 1);
    for (int q = 0; q < 7; ++q)
      candidate_dims[q] = (role == 2 || role == 3)
                              ? block->Get(arrays[role + 2]).data.GetDim(q + 1)
                              : dims[q];
    std::int64_t bad = 0;
    Kokkos::parallel_reduce(
        "CheckCTReplacementArray",
        Kokkos::RangePolicy<DevExecSpace, Kokkos::IndexType<std::int64_t>>(0,
                                                                           data.size()),
        KOKKOS_LAMBDA(const std::int64_t linear, std::int64_t &mismatches) {
          auto remaining = linear;
          int index[7];
          for (int q = 0; q < 7; ++q) {
            index[q] = remaining % dims[q];
            remaining /= dims[q];
          }
          const Real actual =
              data(index[6], index[5], index[4], index[3], index[2], index[1], index[0]);
          if (!Kokkos::isfinite(actual) ||
              actual != CTReplacementExpected(pattern, role, linear, index, true,
                                              candidate_dims))
            ++mismatches;
        },
        Kokkos::Sum<std::int64_t>(bad));
    return bad;
  };

  std::vector<CTReplacementPattern> patterns;
  std::vector<std::string> names;
  CTReplacementPattern base{ndim, ib.s, ib.e, jb.s, jb.e, kb.s, kb.e};
  for (int mode : {0, 3, 4, 5}) {
    auto pattern = base;
    pattern.mode = mode;
    patterns.push_back(pattern);
    names.push_back(mode == 0   ? "empty"
                    : mode == 3 ? "checkerboard"
                    : mode == 4 ? "all"
                                : "halo_only");
  }
  for (int kind = 1; kind <= 2; ++kind) {
    for (int d = 0; d < 3; ++d) {
      // In 1D deliberately seed every edge orientation to exercise the guard.
      if (kind == 1 && d >= ndim) continue;
      if (kind == 2 && ndim == 2 && d != 2) continue;
      for (int location = 0; location < 3; ++location) {
        auto pattern = base;
        pattern.mode = kind;
        pattern.direction = d;
        int seed[3] = {(ib.s + ib.e) / 2, (jb.s + jb.e) / 2, (kb.s + kb.e) / 2};
        const int lower[3] = {ib.s, jb.s, kb.s};
        const int upper[3] = {ib.e, jb.e, kb.e};
        if (location != 0)
          for (int q = 0; q < ndim; ++q) {
            const bool staggered = kind == 1 ? q == d : q != d;
            seed[q] = location == 1 ? lower[q] : upper[q] + staggered;
          }
        pattern.si = seed[0];
        pattern.sj = seed[1];
        pattern.sk = seed[2];
        patterns.push_back(pattern);
        names.push_back(std::string(kind == 1 ? "face_" : "edge_") +
                        std::to_string(d + 1) + "_location_" + std::to_string(location));
      }
    }
  }
  bool all_passed = true;
  for (std::size_t c = 0; c < patterns.size(); ++c) {
    const auto pattern = patterns[c];
    for (int role = 0; role < arrays.size(); ++role)
      seed_array(block->Get(arrays[role]).data, role, pattern);
    Kokkos::fence();
    ApplySelectedCTFallback(&scratch);
    Kokkos::fence();
    std::array<std::int64_t, 8> bad{};
    for (int role = 0; role < arrays.size(); ++role)
      bad[role] = check_array(block->Get(arrays[role]).data, role, pattern);
    ApplySelectedCTFallback(&scratch);
    Kokkos::fence();
    std::int64_t repeat_bad = 0;
    for (int role = 0; role < arrays.size(); ++role)
      repeat_bad += check_array(block->Get(arrays[role]).data, role, pattern);
    const auto state_bad = bad[0] + bad[1];
    const auto input_bad = bad[4] + bad[5] + bad[6] + bad[7];
    const bool passed =
        state_bad == 0 && input_bad == 0 && bad[2] == 0 && bad[3] == 0 && repeat_bad == 0;
    all_passed = all_passed && passed;
    std::cout << "[CT fallback replacement] rank=" << parthenon::Globals::my_rank
              << " stage=" << stage << " ndim=" << ndim << " case=" << names[c]
              << " flux_mismatches=" << bad[2] << " emf_mismatches=" << bad[3]
              << " state_mismatches=" << state_bad << " input_mismatches=" << input_bad
              << " repeat_mismatches=" << repeat_bad
              << " components=" << block->Get("cons").data.GetDim(4)
              << " status=" << (passed ? "PASS" : "FAIL") << std::endl;
  }
  PARTHENON_REQUIRE(all_passed, "CT fallback replacement diagnostic failed.");
  return TaskStatus::complete;
}

namespace {

// Analytic synthetic states, independent of the production admissibility helper.
// Four disjoint cell groups are encoded as bits; A=1, B=2, all=15.
KOKKOS_INLINE_FUNCTION
Real CTCountTestState(const int n, const std::int64_t cell, const int bad_mask,
                      const Real nan, const Real inf) {
  const bool bad = (bad_mask & (1 << (cell % 4))) != 0;
  if (bad) {
    const int kind = cell % 6;
    if (n == IDN && kind == 0) return 0.0;
    if (n == IDN && kind == 1) return -1.0;
    if (n == IEN && kind == 2) return 0.0;
    if (n == IEN && kind == 3) return -1.0;
    if (n == IM1 && kind == 4) return nan;
    if (n == IM2 && kind == 5) return inf;
  }
  return n == IDN ? 1.0 : (n == IEN ? 2.0 : 0.0);
}

} // namespace

TaskStatus TestCTTrialCounts(MeshData<Real> *md, const int stage) {
  PARTHENON_REQUIRE(md->NumBlocks() == 1,
                    "CT count diagnostic requires single-block MeshData.");
  auto pmb = md->GetBlockData(0)->GetBlockSharedPointer();
  PARTHENON_REQUIRE(pmb->pmy_mesh->nbtotal == 1 && !pmb->pmy_mesh->multilevel,
                    "CT count diagnostic requires a uniform single block.");
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);
  const int nx = ib.e - ib.s + 1, ny = jb.e - jb.s + 1;
  const std::int64_t cells = static_cast<std::int64_t>(nx) * ny * (kb.e - kb.s + 1);
  const Real nan = std::numeric_limits<Real>::quiet_NaN();
  const Real inf = std::numeric_limits<Real>::infinity();
  const std::vector<std::string> fields = {"cons", "Bface", "ct_fofc_troubled",
                                           "ct_fofc_trial"};
  // From MeshBlock, not a stage copy: OneCopy must not alias the live solution.
  const std::string name0 = "ct_count_test_0", name1 = "ct_count_test_1";
  auto block0 = pmb->meshblock_data.Add(name0, pmb, fields);
  auto block1 = pmb->meshblock_data.Add(name1, pmb, fields);
  MeshData<Real> state0(name0), state1(name1);
  state0.Initialize(parthenon::BlockList_t{pmb}, pmb->pmy_mesh);
  state1.Initialize(parthenon::BlockList_t{pmb}, pmb->pmy_mesh);
  PARTHENON_REQUIRE(state0.GetBlockData(0) == block0 && state1.GetBlockData(0) == block1,
                    "CT count diagnostic scratch container mismatch.");
  const auto flux_name = block0->Get("cons").metadata().GetFluxName();
  const auto emf_name = block0->Get("Bface").metadata().GetFluxName();
  for (const auto &name : std::vector<std::string>{"cons", "Bface", flux_name, emf_name,
                                                   "ct_fofc_troubled", "ct_fofc_trial"}) {
    const auto a = block0->Get(name).data;
    const auto b = block1->Get(name).data;
    const auto live = md->GetBlockData(0)->Get(name).data;
    PARTHENON_REQUIRE(a.data() != b.data() && a.data() != live.data() &&
                          b.data() != live.data(),
                      "CT count diagnostic unexpectedly aliases state storage.");
    Kokkos::deep_copy(a, Real(0.0));
    Kokkos::deep_copy(b, Real(0.0));
  }
  using TestArray = decltype(block0->Get("cons").data);
  const std::vector<TestArray> inputs = {
      block0->Get("cons").data,    block1->Get("cons").data,
      block0->Get("Bface").data,   block1->Get("Bface").data,
      block0->Get(flux_name).data, block1->Get(flux_name).data,
      block0->Get(emf_name).data,  block1->Get(emf_name).data};
  auto cons = block0->PackVariables(std::vector<std::string>{"cons"});
  // Check entire logical allocations, not just interiors; do not assume a
  // contiguous layout. role=0 is the seeded input, role=8 is persistent flags.
  auto check_array = [&](const TestArray data, const int role, const int bad_mask,
                         const int flag_mask) {
    Kokkos::Array<int, 7> dims;
    for (int q = 0; q < 7; ++q)
      dims[q] = data.GetDim(q + 1);
    std::int64_t bad = 0;
    Kokkos::parallel_reduce(
        "CheckCTCountTestArray",
        Kokkos::RangePolicy<DevExecSpace, Kokkos::IndexType<std::int64_t>>(0,
                                                                           data.size()),
        KOKKOS_LAMBDA(const std::int64_t linear, std::int64_t &mismatches) {
          auto remaining = linear;
          int x[7];
          for (int q = 0; q < 7; ++q) {
            x[q] = remaining % dims[q];
            remaining /= dims[q];
          }
          const int i = x[0], j = x[1], k = x[2];
          const bool interior =
              i >= ib.s && i <= ib.e && j >= jb.s && j <= jb.e && k >= kb.s && k <= kb.e;
          Real expected = 0.0;
          if (interior) {
            const std::int64_t cell =
                (static_cast<std::int64_t>(k - kb.s) * ny + j - jb.s) * nx + i - ib.s;
            if (role == 0) expected = CTCountTestState(x[3], cell, bad_mask, nan, inf);
            if (role == 8) expected = (flag_mask & (1 << (cell % 4))) ? 1.0 : 0.0;
          }
          const Real actual = data(x[6], x[5], x[4], x[3], x[2], x[1], x[0]);
          // NaNs deliberately injected into the input must remain NaNs.
          if (!(actual == expected || (Kokkos::isnan(actual) && Kokkos::isnan(expected))))
            ++mismatches;
        },
        Kokkos::Sum<std::int64_t>(bad));
    return bad;
  };
  struct Case {
    const char *name;
    int bad_mask;
    bool reset;
  };
  const std::array<Case, 10> cases = {{{"valid", 0, true},
                                       {"first_A", 1, false},
                                       {"repeat_A", 1, false},
                                       {"recover_A", 0, false},
                                       {"new_B", 2, false},
                                       {"repeat_union", 3, false},
                                       {"reset_union", 3, true},
                                       {"expand_all", 15, false},
                                       {"recover_all", 0, false},
                                       {"reset_valid", 0, true}}};
  bool all_passed = true;
  int retained_flags = 0;
  for (const auto &test : cases) {
    const int bad_mask = test.bad_mask;
    std::int64_t reset_bad = 0;
    if (test.reset) {
      ResetCTTroubledFlags(&state0);
      retained_flags = 0;
      reset_bad = check_array(block0->Get("ct_fofc_troubled").data, 8, 0, 0);
    }
    Kokkos::deep_copy(block0->Get("cons").data, Real(0.0));
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "SeedCTCountTestState", DevExecSpace(), kb.s, kb.e, jb.s,
        jb.e, ib.s, ib.e, KOKKOS_LAMBDA(const int k, const int j, const int i) {
          const std::int64_t cell =
              (static_cast<std::int64_t>(k - kb.s) * ny + j - jb.s) * nx + i - ib.s;
          for (int n = 0; n <= IB3; ++n)
            cons(n, k, j, i) = CTCountTestState(n, cell, bad_mask, nan, inf);
        });
    Kokkos::fence();
    std::int64_t expected_bad = 0, expected_new = 0;
    // Independent host counting of the prescribed sets, not admissibility calls.
    for (std::int64_t cell = 0; cell < cells; ++cell) {
      const int bit = 1 << (cell % 4);
      if (bad_mask & bit) {
        ++expected_bad;
        if (!(retained_flags & bit)) ++expected_new;
      }
    }
    const auto counts = EvaluateCTTrialState(&state0, &state1, 1.0, 0.0, 0.0);
    Kokkos::fence();
    retained_flags |= bad_mask;
    const auto flag_bad =
        check_array(block0->Get("ct_fofc_troubled").data, 8, 0, retained_flags);
    std::int64_t input_bad = 0;
    for (int role = 0; role < inputs.size(); ++role)
      input_bad += check_array(inputs[role], role, bad_mask, 0);
    const int count_bad = (counts.invalid_cells != expected_bad) +
                          (counts.newly_troubled_cells != expected_new);
    const bool passed =
        count_bad == 0 && reset_bad == 0 && flag_bad == 0 && input_bad == 0;
    all_passed = all_passed && passed;
    std::cout << "[CT trial count test] rank=" << parthenon::Globals::my_rank
              << " stage=" << stage << " ndim=" << pmb->pmy_mesh->ndim
              << " case=" << test.name << " invalid_cells=" << counts.invalid_cells
              << " expected_invalid=" << expected_bad
              << " newly_troubled_cells=" << counts.newly_troubled_cells
              << " expected_new=" << expected_new << " count_mismatches=" << count_bad
              << " reset_mismatches=" << reset_bad << " flag_mismatches=" << flag_bad
              << " input_mismatches=" << input_bad
              << " status=" << (passed ? "PASS" : "FAIL") << std::endl;
  }
  PARTHENON_REQUIRE(all_passed, "CT trial evaluator count/flag diagnostic failed.");
  return TaskStatus::complete;
}

TaskStatus FirstOrderFluxCorrectCT(MeshData<Real> *mu0, MeshData<Real> *mu1,
                                   const Real gam0, const Real gam1, const Real beta_dt) {

  const auto counts =
      EvaluateCTTrialState(mu0, mu1, gam0, gam1, beta_dt);

  auto pmb = mu0->GetBlockData(0)->GetBlockPointer();
  auto pkg = pmb->packages.Get("Hydro");

  if (pkg->Param<bool>("ct_fofc_diagnostics")) {
    const auto ib = mu0->GetBoundsI(IndexDomain::interior);
    const auto jb = mu0->GetBoundsJ(IndexDomain::interior);
    const auto kb = mu0->GetBoundsK(IndexDomain::interior);

    const std::int64_t num_cells =
        static_cast<std::int64_t>(mu0->NumBlocks()) *
        (kb.e - kb.s + 1) *
        (jb.e - jb.s + 1) *
        (ib.e - ib.s + 1);

    std::cout << "[CT trial diagnostic] rank="
              << parthenon::Globals::my_rank
              << " local_pack_cells=" << num_cells
              << " invalid_trial_cells=" << counts.invalid_cells
              << " newly_troubled_cells="
              << counts.newly_troubled_cells
              << std::endl;
  }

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

TaskStatus AssembleLowOrderCornerEMFCT(MeshData<Real> *md)
{
  auto pmb = md->GetBlockData(0)->GetBlockPointer();
  const int ndim = pmb->pmy_mesh->ndim;
  if (ndim < 2) return TaskStatus::complete;

  auto prim_pack =
      md->PackVariables(std::vector<std::string>{"prim"});

  auto low_flux_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_low_flux"});

  auto low_emf_pack =
      md->PackVariables(std::vector<std::string>{"ct_fofc_low_emf"});



  IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);


  // loops need to run over the interior domain + 1 so
  // they reach the end of the mesh
  // for z-normal direction (Ez_edges)
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "CT low-order Ez candidates",
      parthenon::DevExecSpace(),
      0, low_emf_pack.GetDim(5) - 1,
      kb.s, kb.e,
      jb.s, jb.e + 1,
      ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const auto &prim = prim_pack(b);
        const auto &coords = prim_pack.GetCoords(b);
        const CTFaceFluxOutput low_flux{low_flux_pack(b)};
        auto &low_emf = low_emf_pack(b);

        low_emf(TE::E3, 0, k, j, i) =
            CTContactEzValue(low_flux, prim, coords, k, j, i);
      });

  // for y-normal direction (Ey_edges)
  if (ndim > 2) {
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT low-order Ey candidates",
        parthenon::DevExecSpace(),
        0, low_emf_pack.GetDim(5) - 1,
        kb.s, kb.e + 1,
        jb.s, jb.e,
        ib.s, ib.e + 1,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto &prim = prim_pack(b);
          const auto &coords = prim_pack.GetCoords(b);
          const CTFaceFluxOutput low_flux{low_flux_pack(b)};
          auto &low_emf = low_emf_pack(b);

          low_emf(TE::E2, 0, k, j, i) =
              CTContactEyValue(low_flux, prim, coords, k, j, i);
        });

    // for x- normal direction (Ex_edges)
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, "CT low-order Ex candidates",
        parthenon::DevExecSpace(),
        0, low_emf_pack.GetDim(5) - 1,
        kb.s, kb.e + 1,
        jb.s, jb.e + 1,
        ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto &prim = prim_pack(b);
          const auto &coords = prim_pack.GetCoords(b);
          const CTFaceFluxOutput low_flux{low_flux_pack(b)};
          auto &low_emf = low_emf_pack(b);

          low_emf(TE::E1, 0, k, j, i) =
              CTContactExValue(low_flux, prim, coords, k, j, i);
        });
  }

  return TaskStatus::complete;
}

TaskStatus DiagnoseLowOrderFluxesCT(MeshData<Real> *md, const int stage)
{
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
  // The preceding reference loops have filled all required scratch face-flux
  // halos. Check the edge assembly's wiring/coverage against those fluxes, using
  // the shared, previously extracted CT-contact formulas (not a new formula test).
  if (ndim >= 2) {
    auto emf_candidate = md->GetBlockData(0)->PackVariables(
        std::vector<std::string>{"ct_fofc_low_emf"});
    for (int d = 0; d < 3; ++d) {
      if (edges[d] == 0) continue;
      const int iu = ib.e + (d != 0);
      const int ju = jb.e + (d != 1);
      const int ku = kb.e + ((ndim == 3) && (d != 2));
      const auto el = (d == 0) ? TE::E1 : ((d == 1) ? TE::E2 : TE::E3);
      parthenon::par_for(
          DEFAULT_LOOP_PATTERN, "PoisonCTEmfCandidates", parthenon::DevExecSpace(),
          kb.s, ku, jb.s, ju, ib.s, iu,
          KOKKOS_LAMBDA(const int k, const int j, const int i) {
            emf_candidate(el, 0, k, j, i) = nan_value;
          });
    }
    Kokkos::fence();
    AssembleLowOrderCornerEMFCT(md);
    Kokkos::fence();

    for (int d = 0; d < 3; ++d) {
      if (edges[d] == 0) continue;
      const int iu = ib.e + (d != 0);
      const int ju = jb.e + (d != 1);
      const int ku = kb.e + ((ndim == 3) && (d != 2));
      const auto el = (d == 0) ? TE::E1 : ((d == 1) ? TE::E2 : TE::E3);
      Real max_scaled_error = 0.0;
      std::int64_t nonfinite = 0;
      Kokkos::parallel_reduce(
          "CheckCTEmfCandidates",
          Kokkos::MDRangePolicy<parthenon::DevExecSpace, Kokkos::Rank<3>>(
              {kb.s, jb.s, ib.s}, {ku + 1, ju + 1, iu + 1}),
          KOKKOS_LAMBDA(const int k, const int j, const int i, Real &max_error,
                        std::int64_t &bad) {
            const auto &coords = prim.GetCoords();
            Real expected;
            if (d == 0) {
              expected = CTContactExValue(reference_flux, prim, coords, k, j, i);
            } else if (d == 1) {
              expected = CTContactEyValue(reference_flux, prim, coords, k, j, i);
            } else {
              expected = CTContactEzValue(reference_flux, prim, coords, k, j, i);
            }
            const Real actual = emf_candidate(el, 0, k, j, i);
            if (!Kokkos::isfinite(actual) || !Kokkos::isfinite(expected)) {
              ++bad;
              return;
            }
            const Real error = Kokkos::fabs(actual - expected) /
                Kokkos::fmax(1.0, Kokkos::fmax(Kokkos::fabs(actual),
                                              Kokkos::fabs(expected)));
            if (!Kokkos::isfinite(error)) ++bad;
            else max_error = Kokkos::fmax(max_error, error);
          },
          Kokkos::Max<Real>(max_scaled_error), Kokkos::Sum<std::int64_t>(nonfinite));
      const bool passed = nonfinite == 0 && max_scaled_error <= tolerance;
      all_passed = all_passed && passed;
      std::ostringstream message;
      message << std::scientific << std::setprecision(16)
              << "[CT EMF candidate diagnostic] rank=" << parthenon::Globals::my_rank
              << " stage=" << stage << " ndim=" << ndim << " direction=" << d + 1
              << " edges_checked=" << edges[d]
              << " max_scaled_error=" << max_scaled_error << " tolerance=" << tolerance
              << " nonfinite=" << nonfinite << " status=" << (passed ? "PASS" : "FAIL");
      std::cout << message.str() << std::endl;
    }
  } else {
    // Exercise the actual early return without packing or reading inactive edges.
    AssembleLowOrderCornerEMFCT(md);
    std::cout << "[CT EMF candidate diagnostic] rank=" << parthenon::Globals::my_rank
              << " stage=" << stage << " ndim=1 edges_checked=0 skipped=1D"
              << " status=SKIP" << std::endl;
  }

  // This comparison now covers both face-flux and edge-EMF candidate generation.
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
