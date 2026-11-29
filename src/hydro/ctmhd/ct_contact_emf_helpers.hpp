// This file was made in part with generative AI
#ifndef HYDRO_CTMHD_CT_CONTACT_EMF_HELPERS_HPP_
#define HYDRO_CTMHD_CT_CONTACT_EMF_HELPERS_HPP_
//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================

// Parthenon headers
#include <parthenon/package.hpp>

// AthenaPK headers
#include "../../main.hpp"

namespace Hydro::CTMHD {
using parthenon::Real;
using parthenon::X1DIR;
using parthenon::X2DIR;
using parthenon::X3DIR;

// Return one Ez edge value using CT-contact (Gardiner and Stone 2005).
// Inputs may be production face fluxes or complete low-order candidates;
// the caller selects the output storage. This helper does not write fields.
template <typename FaceFluxPack, typename PrimitivePack, typename Coordinates>
KOKKOS_INLINE_FUNCTION parthenon::Real
CTContactEzValue(const FaceFluxPack &cons, const PrimitivePack &prim,
                 const Coordinates &coords, const int k, const int j, const int i) {

  const Real dx = coords.template Dxc<1>(k, j, i); // cell-spacing 'width' in x
  const Real dy = coords.template Dxc<2>(k, j, i);

  // |----------- Step 1 -----------|
  // Extract Ez from the surrounding magnetic face fluxes.
  //                                     x-flux, By-var
  const Real emfx_face_j_i = -cons.flux(X1DIR, IB2, k, j, i);
  const Real emfx_face_jm1_i = -cons.flux(X1DIR, IB2, k, j - 1, i);
  //                                     y-flux, Bx-var
  const Real emfy_face_j_i = cons.flux(X2DIR, IB1, k, j, i);
  const Real emfy_face_j_im1 = cons.flux(X2DIR, IB1, k, j, i - 1);
  //  |------------------------------|

  // |----------- Step 2 -----------|
  // emfz_cell_center = uy*bx - ux*by
  const Real emfz_cell_j_i =
      prim(IV2, k, j, i) * prim(IB1, k, j, i) - prim(IV1, k, j, i) * prim(IB2, k, j, i);
  const Real emfz_cell_jm1_i = prim(IV2, k, j - 1, i) * prim(IB1, k, j - 1, i) -
                               prim(IV1, k, j - 1, i) * prim(IB2, k, j - 1, i);
  const Real emfz_cell_jm1_im1 = prim(IV2, k, j - 1, i - 1) * prim(IB1, k, j - 1, i - 1) -
                                 prim(IV1, k, j - 1, i - 1) * prim(IB2, k, j - 1, i - 1);
  const Real emfz_cell_j_im1 = prim(IV2, k, j, i - 1) * prim(IB1, k, j, i - 1) -
                               prim(IV1, k, j, i - 1) * prim(IB2, k, j, i - 1);
  // |------------------------------|

  // |----------- Step 3 -----------|
  const Real rho_ux_face_j_i = cons.flux(X1DIR, IDN, k, j, i);
  const Real rho_ux_face_jm1_i = cons.flux(X1DIR, IDN, k, j - 1, i);

  const Real rho_uy_face_j_i = cons.flux(X2DIR, IDN, k, j, i);
  const Real rho_uy_face_j_im1 = cons.flux(X2DIR, IDN, k, j, i - 1);
  // Select upwind contributions using the surrounding face mass-flux signs.
  // |------------------------------|

  // |----------- Step 4 -----------|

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
    dEz_dy_xp_three_quarter = 0.5 * (2.0 * (emfz_cell_j_im1 - emfy_face_j_im1) / dy +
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
    dEz_dx_yp_three_quarter = 0.5 * (2.0 * (emfz_cell_jm1_i - emfx_face_jm1_i) / dx +
                                     2.0 * (emfz_cell_j_i - emfx_face_j_i) / dx);
  }

  // finally
  return (0.25 * (emfx_face_jm1_i + emfx_face_j_i + emfy_face_j_im1 + emfy_face_j_i) +
          dy / 8.0 * (dEz_dy_xp_quarter - dEz_dy_xp_three_quarter) +
          dx / 8.0 * (dEz_dx_yp_quarter - dEz_dx_yp_three_quarter));
}

// Return one Ey edge value using CT-contact; no output field is modified.
template <typename FaceFluxPack, typename PrimitivePack, typename Coordinates>
KOKKOS_INLINE_FUNCTION parthenon::Real
CTContactEyValue(const FaceFluxPack &cons, const PrimitivePack &prim,
                 const Coordinates &coords, const int k, const int j, const int i) {
  const Real dx = coords.template Dxc<1>(k, j, i); // cell-spacing 'width' in x
  const Real dz = coords.template Dxc<3>(k, j, i);

  // |----------- Step 1 -----------|
  // Extract Ey from the surrounding magnetic face fluxes.
  //                                     x-flux, Bz-var
  const Real emfx_face_k_i = cons.flux(X1DIR, IB3, k, j, i);
  const Real emfx_face_km1_i = cons.flux(X1DIR, IB3, k - 1, j, i);
  //                                     z-flux, Bx-var
  const Real emfz_face_k_i = -cons.flux(X3DIR, IB1, k, j, i);
  const Real emfz_face_k_im1 = -cons.flux(X3DIR, IB1, k, j, i - 1);
  //  |------------------------------|

  // |----------- Step 2 -----------|

  // emfy_cell_center = uxBz - vzBx
  const Real emfy_cell_k_i =
      -prim(IV3, k, j, i) * prim(IB1, k, j, i) + prim(IV1, k, j, i) * prim(IB3, k, j, i);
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
  // Select upwind contributions using the surrounding face mass-flux signs.
  // |------------------------------|

  // |----------- Step 4 -----------|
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
    dEy_dz_xp_three_quarter = 0.5 * (2.0 * (emfy_cell_k_im1 - emfz_face_k_im1) / dz +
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
    dEy_dx_zp_three_quarter = 0.5 * (2.0 * (emfy_cell_km1_i - emfx_face_km1_i) / dx +
                                     2.0 * (emfy_cell_k_i - emfx_face_k_i) / dx);
  }

  // finally emfy
  return (0.25 * (emfx_face_km1_i + emfx_face_k_i + emfz_face_k_im1 + emfz_face_k_i) +
          dz / 8.0 * (dEy_dz_xp_quarter - dEy_dz_xp_three_quarter) +
          dx / 8.0 * (dEy_dx_zp_quarter - dEy_dx_zp_three_quarter));
}

// Return one Ex edge value using CT-contact; no output field is modified.
template <typename FaceFluxPack, typename PrimitivePack, typename Coordinates>
KOKKOS_INLINE_FUNCTION parthenon::Real
CTContactExValue(const FaceFluxPack &cons, const PrimitivePack &prim,
                 const Coordinates &coords, const int k, const int j, const int i) {
  const Real dy = coords.template Dxc<2>(k, j, i);
  const Real dz = coords.template Dxc<3>(k, j, i);

  // |----------- Step 1 -----------|
  // Extract Ex from the surrounding magnetic face fluxes.
  //                                     y-flux, Bz-var
  const Real emfy_face_k_j = -cons.flux(X2DIR, IB3, k, j, i);
  const Real emfy_face_km1_j = -cons.flux(X2DIR, IB3, k - 1, j, i);
  //                                     z-flux, By-var
  const Real emfz_face_k_j = cons.flux(X3DIR, IB2, k, j, i);
  const Real emfz_face_k_jm1 = cons.flux(X3DIR, IB2, k, j - 1, i);
  //  |------------------------------|

  // |----------- Step 2 -----------|

  // emfx_cell_center = uzBy - uyBz
  const Real emfx_cell_k_j =
      prim(IV3, k, j, i) * prim(IB2, k, j, i) - prim(IV2, k, j, i) * prim(IB3, k, j, i);
  const Real emfx_cell_km1_j = prim(IV3, k - 1, j, i) * prim(IB2, k - 1, j, i) -
                               prim(IV2, k - 1, j, i) * prim(IB3, k - 1, j, i);
  const Real emfx_cell_km1_jm1 = prim(IV3, k - 1, j - 1, i) * prim(IB2, k - 1, j - 1, i) -
                                 prim(IV2, k - 1, j - 1, i) * prim(IB3, k - 1, j - 1, i);
  const Real emfx_cell_k_jm1 = prim(IV3, k, j - 1, i) * prim(IB2, k, j - 1, i) -
                               prim(IV2, k, j - 1, i) * prim(IB3, k, j - 1, i);
  // |------------------------------|

  // |----------- Step 3 -----------|
  const Real rho_uy_face_k_j = cons.flux(X2DIR, IDN, k, j, i);
  const Real rho_uy_face_km1_j = cons.flux(X2DIR, IDN, k - 1, j, i);

  const Real rho_uz_face_k_j = cons.flux(X3DIR, IDN, k, j, i);
  const Real rho_uz_face_k_jm1 = cons.flux(X3DIR, IDN, k, j - 1, i);
  // Select upwind contributions using the surrounding face mass-flux signs.
  // |------------------------------|

  // |----------- Step 4 -----------|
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
    dEx_dz_yp_three_quarter = 0.5 * (2.0 * (emfx_cell_k_jm1 - emfz_face_k_jm1) / dz +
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
    dEx_dy_zp_three_quarter = 0.5 * (2.0 * (emfx_cell_km1_j - emfy_face_km1_j) / dy +
                                     2.0 * (emfx_cell_k_j - emfy_face_k_j) / dy);
  }

  // finally emfx
  return (0.25 * (emfy_face_km1_j + emfy_face_k_j + emfz_face_k_jm1 + emfz_face_k_j) +
          dz / 8.0 * (dEx_dz_yp_quarter - dEx_dz_yp_three_quarter) +
          dy / 8.0 * (dEx_dy_zp_quarter - dEx_dy_zp_three_quarter));
}

} // namespace Hydro::CTMHD

#endif // HYDRO_CTMHD_CT_CONTACT_EMF_HELPERS_HPP_
