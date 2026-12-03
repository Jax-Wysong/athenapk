// This file was made in part with generative AI
#ifndef HYDRO_CTMHD_CTMHD_HPP_
#define HYDRO_CTMHD_CTMHD_HPP_
//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================

// Parthenon headers
#include <parthenon/package.hpp>

// AthenaPK headers
#include "../../main.hpp"

#include <cstdint>

using namespace parthenon::package::prelude;

namespace Hydro::CTMHD {

TaskStatus Assemble_Corner_EMF(MeshData<Real> *md);

TaskStatus UpdateWithFluxEmfCurl(MeshData<Real> *mu0, MeshData<Real> *mu1,
                                 const Real gam0, const Real gam1, const Real beta_dt);

void center_Mag_Field(MeshData<Real> *md);

// Diagnostic-only stage prediction; does not yet correct fluxes or EMFs.
TaskStatus FirstOrderFluxCorrectCT(
    MeshData<Real> *mu0, MeshData<Real> *mu1,
    const Real gam0, const Real gam1, const Real beta_dt);

// Diagnostic-only stage prediction; does not yet correct fluxes or EMFs.
TaskStatus CompareCTTrialState(MeshData<Real> *mu0, const int stage);

TaskStatus TestCTStateAdmissibility();

// Isolated synthetic flux checks; enabled at startup for 3D CT diagnostics.
TaskStatus TestCTLLFFluxes(MeshData<Real> *md);

TaskStatus CalculateLowOrderFluxesCT(MeshData<Real> *md);

TaskStatus AssembleLowOrderCornerEMFCT(MeshData<Real> *md);

TaskStatus ResetCTTroubledFlags(MeshData<Real> *md);

TaskStatus ResetCTSelectionMasks(MeshData<Real> *md);

TaskStatus SelectCTFallbackFaces(MeshData<Real> *md);

TaskStatus SelectCTFallbackEdges(MeshData<Real> *md);

TaskStatus ApplySelectedCTFallback(MeshData<Real> *md);

struct CTTrialCounts {
  std::int64_t invalid_cells = 0;
  std::int64_t newly_troubled_cells = 0;
};

CTTrialCounts EvaluateCTTrialState(
    MeshData<Real> *mu0, MeshData<Real> *mu1,
    const Real gam0, const Real gam1, const Real beta_dt);

// Fill one flag ghost layer from interior periodic images, including corners.
// Restricted to one uniform block with periodic boundaries in active directions.
TaskStatus FillSelfPeriodicCTTroubledFlags(MeshData<Real> *md);

// Synthetic flag lifecycle only; leaves flag workspace cleared for real detection.
TaskStatus TestCTTroubledFlags(MeshData<Real> *md, const int stage);

// Forced periodic flag patterns and face masks; leaves workspace cleared.
TaskStatus TestCTFaceSelections(MeshData<Real> *md, const int stage);

// Synthetic replacement checks in independent storage; no live flux writes.
TaskStatus TestCTFallbackReplacement(MeshData<Real> *md, const int stage);

// Synthetic evaluator counts/flag lifecycle; only independent scratch states.
TaskStatus TestCTTrialCounts(MeshData<Real> *md, const int stage);

// Single-block flux/EMF diagnostic: coverage/reference and production preservation.
TaskStatus DiagnoseLowOrderFluxesCT(MeshData<Real> *md, const int stage);


} // namespace Hydro::CTMHD

#endif // HYDRO_CTMHD_CTMHD_HPP_
