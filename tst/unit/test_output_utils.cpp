//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2024 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2024. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================
// This file was made in part with generative AI.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch.hpp>

#include "basic_types.hpp"
#include "globals.hpp"
#include "interface/mesh_data.hpp"
#include "interface/meshblock_data.hpp"
#include "interface/metadata.hpp"
#include "interface/state_descriptor.hpp"
#include "interface/variable_pack.hpp"
#include "kokkos_abstraction.hpp"
#include "mesh/domain.hpp"
#include "mesh/meshblock.hpp"
#include "outputs/output_utils.hpp"

using parthenon::BlockList_t;
using parthenon::DevExecSpace;
using parthenon::IndexDomain;
using parthenon::IndexShape;
using parthenon::loop_pattern_mdrange_tag;
using parthenon::MeshBlock;
using parthenon::MeshBlockData;
using parthenon::MeshData;
using parthenon::Metadata;
using parthenon::PackIndexMap;
using parthenon::par_for;
using parthenon::Real;
using parthenon::StateDescriptor;

using namespace parthenon::OutputUtils;

TEST_CASE("The VarInfo object produces appropriate ranges", "[VarInfo][OutputUtils]") {
  GIVEN("A MeshBlock with some vars on it") {
    constexpr int NG = 2;
    constexpr int NSIDE = 16;
    constexpr int NDIM = 3;
    constexpr int NFULL = (NSIDE + 2 * NG);

    constexpr auto interior = parthenon::IndexDomain::interior;
    constexpr auto entire = parthenon::IndexDomain::entire;

    // JMM: This needs to be reset to 0 when we're done, because other
    // tests assume it's unset, thus zero-initialized.
    parthenon::Globals::nghost = NG;

    auto pkg = std::make_shared<StateDescriptor>("Test package");

    const std::string scalar_cell = "scalar_cell";
    Metadata m({Metadata::Cell, Metadata::Independent});
    pkg->AddField(scalar_cell, m);

    const std::string tensor_cell = "tensor_cell";
    m = Metadata({Metadata::Cell, Metadata::Independent}, std::vector<int>{3, 4});
    pkg->AddField(tensor_cell, m);

    const std::string tensor_none = "tensor_none";
    m = Metadata({Metadata::None, Metadata::Independent}, std::vector<int>{3, 4});
    pkg->AddField(tensor_none, m);

    // four-vector-valued var with a vector at each face
    const std::string vector_face = "four_vector_face";
    m = Metadata({Metadata::Face, Metadata::Independent}, std::vector<int>{4});
    pkg->AddField(vector_face, m);

    // vector-valued var with a single value at each edge
    const std::string scalar_edge = "scalar_edge";
    m = Metadata({Metadata::Edge, Metadata::Independent});
    pkg->AddField(scalar_edge, m);

    const std::vector<std::string> var_names = {scalar_cell, tensor_cell, tensor_none,
                                                vector_face, scalar_edge};

    auto pmb = std::make_shared<MeshBlock>(NSIDE, NDIM);
    auto pmbd = pmb->meshblock_data.Add("base", pkg, pmb);

    IndexShape cellbounds = pmb->cellbounds;
    IndexShape f_cellbounds = pmb->f_cellbounds;
    THEN("The CellBounds object is reasonable") {
      REQUIRE(cellbounds.ncellsk(entire) == NSIDE + 2 * NG);
      REQUIRE(cellbounds.ncellsk(interior) == NSIDE);
      REQUIRE(cellbounds.ncellsj(entire) == NSIDE + 2 * NG);
      REQUIRE(cellbounds.ncellsj(interior) == NSIDE);
      REQUIRE(cellbounds.ncellsi(entire) == NSIDE + 2 * NG);
      REQUIRE(cellbounds.ncellsi(interior) == NSIDE);
    }

    WHEN("We initialize VarInfo on a scalar cell var") {
      auto v = pmbd->GetVarPtr(scalar_cell);
      VarInfo info(v, cellbounds);

      THEN("The shape is correct over both interior and entire") {
        std::vector<int> shape(10);
        int ndim = info.FillShape<int>(interior, shape.data());
        REQUIRE(ndim == 3);
        for (int i = 0; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE);
        }

        ndim = info.FillShape<int>(entire, shape.data());
        REQUIRE(ndim == 3);
        for (int i = 0; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE + 2 * NG);
        }
      }
      THEN("The size and tensorsize are correct") {
        REQUIRE(info.Size() == NFULL * NFULL * NFULL);
        REQUIRE(info.TensorSize() * info.ntop_elems == 1);
      }
    }

    WHEN("We initialize VarInfo on a tensor cell var") {
      auto v = pmbd->GetVarPtr(tensor_cell);
      VarInfo info(v, cellbounds);

      THEN("The shape is correct over both interior and entire") {
        std::vector<int> shape(10);
        int ndim = info.FillShape<int>(interior, shape.data());
        REQUIRE(ndim == 5);
        REQUIRE(shape[0] == 4);
        REQUIRE(shape[1] == 3);
        for (int i = 2; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE);
        }

        ndim = info.FillShape<int>(entire, shape.data());
        REQUIRE(ndim == 5);
        REQUIRE(shape[0] == 4);
        REQUIRE(shape[1] == 3);
        for (int i = 2; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE + 2 * NG);
        }
      }
      THEN("The size and tensorsize are correct") {
        REQUIRE(info.Size() == 3 * 4 * NFULL * NFULL * NFULL);
        REQUIRE(info.TensorSize() * info.ntop_elems == 3 * 4);
      }
    }

    WHEN("We initialize VarInfo on a tensor no-centering var") {
      auto v = pmbd->GetVarPtr(tensor_none);
      VarInfo info(v, cellbounds);

      THEN("The shape is correct over both interior and entire") {
        std::vector<int> shape(10);
        int ndim = info.FillShape<int>(interior, shape.data());
        REQUIRE(ndim == 2);
        REQUIRE(shape[0] == 4);
        REQUIRE(shape[1] == 3);

        ndim = info.FillShape<int>(entire, shape.data());
        REQUIRE(ndim == 2);
        REQUIRE(shape[0] == 4);
        REQUIRE(shape[1] == 3);
      }
      THEN("The size and tensorsize are correct") {
        REQUIRE(info.Size() == 3 * 4);
        REQUIRE(info.TensorSize() * info.ntop_elems == 3 * 4);
      }
    }

    WHEN("We initialize VarInfo on a vector face var") {
      auto v = pmbd->GetVarPtr(vector_face);
      VarInfo info(v, cellbounds);

      THEN("The shape is correct over both interior and entire") {
        std::vector<int> shape(10);
        int ndim = info.FillShape<int>(interior, shape.data());
        REQUIRE(ndim == 5);
        REQUIRE(shape[0] == 3);
        REQUIRE(shape[1] == 4);
        for (int i = 2; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE + 1);
        }
        info.FillShape<int>(entire, shape.data());
        for (int i = 2; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE + 2 * NG + 1);
        }
      }
      THEN("The size and tensorsize are correct") {
        REQUIRE(info.Size() == 3 * 4 * (NFULL + 1) * (NFULL + 1) * (NFULL + 1));
        REQUIRE(info.TensorSize() * info.ntop_elems == 3 * 4);
      }
      THEN("Requesting reversed padded shape provides correctly shaped object") {
        constexpr int ND = VarInfo::VNDIM;
        auto padded_shape = info.GetPaddedShapeReversed(interior);
        REQUIRE(padded_shape.size() == ND);
        REQUIRE(padded_shape[ND - 1] == NSIDE + 1);
        REQUIRE(padded_shape[ND - 2] == NSIDE + 1);
        REQUIRE(padded_shape[ND - 3] == NSIDE + 1);
        REQUIRE(padded_shape[ND - 4] == 4);
        REQUIRE(padded_shape[0] == 3);
        for (int i = 1; i < ND - 5; ++i) {
          REQUIRE(padded_shape[i] == 1);
        }
      }
      THEN("Requesting padded shape provides correctly shaped object") {
        constexpr int ND = VarInfo::VNDIM;
        auto padded_shape = info.GetPaddedShape(interior);
        REQUIRE(padded_shape.size() == ND);
        REQUIRE(padded_shape[0] == NSIDE + 1);
        REQUIRE(padded_shape[1] == NSIDE + 1);
        REQUIRE(padded_shape[2] == NSIDE + 1);
        REQUIRE(padded_shape[3] == 4);
        for (int i = 4; i < ND - 1; ++i) {
          REQUIRE(padded_shape[i] == 1);
        }
        REQUIRE(padded_shape[ND - 1] == 3);
      }

      THEN("The padded bounds are correct") {
        auto [kb, jb, ib] = info.GetPaddedBoundsKJI(interior);
        REQUIRE(kb.s == NG);
        REQUIRE(kb.e == NSIDE + NG);
        REQUIRE(jb.s == NG);
        REQUIRE(jb.e == NSIDE + NG);
        REQUIRE(ib.s == NG);
        REQUIRE(ib.e == NSIDE + NG);
      }
    }

    WHEN("We initialize VarInfo on a scaler edge var") {
      auto v = pmbd->GetVarPtr(scalar_edge);
      VarInfo info(v, cellbounds);

      THEN("The shape is correct over both interior and entire") {
        std::vector<int> shape(10);
        int ndim = info.FillShape<int>(interior, shape.data());
        REQUIRE(ndim == 4);
        REQUIRE(shape[0] == 3);
        for (int i = 1; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE + 1);
        }
        info.FillShape<int>(entire, shape.data());
        for (int i = 1; i < ndim; ++i) {
          REQUIRE(shape[i] == NSIDE + 2 * NG + 1);
        }
      }
      THEN("The size and tensorsize are correct") {
        REQUIRE(info.Size() == 3 * (NFULL + 1) * (NFULL + 1) * (NFULL + 1));
        REQUIRE(info.TensorSize() * info.ntop_elems == 3);
      }
    }

    WHEN("We request info from all vars") {
      auto vars = parthenon::GetAnyVariables(pmbd->GetVariableVector(),
                                             {parthenon::Metadata::Independent});
      auto all_info = VarInfo::GetAll(vars, cellbounds, f_cellbounds);
      THEN("The labels are all present") {
        for (const std::string &name : var_names) {
          auto pinfo = std::find(all_info.begin(), all_info.end(), name);
          REQUIRE(pinfo != all_info.end());
        }
      }
    }

    // JMM: This needs to be reset to 0 when we're done, because other
    // tests assume it's unset, thus zero-initialized.
    parthenon::Globals::nghost = 0;
  }
}

TEST_CASE("Sparse labeled components use base-name output labels",
          "[VarInfo][OutputUtils]") {
  auto pkg = std::make_shared<StateDescriptor>("Test sparse labels");

  Metadata sparse_scalar_md({Metadata::Cell, Metadata::Independent, Metadata::Sparse});
  Metadata sparse_vector_md(
      {Metadata::Cell, Metadata::Independent, Metadata::Sparse, Metadata::Vector},
      std::vector<int>{3}, std::vector<std::string>{"x", "y", "z"});
  Metadata dense_scalar_md({Metadata::Cell, Metadata::Independent});

  pkg->AddSparsePool("shape_shift", sparse_scalar_md, std::vector<int>{1},
                     std::vector<std::string>{"scalar"});
  pkg->AddSparsePool("velocity", sparse_vector_md, std::vector<int>{3});
  pkg->AddField("density", dense_scalar_md);

  auto pmb = std::make_shared<MeshBlock>(8, 3);
  auto pmbd = pmb->meshblock_data.Add("base", pkg, pmb);

  auto sparse_scalar = VarInfo(pmbd->GetVarPtr("shape_shift_1"), pmb->cellbounds);
  REQUIRE(sparse_scalar.label == "shape_shift_1");
  REQUIRE(sparse_scalar.component_labels ==
          std::vector<std::string>{"shape_shift_scalar"});

  auto sparse_vector = VarInfo(pmbd->GetVarPtr("velocity_3"), pmb->cellbounds);
  REQUIRE(sparse_vector.component_labels ==
          std::vector<std::string>{"velocity_3_x", "velocity_3_y", "velocity_3_z"});

  auto dense_scalar = VarInfo(pmbd->GetVarPtr("density"), pmb->cellbounds);
  REQUIRE(dense_scalar.component_labels == std::vector<std::string>{"density"});
}

TEST_CASE("Duplicate output component names fail metadata generation",
          "[VarInfo][OutputUtils]") {
  auto pkg = std::make_shared<StateDescriptor>("Duplicate sparse labels");

  Metadata sparse_scalar_md({Metadata::Cell, Metadata::Independent, Metadata::Sparse});
  pkg->AddSparsePool("shape_shift", sparse_scalar_md, std::vector<int>{1, 2},
                     std::vector<std::string>{"scalar", "scalar"});

  auto pmb = std::make_shared<MeshBlock>(8, 3);
  auto pmbd = pmb->meshblock_data.Add("base", pkg, pmb);

  auto vars = parthenon::GetAnyVariables(pmbd->GetVariableVector(),
                                         {parthenon::Metadata::Independent});
  REQUIRE_THROWS(VarInfo::GetAll(vars, pmb->cellbounds, pmb->f_cellbounds));
}

namespace {
// Face coordinates of nblocks blocks with nx + 1 faces each, non-uniform and different
// per block, in the layout ComputeCoords returns
std::vector<Real> FaceCoords(int nblocks, int nx, Real scale) {
  std::vector<Real> x;
  for (int b = 0; b < nblocks; ++b) {
    for (int i = 0; i <= nx; ++i) {
      x.push_back(scale * (b + i * i * 0.25));
    }
  }
  return x;
}
} // namespace

TEST_CASE("Single-grid XDMF points and connectivity", "[OutputUtils][XDMF]") {
  const int nblocks = 3;
  for (const int ndim : {2, 3}) {
    const XdmfGridShape shape{ndim, 4, 3, ndim > 2 ? 2 : 1};
    const auto x = FaceCoords(nblocks, shape.nx1, 1.0);
    const auto y = FaceCoords(nblocks, shape.nx2, 2.0);
    const auto z = FaceCoords(nblocks, shape.nx3, 3.0);
    const std::size_t P = shape.NodesPerBlock();
    const std::size_t C = shape.CellsPerBlock();
    REQUIRE(P == std::size_t((shape.nx1 + 1) * (shape.nx2 + 1) * (ndim > 2 ? 3 : 1)));
    REQUIRE(C == std::size_t(shape.nx1 * shape.nx2 * shape.nx3));

    std::vector<Real> px, py, pz;
    ComputeXdmfPoints(shape, x, y, z, px, py, pz);

    THEN("Points are each block's lattice of face coordinates, in k, j, i order") {
      REQUIRE(px.size() == nblocks * P);
      REQUIRE(pz.size() == (ndim > 2 ? nblocks * P : 0));
      std::size_t n = 0;
      for (int b = 0; b < nblocks; ++b) {
        for (int k = 0; k < shape.NodesK(); ++k) {
          for (int j = 0; j < shape.NodesJ(); ++j) {
            for (int i = 0; i < shape.NodesI(); ++i, ++n) {
              REQUIRE(px[n] == x[b * (shape.nx1 + 1) + i]);
              REQUIRE(py[n] == y[b * (shape.nx2 + 1) + j]);
              if (ndim > 2) REQUIRE(pz[n] == z[b * (shape.nx3 + 1) + k]);
            }
          }
        }
      }
    }

    THEN("Cells use their own block's points and are positively oriented") {
      const int64_t first_node = 1000;
      const auto conn = ComputeXdmfConnectivity<int64_t>(shape, nblocks, first_node);
      const int npc = shape.NodesPerCell();
      REQUIRE(conn.size() == nblocks * C * npc);
      for (std::size_t c = 0; c < nblocks * C; ++c) {
        const int64_t lo = first_node + (c / C) * P;
        std::vector<std::array<Real, 3>> v;
        for (int m = 0; m < npc; ++m) {
          const int64_t node = conn[c * npc + m];
          REQUIRE(node >= lo);
          REQUIRE(node < lo + static_cast<int64_t>(P));
          const auto p = node - first_node;
          v.push_back({px[p], py[p], ndim > 2 ? pz[p] : 0.0});
        }
        auto edge = [&](int m, int d) { return v[m][d] - v[0][d]; };
        if (ndim == 2) {
          // corners 0, 1, 2 counterclockwise
          REQUIRE(edge(1, 0) * edge(2, 1) - edge(1, 1) * edge(2, 0) > 0);
        } else {
          // edges along i (corner 1), j (corner 3) and k (corner 4) are right-handed
          const Real vol =
              edge(1, 0) * (edge(3, 1) * edge(4, 2) - edge(3, 2) * edge(4, 1)) -
              edge(1, 1) * (edge(3, 0) * edge(4, 2) - edge(3, 2) * edge(4, 0)) +
              edge(1, 2) * (edge(3, 0) * edge(4, 1) - edge(3, 1) * edge(4, 0));
          REQUIRE(vol > 0);
        }
      }
      // int32 gives the same indices
      const auto conn32 = ComputeXdmfConnectivity<int32_t>(
          shape, nblocks, static_cast<int32_t>(first_node));
      REQUIRE(std::equal(conn.begin(), conn.end(), conn32.begin()));
    }
  }

  THEN("Connectivity switches to 64-bit indices when node indices pass int32") {
    const XdmfGridShape shape{3, 16, 16, 16};
    const std::size_t max_blocks = std::numeric_limits<int32_t>::max() / 17 / 17 / 17;
    REQUIRE(!shape.NeedsInt64(max_blocks));
    REQUIRE(shape.NeedsInt64(max_blocks + 1));
  }
}
