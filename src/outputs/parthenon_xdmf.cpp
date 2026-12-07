//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2023-2024 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2020-2026. Triad National Security, LLC. All rights reserved.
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

// This file was made in part with the assistance of generative AI.

// options for building
#include "config.hpp"
#include "globals.hpp"
#include "pack/default_names.hpp"
#include "utils/error_checking.hpp"

// only proceed if HDF5 output enabled
#ifdef ENABLE_HDF5

// HDF5
#include <hdf5.h>

// C++
#include <iostream>
#include <string>
#include <vector>

// Parthenon
#include "basic_types.hpp"
#include "mesh/mesh.hpp"
#include "outputs/output_utils.hpp"
#include "outputs/parthenon_hdf5.hpp"
#include "outputs/parthenon_xdmf.hpp"
#include "utils/utils.hpp"

namespace parthenon {
using namespace OutputUtils;

namespace XDMF {
namespace impl {
// XDMF subroutine to write a dataitem that refers to an HDF array
static std::string stringXdmfArrayRef(const std::string &prefix,
                                      const std::string &hdfPath,
                                      const std::string &label, const hsize_t *dims,
                                      const int &ndims, const std::string &theType,
                                      const int &precision);
static void writeXdmfArrayRef(std::ofstream &fid, const std::string &prefix,
                              const std::string &hdfPath, const std::string &label,
                              const hsize_t *dims, const int &ndims,
                              const std::string &theType, const int &precision);
static void writeXdmfSlabVariableRef(std::ofstream &fid, const std::string &name,
                                     const std::vector<std::string> &component_labels,
                                     std::string &hdfFile, int iblock,
                                     const int &num_components, int &ndims, hsize_t *dims,
                                     const int nx3, const int nx2, const int nx1,
                                     const bool do_lowerd, const bool isVector,
                                     MetadataFlag where, const int precision);
static void WriteDocumentHeader(std::ofstream &xdmf, SimTime *tm,
                                const std::string &grid_type);
static void WriteDocumentFooter(std::ofstream &xdmf);
static void WriteSingleGrid(std::ofstream &xdmf, const std::string &hdfFile, Mesh *pm,
                            IndexDomain domain, const XdmfGridShape &shape,
                            const std::vector<VarInfo> &var_list, const int precision);
static std::string ParticlePositionRef(const std::string &prefix,
                                       const std::string &swmname,
                                       const std::string &varname,
                                       const std::string &hdffile,
                                       const std::string &datatype,
                                       const std::string &extradims, int particle_count);
static std::string ParticleDatasetRef(const std::string &prefix,
                                      const std::string &swmname,
                                      const std::string &varname,
                                      const std::string &hdffile,
                                      const std::string &datatype,
                                      const std::string &extradims, int particle_count);
static void ParticleVariableRef(std::ofstream &xdmf, const std::string &varname,
                                const SwarmVarInfo &varinfo, const std::string &swmname,
                                const std::string &hdffile, int particle_count);
static void BlockCoordRegularRef(std::ofstream &xdmf, int nbtot, int ib, int nx,
                                 const std::string &hdfFile, const std::string &dir);
static std::string LocationToStringRef(MetadataFlag where);
} // namespace impl

void genXDMF(std::string hdfFile, Mesh *pm, SimTime *tm, IndexDomain domain, int nx1,
             int nx2, int nx3, const std::vector<VarInfo> &var_list,
             const AllSwarmInfo &all_swarm_info, const OutputParameters &params) {
  using namespace HDF5;
  using namespace OutputUtils;
  using namespace impl;
  // using round robin generation.
  // must switch to MPIIO at some point

  // only rank 0 writes XDMF
  if (Globals::my_rank != 0) {
    return;
  }

  // Precision of the variable datasets, including a coordinates field
  const int precision = params.single_precision_output ? 4 : 8;

  if (params.write_xdmf && params.xdmf_single_grid) {
    std::ofstream xdmf(hdfFile + ".xdmf", std::ofstream::trunc);
    WriteDocumentHeader(xdmf, tm, "Uniform");
    WriteSingleGrid(xdmf, hdfFile, pm, domain, XdmfGridShape{pm->ndim, nx1, nx2, nx3},
                    var_list, precision);
    WriteDocumentFooter(xdmf);
  } else if (params.write_xdmf) {
    std::string filename_aux = hdfFile + ".xdmf";
    std::ofstream xdmf;
    hsize_t dims[H5_NDIM] = {0}; // zero-initialized

    // check whether or not coordinates field is provided and find it if it is present
    auto coords_it = std::find_if(var_list.begin(), var_list.end(),
                                  [](const auto &v) { return v.is_coordinate_field; });
    const int ndim_mesh = (nx3 > 1) + (nx2 > 1) + (nx1 > 1);
    const bool is_2d = (ndim_mesh == 2);
    const bool output_coords = (ndim_mesh > 1) && (coords_it != var_list.end());
    if ((coords_it != var_list.end()) && (ndim_mesh < 2) && (Globals::my_rank == 0)) {
      PARTHENON_WARN(
          "Custom coordinates not supported in XDMF for 1D meshes. Reverting to "
          "RectMesh");
    }
    // TODO(JMM): This warning is probably sufficiently annoying we
    // should suppress it, but this is true.
    // const bool is_1d = (ndim_mesh == 1);
    // if (is_1d) {
    //   PARTHENON_DEBUG_WARN("1D output in XDMF can be ill-behaved. Use with caution.");
    // }

    // open file
    xdmf = std::ofstream(filename_aux.c_str(), std::ofstream::trunc);

    WriteDocumentHeader(xdmf, tm, "Collection");

    // Now write Grid for each block
    int ndim;
    dims[0] = pm->nbtotal;
    const int n3_offset = output_coords ? (nx3 > 1) : 1;
    const int n2_offset = output_coords ? (nx2 > 1) : 1;
    std::string mesh_type, dimstring;
    if (output_coords) {
      if (nx3 > 1) {
        mesh_type = "3DSMesh";
        dimstring = StringPrintf("%d %d %d", nx3 + n3_offset, nx2 + n2_offset, nx1 + 1);
      } else if (nx2 > 1) {
        mesh_type = "2DSMesh";
        dimstring = StringPrintf("%d %d", nx2 + n2_offset, nx1 + 1);
      } else {
        PARTHENON_FAIL("Custom coordinates not supported in XDMF for 1D meshes.");
      }
    } else if (is_2d) {
      mesh_type = "2DRectMesh";
      dimstring = StringPrintf("%d %d", nx2 + 1, nx1 + 1);
    } else {
      mesh_type = "3DRectMesh";
      dimstring = StringPrintf("%d %d %d", nx3 + n3_offset, nx2 + n2_offset, nx1 + 1);
    }
    for (int ib = 0; ib < pm->nbtotal; ib++) {
      xdmf << StringPrintf("    <Grid GridType=\"Uniform\" Name=\"%d\">\n", ib);
      xdmf << StringPrintf("      <Topology TopologyType=\"%s\" Dimensions=\"%s\"/>\n",
                           mesh_type.c_str(), dimstring.c_str());
      // JMM: Unfortunately xdmf assumes 2D+ so VX doesn't exist and
      // we can't special case for 1D.
      xdmf << StringPrintf("      <Geometry GeometryType=\"%s\">\n",
                           output_coords ? "X_Y_Z" : (is_2d ? "VXVY" : "VXVYVZ"));
      if (output_coords) {
        ndim = coords_it->FillShape<hsize_t>(domain, &(dims[1])) + 1;
        for (int d = 0; d < 3; ++d) {
          xdmf << StringPrintf(
                      "        <DataItem ItemType=\"Hyperslab\" Dimensions=\"%s\">\n"
                      "          <DataItem Dimensions=\"3 5\" NumberType=\"Int\" "
                      "Format=\"XML\">\n"
                      "            %d %d 0 0 0\n"
                      "            1 1 1 1 1\n"
                      "            1 1 %d %d %d\n"
                      "          </DataItem>\n",
                      dimstring.c_str(), ib, d, nx3 + (nx3 > 1), nx2 + (nx2 > 1),
                      nx1 + (nx1 > 1))
               << stringXdmfArrayRef("          ", hdfFile + ":/", coords_it->label, dims,
                                     ndim, "Float", precision)
               << "        </DataItem>\n";
        }
      } else {
        BlockCoordRegularRef(xdmf, pm->nbtotal, ib, nx1, hdfFile, "x");
        BlockCoordRegularRef(xdmf, pm->nbtotal, ib, nx2, hdfFile, "y");
        if (!is_2d) {
          BlockCoordRegularRef(xdmf, pm->nbtotal, ib, nx3, hdfFile, "z");
        }
      }
      xdmf << "      </Geometry>" << std::endl;

      // write graphics variables
      for (const auto &vinfo : var_list) {
        // Skip coordinates field. This is output elsewhere.
        if (output_coords && vinfo.is_coordinate_field) continue;
        // JMM: Faces/Edges in xdmf appear to be not fully supported by
        // Visit/Paraview.
        if ((vinfo.where != MetadataFlag({Metadata::Cell})) &&
            (vinfo.where != MetadataFlag({Metadata::Node}))) {
          continue;
        }
        ndim = vinfo.FillShape<hsize_t>(domain, &(dims[1])) + 1;
        const int num_components = vinfo.num_components;
        writeXdmfSlabVariableRef(xdmf, vinfo.label, vinfo.component_labels, hdfFile, ib,
                                 num_components, ndim, dims, dims[ndim - 3],
                                 dims[ndim - 2], dims[ndim - 1], output_coords || is_2d,
                                 vinfo.is_vector, vinfo.where, precision);
      }
      xdmf << "    </Grid>" << std::endl;
    }

    WriteDocumentFooter(xdmf);
    xdmf.close();
  }

  // Particles are defined as their own "mesh"
  if (params.write_swarm_xdmf && all_swarm_info.all_info.size() > 0) {
    std::string sfilename_aux = hdfFile + ".swarm.xdmf";
    std::ofstream pxdmf;

    // open file
    pxdmf = std::ofstream(sfilename_aux.c_str(), std::ofstream::trunc);

    WriteDocumentHeader(pxdmf, tm, "Collection");

    for (const auto &[swmname, swminfo] : all_swarm_info.all_info) {
      pxdmf << StringPrintf("    <Grid GridType=\"Uniform\" Name=\"%s\">\n"
                            "      <Topology TopologyType=\"Polyvertex\" "
                            "NodesPerElement=\"%d\">\n"
                            "      </Topology>\n"
                            "      <Geometry GeometryType=\"XYZ\">\n",
                            swmname.c_str(), swminfo.global_count, swminfo.global_count,
                            swminfo.global_count, hdfFile.c_str(), swmname.c_str());
      pxdmf << ParticlePositionRef("        ", swmname, "swarm_positions", hdfFile,
                                   "Float", "", swminfo.global_count);
      pxdmf << "      </Geometry>" << std::endl;
      for (const auto &[varname, varinfo] : swminfo.var_info) {
        if ((varname == swarm_position::x::name()) ||
            (varname == swarm_position::y::name()) ||
            (varname == swarm_position::z::name())) {
          continue; // We already did this one!
        }
        ParticleVariableRef(pxdmf, varname, varinfo, swmname, hdfFile,
                            swminfo.global_count);
      }
      // Write info for default (auto-generated) "id"s in case there's no native id field
      // for the given swarm nor a custom "id" field.
      if (swminfo.var_info.count(swarm_position::id::name()) == 0 &&
          swminfo.var_info.count("id") == 0) {
        auto swid = SwarmVarInfo(1, 1, 1, 1, 1, 0, "Int", false);
        ParticleVariableRef(pxdmf, "id", swid, swmname, hdfFile, swminfo.global_count);
      }
      pxdmf << "    </Grid>" << std::endl;
    }

    WriteDocumentFooter(pxdmf);
    pxdmf.close();
  }
}

namespace impl {
// XDMF subroutine to write a dataitem that refers to an HDF array
static std::string stringXdmfArrayRef(const std::string &prefix,
                                      const std::string &hdfPath,
                                      const std::string &label, const hsize_t *dims,
                                      const int &ndims, const std::string &theType,
                                      const int &precision) {
  std::string mystr = prefix + R"(<DataItem Format="HDF" Dimensions=")";
  mystr += std::to_string(dims[0]);
  for (int i = 1; i < ndims; i++) {
    mystr += " " + std::to_string(dims[i]);
  }
  mystr += "\" Name=\"" + label + "\"";
  mystr += " NumberType=\"" + theType + "\"";
  mystr += R"( Precision=")" + std::to_string(precision) + R"(">)" + '\n';
  mystr += prefix + "  " + hdfPath + label + '\n' + prefix + "</DataItem>" + '\n';
  return mystr;
}

static void writeXdmfArrayRef(std::ofstream &fid, const std::string &prefix,
                              const std::string &hdfPath, const std::string &label,
                              const hsize_t *dims, const int &ndims,
                              const std::string &theType, const int &precision) {
  fid << stringXdmfArrayRef(prefix, hdfPath, label, dims, ndims, theType, precision)
      << std::flush;
}

static void writeXdmfSlabVariableRef(std::ofstream &fid, const std::string &name,
                                     const std::vector<std::string> &component_labels,
                                     std::string &hdfFile, int iblock,
                                     const int &num_components, int &ndims, hsize_t *dims,
                                     const int nx3, const int nx2, const int nx1,
                                     const bool do_lowerd, const bool isVector,
                                     MetadataFlag where, const int precision) {
  // writes a slab reference to file
  std::vector<std::string> names;
  int nentries = 1;
  // TODO(JMM): Metadata::Vector seems like it had special treatment
  // at one point in xdmf's history. But the version I picked up when
  // looking at this PR had something wrong with it. I'm punting on
  // this and simply having XDMF record each vector component as a
  // separate variable.
  bool is_cell_vector = false;
  if (num_components == 1 || is_cell_vector) {
    // we only make one entry, because either num_components == 1, or we write this as a
    // vector
    names.push_back(component_labels[0]);
  } else {
    nentries = num_components;
    for (int i = 0; i < num_components; i++) {
      names.push_back(component_labels[i]);
    }
  }

  std::string dims321 = std::to_string(nx1);
  if (!do_lowerd || (nx2 > 1)) {
    dims321 = std::to_string(nx2) + " " + dims321;
  }
  if (!do_lowerd || (nx3 > 1)) {
    dims321 = std::to_string(nx3) + " " + dims321;
  }

  const int tensor_dims = ndims - 1 - 3;
  auto wherestring = LocationToStringRef(where);
  if (tensor_dims == 0) {
    const std::string prefix = "      ";
    fid << prefix << R"(<Attribute Name=")" << names[0] << wherestring;
    fid << ">" << std::endl;
    fid << prefix << "  "
        << R"(<DataItem ItemType="HyperSlab" Dimensions=")";
    fid << dims321 << R"(">)" << std::endl;
    // "3" rows for START, STRIDE, and COUNT for each slab with "4" entries.
    // START: iblock 0   0   0
    // STRIDE: 1     1   1   1
    // COUNT:  1     nx3 nx2 nx1
    fid << prefix << "    "
        << R"(<DataItem Dimensions="3 4" NumberType="Int" Format="XML">)"
        << "\n"
        << prefix << "      " << iblock << " 0 0 0\n"
        << prefix << "      1 1 1 1\n"
        << prefix << "      1 " << nx3 << " " << nx2 << " " << nx1 << "\n"
        << prefix << "    </DataItem>" << std::endl;
    writeXdmfArrayRef(fid, prefix + "    ", hdfFile + ":/", name, dims, ndims, "Float",
                      precision);
    fid << prefix << "  "
        << "</DataItem>" << std::endl;
    fid << prefix << "</Attribute>" << std::endl;
  } else if (tensor_dims == 1) {
    const std::string prefix = "      ";
    for (int i = 0; i < nentries; i++) {
      fid << prefix << R"(<Attribute Name=")" << names[i] << wherestring;
      if (is_cell_vector) {
        fid << R"( AttributeType="Vector")"
            << R"( Dimensions=")" << dims[1] << " " << dims321 << R"(")";
      }
      fid << ">" << std::endl;
      fid << prefix << "  "
          << R"(<DataItem ItemType="HyperSlab" Dimensions=")" << dims321 << R"(">)"
          << std::endl;
      // "3" rows for START, STRIDE, and COUNT for each slab with "5" entries.
      // START: iblock variable(_component)  0   0   0
      // STRIDE: 1               1           1   1   1
      // COUNT:  1               dims[1]     nx3 nx2 nx1
      fid << prefix << "    "
          << R"(<DataItem Dimensions="3 5" NumberType="Int" Format="XML">)"
          << "\n"
          << prefix << "      " << iblock << " " << i << " 0 0 0\n"
          << prefix << "      "
          << "1 1 1 1 1\n"
          << prefix << "      "
          << "1 1 " << nx3 << " " << nx2 << " " << nx1 << "\n"
          << prefix << "    </DataItem>" << std::endl;
      writeXdmfArrayRef(fid, prefix + "    ", hdfFile + ":/", name, dims, ndims, "Float",
                        precision);
      fid << prefix << "  "
          << "</DataItem>" << std::endl;
      fid << prefix << "</Attribute>" << std::endl;
    }
  }
  // TODO(BRR) Support tensor dims 2 and 3
}
// Writes everything before the grids: the XML header, the opening of the outermost grid
// and the cycle and time.
static void WriteDocumentHeader(std::ofstream &xdmf, SimTime *tm,
                                const std::string &grid_type) {
  xdmf << R"(<?xml version="1.0" ?>)" << std::endl;
  xdmf << R"(<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd">)" << std::endl;
  xdmf << R"(<Xdmf Version="3.0">)" << std::endl;
  xdmf << R"(<Information Name="TimeVaryingMetaData" Value="True"/>)" << std::endl;
  xdmf << "  <Domain>" << std::endl;
  xdmf << R"(  <Grid Name="Mesh" GridType=")" << grid_type << R"(">)" << std::endl;
  if (tm != nullptr) {
    xdmf << R"(    <Information Name="Cycle" Value=")" << tm->ncycle << R"("/>)"
         << std::endl;
    xdmf << R"(    <Time Value=")" << tm->time << R"("/>)" << std::endl;
  }
}

static void WriteDocumentFooter(std::ofstream &xdmf) {
  xdmf << "    </Grid>" << std::endl;
  xdmf << "  </Domain>" << std::endl;
  xdmf << "</Xdmf>" << std::endl;
}

static std::string JoinDims(const std::vector<hsize_t> &dims) {
  std::string out;
  for (const auto d : dims) {
    out += (out.empty() ? "" : " ") + std::to_string(d);
  }
  return out;
}

// A HyperSlab over all blocks of a dataset with shape (nb, [ncomp], nk, nj, ni), picking
// component `comp` when the dataset has a component dimension.
static std::string AllBlocksSlab(const std::string &prefix, const std::string &hdfFile,
                                 const std::string &dataset, const hsize_t *dims,
                                 const int ndims, const int comp, const int precision) {
  const bool has_comp = ndims == 5;
  std::vector<hsize_t> start(ndims, 0), stride(ndims, 1), count(dims, dims + ndims);
  // Result shape: blocks then the spatial dimensions that are not 1
  std::vector<hsize_t> result = {dims[0]};
  for (int d = ndims - 3; d < ndims; ++d) {
    if (dims[d] > 1) result.push_back(dims[d]);
  }
  if (has_comp) {
    start[1] = comp;
    count[1] = 1;
  }
  return prefix + R"(<DataItem ItemType="HyperSlab" Dimensions=")" + JoinDims(result) +
         "\">\n" + prefix + R"(  <DataItem Dimensions="3 )" + std::to_string(ndims) +
         R"(" NumberType="Int" Format="XML">)" + "\n" + prefix + "    " +
         JoinDims(start) + "\n" + prefix + "    " + JoinDims(stride) + "\n" + prefix +
         "    " + JoinDims(count) + "\n" + prefix + "  </DataItem>\n" +
         stringXdmfArrayRef(prefix + "  ", hdfFile + ":/", dataset, dims, ndims, "Float",
                            precision) +
         prefix + "</DataItem>\n";
}

// The whole dump as one Unstructured grid. Points and connectivity are the /XdmfMesh
// datasets written by PHDF5Output::WriteXdmfMesh_, and each variable component is one
// HyperSlab over all blocks of its dataset.
static void WriteSingleGrid(std::ofstream &xdmf, const std::string &hdfFile, Mesh *pm,
                            IndexDomain domain, const XdmfGridShape &shape,
                            const std::vector<VarInfo> &var_list, const int precision) {
  const hsize_t nb = pm->nbtotal;
  const hsize_t num_points = nb * shape.NodesPerBlock();
  const hsize_t num_cells = nb * shape.CellsPerBlock();
  // Dataset shape: blocks, then FillShape fills the rest
  hsize_t dims[HDF5::H5_NDIM] = {nb};

  // Topology
  const hsize_t conn_dims[2] = {num_cells, static_cast<hsize_t>(shape.NodesPerCell())};
  xdmf << R"(    <Topology TopologyType=")"
       << (shape.ndim > 2 ? "Hexahedron" : "Quadrilateral") << R"(" NumberOfElements=")"
       << num_cells << "\">\n"
       << stringXdmfArrayRef("      ", hdfFile + ":/XdmfMesh/", "Connectivity", conn_dims,
                             2, "Int", shape.NeedsInt64(nb) ? 8 : 4)
       << "    </Topology>\n";

  // Geometry: a coordinates field on the node lattice, or the /XdmfMesh points
  auto coords_it = std::find_if(var_list.begin(), var_list.end(), [&](const auto &v) {
    return v.is_coordinate_field && shape.IsNodeLattice(v, domain);
  });
  if (coords_it != var_list.end()) {
    const int ndim = coords_it->FillShape<hsize_t>(domain, &(dims[1])) + 1;
    xdmf << R"(    <Geometry GeometryType="X_Y_Z">)" << "\n";
    for (int d = 0; d < 3; ++d) {
      xdmf << AllBlocksSlab("      ", hdfFile, coords_it->label, dims, ndim, d,
                            precision);
    }
  } else if (shape.ndim > 2) {
    xdmf << R"(    <Geometry GeometryType="X_Y_Z">)" << "\n";
    for (const std::string dir : {"X", "Y", "Z"}) {
      xdmf << stringXdmfArrayRef("      ", hdfFile + ":/XdmfMesh/", dir, &num_points, 1,
                                 "Float", sizeof(Real));
    }
  } else {
    const hsize_t xy_dims[2] = {num_points, 2};
    xdmf << R"(    <Geometry GeometryType="XY">)" << "\n"
         << stringXdmfArrayRef("      ", hdfFile + ":/XdmfMesh/", "XY", xy_dims, 2,
                               "Float", sizeof(Real));
  }
  xdmf << "    </Geometry>\n";

  // Variables. The same ones as the per-block grids, except node variables that are
  // not on the lattice.
  for (const auto &vinfo : var_list) {
    if (coords_it != var_list.end() && vinfo.is_coordinate_field) continue;
    const bool is_cell = vinfo.where == MetadataFlag({Metadata::Cell});
    const bool is_node = vinfo.where == MetadataFlag({Metadata::Node});
    if (!is_cell && !is_node) continue;
    if (is_node && !shape.IsNodeLattice(vinfo, domain)) {
      PARTHENON_WARN("Node variable " + vinfo.label +
                     " does not have one value per node of the output domain. It is "
                     "left out of the single-grid XDMF file.");
      continue;
    }
    const int ndim = vinfo.FillShape<hsize_t>(domain, &(dims[1])) + 1;
    // block dimension + 3 spatial, plus one for a rank 1 tensor
    if (ndim > 5) continue;
    const int ncomp = (ndim == 5) ? dims[1] : 1;
    for (int c = 0; c < ncomp; ++c) {
      xdmf << R"(    <Attribute Name=")" << vinfo.component_labels[c]
           << LocationToStringRef(vinfo.where) << ">\n"
           << AllBlocksSlab("      ", hdfFile, vinfo.label, dims, ndim, c, precision)
           << "    </Attribute>\n";
    }
  }
}

static std::string ParticlePositionRef(const std::string &prefix,
                                       const std::string &swmname,
                                       const std::string &varname,
                                       const std::string &hdffile,
                                       const std::string &datatype,
                                       const std::string &extradims, int particle_count) {
  std::string precision_string =
      (datatype == "Float" || datatype == "UInt") ? " Precision=\"8\"" : "";
  auto part =
      StringPrintf("%s<DataItem Format=\"HDF\" Dimensions=\"%s%d 3\" Name=\"%s\" "
                   "NumberType=\"%s\"%s>\n"
                   "%s  %s:/%s/SwarmVars/%s\n"
                   "%s</DataItem>\n",
                   prefix.c_str(), extradims.c_str(), particle_count, varname.c_str(),
                   datatype.c_str(), precision_string.c_str(), prefix.c_str(),
                   hdffile.c_str(), swmname.c_str(), varname.c_str(), prefix.c_str());
  return part;
}
static std::string ParticleDatasetRef(const std::string &prefix,
                                      const std::string &swmname,
                                      const std::string &varname,
                                      const std::string &hdffile,
                                      const std::string &datatype,
                                      const std::string &extradims, int particle_count) {
  std::string precision_string =
      (datatype == "Float" || datatype == "UInt") ? " Precision=\"8\"" : "";
  // Some vis tools (like Visit) expect an "id" field for particles in the xdmf file.
  // If we use the proper internal id field (rather than the autogenerated one), we'll
  // override the internal name with the expected name.
  auto known_varname = varname == swarm_position::id::name() ? "id" : varname;
  auto part = StringPrintf("%s<DataItem Format=\"HDF\" Dimensions=\"%s%d\" Name=\"%s\" "
                           "NumberType=\"%s\"%s>\n"
                           "%s  %s:/%s/SwarmVars/%s\n"
                           "%s</DataItem>\n",
                           prefix.c_str(), extradims.c_str(), particle_count,
                           known_varname.c_str(), datatype.c_str(),
                           precision_string.c_str(), prefix.c_str(), hdffile.c_str(),
                           swmname.c_str(), varname.c_str(), prefix.c_str());
  return part;
}
static void ParticleVariableRef(std::ofstream &xdmf, const std::string &varname,
                                const SwarmVarInfo &varinfo, const std::string &swmname,
                                const std::string &hdffile, int particle_count) {
  const char fmt[] =
      "      <Attribute Name=\"%s\" AttributeType=\"%s\" Center=\"Node\">\n";
  if (varinfo.vector) { // vector logic
    std::string name = swmname + "/" + varname;
    xdmf << StringPrintf(fmt, name.c_str(), "Vector");
    xdmf << StringPrintf("        <DataItem Dimensions=\"%d 3\" Function=\"JOIN($0, $1, "
                         "$2)\" ItemType=\"Function\">\n",
                         particle_count);
    for (int d = 0; d < 3; ++d) {
      xdmf << StringPrintf(
          "          <DataItem ItemType=\"HyperSlab\" Dimensions=\"%d\">\n"
          "            <DataItem Dimensions=\"3 2\" Format=\"XML\">\n"
          "              %d 0\n"
          "              1 1\n"
          "              1 %d\n"
          "            </DataItem>\n",
          particle_count, d, particle_count);
      xdmf << ParticleDatasetRef("            ", swmname, varname, hdffile,
                                 varinfo.swtype, "3 ", particle_count);
      xdmf << "          </DataItem>" << std::endl;
    }
    xdmf << "        </DataItem>" << std::endl;
    xdmf << "      </Attribute>" << std::endl;
  } else {
    const int rank = varinfo.tensor_rank;
    std::string extradims;
    for (int i = rank + 1; i >= 2; --i) {
      extradims += StringPrintf("%d ", varinfo.GetN(i));
    }
    for (int n6 = 0; n6 < varinfo.GetN(6); ++n6) {
      for (int n5 = 0; n5 < varinfo.GetN(5); ++n5) {
        for (int n4 = 0; n4 < varinfo.GetN(4); ++n4) {
          for (int n3 = 0; n3 < varinfo.GetN(3); ++n3) {
            for (int n2 = 0; n2 < varinfo.GetN(2); ++n2) {
              std::string name = swmname + "/" + varname;
              if (rank > 4) name += StringPrintf("_%d", n6);
              if (rank > 3) name += StringPrintf("_%d", n5);
              if (rank > 2) name += StringPrintf("_%d", n4);
              if (rank > 1) name += StringPrintf("_%d", n3);
              if (rank > 0) name += StringPrintf("_%d", n2);
              xdmf << StringPrintf(fmt, name.c_str(), "Scalar");
              if (rank > 0) {
                std::string starts = "";
                int n[5] = {n2, n3, n4, n5, n6};
                for (int i = 0; i < rank; ++i) {
                  starts = std::to_string(n[i]) + " " + starts;
                }
                std::string strides = "";
                for (int i = 0; i < rank; ++i) {
                  strides += " 1";
                }
                std::string counts = "";
                for (int i = 0; i < rank; ++i) {
                  counts += "1 ";
                }
                xdmf << StringPrintf(
                    "        <DataItem ItemType=\"HyperSlab\" Dimensions=\"%d\">\n"
                    "          <DataItem Dimensions=\"3 %d\" Format=\"XML\">\n"
                    "            %s0\n"
                    "            1%s\n"
                    "            %s%d\n"
                    "          </DataItem>\n",
                    particle_count, rank + 1, starts.c_str(), strides.c_str(),
                    counts.c_str(), particle_count);
                xdmf << ParticleDatasetRef("          ", swmname, varname, hdffile,
                                           varinfo.swtype, extradims.c_str(),
                                           particle_count);
                xdmf << "        </DataItem>\n";
              } else {
                xdmf << ParticleDatasetRef("        ", swmname, varname, hdffile,
                                           varinfo.swtype, "", particle_count);
              }
              xdmf << "      </Attribute>" << std::endl;
            }
          }
        }
      }
    }
  }
}

static void BlockCoordRegularRef(std::ofstream &xdmf, int nbtot, int ib, int nx,
                                 const std::string &hdfFile, const std::string &dir) {
  hsize_t dims[] = {static_cast<hsize_t>(nbtot), static_cast<hsize_t>(nx + 1)};
  xdmf << StringPrintf(
      "        <DataItem ItemType=\"HyperSlab\" Dimensions=\"%d\">\n"
      "          <DataItem Dimensions=\"3 2\" NumberType=\"Int\" Format=\"XML\">\n"
      "            %d 0 1\n"
      "            1 1 %d\n"
      "          </DataItem>\n",
      nx + 1, ib, nx + 1);
  writeXdmfArrayRef(xdmf, "          ", hdfFile + ":/Locations/", dir, dims, 2, "Float",
                    8);
  xdmf << "        </DataItem>" << std::endl;
}

static std::string LocationToStringRef(MetadataFlag where) {
  if (where == MetadataFlag({Metadata::Node})) {
    return R"(" Center="Node")";
  } else if (where == MetadataFlag({Metadata::Cell})) {
    return R"(" Center="Cell")";
  } else if (where == MetadataFlag({Metadata::Face})) {
    return R"(" Center="Face")";
  } else if (where == MetadataFlag({Metadata::Edge})) {
    return R"(" Center="Edge")";
  } else { // if (where == MetadataFlag({Metadata::None})) {
    return R"(" Center="Other")";
  }
}

} // namespace impl
} // namespace XDMF
} // namespace parthenon

#endif // ENABLE_HDF5
