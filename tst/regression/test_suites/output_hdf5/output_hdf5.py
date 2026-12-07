# ========================================================================================
# Parthenon performance portable AMR framework
# Copyright(C) 2020-2024 The Parthenon collaboration
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# (C) (or copyright) 2020-2024. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================

# Modules
import numpy as np
import sys
import os
import utils.test_case
import h5py
import xml.etree.ElementTree as ET

# To prevent littering up imported folders with .pyc files or __pycache_ folder
sys.dont_write_bytecode = True


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        """
        Setup simulation parameters.
        """

        # TEST: 2D AMR
        if step == 1:
            # add param missing from input file to test cmdline override
            parameters.driver_cmd_line_args = [
                "parthenon/mesh/nx1=64",
            ]
            return parameters
        # TEST: 3D AMR
        elif step == 2:
            parameters.driver_cmd_line_args = [
                "parthenon/job/problem_id=advection_3d",  # change name for new outputs
                "parthenon/mesh/numlevel=2",  # reduce AMR depth for smaller sim
                "parthenon/mesh/nx1=32",
                "parthenon/meshblock/nx1=8",
                "parthenon/mesh/nx2=32",
                "parthenon/meshblock/nx2=8",
                "parthenon/mesh/nx3=32",
                "parthenon/meshblock/nx3=8",
                "parthenon/time/integrator=rk1",
                "Advection/cfl=0.3",
            ]
        # Single-grid XDMF, 2D with ghost zones
        elif step == 3:
            parameters.driver_cmd_line_args = [
                "parthenon/job/problem_id=advection_2d_single_grid",
                "parthenon/mesh/nx1=64",
                "parthenon/time/tlim=0.01",
                "parthenon/output0/xdmf_single_grid=true",
                "parthenon/output0/ghost_zones=true",
            ]
        # Single-grid XDMF, 3D in single precision
        elif step == 4:
            parameters.driver_cmd_line_args = [
                "parthenon/job/problem_id=advection_3d_single_grid",
                "parthenon/mesh/numlevel=2",
                "parthenon/mesh/nx1=32",
                "parthenon/meshblock/nx1=8",
                "parthenon/mesh/nx2=32",
                "parthenon/meshblock/nx2=8",
                "parthenon/mesh/nx3=32",
                "parthenon/meshblock/nx3=8",
                "parthenon/time/integrator=rk1",
                "Advection/cfl=0.3",
                "parthenon/time/tlim=0.01",
                "parthenon/output0/xdmf_single_grid=true",
                "parthenon/output0/single_precision_output=true",
            ]
        # Same as step 1 but shortened for calculating coverage
        elif step == 5:
            parameters.coverage_status = "only-coverage"
            parameters.driver_cmd_line_args = [
                "parthenon/mesh/nx1=64",
                "parthenon/time/tlim=0.01",
            ]
        # Same as step 2 but shortened for calculating coverage
        elif step == 6:
            parameters.coverage_status = "only-coverage"
            parameters.driver_cmd_line_args = [
                "parthenon/job/problem_id=advection_3d",  # change name for new outputs
                "parthenon/mesh/numlevel=2",  # reduce AMR depth for smaller sim
                "parthenon/mesh/nx1=32",
                "parthenon/meshblock/nx1=8",
                "parthenon/mesh/nx2=32",
                "parthenon/meshblock/nx2=8",
                "parthenon/mesh/nx3=32",
                "parthenon/meshblock/nx3=8",
                "parthenon/time/integrator=rk1",
                "Advection/cfl=0.3",
                "parthenon/time/tlim=0.01",
            ]
        return parameters

    def Analyse(self, parameters):
        """
        Analyze the output and determine if the test passes.
        """
        analyze_status = True
        print(os.getcwd())

        sys.path.insert(
            1,
            parameters.parthenon_path
            + "/scripts/python/packages/parthenon_tools/parthenon_tools",
        )

        try:
            import phdf_diff
            import phdf
        except ModuleNotFoundError:
            print("Couldn't find modules to read/compare Parthenon hdf5 files.")
            return False

        # TODO(pgrete) make sure this also works/doesn't fail for the user
        ret_2d = phdf_diff.compare(
            [
                "advection_2d.out0.final.phdf",
                parameters.parthenon_path
                + "/tst/regression/gold_standard/advection_2d.out0.final.phdf",
            ],
            one=True,
        )
        ret_3d = phdf_diff.compare(
            [
                "advection_3d.out0.final.phdf",
                parameters.parthenon_path
                + "/tst/regression/gold_standard/advection_3d.out0.final.phdf",
            ],
            one=True,
        )

        if ret_2d != 0 or ret_3d != 0:
            analyze_status = False

        hst_2d = np.genfromtxt("advection_2d.out1.hst")
        hst_3d = np.genfromtxt("advection_3d.out1.hst")
        ref_results = [
            ["time", 1.0, 1.0],
            ["dt", 1.75781e-03, 3.12500e-03],
            ["cycle", 5.69000e02, 2.14000e02],
            ["nbtotal", 1.30000e02, 2.04000e02],
            ["total_advected", 7.06177e-02, 1.39160e-02],
            ["advected_powers_0", 7.06177e-02, 1.39160e-02],
            ["advected_powers_1", 3.88112e-02, 2.59597e-03],
            ["advected_powers_2", 2.65948e-02, 7.19427e-04],
            ["max_advected", 9.43685e-01, 4.80914e-01],
            [
                "min_advected",
                1.69755e-10,
                1.45889e-07,
            ],
        ]
        # check header labels
        for fname in ["advection_2d.out1.hst", "advection_3d.out1.hst"]:
            with open(fname, "r") as f:
                f.readline()
                header = f.readline()[1:].split()
                for i, val in enumerate(ref_results):
                    col_label = (header[i].strip()).split("=", 1)[1]
                    if col_label != val[0]:
                        print(
                            "Wrong",
                            val[0],
                            "label in hst output of",
                            fname,
                            ":",
                            col_label,
                        )
                        analyze_status = False
        # check results in last row (at the final time of the sim)
        for i, val in enumerate(ref_results):
            if hst_2d[-1:, i] != val[1]:
                print(
                    "Wrong",
                    val[0],
                    "in hst output of 2D problem:",
                    hst_2d[-1:, i],
                    val[1],
                )
                analyze_status = False
            if hst_3d[-1:, i] != val[2]:
                print(
                    "Wrong",
                    val[0],
                    "in hst output of 3D problem:",
                    hst_3d[-1:, i],
                    val[2],
                )
                analyze_status = False

        # Parameter override warning form cmdline should be shown for each run
        for output in parameters.stdouts:
            warning_found = False
            for line in output.decode("utf-8").split("\n"):
                if ("nx1" in line) and ("will be added" in line):
                    warning_found = True
            if not warning_found:
                print(
                    f"\n\n!!!! TEST ERROR !!!\n"
                    f"Parameter override not triggered, but you should never be here "
                    f"because the simulation should not have started in the first place. "
                    f"Something is really wrong. Please open an issue on GitHub"
                )
                analyze_status = False

        # check contents of matadata_none_var
        for dim in [2, 3]:
            data = phdf.phdf(f"advection_{dim}d.out0.final.phdf")
            profile = data.Get("metadata_none_var", flatten=False)
            for index in np.ndindex(profile.shape):
                ib, j, k, l, m = index
                expected_value = l + k + j + m
                actual_value = profile[ib, j, k, l, m]
                if expected_value != actual_value:
                    print("metadata_none_var is incorrect")
                    analyze_status = False

        # Checking Parthenon histograms versus numpy ones
        for dim in [2, 3]:
            # 1D histogram with binning of a variable with bins defined by a var
            data = phdf.phdf(f"advection_{dim}d.out0.final.phdf")
            advected = data.Get("advected")
            hist_np1d = np.histogram(
                advected, [1e-9, 1e-4, 1e-1, 2e-1, 5e-1, 1e0], weights=advected
            )
            with h5py.File(
                f"advection_{dim}d.out2.histograms.final.hdf", "r"
            ) as infile:
                hist_parth = infile["hist0/data"][:]
                all_close = np.allclose(hist_parth, hist_np1d[0])
                if not all_close:
                    print(f"1D variable-based hist for {dim}D setup don't match")
                    analyze_status = False

            # 2D histogram with binning of a variable with bins defined by one var and one coord
            omadvected = data.Get("one_minus_advected_sq")
            z, y, x = data.GetVolumeLocations()
            hist_np2d = np.histogram2d(
                x.flatten(),
                omadvected.flatten(),
                [[-0.5, -0.25, 0, 0.25, 0.5], [0, 0.5, 1]],
                weights=advected.flatten(),
            )
            with h5py.File(
                f"advection_{dim}d.out2.histograms.final.hdf", "r"
            ) as infile:
                hist_parth = infile["name/data"][:]
                # testing slices separately to ensure matching numpy convention
                all_close = np.allclose(hist_parth[:, 0], hist_np2d[0][:, 0])
                all_close &= np.allclose(hist_parth[:, 1], hist_np2d[0][:, 1])
                if not all_close:
                    print(f"2D hist for {dim}D setup don't match")
                    analyze_status = False

            # 1D histogram (simple sampling) with bins defined by a var
            hist_np1d = np.histogram(advected, np.logspace(-9, 0, 11, endpoint=True))
            with h5py.File(
                f"advection_{dim}d.out2.histograms.final.hdf", "r"
            ) as infile:
                hist_parth = infile["other_name/data"][:]
                all_close = np.allclose(hist_parth, hist_np1d[0])
                if not all_close:
                    print(f"1D sampling-based hist for {dim}D setup don't match")
                    analyze_status = False

            # 2D histogram with volume weighted binning of a variable with bins defined by coords
            vols = np.einsum(
                "ai,aj,ak->aijk", np.diff(data.zf), np.diff(data.yf), np.diff(data.xf)
            )
            hist_np2d = np.histogram2d(
                x.flatten(),
                y.flatten(),
                [[-0.5, -0.25, 0, 0.25, 0.5], [-0.5, -0.1, 0, 0.1, 0.5]],
                weights=advected.flatten() * vols.flatten() * omadvected.flatten(),
            )
            with h5py.File(
                f"advection_{dim}d.out3.histograms.final.hdf", "r"
            ) as infile:
                hist_parth = infile["hist0/data"][:]
                # testing slices separately to ensure matching numpy convention
                all_close = np.allclose(hist_parth[:, 0], hist_np2d[0][:, 0])
                all_close &= np.allclose(hist_parth[:, 1], hist_np2d[0][:, 1])
                all_close &= np.allclose(hist_parth[:, 2], hist_np2d[0][:, 2])
                all_close &= np.allclose(hist_parth[:, 3], hist_np2d[0][:, 3])
                if not all_close:
                    print(f"2D vol-weighted hist for {dim}D setup don't match")
                    analyze_status = False

        for dim in [2, 3]:
            for dump in ["00000", "final"]:
                analyze_status &= check_single_grid_xdmf(
                    f"advection_{dim}d_single_grid.out0.{dump}.phdf",
                    f"advection_{dim}d.out0.00000.phdf.xdmf",
                )

        return analyze_status


def check_single_grid_xdmf(phdf_name, per_block_xdmf):
    """Check a single-grid XDMF file against the .phdf it describes.

    Every HDF DataItem must name a dataset with the declared shape, type and
    precision, and every hyperslab must lie inside it. The points must be each
    block's lattice from /Locations, bitwise. Each cell must use only its own
    block's points and be positively oriented. The (name, center) set of the
    attributes must equal that of the per-block XDMF file of the same deck.
    """
    errors = []
    grids = ET.parse(phdf_name + ".xdmf").getroot().findall("./Domain/Grid")
    if len(grids) != 1 or grids[0].get("GridType") != "Uniform":
        print(f"ERROR: {phdf_name}.xdmf does not hold exactly one Uniform grid")
        return False
    grid = grids[0]

    def ints(text):
        return [int(v) for v in text.split()]

    with h5py.File(phdf_name, "r") as f:
        info = f["Info"].attrs
        nb = int(info["NumMeshBlocks"])
        ndim = int(info["NumDims"])
        nx = [int(v) for v in info["MeshBlockSize"]]
        nodes = [nx[0] + 1, nx[1] + 1, nx[2] + 1 if ndim == 3 else 1]
        points_per_block = int(np.prod(nodes))
        cells_per_block = int(np.prod(nx[:ndim]))

        def load(item):
            path = item.text.strip().split(":", 1)[1]
            dset = f[path]
            dims = ints(item.get("Dimensions"))
            if list(dset.shape) != dims:
                errors.append(f"{path} has shape {dset.shape}, declared {dims}")
            if dset.dtype.itemsize != int(item.get("Precision")):
                errors.append(f"{path} has precision {dset.dtype.itemsize}")
            kind = {"Float": "f", "Int": "i"}[item.get("NumberType")]
            if dset.dtype.kind != kind:
                errors.append(f"{path} has type {dset.dtype}")
            return dset[...]

        def value(item):
            if item.get("ItemType") != "HyperSlab":
                return load(item)
            selection, data_item = item.findall("DataItem")
            start, stride, count = np.array(ints(selection.text)).reshape(3, -1)
            data = load(data_item)
            if np.any(start + (count - 1) * stride >= data.shape):
                errors.append(f"hyperslab {start} {count} outside {data.shape}")
            slab = data[
                tuple(slice(s, s + c * t, t) for s, c, t in zip(start, count, stride))
            ]
            if slab.size != np.prod(ints(item.get("Dimensions"))):
                errors.append(f"hyperslab size {slab.size} differs from Dimensions")
            return slab.ravel()

        topology = grid.find("Topology")
        expected = "Hexahedron" if ndim == 3 else "Quadrilateral"
        if topology.get("TopologyType") != expected:
            errors.append(f"topology {topology.get('TopologyType')}, not {expected}")
        if int(topology.get("NumberOfElements")) != nb * cells_per_block:
            errors.append("NumberOfElements is not blocks times cells per block")
        conn = value(topology.find("DataItem"))

        geometry = grid.find("Geometry")
        items = geometry.findall("DataItem")
        if geometry.get("GeometryType") == "XY":
            xy = value(items[0])
            points = [xy[:, 0], xy[:, 1]]
        else:
            points = [value(item) for item in items][:ndim]

        loc = [f["Locations/x"][...], f["Locations/y"][...], f["Locations/z"][...]]
        for d in range(ndim):
            lattice = np.empty((nb,) + tuple(nodes[::-1]))
            for b in range(nb):
                axes = [loc[e][b, : nodes[e]] for e in range(3)]
                lattice[b] = np.meshgrid(*axes[::-1], indexing="ij")[2 - d]
            if not np.array_equal(lattice.ravel(), points[d]):
                errors.append(f"points in direction {d} differ from /Locations")

        conn = conn.reshape(nb, cells_per_block, -1)
        first = (np.arange(nb) * points_per_block)[:, None, None]
        if np.any(conn < first) or np.any(conn >= first + points_per_block):
            errors.append("a cell uses points of another block")
        conn = conn.reshape(nb * cells_per_block, -1)
        xyz = np.zeros((nb * points_per_block, 3))
        for d in range(ndim):
            xyz[:, d] = points[d]
        origin = xyz[conn[:, 0]]
        if ndim == 2:
            orient = np.cross(xyz[conn[:, 1]] - origin, xyz[conn[:, 2]] - origin)[:, 2]
        else:
            orient = np.einsum(
                "ij,ij->i",
                xyz[conn[:, 1]] - origin,
                np.cross(xyz[conn[:, 3]] - origin, xyz[conn[:, 4]] - origin),
            )
        if np.any(orient <= 0):
            errors.append(f"{np.sum(orient <= 0)} cells are not positively oriented")

        attributes = set()
        for attribute in grid.findall("Attribute"):
            center = attribute.get("Center")
            values = value(attribute.find("DataItem"))
            per_block = cells_per_block if center == "Cell" else points_per_block
            if values.size != nb * per_block:
                errors.append(f"{attribute.get('Name')} has {values.size} values")
            attributes.add((attribute.get("Name"), center))

    first_block = ET.parse(per_block_xdmf).getroot().find("./Domain/Grid/Grid")
    expected = {
        (a.get("Name"), a.get("Center")) for a in first_block.findall("Attribute")
    }
    if attributes != expected:
        errors.append(
            f"attributes differ from {per_block_xdmf}: {attributes ^ expected}"
        )

    for error in errors:
        print(f"ERROR: {phdf_name}.xdmf: {error}")
    return not errors
