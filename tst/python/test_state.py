# ========================================================================================
# Parthenon performance portable AMR framework
# Copyright(C) 2026 The Parthenon collaboration
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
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
"""Tests of the StateDescriptor callback bindings, run against the parthenon package of
the Python advection example (built with parthenon_add_python_module), which must be on
the Python path."""

import unittest

from advection import parthenon


def callback(rc):
    pass


def other_callback(rc):
    pass


class TestCallbackRegistration(unittest.TestCase):
    def setUp(self):
        self.pkg = parthenon.StateDescriptor("pkg")

    def test_unregistered(self):
        self.assertFalse(self.pkg.FillDerivedBlock)
        self.assertIsNone(self.pkg.FillDerivedBlock.callback)

    def test_assign(self):
        self.pkg.FillDerivedBlock = callback
        registration = self.pkg.FillDerivedBlock
        self.assertTrue(registration)
        self.assertIs(registration.callback, callback)
        self.assertEqual(registration.depends_on, [])
        self.assertEqual(registration.required_by, [])

    def test_register(self):
        self.pkg.FillDerivedBlock.Register(callback, after=["a", "b"], before=["c"])
        registration = self.pkg.FillDerivedBlock
        self.assertIs(registration.callback, callback)
        self.assertEqual(registration.depends_on, ["a", "b"])
        self.assertEqual(registration.required_by, ["c"])
        # Other callbacks are unaffected
        self.assertFalse(self.pkg.PreFillDerivedBlock)

    def test_assign_clears_dependencies(self):
        self.pkg.FillDerivedMesh.Register(callback, after=["a"], before=["b"])
        self.pkg.FillDerivedMesh = other_callback
        registration = self.pkg.FillDerivedMesh
        self.assertIs(registration.callback, other_callback)
        self.assertEqual(registration.depends_on, [])
        self.assertEqual(registration.required_by, [])

    def test_assign_none(self):
        self.pkg.EstimateTimestepBlock.Register(lambda rc: 1.0, after=["a"])
        self.pkg.EstimateTimestepBlock = None
        self.assertFalse(self.pkg.EstimateTimestepBlock)
        self.assertEqual(self.pkg.EstimateTimestepBlock.depends_on, [])

    def test_registration_of_package(self):
        # The registration is the package's, so registering through a reference held
        # after the package was added to Packages changes the package's callback
        packages = parthenon.Packages()
        packages.Add(self.pkg)
        registration = packages.Get("pkg").CheckRefinementBlock
        registration.Register(callback, before=["other"])
        self.assertEqual(self.pkg.CheckRefinementBlock.required_by, ["other"])


if __name__ == "__main__":
    unittest.main()

# This file was made in part with generative AI.
