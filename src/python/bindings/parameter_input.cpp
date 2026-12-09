//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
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

#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "outputs/io_wrapper.hpp"
#include "parameter_input.hpp"
#include "parthenon_mpi.hpp"
#include "parthenon_nanobind.hpp"

namespace parthenon {
namespace python {

namespace {
// Values that can be added from Python. They are all added as unresolved strings, like
// values read from an input file, so that they can be read as any type that the string
// can be converted to (e.g., 1 can be read as an integer or a Real). A list is written
// as comma separated values, so it can be read with GetVector.
using PyParamScalar = std::variant<bool, int, Real, std::string>;
using PyParamValue = std::variant<PyParamScalar, std::vector<PyParamScalar>>;

std::string ToString(const PyParamScalar &value) {
  if (const auto *str = std::get_if<std::string>(&value)) return *str;
  if (const auto *b = std::get_if<bool>(&value)) return *b ? "true" : "false";
  if (const auto *i = std::get_if<int>(&value)) return std::to_string(*i);
  // Python's str of a float is the shortest string that converts back to the same value
  return nb::str(nb::float_(std::get<Real>(value))).c_str();
}

ParamValue ToParamValue(const PyParamValue &value) {
  if (const auto *scalar = std::get_if<PyParamScalar>(&value)) {
    return UnresolvedString(ToString(*scalar));
  }
  std::string joined;
  for (const auto &element : std::get<std::vector<PyParamScalar>>(value)) {
    const auto str = ToString(element);
    if (str.find(',') != std::string::npos) {
      throw nb::value_error(
          ("List elements can't contain commas, got '" + str + "'").c_str());
    }
    joined += (joined.empty() ? "" : ", ") + str;
  }
  return UnresolvedString(joined);
}

// Add the parameters of an input file to pin. Once MPI is initialized, this is
// collective: rank 0 reads the file and broadcasts it, as in ParameterInput(filename).
// Before that (e.g., when parthenon.cli reads the input file before ParthenonInitEnv),
// every rank reads the file.
void LoadFile(ParameterInput &pin, const std::string &filename) {
  if (!std::ifstream(filename)) {
    throw nb::value_error(("Cannot open input file " + filename).c_str());
  }
  int mpi_initialized = 0;
#ifdef MPI_PARALLEL
  PARTHENON_MPI_CHECK(MPI_Initialized(&mpi_initialized));
#endif
  if (mpi_initialized) {
    IOWrapper infile;
    infile.Open(filename.c_str(), IOWrapper::FileMode::read);
    pin.LoadFromFile(infile);
    infile.Close();
  } else {
    std::ifstream is(filename);
    pin.LoadFromStream(is);
  }
}

std::pair<std::string, std::string> SplitPath(const std::string &path) {
  const auto pos = path.rfind('/');
  if (pos == std::string::npos) {
    throw nb::key_error(
        ("Expected a key of the form 'block/name', got '" + path + "'").c_str());
  }
  return {path.substr(0, pos), path.substr(pos + 1)};
}
} // namespace

void BindParameterInput(nb::module_ &m) {
  using PI = ParameterInput;
  nb::class_<PI>(m, "ParameterInput",
                 "Runtime input parameters, organized into blocks of named values.\n\n"
                 "Parameters may be added (add, load_string, load_file) until the first "
                 "time a value is read, after which parsing is finalized.")
      .def(nb::init<>())
      .def("load_file", &LoadFile, nb::arg("filename"),
           "Add parameters from a Parthenon input file. Once MPI is initialized, this "
           "must be called on all ranks: rank 0 reads the file and broadcasts it. "
           "Before that, each rank reads the file.")
      .def(
          "load_string",
          [](PI &self, const std::string &input) {
            std::istringstream is(input);
            self.LoadFromStream(is);
          },
          nb::arg("input"), "Add parameters from a string in input file format.")
      .def(
          "add",
          [](PI &self, const std::string &block, const std::string &name,
             const PyParamValue &value) {
            self.AddParsedParameter(block, name, ToParamValue(value), "# From Python");
          },
          nb::arg("block"), nb::arg("name"), nb::arg("value"),
          "Add (or override) a parameter during parsing.")
      .def("overlay", &PI::Overlay, nb::arg("other"),
           "Add all parameters from other, overriding existing ones.")
      .def("finalize_parsing", &PI::FinalizeParsing)
      .def("block_names", &PI::GetBlockNames)
      .def("parameter_names", &PI::GetParameterNames, nb::arg("block"))
      .def("has", &PI::DoesParameterExist, nb::arg("block"), nb::arg("name"))
      .def("has_block", &PI::DoesBlockExist, nb::arg("block"))
      .def("get_string_repr", &PI::GetAsUnresolvedString, nb::arg("block"),
           nb::arg("name"))
      .def(
          "GetInteger",
          [](PI &self, const std::string &b, const std::string &n) {
            return self.GetInteger(b, n);
          },
          nb::arg("block"), nb::arg("name"))
      .def(
          "GetReal",
          [](PI &self, const std::string &b, const std::string &n) {
            return self.GetReal(b, n);
          },
          nb::arg("block"), nb::arg("name"))
      .def(
          "GetBoolean",
          [](PI &self, const std::string &b, const std::string &n) {
            return self.GetBoolean(b, n);
          },
          nb::arg("block"), nb::arg("name"))
      .def(
          "GetString",
          [](PI &self, const std::string &b, const std::string &n) {
            return self.GetString(b, n);
          },
          nb::arg("block"), nb::arg("name"))
      .def(
          "GetOrAddInteger",
          [](PI &self, const std::string &b, const std::string &n, int v) {
            return self.GetOrAddInteger(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("default"))
      .def(
          "GetOrAddReal",
          [](PI &self, const std::string &b, const std::string &n, Real v) {
            return self.GetOrAddReal(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("default"))
      .def(
          "GetOrAddBoolean",
          [](PI &self, const std::string &b, const std::string &n, bool v) {
            return self.GetOrAddBoolean(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("default"))
      .def(
          "GetOrAddString",
          [](PI &self, const std::string &b, const std::string &n, const std::string &v) {
            return self.GetOrAddString(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("default"))
      .def(
          "SetInteger",
          [](PI &self, const std::string &b, const std::string &n, int v) {
            self.SetInteger(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("value"))
      .def(
          "SetReal",
          [](PI &self, const std::string &b, const std::string &n, Real v) {
            self.SetReal(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("value"))
      .def(
          "SetBoolean",
          [](PI &self, const std::string &b, const std::string &n, bool v) {
            self.SetBoolean(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("value"))
      .def(
          "SetString",
          [](PI &self, const std::string &b, const std::string &n, const std::string &v) {
            self.SetString(b, n, v);
          },
          nb::arg("block"), nb::arg("name"), nb::arg("value"))
      .def(
          "__contains__",
          [](PI &self, const std::string &path) {
            const auto [block, name] = SplitPath(path);
            return self.DoesParameterExist(block, name);
          },
          nb::arg("path"))
      .def(
          "__getitem__",
          [](PI &self, const std::string &path) {
            const auto [block, name] = SplitPath(path);
            if (!self.DoesParameterExist(block, name)) throw nb::key_error(path.c_str());
            return self.GetAsUnresolvedString(block, name);
          },
          nb::arg("path"),
          "Return the string representation of 'block/name'. Use the typed getters "
          "to read a value as a specific type.")
      .def(
          "__setitem__",
          [](PI &self, const std::string &path, const PyParamValue &value) {
            const auto [block, name] = SplitPath(path);
            self.AddParsedParameter(block, name, ToParamValue(value), "# From Python");
          },
          nb::arg("path"), nb::arg("value"))
      .def("dump", [](PI &self) {
        std::ostringstream os;
        self.ParameterDump(os);
        return os.str();
      });
}

} // namespace python
} // namespace parthenon
