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

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "basic_types.hpp"
#include "interface/mesh_data.hpp"
#include "interface/meshblock_data.hpp"
#include "interface/metadata.hpp"
#include "interface/packages.hpp"
#include "interface/params.hpp"
#include "interface/state_descriptor.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "parthenon_nanobind.hpp"

namespace parthenon {
namespace python {

std::unordered_map<std::type_index, ParamReader> &ParamReaders() {
  static std::unordered_map<std::type_index, ParamReader> readers;
  return readers;
}

namespace {
nb::object ReadParam(const StateDescriptor &pkg, const std::string &key) {
  const std::type_index type = pkg.ParamType(key);
  const auto &readers = ParamReaders();
  const auto it = readers.find(type);
  if (it == readers.end()) {
    throw nb::type_error(("Param '" + key + "' of package '" + pkg.label() +
                          "' has type " + type.name() +
                          " which is not readable from Python (see "
                          "parthenon::python::RegisterParamType)")
                             .c_str());
  }
  return it->second(pkg, key);
}

template <typename... Ts>
void RegisterParamTypes() {
  (RegisterParamType<Ts>(), ...);
}

// Store Python scalars with the matching C++ type so that C++ code can read them with
// Param<T>; any other Python object is stored as an nb::object.
void AddPyParam(StateDescriptor &pkg, const std::string &key, nb::handle value,
                Params::Mutability mutability) {
  if (nb::isinstance<nb::bool_>(value)) {
    pkg.AddParam(key, nb::cast<bool>(value), mutability);
  } else if (nb::isinstance<nb::int_>(value)) {
    pkg.AddParam(key, nb::cast<int>(value), mutability);
  } else if (nb::isinstance<nb::float_>(value)) {
    pkg.AddParam(key, nb::cast<Real>(value), mutability);
  } else if (nb::isinstance<nb::str>(value)) {
    pkg.AddParam(key, nb::cast<std::string>(value), mutability);
  } else {
    pkg.AddParam(key, nb::borrow<nb::object>(value), mutability);
  }
}

// Binds CallbackRegistration<Func>, the type of StateDescriptor callbacks with the
// signature Func, as the Python class name. Each signature is bound once, and the
// StateDescriptor callback properties (DefCallback) return these objects.
template <typename Func>
void BindCallbackRegistration(nb::module_ &m, const char *name) {
  using CR = CallbackRegistration<Func>;
  nb::class_<CR>(m, name,
                 "A StateDescriptor callback and the packages whose callbacks it must "
                 "run after or before. Assigning a callable to the StateDescriptor "
                 "attribute registers it without dependencies.")
      .def(
          "Register",
          [](CR &self, Func fn, const std::vector<std::string> &after,
             const std::vector<std::string> &before) {
            self.Register(std::move(fn), after, before);
          },
          nb::arg("fn"), nb::kw_only(), nb::arg("after") = std::vector<std::string>{},
          nb::arg("before") = std::vector<std::string>{},
          "Register fn to run after the same callback of the packages in after and "
          "before that of the packages in before. Packages that do not register this "
          "callback are ignored.")
      .def_prop_ro("callback",
                   [](const CR &self) -> std::optional<Func> {
                     if (!self.IsRegistered()) return std::nullopt;
                     return self.callback;
                   })
      .def_ro("depends_on", &CR::depends_on,
              "Packages whose callbacks run before this one.")
      .def_ro("required_by", &CR::required_by,
              "Packages whose callbacks run after this one.")
      .def("__bool__", &CR::IsRegistered);
}

// Binds the StateDescriptor callback Member as the property name. Reading it gives the
// CallbackRegistration, whose Register method sets the callback with dependencies.
// Assigning a callable sets the callback without dependencies, and assigning None
// clears it.
template <auto Member>
void DefCallback(nb::class_<StateDescriptor> &cls, const char *name) {
  using CR = std::remove_cvref_t<decltype(std::declval<StateDescriptor &>().*Member)>;
  using Func = typename CR::FunctionType;
  cls.def_prop_rw(
      name, [](StateDescriptor &self) -> CR & { return self.*Member; },
      [](StateDescriptor &self, std::optional<Func> fn) {
        self.*Member = fn ? std::move(*fn) : Func(nullptr);
      },
      nb::arg("fn").none(), nb::rv_policy::reference_internal);
}
} // namespace

void BindState(nb::module_ &m) {
  nb::enum_<TaskStatus>(m, "TaskStatus")
      .value("complete", TaskStatus::complete)
      .value("incomplete", TaskStatus::incomplete)
      .value("iterate", TaskStatus::iterate)
      .value("fail", TaskStatus::fail);

  nb::enum_<AmrTag>(m, "AmrTag")
      .value("derefine", AmrTag::derefine)
      .value("same", AmrTag::same)
      .value("refine", AmrTag::refine);

  nb::class_<MetadataFlag>(m, "MetadataFlag")
      .def_prop_ro("name", &MetadataFlag::Name)
      .def("__eq__",
           [](const MetadataFlag &a, nb::handle b) {
             return nb::isinstance<MetadataFlag>(b) && a == nb::cast<MetadataFlag>(b);
           })
      .def("__repr__",
           [](const MetadataFlag &f) { return "<MetadataFlag " + f.Name() + ">"; });

  nb::class_<Metadata> metadata(m, "Metadata");
  metadata.def(nb::init<>())
      .def(nb::init<const std::vector<MetadataFlag> &, const std::vector<int> &,
                    const std::vector<std::string> &>(),
           nb::arg("flags"), nb::arg("shape") = std::vector<int>{},
           nb::arg("component_labels") = std::vector<std::string>{})
      .def("IsSet", &Metadata::IsSet, nb::arg("flag"))
      .def_prop_ro("shape", &Metadata::Shape);
  // The flags are class attributes. None (no topology) is not a valid Python attribute
  // name and is the default topology, so it is not bound.
#define PARTHENON_INTERNAL_FOR_FLAG(name)                                                \
  if (std::string_view(#name) != "None") metadata.attr(#name) = Metadata::name;
  PARTHENON_INTERNAL_FOREACH_BUILTIN_FLAG
#undef PARTHENON_INTERNAL_FOR_FLAG

  nb::enum_<Params::Mutability>(m, "Mutability")
      .value("Immutable", Params::Mutability::Immutable)
      .value("Mutable", Params::Mutability::Mutable)
      .value("Restart", Params::Mutability::Restart);

  // Passed to package callbacks; gives access to the block that the data belongs to.
  // MeshData is bound in mesh.cpp.
  nb::class_<MeshBlockData<Real>>(m, "MeshBlockData")
      .def_prop_ro("block", &MeshBlockData<Real>::GetBlockPointer,
                   nb::rv_policy::reference);

  using SD = StateDescriptor;
  BindCallbackRegistration<decltype(SD::FillDerivedBlock)::FunctionType>(m,
                                                                         "BlockCallback");
  BindCallbackRegistration<decltype(SD::FillDerivedMesh)::FunctionType>(m,
                                                                        "MeshCallback");
  BindCallbackRegistration<decltype(SD::EstimateTimestepBlock)::FunctionType>(
      m, "BlockTimestepCallback");
  BindCallbackRegistration<decltype(SD::EstimateTimestepMesh)::FunctionType>(
      m, "MeshTimestepCallback");
  BindCallbackRegistration<decltype(SD::CheckRefinementBlock)::FunctionType>(
      m, "BlockRefinementCallback");
  BindCallbackRegistration<decltype(SD::UserWorkBeforeLoopMesh)::FunctionType>(
      m, "MeshUserWorkCallback");

  RegisterParamTypes<bool, int, Real, std::string, std::size_t, std::vector<bool>,
                     std::vector<int>, std::vector<Real>, std::vector<std::string>,
                     nb::object>();

  nb::class_<SD> state_descriptor(m, "StateDescriptor");
  state_descriptor.def(nb::init<const std::string &>(), nb::arg("label"))
      .def_prop_ro("label", &StateDescriptor::label)
      .def(
          "AddField",
          [](StateDescriptor &self, const std::string &name, const Metadata &md) {
            return self.AddField(name, md);
          },
          nb::arg("name"), nb::arg("metadata"))
      .def(
          "AddParam",
          [](StateDescriptor &self, const std::string &key, nb::handle value,
             Params::Mutability mutability) { AddPyParam(self, key, value, mutability); },
          nb::arg("key"), nb::arg("value"),
          nb::arg("mutability") = Params::Mutability::Immutable,
          "Add a parameter. bool, int, float and str values are stored as the "
          "corresponding C++ type; any other object is stored as a Python object.")
      .def("Param", &ReadParam, nb::arg("key"),
           nb::sig("def Param(self, key: str) -> typing.Any"))
      .def(
          "HasParam",
          [](StateDescriptor &self, const std::string &key) {
            return self.AllParams().hasKey(key);
          },
          nb::arg("key"));
  DefCallback<&SD::PreFillDerivedBlock>(state_descriptor, "PreFillDerivedBlock");
  DefCallback<&SD::FillDerivedBlock>(state_descriptor, "FillDerivedBlock");
  DefCallback<&SD::PostFillDerivedBlock>(state_descriptor, "PostFillDerivedBlock");
  DefCallback<&SD::PreFillDerivedMesh>(state_descriptor, "PreFillDerivedMesh");
  DefCallback<&SD::FillDerivedMesh>(state_descriptor, "FillDerivedMesh");
  DefCallback<&SD::PostFillDerivedMesh>(state_descriptor, "PostFillDerivedMesh");
  DefCallback<&SD::EstimateTimestepBlock>(state_descriptor, "EstimateTimestepBlock");
  DefCallback<&SD::EstimateTimestepMesh>(state_descriptor, "EstimateTimestepMesh");
  DefCallback<&SD::CheckRefinementBlock>(state_descriptor, "CheckRefinementBlock");
  DefCallback<&SD::UserWorkBeforeLoopMesh>(state_descriptor, "UserWorkBeforeLoopMesh");

  nb::class_<Packages_t>(m, "Packages")
      .def(nb::init<>())
      .def("Add", &Packages_t::Add, nb::arg("package"))
      .def(
          "Get",
          [](const Packages_t &self, const std::string &name) {
            const auto &all = self.AllPackages();
            const auto it = all.find(name);
            if (it == all.end()) throw nb::key_error(name.c_str());
            return it->second;
          },
          nb::arg("name"))
      .def("__contains__",
           [](const Packages_t &self, const std::string &name) {
             return self.AllPackages().count(name) > 0;
           })
      .def("names", [](const Packages_t &self) {
        std::vector<std::string> names;
        for (const auto &[name, pkg] : self.AllPackages()) {
          names.push_back(name);
        }
        return names;
      });
}

} // namespace python
} // namespace parthenon
