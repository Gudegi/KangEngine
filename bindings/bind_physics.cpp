///
/// Physics Python Bindings
/// PhysicsWorld, Articulation, PhysicsBridge  (PhysX only)
///

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include "py_array_view.hpp"

#ifdef KANGENGINE_USE_PHYSX
#include "asset/heightmap_loader.hpp"
#include "asset/articulation_desc.hpp"
#include "asset/rigid_desc.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/scene_physics_system.hpp"
#include "physics/articulation.hpp"
#include "physics/articulation_collision_query.hpp"
#include "physics/articulation_contacts.hpp"
#include "physics/articulation_touch.hpp"
#include "physics/d6_joint.hpp"
#include "physics/physics_material.hpp"
#include "physics/mass_properties_utils.hpp"
#include "physics/material_utils.hpp"
#include "physics/physics.hpp"
#include <extensions/PxRigidBodyExt.h>
#include <geometry/PxMeshQuery.h>
#endif

namespace py = pybind11;

#ifdef KANGENGINE_USE_PHYSX
namespace {

py::list queryShapeInfo(const std::vector<KE::Physics::QueryShape>& shapes,
                       bool includeMeshData, bool includeActorPose = true) {
    py::list result;
    for (const auto& shape : shapes) {
        py::dict row;
        row["body_idx"] = shape.bodyIdx;
        row["shape_idx"] = shape.shapeIdx;
        row["environment_idx"] = shape.environmentIdx;
        row["name"] = shape.name;
        auto poseValues = [](const physx::PxTransform& p) {
            return std::array<float, 7>{p.p.x, p.p.y, p.p.z, p.q.x, p.q.y, p.q.z, p.q.w};
        };
        row["local_pose"] = poseValues(shape.localPose);
        row["actor_pose"] = includeActorPose ? py::cast(poseValues(shape.actorPose))
                                             : py::none();
        const auto& g = shape.geometry;
        using namespace physx;
        const auto type = g.getType();
        if (type == PxGeometryType::eSPHERE) {
            row["type"] = "sphere";
            row["radius"] = g.sphere().radius;
        } else if (type == PxGeometryType::eCAPSULE) {
            row["type"] = "capsule";
            row["radius"] = g.capsule().radius;
            row["half_height"] = g.capsule().halfHeight;
            row["axis"] = "x";
        } else if (type == PxGeometryType::eBOX) {
            row["type"] = "box";
            const auto h = g.box().halfExtents;
            row["half_extents"] = std::array<float, 3>{h.x, h.y, h.z};
        } else if (type == PxGeometryType::ePLANE) {
            row["type"] = "plane";
            row["normal_axis"] = "x";
        } else if (type == PxGeometryType::eCONVEXMESH || type == PxGeometryType::eTRIANGLEMESH) {
            const bool convex = type == PxGeometryType::eCONVEXMESH;
            row["type"] = convex ? "convex_mesh" : "triangle_mesh";
            const auto scale = convex ? g.convexMesh().scale : g.triangleMesh().scale;
            row["mesh_scale"] = std::array<float, 3>{scale.scale.x, scale.scale.y, scale.scale.z};
            row["mesh_scale_rotation_xyzw"] = std::array<float, 4>{scale.rotation.x, scale.rotation.y, scale.rotation.z, scale.rotation.w};
            if (includeMeshData) {
                const auto count = convex ? g.convexMesh().convexMesh->getNbVertices() : g.triangleMesh().triangleMesh->getNbVertices();
                const auto* vertices = convex ? g.convexMesh().convexMesh->getVertices() : g.triangleMesh().triangleMesh->getVertices();
                std::vector<std::array<float, 3>> points;
                for (PxU32 idx = 0; idx < count; ++idx)
                    points.push_back({vertices[idx].x, vertices[idx].y, vertices[idx].z});
                row["vertices"] = points;
                std::vector<std::array<PxU32, 3>> triangles;
                if (convex) {
                    const auto* mesh = g.convexMesh().convexMesh;
                    const auto* indices = mesh->getIndexBuffer();
                    for (PxU32 idx = 0; idx < mesh->getNbPolygons(); ++idx) {
                        PxHullPolygon polygon;
                        mesh->getPolygonData(idx, polygon);
                        for (PxU32 k = 1; k + 1 < polygon.mNbVerts; ++k)
                            triangles.push_back({indices[polygon.mIndexBase], indices[polygon.mIndexBase + k], indices[polygon.mIndexBase + k + 1]});
                    }
                } else {
                    const auto* mesh = g.triangleMesh().triangleMesh;
                    const bool small = mesh->getTriangleMeshFlags() & PxTriangleMeshFlag::e16_BIT_INDICES;
                    const void* indices = mesh->getTriangles();
                    for (PxU32 idx = 0; idx < mesh->getNbTriangles(); ++idx) {
                        std::array<PxU32, 3> triangle;
                        for (int k = 0; k < 3; ++k)
                            triangle[k] = small ? static_cast<const PxU16*>(indices)[3 * idx + k] : static_cast<const PxU32*>(indices)[3 * idx + k];
                        triangles.push_back(triangle);
                    }
                }
                row["triangles"] = triangles;
            }
        } else if (type == PxGeometryType::eHEIGHTFIELD) {
            row["type"] = "heightfield";
            const auto& h = g.heightField();
            row["height_scale"] = h.heightScale;
            row["row_scale"] = h.rowScale;
            row["column_scale"] = h.columnScale;
            row["rows"] = h.heightField->getNbRows();
            row["columns"] = h.heightField->getNbColumns();
            row["mesh_data_available"] = includeMeshData;
            if (includeMeshData) {
                const PxU32 rows = h.heightField->getNbRows();
                const PxU32 columns = h.heightField->getNbColumns();
                std::vector<std::array<float, 3>> vertices(size_t(rows) * columns);
                std::vector<std::array<PxU32, 3>> triangles;
                // PhysX supplies cooked tessellation, holes, and scaled local vertices.
                for (PxU32 r = 0; r + 1 < rows; ++r) {
                    for (PxU32 c = 0; c + 1 < columns; ++c) {
                        for (PxU32 side = 0; side < 2; ++side) {
                            const PxU32 id = 2 * (r * columns + c) + side;
                            if (h.heightField->getTriangleMaterialIndex(id) ==
                                PxHeightFieldMaterial::eHOLE)
                                continue;
                            PxTriangle triangle;
                            std::array<PxU32, 3> ids;
                            PxMeshQuery::getTriangle(h, PxTransform(PxIdentity), id,
                                                     triangle, ids.data());
                            for (int corner = 0; corner < 3; ++corner) {
                                const auto& point = triangle.verts[corner];
                                vertices.at(ids[corner]) = {point.x, point.y, point.z};
                            }
                            triangles.push_back(ids);
                        }
                    }
                }
                row["vertices"] = std::move(vertices);
                row["triangles"] = std::move(triangles);
            }
        } else {
            row["type"] = "unsupported";
        }
        result.append(row);
    }
    return result;
}

void appendCollisionGeometry(const PxRigidActor& actor, int bodyIdx,
                             int environmentIdx,
                             std::vector<KE::Physics::QueryShape>& snapshot,
                             bool readActorPose = true) {
    std::vector<PxShape*> shapes(actor.getNbShapes());
    actor.getShapes(shapes.data(), static_cast<PxU32>(shapes.size()));
    for (size_t shapeIdx = 0; shapeIdx < shapes.size(); ++shapeIdx) {
        const auto& shape = *shapes[shapeIdx];
        if (!(shape.getFlags() & PxShapeFlag::eSIMULATION_SHAPE))
            continue;

        KE::Physics::QueryShape row;
        row.geometry.storeAny(shape.getGeometry());
        row.localPose = shape.getLocalPose();
        row.actorPose =
            readActorPose ? actor.getGlobalPose() : PxTransform(PxIdentity);
        row.bodyIdx = bodyIdx;
        row.environmentIdx = environmentIdx;
        row.shapeIdx = static_cast<int>(shapeIdx);
        row.name = actor.getName() ? actor.getName()
                                   : (bodyIdx < 0 ? "static" : "dynamic");
        snapshot.push_back(row);
    }
}

py::tuple collisionShapeLayoutToPy(
    const std::vector<KE::Physics::CollisionShapeInfo>& shapes) {
    std::vector<std::string> names;
    std::vector<int> bodyIds, geomIds;
    py::array_t<float> poses({static_cast<py::ssize_t>(shapes.size()), py::ssize_t(7)});
    auto values = poses.mutable_unchecked<2>();
    for (size_t shapeIdx = 0; shapeIdx < shapes.size(); ++shapeIdx) {
        const auto& shape = shapes[shapeIdx];
        names.push_back(shape.name);
        bodyIds.push_back(shape.bodyIdx);
        geomIds.push_back(shape.geomIdx);
        const auto& pose = shape.localPose;
        const float row[] = {pose.p.x, pose.p.y, pose.p.z,
                             pose.q.x, pose.q.y, pose.q.z, pose.q.w};
        for (int column = 0; column < 7; ++column)
            values(shapeIdx, column) = row[column];
    }
    return py::make_tuple(names, bodyIds, geomIds, poses);
}

template <std::size_t N>
std::array<float, N> fixedFloatValues(py::handle obj, const char* name) {
    FloatArray array = FloatArray::ensure(obj);
    if (!array)
        throw py::value_error(std::string(name) + " expects " +
                              std::to_string(N) + " numeric values");
    py::buffer_info info = array.request();
    if (info.size != static_cast<py::ssize_t>(N))
        throw py::value_error(std::string(name) + " expects exactly " +
                              std::to_string(N) + " values");
    const auto* values = static_cast<const float*>(info.ptr);
    std::array<float, N> result{};
    std::copy_n(values, N, result.begin());
    return result;
}

KE::Physics::PhysicsMaterialDesc physicsMaterialFromPy(py::handle obj,
                                                       const char* name) {
    if (py::isinstance<KE::Physics::PhysicsMaterialDesc>(obj))
        return obj.cast<KE::Physics::PhysicsMaterialDesc>();

    if (auto values = fixedFloatArray<3>(obj, name)) {
        return KE::Physics::PhysicsMaterialDesc{(*values)[0], (*values)[1],
                                                (*values)[2]};
    }

    if (py::isinstance<py::sequence>(obj) && py::len(obj) == 3) {
        auto seq = obj.cast<py::sequence>();
        return KE::Physics::PhysicsMaterialDesc{
            seq[0].cast<float>(), seq[1].cast<float>(), seq[2].cast<float>()};
    }

    throw py::value_error(std::string(name) +
                          " expects PhysicsMaterialDesc or 3 values "
                          "[static_friction, dynamic_friction, restitution]");
}

std::vector<uint32_t> triangleIndicesFromPy(py::handle obj,
                                            const char* name) {
    if (obj.is_none())
        return {};
    using IndexArray =
        py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
    IndexArray array = IndexArray::ensure(obj);
    if (!array)
        throw py::value_error(std::string(name) + " expects an integer array");
    py::buffer_info info = array.request();
    if (!((info.ndim == 1 && info.shape[0] % 3 == 0) ||
          (info.ndim == 2 && info.shape[1] == 3))) {
        throw py::value_error(std::string(name) +
                              " expects shape [3*N] or [N, 3]");
    }
    const auto* values = static_cast<const int64_t*>(info.ptr);
    std::vector<uint32_t> result;
    result.reserve(static_cast<size_t>(info.size));
    for (py::ssize_t i = 0; i < info.size; ++i) {
        if (values[i] < 0 ||
            static_cast<uint64_t>(values[i]) >
                static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            throw py::value_error(std::string(name) +
                                  " contains an invalid index");
        }
        result.push_back(static_cast<uint32_t>(values[i]));
    }
    return result;
}

py::array_t<float>
convexVerticesToPy(const std::vector<glm::vec3>& vertices) {
    py::array_t<float> result(
        {static_cast<py::ssize_t>(vertices.size()), py::ssize_t(3)});
    auto view = result.mutable_unchecked<2>();
    for (py::ssize_t i = 0;
         i < static_cast<py::ssize_t>(vertices.size()); ++i) {
        const glm::vec3& vertex = vertices[static_cast<size_t>(i)];
        view(i, 0) = vertex.x;
        view(i, 1) = vertex.y;
        view(i, 2) = vertex.z;
    }
    return result;
}

py::array_t<uint32_t>
convexIndicesToPy(const std::vector<uint32_t>& indices) {
    py::array_t<uint32_t> result(
        {static_cast<py::ssize_t>(indices.size() / 3), py::ssize_t(3)});
    if (!indices.empty())
        std::memcpy(result.mutable_data(), indices.data(),
                    indices.size() * sizeof(uint32_t));
    return result;
}

std::vector<std::shared_ptr<KE::Scene::MeshData>>
convexCollisionMeshes(const physx::PxRigidActor& actor) {
    const physx::PxU32 shapeCount = actor.getNbShapes();
    std::vector<physx::PxShape*> shapes(shapeCount);
    actor.getShapes(shapes.data(), shapeCount);

    std::vector<std::shared_ptr<KE::Scene::MeshData>> result;
    result.reserve(shapeCount);
    for (physx::PxShape* shape : shapes) {
        if (!shape)
            continue;
        auto mesh = KE::Physics::buildConvexCollisionMesh(*shape);
        if (mesh)
            result.push_back(std::move(mesh));
    }
    return result;
}

} // namespace
#endif

void bind_physics(py::module& m) {
#ifdef KANGENGINE_USE_PHYSX
    using namespace KE;
    using namespace KE::Asset;
    using namespace KE::Physics;

    py::module physics = m.def_submodule(
        "physics", "PhysX world, articulation, and collision material APIs.");

    py::class_<PhysicsGpuDynamicsConfig>(
        physics, "PhysicsGpuDynamicsConfig",
        "PhysX GPU dynamics buffer capacities used during scene creation.")
        .def(py::init([](uint64_t temp_buffer_capacity,
                         uint32_t max_rigid_contact_count,
                         uint32_t max_rigid_patch_count, uint32_t heap_capacity,
                         uint32_t found_lost_pairs_capacity,
                         uint32_t found_lost_aggregate_pairs_capacity,
                         uint32_t total_aggregate_pairs_capacity,
                         uint32_t collision_stack_size,
                         uint32_t max_num_partitions) {
                 PhysicsGpuDynamicsConfig config;
                 config.tempBufferCapacity = temp_buffer_capacity;
                 config.maxRigidContactCount = max_rigid_contact_count;
                 config.maxRigidPatchCount = max_rigid_patch_count;
                 config.heapCapacity = heap_capacity;
                 config.foundLostPairsCapacity = found_lost_pairs_capacity;
                 config.foundLostAggregatePairsCapacity =
                     found_lost_aggregate_pairs_capacity;
                 config.totalAggregatePairsCapacity =
                     total_aggregate_pairs_capacity;
                 config.collisionStackSize = collision_stack_size;
                 config.maxNumPartitions = max_num_partitions;
                 return config;
             }),
             py::kw_only(),
             py::arg("temp_buffer_capacity") =
                 PhysicsGpuDynamicsConfig{}.tempBufferCapacity,
             py::arg("max_rigid_contact_count") =
                 PhysicsGpuDynamicsConfig{}.maxRigidContactCount,
             py::arg("max_rigid_patch_count") =
                 PhysicsGpuDynamicsConfig{}.maxRigidPatchCount,
             py::arg("heap_capacity") = PhysicsGpuDynamicsConfig{}.heapCapacity,
             py::arg("found_lost_pairs_capacity") =
                 PhysicsGpuDynamicsConfig{}.foundLostPairsCapacity,
             py::arg("found_lost_aggregate_pairs_capacity") =
                 PhysicsGpuDynamicsConfig{}.foundLostAggregatePairsCapacity,
             py::arg("total_aggregate_pairs_capacity") =
                 PhysicsGpuDynamicsConfig{}.totalAggregatePairsCapacity,
             py::arg("collision_stack_size") =
                 PhysicsGpuDynamicsConfig{}.collisionStackSize,
             py::arg("max_num_partitions") =
                 PhysicsGpuDynamicsConfig{}.maxNumPartitions,
             "Create GPU dynamics capacities from keyword arguments.")
        .def_readwrite("temp_buffer_capacity",
                       &PhysicsGpuDynamicsConfig::tempBufferCapacity,
                       "Temporary GPU buffer capacity in bytes.")
        .def_readwrite("max_rigid_contact_count",
                       &PhysicsGpuDynamicsConfig::maxRigidContactCount,
                       "Maximum rigid contact count.")
        .def_readwrite("max_rigid_patch_count",
                       &PhysicsGpuDynamicsConfig::maxRigidPatchCount,
                       "Maximum rigid contact patch count.")
        .def_readwrite("heap_capacity", &PhysicsGpuDynamicsConfig::heapCapacity,
                       "GPU dynamics heap capacity in bytes.")
        .def_readwrite("found_lost_pairs_capacity",
                       &PhysicsGpuDynamicsConfig::foundLostPairsCapacity,
                       "Capacity for found and lost rigid pairs.")
        .def_readwrite(
            "found_lost_aggregate_pairs_capacity",
            &PhysicsGpuDynamicsConfig::foundLostAggregatePairsCapacity,
            "Capacity for found and lost aggregate pairs.")
        .def_readwrite("total_aggregate_pairs_capacity",
                       &PhysicsGpuDynamicsConfig::totalAggregatePairsCapacity,
                       "Capacity for all aggregate pairs.")
        .def_readwrite("collision_stack_size",
                       &PhysicsGpuDynamicsConfig::collisionStackSize,
                       "GPU collision stack size in bytes.")
        .def_readwrite("max_num_partitions",
                       &PhysicsGpuDynamicsConfig::maxNumPartitions,
                       "Maximum GPU dynamics partition count.")
        .def("__repr__", [](const PhysicsGpuDynamicsConfig& config) {
            return py::str(
                       "PhysicsGpuDynamicsConfig("
                       "temp_buffer_capacity={!r}, "
                       "max_rigid_contact_count={!r}, "
                       "max_rigid_patch_count={!r}, heap_capacity={!r}, "
                       "found_lost_pairs_capacity={!r}, "
                       "found_lost_aggregate_pairs_capacity={!r}, "
                       "total_aggregate_pairs_capacity={!r}, "
                       "collision_stack_size={!r}, max_num_partitions={!r})")
                .attr("format")(
                    config.tempBufferCapacity, config.maxRigidContactCount,
                    config.maxRigidPatchCount, config.heapCapacity,
                    config.foundLostPairsCapacity,
                    config.foundLostAggregatePairsCapacity,
                    config.totalAggregatePairsCapacity,
                    config.collisionStackSize, config.maxNumPartitions);
        });

    py::enum_<MaterialCombineMode>(physics, "MaterialCombineMode")
        .value("AVERAGE", MaterialCombineMode::Average)
        .value("MIN", MaterialCombineMode::Min)
        .value("MULTIPLY", MaterialCombineMode::Multiply)
        .value("MAX", MaterialCombineMode::Max);

    // PhysicsConfig
    py::class_<PhysicsConfig>(
        physics, "PhysicsConfig",
        "PhysX world configuration including timestep, up axis, and reporting.")
        .def(py::init([](float dt, int solver_type, float static_friction,
                         float dynamic_friction, float restitution,
                         bool enable_gpu,
                         const PhysicsGpuDynamicsConfig& gpu_dynamics,
                         bool enable_contact_reports,
                         bool enable_body_accelerations,
                         uint32_t cpu_dispatcher_threads,
                         float bounce_threshold_velocity,
                         float friction_offset_threshold,
                         float friction_correlation_distance,
                         bool enable_stabilization,
                         MaterialCombineMode friction_combine_mode,
                         MaterialCombineMode restitution_combine_mode) {
                 PhysicsConfig config;
                 config.dt = dt;
                 if (solver_type == 0) {
                     config.solverType = PxSolverType::ePGS;
                 } else if (solver_type == 1) {
                     config.solverType = PxSolverType::eTGS;
                 } else {
                     throw py::value_error(
                         "solver_type must be 0 (PGS) or 1 (TGS)");
                 }
                 config.friction[0] = static_friction;
                 config.friction[1] = dynamic_friction;
                 config.friction[2] = restitution;
                 config.frictionCombineMode = friction_combine_mode;
                 config.restitutionCombineMode = restitution_combine_mode;
                 config.enableGPU = enable_gpu;
                 config.gpuDynamics = gpu_dynamics;
                 config.enableContactReports = enable_contact_reports;
                 config.enableBodyAccelerations = enable_body_accelerations;
                 config.cpuDispatcherThreads = cpu_dispatcher_threads;
                 config.bounceThresholdVelocity = bounce_threshold_velocity;
                 config.frictionOffsetThreshold = friction_offset_threshold;
                 config.frictionCorrelationDistance =
                     friction_correlation_distance;
                 config.enableStabilization = enable_stabilization;
                 return config;
             }),
             py::kw_only(), py::arg_v("dt", PhysicsConfig{}.dt, "1.0 / 60.0"),
             py::arg("solver_type") = 1,
             py::arg("static_friction") = PhysicsConfig{}.friction[0],
             py::arg("dynamic_friction") = PhysicsConfig{}.friction[1],
             py::arg("restitution") = PhysicsConfig{}.friction[2],
             py::arg("enable_gpu") = PhysicsConfig{}.enableGPU,
             py::arg_v("gpu_dynamics", PhysicsConfig{}.gpuDynamics,
                       "PhysicsGpuDynamicsConfig()"),
             py::arg("enable_contact_reports") =
                 PhysicsConfig{}.enableContactReports,
             py::arg("enable_body_accelerations") =
                 PhysicsConfig{}.enableBodyAccelerations,
             py::arg("cpu_dispatcher_threads") =
                 PhysicsConfig{}.cpuDispatcherThreads,
             py::arg("bounce_threshold_velocity") =
                 PhysicsConfig{}.bounceThresholdVelocity,
             py::arg("friction_offset_threshold") =
                 PhysicsConfig{}.frictionOffsetThreshold,
             py::arg("friction_correlation_distance") =
                 PhysicsConfig{}.frictionCorrelationDistance,
             py::arg("enable_stabilization") =
                 PhysicsConfig{}.enableStabilization,
             py::arg("friction_combine_mode") = MaterialCombineMode::Min,
             py::arg("restitution_combine_mode") = MaterialCombineMode::Average,
             "Create physics configuration from keyword arguments.")
        .def_static("y_up", &PhysicsConfig::yUp,
                    "Create configuration for a Y-up world.")
        .def_static("z_up", &PhysicsConfig::zUp,
                    "Create configuration for a Z-up world.")
        .def_readwrite("dt", &PhysicsConfig::dt,
                       "Simulation timestep in seconds.")
        .def_readwrite("friction_combine_mode", &PhysicsConfig::frictionCombineMode)
        .def_readwrite("restitution_combine_mode", &PhysicsConfig::restitutionCombineMode)
        .def_property(
            "static_friction",
            [](const PhysicsConfig& c) { return c.friction[0]; },
            [](PhysicsConfig& c, float value) { c.friction[0] = value; },
            "Default material static friction.")
        .def_property(
            "dynamic_friction",
            [](const PhysicsConfig& c) { return c.friction[1]; },
            [](PhysicsConfig& c, float value) { c.friction[1] = value; },
            "Default material dynamic friction.")
        .def_property(
            "restitution", [](const PhysicsConfig& c) { return c.friction[2]; },
            [](PhysicsConfig& c, float value) { c.friction[2] = value; },
            "Default material restitution.")
        .def_readwrite("enable_gpu", &PhysicsConfig::enableGPU,
                       "Enable PhysX GPU features when available.")
        .def_readwrite("gpu_dynamics", &PhysicsConfig::gpuDynamics,
                       "GPU dynamics memory capacities used at scene creation.")
        .def_readwrite("enable_contact_reports",
                       &PhysicsConfig::enableContactReports,
                       "Enable contact collection during simulation.")
        .def_readwrite("enable_body_accelerations",
                       &PhysicsConfig::enableBodyAccelerations,
                       "Enable PhysX rigid-body acceleration state.")
        .def_readwrite("cpu_dispatcher_threads",
                       &PhysicsConfig::cpuDispatcherThreads,
                       "Worker threads used by the PhysX CPU dispatcher.")
        .def_readwrite("bounce_threshold_velocity",
                       &PhysicsConfig::bounceThresholdVelocity,
                       "Relative speed below which contacts do not bounce.")
        .def_readwrite("friction_offset_threshold",
                       &PhysicsConfig::frictionOffsetThreshold,
                       "Contact separation threshold for friction anchors.")
        .def_readwrite("friction_correlation_distance",
                       &PhysicsConfig::frictionCorrelationDistance,
                       "Distance used to correlate friction patches.")
        .def_readwrite("enable_stabilization",
                       &PhysicsConfig::enableStabilization,
                       "Enable the PhysX scene stabilization pass.")
        .def_property(
            "solver_type",
            [](const PhysicsConfig& c) {
                return c.solverType == PxSolverType::ePGS ? 0 : 1;
            },
            [](PhysicsConfig& c, int value) {
                if (value == 0) {
                    c.solverType = PxSolverType::ePGS;
                } else if (value == 1) {
                    c.solverType = PxSolverType::eTGS;
                } else {
                    throw py::value_error(
                        "solver_type must be 0 (PGS) or 1 (TGS)");
                }
            },
            "Solver type: 0 for PGS, 1 for TGS.")
        .def("__repr__", [](const PhysicsConfig& config) {
            const int solver_type =
                config.solverType == PxSolverType::ePGS ? 0 : 1;
            return py::str("PhysicsConfig(dt={:g}, solver_type={!r}, "
                           "static_friction={:g}, dynamic_friction={:g}, "
                           "restitution={:g}, enable_gpu={!r}, "
                           "gpu_dynamics={!r}, enable_contact_reports={!r}, "
                           "enable_body_accelerations={!r}, "
                           "cpu_dispatcher_threads={!r}, "
                           "bounce_threshold_velocity={:g}, "
                           "friction_offset_threshold={:g}, "
                           "friction_correlation_distance={:g}, "
                           "enable_stabilization={!r}, friction_combine_mode={!r}, "
                           "restitution_combine_mode={!r})")
                .attr("format")(
                    config.dt, solver_type, config.friction[0],
                    config.friction[1], config.friction[2], config.enableGPU,
                    config.gpuDynamics, config.enableContactReports,
                    config.enableBodyAccelerations,
                    config.cpuDispatcherThreads, config.bounceThresholdVelocity,
                    config.frictionOffsetThreshold,
                    config.frictionCorrelationDistance,
                    config.enableStabilization, config.frictionCombineMode,
                    config.restitutionCombineMode);
        });

    py::class_<PhysicsMaterialDesc>(
        physics, "PhysicsMaterialDesc",
        "PhysX material factors used by collision shapes.")
        .def(py::init<>(), "Create default material [1, 1, 0].")
        .def(py::init<float, float, float, MaterialCombineMode, MaterialCombineMode>(),
             py::arg("static_friction") = 1.f,
             py::arg("dynamic_friction") = 1.f, py::arg("restitution") = 0.f,
             py::kw_only(),
             py::arg("friction_combine_mode") = MaterialCombineMode::Min,
             py::arg("restitution_combine_mode") = MaterialCombineMode::Average,
             "Create a material from scalar PhysX material factors.")
        .def(py::init([](py::handle values) {
                 return physicsMaterialFromPy(values, "PhysicsMaterialDesc");
             }),
             py::arg("values"),
             "Create from [static_friction, dynamic_friction, restitution]. "
             "Accepts list/tuple, NumPy array, or CPU torch tensor.")
        .def_readwrite("static_friction", &PhysicsMaterialDesc::staticFriction,
                       "PhysX static friction coefficient.")
        .def_readwrite("dynamic_friction",
                       &PhysicsMaterialDesc::dynamicFriction,
                       "PhysX dynamic friction coefficient.")
        .def_readwrite("restitution", &PhysicsMaterialDesc::restitution,
                       "PhysX restitution coefficient.")
        .def_readwrite("friction_combine_mode", &PhysicsMaterialDesc::frictionCombineMode)
        .def_readwrite("restitution_combine_mode", &PhysicsMaterialDesc::restitutionCombineMode)
        .def(
            "as_tuple",
            [](const PhysicsMaterialDesc& material) {
                return py::make_tuple(material.staticFriction,
                                      material.dynamicFriction,
                                      material.restitution);
            },
            "Return (static_friction, dynamic_friction, restitution).")
        .def("__repr__", [](const PhysicsMaterialDesc& material) {
            return "PhysicsMaterialDesc(static_friction=" +
                   std::to_string(material.staticFriction) +
                   ", dynamic_friction=" +
                   std::to_string(material.dynamicFriction) +
                   ", restitution=" + std::to_string(material.restitution) +
                   ", friction_combine_mode=" +
                   py::str(py::cast(material.frictionCombineMode)).cast<std::string>() +
                   ", restitution_combine_mode=" +
                   py::str(py::cast(material.restitutionCombineMode)).cast<std::string>() +
                   ")";
        });

    py::class_<CollisionMaterialOverride>(
        physics, "CollisionMaterialOverride",
        "Collision material override matched by body/geom name or index. "
        "Later overrides win.")
        .def(py::init<>(), "Create an empty/global override descriptor.")
        .def(py::init([](py::handle material) {
                 CollisionMaterialOverride entry;
                 entry.material = physicsMaterialFromPy(material, "material");
                 return entry;
             }),
             py::arg("material"),
             "Create a global material override for every collision geom.")
        .def_static(
            "all_geoms",
            [](py::handle material) {
                CollisionMaterialOverride entry;
                entry.material = physicsMaterialFromPy(material, "material");
                return entry;
            },
            py::arg("material"),
            "Override every collision geom in the built actor/articulation.")
        .def_static(
            "for_body",
            [](const std::string& bodyName, py::handle material) {
                CollisionMaterialOverride entry;
                entry.bodyName = bodyName;
                entry.material = physicsMaterialFromPy(material, "material");
                return entry;
            },
            py::arg("body_name"), py::arg("material"),
            "Override every collision geom on a named body.")
        .def_static(
            "for_geom",
            [](const std::string& bodyName, const std::string& geomName,
               py::handle material) {
                CollisionMaterialOverride entry;
                entry.bodyName = bodyName;
                entry.geomName = geomName;
                entry.material = physicsMaterialFromPy(material, "material");
                return entry;
            },
            py::arg("body_name"), py::arg("geom_name"), py::arg("material"),
            "Override one named collision geom on a named body.")
        .def_static(
            "for_indices",
            [](int bodyIndex, int geomIndex, py::handle material) {
                CollisionMaterialOverride entry;
                entry.bodyIndex = bodyIndex;
                entry.geomIndex = geomIndex;
                entry.material = physicsMaterialFromPy(material, "material");
                return entry;
            },
            py::arg("body_index"), py::arg("geom_index"), py::arg("material"),
            "Override by imported body index and collision geom index.")
        .def_readwrite("body_index", &CollisionMaterialOverride::bodyIndex,
                       "Matched body index, or -1 for name/all matching.")
        .def_readwrite("body_name", &CollisionMaterialOverride::bodyName,
                       "Matched body name, or empty for all bodies.")
        .def_readwrite("geom_index", &CollisionMaterialOverride::geomIndex,
                       "Matched geom index inside the body, or -1.")
        .def_readwrite("geom_name", &CollisionMaterialOverride::geomName,
                       "Matched geom name, or empty for all geoms.")
        .def_readwrite("material", &CollisionMaterialOverride::material,
                       "Override material.")
        .def("__repr__", [](const CollisionMaterialOverride& entry) {
            return "CollisionMaterialOverride(body_index=" +
                   std::to_string(entry.bodyIndex) + ", body_name='" +
                   entry.bodyName +
                   "', geom_index=" + std::to_string(entry.geomIndex) +
                   ", geom_name='" + entry.geomName + "', material=" +
                   py::repr(py::cast(entry.material)).cast<std::string>() + ")";
        });

    physics.def(
        "mjcf_friction_to_physx",
        [](const std::vector<float>& friction) {
            return mjcfFrictionToPhysX(friction);
        },
        py::arg("friction"),
        "Map MJCF geom friction values to KangEngine's PhysX material "
        "descriptor.");

    auto bindContactBatch = [&](auto cls) {
        using Batch = typename decltype(cls)::type;
        cls.def("sample", [](const Batch& batch, const PhysicsWorld& world,
                             py::array_t<float, py::array::c_style> out) {
            batch.sample(world, out.mutable_data(), out.size());
        }, py::arg("world"), py::arg("out").noconvert());
    };
    bindContactBatch(py::class_<ArticulationTouchBatch>(physics, "_ArticulationTouchBatch"));
    auto contactBatch = py::class_<ArticulationContactBatch>(physics, "_ArticulationContactBatch");
    bindContactBatch(contactBatch);
    contactBatch.def("sample_ground", [](const ArticulationContactBatch& batch,
                                         const PhysicsWorld& world,
                                         py::array_t<float, py::array::c_style> out) {
        batch.sample(world, out.mutable_data(), out.size(), true);
    }, py::arg("world"), py::arg("out").noconvert());

    py::class_<ContactPoint>(physics, "ContactPoint",
                             "Contact point reported by the PhysX world.")
        .def_readonly("position", &ContactPoint::position,
                      "World-space contact position.")
        .def_readonly("normal", &ContactPoint::normal,
                      "World-space contact normal.")
        .def_readonly("impulse", &ContactPoint::impulse, "Contact impulse.")
        .def_readonly("separation", &ContactPoint::separation,
                      "Contact separation distance.");

    py::class_<ConvexMeshPart>(
        physics, "ConvexMeshPart",
        "Backend-neutral convex part produced by PhysX, CoACD, or VisACD.")
        .def(py::init([](const FloatArray& vertices, py::object indices,
                         py::handle localPosition,
                         py::handle localRotationXyzw) {
                 ConvexMeshPart part;
                 part.vertices = vec3Array(vertices, "vertices");
                 part.indices = triangleIndicesFromPy(indices, "indices");
                 auto p = fixedFloatValues<3>(localPosition, "local_position");
                 auto q = fixedFloatValues<4>(localRotationXyzw,
                                              "local_quat_xyzw");
                 part.localPosition = glm::vec3(p[0], p[1], p[2]);
                 part.localRotation =
                     glm::quat(q[3], q[0], q[1], q[2]);
                 return part;
             }),
             py::arg("vertices"), py::arg("indices") = py::none(),
             py::arg("local_position") = std::array<float, 3>{0.f, 0.f, 0.f},
             py::arg("local_quat_xyzw") =
                 std::array<float, 4>{0.f, 0.f, 0.f, 1.f})
        .def_static(
            "from_mesh_data",
            [](const Scene::MeshData& mesh) {
                ConvexMeshPart part;
                part.vertices = mesh.vertices;
                part.indices.assign(mesh.indices.begin(), mesh.indices.end());
                return part;
            },
            py::arg("mesh"), "Create a convex part from scene.MeshData.")
        .def_property_readonly("vertices", [](const ConvexMeshPart& self) {
            return convexVerticesToPy(self.vertices);
        })
        .def_property_readonly("indices", [](const ConvexMeshPart& self) {
            return convexIndicesToPy(self.indices);
        })
        .def_property(
            "local_position",
            [](const ConvexMeshPart& self) {
                return py::make_tuple(self.localPosition.x,
                                      self.localPosition.y,
                                      self.localPosition.z);
            },
            [](ConvexMeshPart& self, py::handle value) {
                auto p = fixedFloatValues<3>(value, "local_position");
                self.localPosition = glm::vec3(p[0], p[1], p[2]);
            })
        .def_property(
            "local_quat_xyzw",
            [](const ConvexMeshPart& self) {
                return py::make_tuple(self.localRotation.x,
                                      self.localRotation.y,
                                      self.localRotation.z,
                                      self.localRotation.w);
            },
            [](ConvexMeshPart& self, py::handle value) {
                auto q = fixedFloatValues<4>(value, "local_quat_xyzw");
                self.localRotation =
                    glm::quat(q[3], q[0], q[1], q[2]);
            })
        .def_property_readonly("vertex_count",
                               [](const ConvexMeshPart& self) {
                                   return self.vertices.size();
                               })
        .def_property_readonly("triangle_count",
                               [](const ConvexMeshPart& self) {
                                   return self.indices.size() / 3;
                               });

    py::class_<ConvexCookingOptions>(
        physics, "ConvexCookingOptions", "PhysX convex hull cooking options.")
        .def(py::init<>())
        .def_readwrite("vertex_limit", &ConvexCookingOptions::vertexLimit)
        .def_readwrite("gpu_compatible",
                       &ConvexCookingOptions::gpuCompatible);

    py::class_<PxRigidDynamic, std::unique_ptr<PxRigidDynamic, py::nodelete>>(
        m, "RigidDynamic", "PhysX dynamic rigid body owned by a PhysicsWorld.")
        .def("_collision_shape_layout", [](const PxRigidDynamic& self,
                                           const Asset::RigidDesc& data) {
            return collisionShapeLayoutToPy(
                Physics::collisionShapes(self, 0, data.name, data.collisionGeoms));
        })
        .def("get_collision_materials", [](const PxRigidDynamic& self) {
            return Physics::collisionMaterials(self);
        }, "Return independent material descriptions in collision shape order.")
        .def(
            "get_root_position",
            [](const PxRigidDynamic& self) {
                PxTransform pose = self.getGlobalPose();
                return floatArrayFromVector({pose.p.x, pose.p.y, pose.p.z});
            },
            "Return root position as [x, y, z].")
        .def(
            "get_root_quat_xyzw",
            [](const PxRigidDynamic& self) {
                PxTransform pose = self.getGlobalPose();
                return floatArrayFromVector(
                    {pose.q.x, pose.q.y, pose.q.z, pose.q.w});
            },
            "Return root rotation as XYZW quaternion.")
        .def(
            "get_root_linear_velocity",
            [](const PxRigidDynamic& self) {
                PxVec3 v = self.getLinearVelocity();
                return floatArrayFromVector({v.x, v.y, v.z});
            },
            "Return root linear velocity.")
        .def(
            "get_root_angular_velocity",
            [](const PxRigidDynamic& self) {
                PxVec3 v = self.getAngularVelocity();
                return floatArrayFromVector({v.x, v.y, v.z});
            },
            "Return root angular velocity.")
        .def("get_mass", &PxRigidDynamic::getMass, "Return rigid body mass.")
        .def("is_sleeping", &PxRigidDynamic::isSleeping,
             "Return whether this rigid body is sleeping.")
        .def("set_mass", [](PxRigidDynamic& self, float mass) {
            KE::Physics::validateMass(mass);
            self.setMass(mass);
        }, py::arg("mass"), "Set mass in kg without changing inertia or waking the actor.")
        .def("set_mass_space_inertia", [](PxRigidDynamic& self, py::handle inertia) {
            const auto v = fixedFloatValues<3>(inertia, "inertia");
            const PxVec3 value(v[0], v[1], v[2]);
            KE::Physics::validateMassSpaceInertia(value);
            self.setMassSpaceInertiaTensor(value);
        }, py::arg("inertia"), "Set principal inertia in kg*m^2 in the COM frame.")
        .def("get_local_com_pose", [](const PxRigidDynamic& self) {
            const auto p = self.getCMassLocalPose();
            return floatArrayFromVector({p.p.x, p.p.y, p.p.z,
                                          p.q.x, p.q.y, p.q.z, p.q.w});
        }, "Return actor-local [position xyz, rotation xyzw].")
        .def("set_local_com_pose", [](PxRigidDynamic& self, py::handle pose) {
            const auto p = fixedFloatValues<7>(pose, "pose");
            const PxTransform value(PxVec3(p[0], p[1], p[2]),
                                     PxQuat(p[3], p[4], p[5], p[6]));
            KE::Physics::validateLocalCOMPose(value);
            self.setCMassLocalPose(value);
        }, py::arg("pose"), "Set actor-local [position xyz, rotation xyzw]; preserve actor pose.")
        .def("num_shapes", &PxRigidDynamic::getNbShapes,
             "Return the number of collision shapes attached to this body.")
        .def("get_convex_collision_meshes",
             [](const PxRigidDynamic& self) {
                 return convexCollisionMeshes(self);
             },
             "Return render meshes reconstructed from cooked convex shapes.")
        .def("get_inverse_mass", &PxRigidDynamic::getInvMass,
             "Return inverse rigid body mass.")
        .def(
            "get_local_com_position",
            [](const PxRigidDynamic& self) {
                const PxVec3 position = self.getCMassLocalPose().p;
                return floatArrayFromVector(
                    {position.x, position.y, position.z});
            },
            "Return the center-of-mass position in the actor frame.")
        .def(
            "get_local_com_quat_xyzw",
            [](const PxRigidDynamic& self) {
                const PxQuat rotation = self.getCMassLocalPose().q;
                return floatArrayFromVector(
                    {rotation.x, rotation.y, rotation.z, rotation.w});
            },
            "Return the center-of-mass frame rotation as an XYZW quaternion.")
        .def(
            "get_mass_space_inertia",
            [](const PxRigidDynamic& self) {
                const PxVec3 inertia = self.getMassSpaceInertiaTensor();
                return floatArrayFromVector({inertia.x, inertia.y, inertia.z});
            },
            "Return the diagonal inertia tensor in the center-of-mass frame.")
        .def(
            "get_mass_space_inverse_inertia",
            [](const PxRigidDynamic& self) {
                const PxVec3 inertia = self.getMassSpaceInvInertiaTensor();
                return floatArrayFromVector({inertia.x, inertia.y, inertia.z});
            },
            "Return inverse diagonal inertia in the center-of-mass frame.")
        .def(
            "set_kinematic",
            [](PxRigidDynamic& self, bool enabled) {
                self.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, enabled);
            },
            py::arg("enabled") = true,
            "Enable or disable kinematic rigid-body behavior.")
        .def("release", &PxRigidDynamic::release,
             "Release the underlying PhysX actor.")
        .def(
            "set_root_velocity",
            [](PxRigidDynamic& self, const FloatArray& linear_velocity,
               const FloatArray& angular_velocity) {
                auto lv = vec3ArrayView(linear_velocity, "linear_velocity");
                auto av = vec3ArrayView(angular_velocity, "angular_velocity");
                if (lv.count != 1 || av.count != 1)
                    throw py::value_error("root velocities must have shape [3]");
                const PxVec3 linear(lv.data[0], lv.data[1], lv.data[2]);
                const PxVec3 angular(av.data[0], av.data[1], av.data[2]);
                if (!linear.isFinite() || !angular.isFinite())
                    throw py::value_error("root velocities must be finite");
                if (self.getRigidBodyFlags() & PxRigidBodyFlag::eKINEMATIC)
                    throw py::value_error("root velocity requires a non-kinematic rigid");
                self.setLinearVelocity(linear);
                self.setAngularVelocity(angular);
            },
            py::arg("linear_velocity"), py::arg("angular_velocity"))
        .def(
            "set_root_state",
            [](PxRigidDynamic& self, const FloatArray& pos,
               const FloatArray& quat_xyzw, const FloatArray& linear_velocity,
               const FloatArray& angular_velocity) {
                auto p = vec3ArrayView(pos, "pos");
                auto q = vec4ArrayView(quat_xyzw, "quat_xyzw");
                auto lv = vec3ArrayView(linear_velocity, "linear_velocity");
                auto av = vec3ArrayView(angular_velocity, "angular_velocity");
                if (p.count != 1 || q.count != 1 || lv.count != 1 ||
                    av.count != 1) {
                    throw py::value_error(
                        "set_root_state expects single pos[3], quat_xyzw[4], "
                        "linear_velocity[3], angular_velocity[3]");
                }
                self.setGlobalPose(PxTransform(
                    PxVec3(p.data[0], p.data[1], p.data[2]),
                    PxQuat(q.data[0], q.data[1], q.data[2], q.data[3])));

                if (!(self.getRigidBodyFlags() & PxRigidBodyFlag::eKINEMATIC)) {
                    self.setLinearVelocity(
                        PxVec3(lv.data[0], lv.data[1], lv.data[2]));
                    self.setAngularVelocity(
                        PxVec3(av.data[0], av.data[1], av.data[2]));
                    self.wakeUp();
                }
            },
            py::arg("pos"), py::arg("quat_xyzw"), py::arg("linear_velocity"),
            py::arg("angular_velocity"),
            "Reset root pose and dynamic velocities; kinematics use pose only.")
        .def(
            "set_root_state",
            [](PxRigidDynamic& self, const std::vector<float>& pos,
               const std::vector<float>& quat_xyzw,
               const std::vector<float>& linear_velocity,
               const std::vector<float>& angular_velocity) {
                if (pos.size() != 3 || quat_xyzw.size() != 4 ||
                    linear_velocity.size() != 3 ||
                    angular_velocity.size() != 3) {
                    throw std::runtime_error(
                        "set_root_state expects pos[3], quat_xyzw[4], "
                        "linear_velocity[3], angular_velocity[3]");
                }
                self.setGlobalPose(
                    PxTransform(PxVec3(pos[0], pos[1], pos[2]),
                                PxQuat(quat_xyzw[0], quat_xyzw[1], quat_xyzw[2],
                                       quat_xyzw[3])));

                if (!(self.getRigidBodyFlags() & PxRigidBodyFlag::eKINEMATIC)) {
                    self.setLinearVelocity(PxVec3(linear_velocity[0],
                                                  linear_velocity[1],
                                                  linear_velocity[2]));
                    self.setAngularVelocity(PxVec3(angular_velocity[0],
                                                   angular_velocity[1],
                                                   angular_velocity[2]));
                    self.wakeUp();
                }
            },
            py::arg("pos"), py::arg("quat_xyzw"),
            py::arg("linear_velocity") = std::vector<float>{0.f, 0.f, 0.f},
            py::arg("angular_velocity") = std::vector<float>{0.f, 0.f, 0.f},
            "Reset root pose and dynamic velocities; kinematics use pose only.")
        .def(
            "add_force",
            [](PxRigidDynamic& self, const FloatArray& force) {
                auto f = vec3ArrayView(force, "force");
                if (f.count != 1)
                    throw py::value_error("add_force expects force[3]");
                self.addForce(PxVec3(f.data[0], f.data[1], f.data[2]));
            },
            py::arg("force"), "Apply a world-space force from a numpy array.")
        .def(
            "add_force",
            [](PxRigidDynamic& self, const std::vector<float>& force) {
                if (force.size() != 3)
                    throw std::runtime_error("add_force expects force[3]");
                self.addForce(PxVec3(force[0], force[1], force[2]));
            },
            py::arg("force"), "Apply a world-space force.")
        .def(
            "add_force_at_position",
            [](PxRigidDynamic& self, const FloatArray& force,
               const FloatArray& position) {
                auto f = vec3ArrayView(force, "force");
                auto p = vec3ArrayView(position, "position");
                if (f.count != 1 || p.count != 1) {
                    throw py::value_error(
                        "add_force_at_position expects force[3] and "
                        "position[3]");
                }
                PxRigidBodyExt::addForceAtPos(
                    self, PxVec3(f.data[0], f.data[1], f.data[2]),
                    PxVec3(p.data[0], p.data[1], p.data[2]));
            },
            py::arg("force"), py::arg("position"),
            "Apply a world-space force at a world-space position.")
        .def(
            "add_force_at_position",
            [](PxRigidDynamic& self, const std::vector<float>& force,
               const std::vector<float>& position) {
                if (force.size() != 3 || position.size() != 3) {
                    throw std::runtime_error(
                        "add_force_at_position expects force[3] and "
                        "position[3]");
                }
                PxRigidBodyExt::addForceAtPos(
                    self, PxVec3(force[0], force[1], force[2]),
                    PxVec3(position[0], position[1], position[2]));
            },
            py::arg("force"), py::arg("position"),
            "Apply a world-space force at a world-space position.");

    py::class_<PxRigidStatic, std::unique_ptr<PxRigidStatic, py::nodelete>>(
        m, "RigidStatic", "PhysX static rigid body owned by a PhysicsWorld.")
        .def("_collision_shape_layout", [](const PxRigidStatic& self,
                                           const Asset::RigidDesc& data) {
            return collisionShapeLayoutToPy(
                Physics::collisionShapes(self, 0, data.name, data.collisionGeoms));
        })
        .def("get_collision_materials", [](const PxRigidStatic& self) {
            return Physics::collisionMaterials(self);
        }, "Return independent material descriptions in collision shape order.")
        .def("get_root_position",
             [](const PxRigidStatic& self) {
                 const PxTransform pose = self.getGlobalPose();
                 return floatArrayFromVector({pose.p.x, pose.p.y, pose.p.z});
             })
        .def("get_root_quat_xyzw",
             [](const PxRigidStatic& self) {
                 const PxTransform pose = self.getGlobalPose();
                 return floatArrayFromVector(
                     {pose.q.x, pose.q.y, pose.q.z, pose.q.w});
             })
        .def(
            "set_root_pose",
            [](PxRigidStatic& self, const std::vector<float>& pos,
               const std::vector<float>& rotXyzw) {
                if (pos.size() != 3 || rotXyzw.size() != 4)
                    throw py::value_error(
                        "set_root_pose expects pos[3], quat_xyzw[4]");
                self.setGlobalPose(PxTransform(
                    PxVec3(pos[0], pos[1], pos[2]),
                    PxQuat(rotXyzw[0], rotXyzw[1], rotXyzw[2], rotXyzw[3])));
            },
            py::arg("pos"), py::arg("quat_xyzw"))
        .def("num_shapes", &PxRigidStatic::getNbShapes,
             "Return the number of collision shapes attached to this body.")
        .def("get_convex_collision_meshes",
             [](const PxRigidStatic& self) {
                 return convexCollisionMeshes(self);
             },
             "Return render meshes reconstructed from cooked convex shapes.")
        .def("release", &PxRigidStatic::release);

    physics.attr("RigidStatic") = m.attr("RigidStatic");
    physics.attr("RigidDynamic") = m.attr("RigidDynamic");

    // PhysicsWorld (non-copyable, non-movable — Python must keep it alive)
    py::enum_<D6Axis>(physics, "D6Axis")
        .value("X", D6Axis::X).value("Y", D6Axis::Y).value("Z", D6Axis::Z)
        .value("TWIST", D6Axis::Twist).value("SWING1", D6Axis::Swing1).value("SWING2", D6Axis::Swing2);
    py::enum_<D6Motion>(physics, "D6Motion")
        .value("LOCKED", D6Motion::Locked).value("LIMITED", D6Motion::Limited).value("FREE", D6Motion::Free);
    py::enum_<D6DriveAxis>(physics, "D6DriveAxis")
        .value("X", D6DriveAxis::X).value("Y", D6DriveAxis::Y).value("Z", D6DriveAxis::Z)
        .value("TWIST", D6DriveAxis::Twist).value("SWING", D6DriveAxis::Swing).value("SLERP", D6DriveAxis::Slerp);
    py::class_<D6DriveConfig>(physics, "D6DriveConfig")
        .def(py::init([](float stiffness, float damping, float forceLimit, bool acceleration) {
            return D6DriveConfig{stiffness, damping, forceLimit, acceleration};
        }), py::kw_only(), py::arg("stiffness") = 0.f, py::arg("damping") = 0.f,
            py::arg("force_limit") = PX_MAX_F32, py::arg("acceleration") = false)
        .def_readwrite("stiffness", &D6DriveConfig::stiffness)
        .def_readwrite("damping", &D6DriveConfig::damping)
        .def_readwrite("force_limit", &D6DriveConfig::forceLimit)
        .def_readwrite("acceleration", &D6DriveConfig::acceleration);
    py::class_<D6JointConfig>(physics, "D6JointConfig")
        .def(py::init<>())
        .def(py::init<const D6JointConfig&>(), py::arg("config"))
        .def_property("locked_axes", &D6JointConfig::lockedAxes, &D6JointConfig::setLockedAxes)
        .def_readwrite("motions", &D6JointConfig::motions)
        .def_readwrite("linear_limits", &D6JointConfig::linearLimits)
        .def_readwrite("twist_limits", &D6JointConfig::twistLimits)
        .def_readwrite("swing_limits", &D6JointConfig::swingLimits)
        .def_readwrite("drives", &D6JointConfig::drives)
        .def_readwrite("drive_target", &D6JointConfig::driveTarget)
        .def_readwrite("drive_linear_velocity", &D6JointConfig::driveLinearVelocity)
        .def_readwrite("drive_angular_velocity", &D6JointConfig::driveAngularVelocity)
        .def_readwrite("break_force", &D6JointConfig::breakForce)
        .def_readwrite("break_torque", &D6JointConfig::breakTorque)
        .def_readwrite("enabled", &D6JointConfig::enabled)
        .def_readwrite("frame0", &D6JointConfig::frame0)
        .def_readwrite("frame1", &D6JointConfig::frame1)
        .def("validate", &D6JointConfig::validate, "Validate all settings without changing a joint.");
    py::class_<JointBody, std::shared_ptr<JointBody>>(physics, "JointBody")
        .def_property_readonly("valid", &JointBody::valid);
    py::class_<D6Joint, std::shared_ptr<D6Joint>>(physics, "D6Joint")
        .def_property_readonly("valid", &D6Joint::valid)
        .def_property_readonly("enabled", &D6Joint::enabled)
        .def_property_readonly("broken", &D6Joint::broken)
        .def_property_readonly("config", &D6Joint::config, "Return an independent configuration snapshot.")
        .def("set_motion", &D6Joint::setMotion, py::arg("axis"), py::arg("motion"))
        .def("set_linear_limit", &D6Joint::setLinearLimit, py::arg("axis"), py::arg("lower"), py::arg("upper"))
        .def("set_twist_limit", &D6Joint::setTwistLimit, py::arg("lower"), py::arg("upper"))
        .def("set_swing_limit", &D6Joint::setSwingLimit, py::arg("y_angle"), py::arg("z_angle"))
        .def("set_drive", &D6Joint::setDrive, py::arg("axis"), py::arg("config"))
        .def("set_drive_target", &D6Joint::setDriveTarget, py::arg("pose"))
        .def("set_drive_velocity", &D6Joint::setDriveVelocity, py::arg("linear"), py::arg("angular"))
        .def("set_break_force", &D6Joint::setBreakForce, py::arg("force"), py::arg("torque"))
        .def("get_wrench", &D6Joint::getWrench,
             "Read [Fx,Fy,Fz,Tx,Ty,Tz] on endpoint 1 in world axes, torque about frame1. "
             "Call after a completed step. Disabled/broken joints return zero. "
             "Direct GPU reads synchronize. TGS torque reporting has backend limitations; see D6_JOINTS.md.")
        .def_static("_validate_wrench_batch", [](py::tuple joints, const PhysicsWorld* owner, bool cuda) {
            for (auto item : joints) {
                const auto& world = item.cast<D6Joint&>().world();
                if (!owner)
                    owner = &world;
                if (owner != &world)
                    throw py::value_error("D6 joints must belong to the same physics world");
            }
            if (owner && owner->isGpuEnabled() != cuda)
                throw py::value_error("pass gpu_system only for a GPU D6 sensor and always for Direct GPU reads");
            if (joints.size())
                owner->warnD6WrenchOnce();
        })
        .def_static("_read_wrenches", [](py::tuple joints, py::array_t<float, py::array::c_style> out) {
            if (out.size() != 6 * py::ssize_t(joints.size()))
                throw py::value_error("expected six wrench components per D6 joint");
            float* dest = out.mutable_data();
            for (auto joint : joints) {
                const auto wrench = joint.cast<D6Joint&>().getWrench();
                dest = std::copy(wrench.begin(), wrench.end(), dest);
            }
        }, py::arg("joints"), py::arg("out").noconvert())
        .def_property_readonly("frame0", &D6Joint::frame0)
        .def_property_readonly("frame1", &D6Joint::frame1)
        .def("set_enabled", &D6Joint::setEnabled, py::arg("enabled"))
        .def("set_frame0", &D6Joint::setFrame0, py::arg("frame0"))
        .def("set_frame1", &D6Joint::setFrame1, py::arg("frame1"))
        .def("set_frames", &D6Joint::setFrames, py::arg("frame0"), py::arg("frame1"))
        .def("release", &D6Joint::release);

    using Scene::ScenePhysicsSystem;
    py::class_<ScenePhysicsSystem>(
        physics, "ScenePhysicsSystem",
        "Optional CPU rigid-body and articulation synchronization.")
        .def("register_rigid_body", &ScenePhysicsSystem::registerRigidBody,
             py::arg("prim"))
        .def("register_articulation", &ScenePhysicsSystem::registerArticulation,
             py::arg("root"))
        .def("register_subtree", &ScenePhysicsSystem::registerSubtree,
             py::arg("root"))
        .def("unregister",
             py::overload_cast<Scene::RigidBodyComponent&>(
                 &ScenePhysicsSystem::unregister),
             py::arg("component"))
        .def("unregister",
             py::overload_cast<Scene::ArticulationComponent&>(
                 &ScenePhysicsSystem::unregister),
             py::arg("component"))
        .def("clear", &ScenePhysicsSystem::clear)
        .def("reset", &ScenePhysicsSystem::reset)
        .def(
            "get_state",
            [](const ScenePhysicsSystem& system, const Scene::Prim& prim) {
                const auto state = system.getState(prim);
                const auto vec = [](glm::vec3 v) {
                    return py::make_tuple(v.x, v.y, v.z);
                };
                const auto q = state.rotation;
                py::dict result;
                result["position"] = vec(state.position);
                result["quat_xyzw"] = py::make_tuple(q.x, q.y, q.z, q.w);
                result["linear_velocity"] = vec(state.linearVelocity);
                result["angular_velocity"] = vec(state.angularVelocity);
                result["dof_positions"] = state.dofPositions;
                result["dof_velocities"] = state.dofVelocities;
                return result;
            },
            py::arg("prim"))
        .def_property_readonly("registration_count",
                               &ScenePhysicsSystem::registrationCount)
        .def("sync_before_simulation",
             &ScenePhysicsSystem::syncBeforeSimulation)
        .def("sync_after_simulation", &ScenePhysicsSystem::syncAfterSimulation)
        .def("step", &ScenePhysicsSystem::step,
             "Sync active and static state, step the world once and publish "
             "dynamic poses.");

    py::class_<ContactDisplayData, std::shared_ptr<ContactDisplayData>>(
        physics, "_ContactDisplayData")
        .def_readonly("sleeping_count", &ContactDisplayData::sleepingCount);

    py::class_<PhysicsWorld>(
        physics, "PhysicsWorld",
        "PhysX simulation world for rigid bodies and articulations.")
        .def(py::init([](PhysicsConfig config) {
                 return std::make_unique<PhysicsWorld>(config, [](const char* message) {
                     py::gil_scoped_acquire gil;
                     if (PyErr_WarnEx(PyExc_RuntimeWarning, message, 1) < 0)
                         throw py::error_already_set();
                 });
             }), py::arg("config") = PhysicsConfig{},
             "Create a physics world from configuration.")
        .def(
            "get_static_collision_geometry",
            [](PhysicsWorld& world) {
                auto* scene = world.getScene();
                const auto flags = PxActorTypeFlag::eRIGID_STATIC;
                std::vector<PxActor*> actors(scene->getNbActors(flags));
                scene->getActors(flags, actors.data(),
                                 static_cast<PxU32>(actors.size()));
                std::vector<Physics::QueryShape> snapshot;
                for (size_t actorIdx = 0; actorIdx < actors.size();
                     ++actorIdx) {
                    const auto& actor =
                        *static_cast<PxRigidStatic*>(actors[actorIdx]);
                    appendCollisionGeometry(
                        actor, -1, static_cast<int>(actorIdx), snapshot);
                }
                return queryShapeInfo(snapshot, true);
            },
            "Copy static simulation shapes between completed physics steps.")
        .def_property_readonly(
            "_cpu_collision_poses_available",
            [](const PhysicsWorld& world) { return !world.isGpuEnabled(); })
        .def_property_readonly("_contact_reports_enabled",
                               &PhysicsWorld::contactReportsEnabled)
        .def("_create_contact_batch", [](const PhysicsWorld& world,
                                         const std::vector<Articulation*>& robots,
                                         const std::vector<int>& bodies) {
            return ArticulationContactBatch(world, robots, bodies);
        })
        .def("_create_touch_batch", [](const PhysicsWorld& world,
                                       const std::vector<Articulation*>& robots,
                                       const std::vector<int>& bodies,
                                       const std::vector<std::array<float, 4>>& regions,
                                       const std::vector<ArticulationTouchBatch::PadDesc>& pads) {
            return ArticulationTouchBatch(world, robots, bodies, regions, pads);
        }, py::arg("robots"), py::arg("bodies"), py::arg("regions"), py::arg("pads") = py::tuple())
        .def_property_readonly("_contact_dt", &PhysicsWorld::contactDt)
        .def_property_readonly(
            "_contact_revision",
            [](const PhysicsWorld& world) {
                const auto* scene = world.getScene();
                const auto flags = PxActorTypeFlag::eRIGID_STATIC |
                                   PxActorTypeFlag::eRIGID_DYNAMIC;
                return py::make_tuple(world.contactRevision(),
                                      scene->getNbActors(flags),
                                      scene->getNbArticulations());
            })
        .def(
            "_frame_display_info",
            [](PhysicsWorld& world) {
                std::vector<std::shared_ptr<JointBody>> bodies;
                std::vector<int> jointBodyIds;
                std::vector<std::array<float, 7>> jointFrames;
                for (auto* actor : world.inspectionActors()) {
                    if (!actor->is<PxRigidBody>())
                        continue;

                    const int bodyIdx = static_cast<int>(bodies.size());
                    bodies.push_back(std::make_shared<JointBody>(world, actor));
                    if (auto* link = actor->is<PxArticulationLink>()) {
                        if (const auto* joint = link->getInboundJoint()) {
                            const auto pose = joint->getChildPose();
                            jointBodyIds.push_back(bodyIdx);
                            jointFrames.push_back({pose.p.x, pose.p.y, pose.p.z,
                                                   pose.q.x, pose.q.y, pose.q.z,
                                                   pose.q.w});
                        }
                    }
                }
                return py::make_tuple(bodies, jointBodyIds, jointFrames);
            })
        .def("_com_display_info",
             [](PhysicsWorld& world) {
                 std::vector<std::shared_ptr<JointBody>> bodies;
                 std::vector<std::array<float, 3>> centers;
                 std::vector<float> masses;
                 std::vector<int> groups;
                 std::unordered_map<const PxArticulationReducedCoordinate*, int>
                     robots;
                 for (auto* actor : world.inspectionActors()) {
                     auto* body = actor->is<PxRigidBody>();
                     if (!body)
                         continue;

                     const auto center = body->getCMassLocalPose().p;
                     bodies.push_back(
                         std::make_shared<JointBody>(world, actor));
                     centers.push_back({center.x, center.y, center.z});
                     masses.push_back(body->getMass());
                     int group = -1;
                     if (auto* link = actor->is<PxArticulationLink>()) {
                         const auto* robot = &link->getArticulation();
                         auto entry = robots.emplace(
                             robot, static_cast<int>(robots.size()));
                         group = entry.first->second;
                     }
                     groups.push_back(group);
                 }
                 return py::make_tuple(bodies, centers, masses, groups);
             })
        .def("_contact_display_info",
             [](PhysicsWorld& world) {
                 std::vector<std::shared_ptr<JointBody>> bodies;
                 std::vector<std::array<float, 3>> centers;
                 std::vector<float> radii;
                 float mass = 0.0f;
                 for (auto* actor : world.inspectionActors()) {
                     if (auto* body = actor->is<PxRigidBody>()) {
                         bodies.push_back(
                             std::make_shared<JointBody>(world, actor));
                         const auto center = body->getCMassLocalPose().p;
                         centers.push_back({center.x, center.y, center.z});
                         const auto* rigid = actor->is<PxRigidDynamic>();
                         if (!rigid || !(rigid->getRigidBodyFlags() &
                                         PxRigidBodyFlag::eKINEMATIC))
                             mass += body->getMass();
                     } else
                         continue;
                     std::vector<PxShape*> shapes(actor->getNbShapes());
                     actor->getShapes(shapes.data(),
                                      static_cast<PxU32>(shapes.size()));
                     for (const auto* shape : shapes) {
                         if (!(shape->getFlags() &
                               PxShapeFlag::eSIMULATION_SHAPE) ||
                             shape->getGeometry().getType() ==
                                 PxGeometryType::ePLANE)
                             continue;
                         PxBounds3 bounds;
                         if (!PxGeometryQuery::computeGeomBounds(
                                 bounds, shape->getGeometry(),
                                 shape->getLocalPose()))
                             continue;
                         const float radius = bounds.getExtents().magnitude();
                         if (std::isfinite(radius) && radius > 0.0f)
                             radii.push_back(radius);
                     }
                 }
                 float length = 0.2f;
                 if (!radii.empty()) {
                     auto middle = radii.begin() + radii.size() / 2;
                     std::nth_element(radii.begin(), middle, radii.end());
                     length = *middle * 0.5f;
                 }
                 const float weight =
                     mass * world.getScene()->getGravity().magnitude();
                 return py::make_tuple(length,
                                       weight > 0.0f ? 5.0f / weight : 0.5f,
                                       bodies, centers);
             })
        .def("_get_contact_display_data",
             [](PhysicsWorld& world, bool velocities) {
                 auto display = world.inspectContacts();
                 const auto& contacts = display->points;
                 py::array_t<float> result(
                     {static_cast<py::ssize_t>(contacts.size()),
                      py::ssize_t(13)});
                 auto out = result.mutable_unchecked<2>();
                 for (size_t i = 0; i < contacts.size(); ++i) {
                     const auto& c = contacts[i];
                     const auto relative =
                         velocities && i >= display->sleepingCount
                             ? c.relativeVelocity()
                             : glm::vec3(0.f);
                     for (int axis = 0; axis < 3; ++axis) {
                         out(i, axis) = c.position[axis];
                         out(i, 3 + axis) = c.normal[axis];
                         out(i, 6 + axis) = c.impulse[axis];
                         out(i, 10 + axis) = relative[axis];
                     }
                     out(i, 9) = c.separation;
                 }
                 return py::make_tuple(result, display);
             })
        .def("_pick_collision_body",
             [](PhysicsWorld& world, const glm::vec3& origin,
                const glm::vec3& direction, float distance, bool statics,
                bool dynamics) -> py::object {
                 const float length = glm::length(direction);
                 if (!std::isfinite(length) || length <= 0 ||
                     !std::isfinite(distance) || distance <= 0 ||
                     !std::isfinite(origin.x) || !std::isfinite(origin.y) ||
                     !std::isfinite(origin.z))
                     throw std::invalid_argument(
                         "Collider picking requires a finite ray and positive "
                         "distance");
                 if (dynamics && world.isGpuEnabled())
                     throw std::runtime_error(
                         "Dynamic collider inspection requires CPU physics");
                 if (!statics && !dynamics)
                     return py::none();

                 struct Filter : PxQueryFilterCallback {
                     PxQueryHitType::Enum preFilter(const PxFilterData&,
                                                    const PxShape* shape,
                                                    const PxRigidActor*,
                                                    PxHitFlags&) override {
                         return shape->getFlags() &
                                        PxShapeFlag::eSIMULATION_SHAPE
                                    ? PxQueryHitType::eBLOCK
                                    : PxQueryHitType::eNONE;
                     }
                     PxQueryHitType::Enum
                     postFilter(const PxFilterData&, const PxQueryHit&,
                                const PxShape*, const PxRigidActor*) override {
                         return PxQueryHitType::eBLOCK;
                     }
                 } filter;
                 PxQueryFilterData query;
                 query.flags = PxQueryFlag::ePREFILTER;
                 if (statics)
                     query.flags |= PxQueryFlag::eSTATIC;
                 if (dynamics)
                     query.flags |= PxQueryFlag::eDYNAMIC;
                 const auto unit = direction / length;
                 PxRaycastBuffer hit;
                 world.getScene()->raycast(PxVec3(origin.x, origin.y, origin.z),
                                           PxVec3(unit.x, unit.y, unit.z),
                                           distance, hit, PxHitFlag::eDEFAULT,
                                           query, &filter);
                 if (!hit.hasBlock)
                     return py::none();
                 auto* actor = hit.block.actor;
                 std::vector<PxShape*> shapes(actor->getNbShapes());
                 actor->getShapes(shapes.data(),
                                  static_cast<PxU32>(shapes.size()));
                 const auto found =
                     std::find(shapes.begin(), shapes.end(), hit.block.shape);
                 return py::make_tuple(
                     std::make_shared<JointBody>(world, actor),
                     int(found - shapes.begin()));
             })
        .def("_inspection_motion", [](PhysicsWorld& world,
                  const std::shared_ptr<JointBody>& body)
                  -> std::optional<Scene::BodyMotion> {
            if (world.isGpuEnabled() || !body || !body->valid())
                return std::nullopt;
            auto* actor = body->actor()->is<PxRigidBody>();
            if (!actor || actor->getScene() != world.getScene())
                return std::nullopt;
            return Scene::BodyMotion{actor->getMass(),
                                     pxToGlm(actor->getLinearVelocity()),
                                     pxToGlm(actor->getAngularVelocity())};
        })
        .def("_get_collision_body_geometry",
             [](PhysicsWorld& world, const std::shared_ptr<JointBody>& body,
                bool includeMeshData) -> py::object {
                 if (!body || !body->valid())
                     return py::none();
                 const auto* actor = body->actor();
                 if (actor->getScene() != world.getScene())
                     throw std::invalid_argument(
                         "Collision body belongs to another world");

                 const char* kind = "static";
                 if (actor->is<PxArticulationLink>())
                     kind = "articulation";
                 else if (const auto* dynamic = actor->is<PxRigidDynamic>())
                     kind = dynamic->getRigidBodyFlags() &
                                    PxRigidBodyFlag::eKINEMATIC
                                ? "kinematic"
                                : "dynamic";

                 // GPU shape topology is host-readable; its world pose is not.
                 const bool readPose =
                     !world.isGpuEnabled() || actor->is<PxRigidStatic>();
                 py::dict result;
                 result["kind"] = kind;
                 result["available"] = true;
                 std::vector<Physics::QueryShape> snapshot;
                 appendCollisionGeometry(*actor, 0, -1, snapshot, readPose);
                 result["shapes"] = queryShapeInfo(snapshot, includeMeshData, readPose);
                 return result;
             },
             py::arg("body"), py::arg("include_mesh_data") = true)
        .def("_get_dynamic_collision_geometry",
             [](PhysicsWorld& world) {
                 auto* scene = world.getScene();
                 std::vector<Physics::QueryShape> snapshot;
                 std::vector<std::shared_ptr<JointBody>> bodies;
                 auto append = [&](PxRigidActor& actor) {
                     const size_t previousSize = snapshot.size();
                     appendCollisionGeometry(
                         actor, static_cast<int>(bodies.size()), -1, snapshot,
                         !world.isGpuEnabled());
                     if (snapshot.size() != previousSize)
                         bodies.push_back(
                             std::make_shared<JointBody>(world, &actor));
                 };

                 std::vector<PxActor*> actors(
                     scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC));
                 scene->getActors(PxActorTypeFlag::eRIGID_DYNAMIC,
                                  actors.data(),
                                  static_cast<PxU32>(actors.size()));
                 for (auto* actor : actors)
                     append(*static_cast<PxRigidDynamic*>(actor));

                 std::vector<PxArticulationReducedCoordinate*> articulations(
                     scene->getNbArticulations());
                 scene->getArticulations(
                     articulations.data(),
                     static_cast<PxU32>(articulations.size()));
                 for (auto* articulation : articulations) {
                     std::vector<PxArticulationLink*> links(
                         articulation->getNbLinks());
                     articulation->getLinks(links.data(),
                                            static_cast<PxU32>(links.size()));
                     for (auto* link : links)
                         append(*link);
                 }
                 // JointBody supplies deletion/world-lifetime checks, not joint
                 // state.
                 return py::make_tuple(
                     queryShapeInfo(snapshot, true, !world.isGpuEnabled()),
                     bodies);
             })
        .def(
            "_get_collision_body_poses",
            [](PhysicsWorld& world,
               const std::vector<std::shared_ptr<JointBody>>& bodies) {
                if (world.isGpuEnabled())
                    throw std::runtime_error(
                        "Dynamic collider inspection requires CPU physics");

                const auto count = static_cast<py::ssize_t>(bodies.size());
                py::array_t<float> poses({count, py::ssize_t(7)});
                py::array_t<bool> valid(count);
                auto values = poses.mutable_unchecked<2>();
                auto alive = valid.mutable_unchecked<1>();
                for (py::ssize_t idx = 0; idx < count; ++idx) {
                    const auto& body = bodies[idx];
                    const auto* actor =
                        body && body->valid() ? body->actor() : nullptr;
                    alive(idx) = actor && actor->getScene() == world.getScene();
                    const PxTransform pose = alive(idx)
                                                 ? actor->getGlobalPose()
                                                 : PxTransform(PxIdentity);
                    const float row[] = {pose.p.x, pose.p.y, pose.p.z, pose.q.x,
                                         pose.q.y, pose.q.z, pose.q.w};
                    for (int column = 0; column < 7; ++column)
                        values(idx, column) = row[column];
                }
                return py::make_tuple(poses, valid);
            })
        .def("get_collision_geometry", [](PhysicsWorld& world, const Articulation& robot,
                const std::vector<PxRigidStatic*>& environment, bool includeMeshData) {
            const auto shapes = Physics::collectQueryShapes(world, robot, environment);
            py::dict result;
            result["robot"] = queryShapeInfo(shapes.robot, includeMeshData);
            result["environment"] = queryShapeInfo(shapes.environment, includeMeshData);
            result["body_names"] = robot.bodyNames();
            result["adjacent_body_pairs"] = std::vector<std::array<int, 2>>(shapes.adjacent.begin(), shapes.adjacent.end());
            return result;
        }, py::arg("articulation"), py::kw_only(),
           py::arg("environment") = std::vector<PxRigidStatic*>{}, py::arg("include_mesh_data") = false,
           "Copy actual collider metadata; mesh vertices are unscaled and optional.")
        .def("query_collisions", [](PhysicsWorld& world, const Articulation& robot,
                FloatArray linkPoses, const std::vector<PxRigidStatic*>& environment,
                bool selfCollision, bool excludeAdjacent, py::object bodyPairs,
                const std::vector<std::array<int, 2>>& excludedBodyPairs,
                const std::vector<std::array<int, 2>>& excludedEnvironmentPairs, bool includeContacts) {
            const auto info = linkPoses.request();
            const auto shapes = Physics::collectQueryShapes(world, robot, environment);
            if ((info.ndim != 2 && info.ndim != 3) || info.shape.back() != 7 ||
                info.shape[info.ndim - 2] != shapes.numBodies)
                throw py::value_error("link_poses must have shape (B, 7) or (F, B, 7), in logical body order");
            const size_t frames = info.ndim == 2 ? 1 : static_cast<size_t>(info.shape[0]);
            const auto* data = static_cast<const float*>(info.ptr);
            std::vector<PxTransform> poses;
            poses.reserve(frames * shapes.numBodies);
            for (size_t idx = 0; idx < frames * shapes.numBodies; ++idx) {
                const auto* p = data + 7 * idx;
                poses.emplace_back(PxVec3(p[0], p[1], p[2]), PxQuat(p[3], p[4], p[5], p[6]));
            }
            std::optional<std::vector<std::array<int, 2>>> included;
            if (!bodyPairs.is_none())
                included = bodyPairs.cast<std::vector<std::array<int, 2>>>();
            const auto rows = Physics::queryCollisionPoses(shapes, poses, frames, selfCollision,
                excludeAdjacent, included ? &*included : nullptr, excludedBodyPairs, excludedEnvironmentPairs, includeContacts);
            py::list result;
            for (const auto& row : rows) {
                py::dict item;
                item["frame_idx"] = row.frameIdx;
                item["body_a"] = row.bodyA;
                item["shape_a"] = row.shapeA;
                item["body_b"] = row.bodyB;
                item["shape_b"] = row.shapeB;
                item["environment_idx"] = row.environmentIdx;
                item["status"] = row.status;
                item["depth"] = row.depth;
                item["direction"] = std::array<float, 3>{row.direction.x, row.direction.y, row.direction.z};
                if (includeContacts) {
                    item["contact_status"] = row.contactsAvailable ? "generated" : "unavailable";
                    py::list contacts;
                    for (const auto& contact : row.contacts) {
                        py::dict point;
                        point["position"] = std::array<float, 3>{contact.point.x, contact.point.y, contact.point.z};
                        point["normal"] = std::array<float, 3>{contact.normal.x, contact.normal.y, contact.normal.z};
                        point["separation"] = contact.separation;
                        point["face_index_b"] = contact.internalFaceIndex1 == 0xffffffffu ? -1 : static_cast<int64_t>(contact.internalFaceIndex1);
                        contacts.append(point);
                    }
                    item["contacts"] = contacts;
                }
                result.append(item);
            }
            return result;
        }, py::arg("articulation"), py::arg("link_poses"), py::kw_only(),
           py::arg("environment") = std::vector<PxRigidStatic*>{}, py::arg("self_collision") = true,
           py::arg("exclude_adjacent") = true, py::arg("body_pairs") = py::none(),
           py::arg("excluded_body_pairs") = std::vector<std::array<int, 2>>{},
           py::arg("excluded_environment_pairs") = std::vector<std::array<int, 2>>{},
           py::arg("include_contacts") = false,
           "Read-only CPU geometry query on world xyz/xyzw link poses, single or batched; no simulation step.")
        .def("joint_body", [](PhysicsWorld& world, PxRigidDynamic& body) {
            return std::make_shared<JointBody>(world, &body);
        }, py::arg("body"), py::keep_alive<0, 1>())
        .def("joint_body", [](PhysicsWorld& world, PxRigidStatic& body) {
            return std::make_shared<JointBody>(world, &body);
        }, py::arg("body"), py::keep_alive<0, 1>())
        .def("create_d6_joint", &D6Joint::create, py::arg("body0"), py::arg("body1"),
             py::arg("config") = D6JointConfig{}, py::keep_alive<0, 1>())
        .def("step", &PhysicsWorld::step,
             "Advance simulation by one configured timestep.")
        .def("get_simulation_statistics", [](const PhysicsWorld& self) {
            PxSimulationStatistics stats;
            self.getScene()->getSimulationStatistics(stats);
            py::dict result;
            result["contact_pairs"] = stats.nbDiscreteContactPairsTotal;
#if PX_PHYSICS_VERSION_MAJOR == 5 && PX_PHYSICS_VERSION_MINOR >= 8
            const auto& memory = stats.gpuDynamicsMemoryConfigStatistics;
            result["rigid_contact_count"] = memory.rigidContactCount;
            result["rigid_patch_count"] = memory.rigidPatchCount;
            result["found_lost_pairs"] = memory.foundLostPairs;
            result["collision_stack_size"] = memory.collisionStackSize;
            result["gpu_heap_bytes"] = stats.gpuMemHeap;
#endif
            return result;
        })
        .def("num_cached_triangle_meshes", &PhysicsWorld::numCachedTriangleMeshes)
        .def("remove_static_actor", &PhysicsWorld::removeStaticActor, py::arg("actor"))
        .def("add_triangle_mesh", [](PhysicsWorld& self,
                std::shared_ptr<Scene::MeshData> mesh, const std::vector<float>& position,
                const std::vector<float>& rotation, const PhysicsMaterialDesc& material,
                bool gpuCompatible, float contactOffset, float restOffset, bool registerAsGround,
                uint32_t numPrimsPerLeaf, float weldTolerance) {
            if (position.size() != 3 || rotation.size() != 4)
                throw py::value_error("position requires 3 values and quat_xyzw requires 4");
            return self.createStaticTriangleMesh(mesh,
                glm::vec3(position[0], position[1], position[2]),
                glm::quat(rotation[3], rotation[0], rotation[1], rotation[2]),
                material, gpuCompatible, contactOffset, restOffset, registerAsGround,
                numPrimsPerLeaf, weldTolerance);
        }, py::arg("mesh"), py::kw_only(),
           py::arg("position") = std::vector<float>{0, 0, 0},
           py::arg("quat_xyzw") = std::vector<float>{0, 0, 0, 1},
           py::arg("material") = PhysicsMaterialDesc{}, py::arg("gpu_compatible") = true,
           py::arg("contact_offset") = 0.02f, py::arg("rest_offset") = 0.f,
           py::arg("register_as_ground") = true,
           py::arg("num_prims_per_leaf") = 4, py::arg("weld_tolerance") = 0.f,
           py::return_value_policy::reference_internal)
        .def("add_default_ground", &PhysicsWorld::addDefaultGround,
             "Add a default static ground plane.")
        .def("clear_ground_actors", &PhysicsWorld::clearGroundActors,
             "Remove all ground actors from the scene.")
        .def("num_ground_actors", &PhysicsWorld::numGroundActors,
             "Return the number of ground actors.")
        .def("num_cached_materials", &PhysicsWorld::numCachedMaterials,
             "Return the number of non-default cached PhysX materials.")
        .def("num_body_actors", &PhysicsWorld::numBodyActors,
             "Return the number of dynamic body actors.")
        .def("num_contacts", &PhysicsWorld::numContacts,
             "Return the number of collected contact points.")
        .def("get_contacts", [](const PhysicsWorld& self,
                                const PxRigidDynamic* rigid) {
            std::vector<ContactPoint> contacts;
            for (const auto& source : self.getContacts()) {
                if (rigid && source.actor0 != rigid && source.actor1 != rigid)
                    continue;
                ContactPoint contact = source;
                if (rigid && source.actor1 == rigid) {
                    contact.actor0 = source.actor1;
                    contact.actor1 = source.actor0;
                    contact.normal = -source.normal;
                    contact.impulse = -source.impulse;
                }
                contacts.push_back(contact);
            }
            return contacts;
        }, py::arg("rigid") = nullptr,
           "Return last-step contact snapshots. With rigid, filter contacts "
           "and orient normals and impulses onto that body.")
        .def("clear_contacts", &PhysicsWorld::clearContacts,
             "Clear collected contact points.")
        .def(
            "add_static_box",
            [](PhysicsWorld& self, const std::vector<float>& halfExtents,
               const std::vector<float>& pos, const std::vector<float>& rotXyzw,
               bool registerAsGround) {
                if (halfExtents.size() != 3 || pos.size() != 3 ||
                    rotXyzw.size() != 4) {
                    throw py::value_error(
                        "add_static_box expects half_extents[3], pos[3], "
                        "and quat_xyzw[4]");
                }
                return self.createStaticBox(
                    glm::vec3(halfExtents[0], halfExtents[1], halfExtents[2]),
                    glm::vec3(pos[0], pos[1], pos[2]),
                    glm::quat(rotXyzw[3], rotXyzw[0], rotXyzw[1], rotXyzw[2]),
                    registerAsGround);
            },
            py::arg("half_extents"), py::arg("pos"),
            py::arg("quat_xyzw") = std::vector<float>{0.f, 0.f, 0.f, 1.f},
            py::arg("register_as_ground") = true,
            py::return_value_policy::reference_internal,
            "Add a static box collider, useful for ramps and simple terrain.")
        .def(
            "add_heightfield",
            [](PhysicsWorld& self, const FloatArray& heights, int rows,
               int cols, float horizontalScale, UpAxis upAxis, bool center,
               bool registerAsGround, const PhysicsMaterialDesc& material) {
                auto h = floatVectorView(heights, "heights");
                if (rows < 2 || cols < 2)
                    throw py::value_error(
                        "add_heightfield expects rows >= 2 and cols >= 2");
                if (h.count != size_t(rows) * size_t(cols))
                    throw py::value_error(
                        "add_heightfield expects heights.size == rows * cols");
                return self.createStaticHeightField(
                           h.data, rows, cols, horizontalScale, material,
                           upAxis, center, registerAsGround) != nullptr;
            },
            py::arg("heights"), py::arg("rows"), py::arg("cols"),
            py::arg("horizontal_scale") = 1.0f, py::arg("up_axis") = UpAxis::Y,
            py::arg("center") = true, py::arg("register_as_ground") = true,
            py::arg("material") = PhysicsMaterialDesc{},
            "Create a static PhysX heightfield collider from a row-major "
            "float height grid. The shape is registered as ground by default.")
        .def(
            "add_heightmap_collision",
            [](PhysicsWorld& self, const std::string& path, UpAxis upAxis,
               float horizontalScale, float heightScale, float heightOffset,
               int sampleStride, bool center, bool registerAsGround,
               const PhysicsMaterialDesc& material) {
                Asset::HeightmapTerrainOptions options;
                options.upAxis = upAxis;
                options.horizontalScale = horizontalScale;
                options.heightScale = heightScale;
                options.heightOffset = heightOffset;
                options.sampleStride = sampleStride;
                Asset::HeightFieldData field =
                    Asset::HeightmapLoader::loadHeightField(path, options);
                if (field.heights.empty())
                    return false;
                return self.createStaticHeightField(
                           field.heights.data(), field.rows, field.cols,
                           field.horizontalScale, material, upAxis, center,
                           registerAsGround) != nullptr;
            },
            py::arg("path"), py::arg("up_axis") = UpAxis::Y,
            py::arg("horizontal_scale") = 1.0f, py::arg("height_scale") = 64.0f,
            py::arg("height_offset") = -16.0f, py::arg("sample_stride") = 1,
            py::arg("center") = true, py::arg("register_as_ground") = true,
            py::arg("material") = PhysicsMaterialDesc{},
            "Load a heightmap image and create a static PhysX heightfield "
            "collider using the same sampling options as the render terrain.")
        .def(
            "create_dynamic_box",
            [](PhysicsWorld& self, const std::vector<float>& halfExtents,
               const std::vector<float>& pos, const std::vector<float>& rotXyzw,
               float density) {
                if (halfExtents.size() != 3 || pos.size() != 3 ||
                    rotXyzw.size() != 4) {
                    throw py::value_error(
                        "create_dynamic_box expects half_extents[3], pos[3], "
                        "and quat_xyzw[4]");
                }
                return self.createDynamicBox(
                    glm::vec3(halfExtents[0], halfExtents[1], halfExtents[2]),
                    glm::vec3(pos[0], pos[1], pos[2]),
                    glm::quat(rotXyzw[3], rotXyzw[0], rotXyzw[1], rotXyzw[2]),
                    density);
            },
            py::arg("half_extents"), py::arg("pos"),
            py::arg("quat_xyzw") = std::vector<float>{0.f, 0.f, 0.f, 1.f},
            py::arg("density") = 1.0f, py::return_value_policy::reference,
            "Create a dynamic box for low-level physics tests and tools.")
        .def(
            "create_dynamic_sphere",
            [](PhysicsWorld& self, float radius, const std::vector<float>& pos,
               const std::vector<float>& rotXyzw, float density) {
                if (pos.size() != 3 || rotXyzw.size() != 4) {
                    throw py::value_error(
                        "create_dynamic_sphere expects pos[3] and "
                        "quat_xyzw[4]");
                }
                return self.createDynamicSphere(
                    radius, glm::vec3(pos[0], pos[1], pos[2]),
                    glm::quat(rotXyzw[3], rotXyzw[0], rotXyzw[1], rotXyzw[2]),
                    density);
            },
            py::arg("radius"), py::arg("pos"),
            py::arg("quat_xyzw") = std::vector<float>{0.f, 0.f, 0.f, 1.f},
            py::arg("density") = 1.0f, py::return_value_policy::reference,
            "Create a dynamic sphere for low-level physics tests and tools.")
        .def(
            "create_dynamic_convex_compound",
            [](PhysicsWorld& self, const std::vector<ConvexMeshPart>& parts,
               const FloatArray& pos, const FloatArray& rotXyzw, float density,
               const ConvexCookingOptions& cooking,
               const PhysicsMaterialDesc& material, PxU32 collisionGroup,
               float contactOffset, float restOffset) {
                auto p = vec3ArrayView(pos, "pos");
                auto q = vec4ArrayView(rotXyzw, "quat_xyzw");
                if (p.count != 1 || q.count != 1)
                    throw py::value_error(
                        "create_dynamic_convex_compound expects pos[3] and "
                        "quat_xyzw[4]");
                return self.createDynamicConvexCompound(
                    parts, glm::vec3(p.data[0], p.data[1], p.data[2]),
                    glm::quat(q.data[3], q.data[0], q.data[1], q.data[2]),
                    density, cooking, material, collisionGroup, contactOffset,
                    restOffset);
            },
            py::arg("parts"), py::arg("pos"),
            py::arg("quat_xyzw") = std::array<float, 4>{0.f, 0.f, 0.f, 1.f},
            py::arg("density") = 1.0f,
            py::arg("cooking") = ConvexCookingOptions{},
            py::arg("material") = PhysicsMaterialDesc{},
            py::arg("collision_group") = 0,
            py::arg("contact_offset") = 0.02f,
            py::arg("rest_offset") = 0.0f,
            py::return_value_policy::reference,
            "Cook convex parts and attach them as a compound collider to one "
            "dynamic rigid body.")
        .def(
            "create_static_convex_compound",
            [](PhysicsWorld& self, const std::vector<ConvexMeshPart>& parts,
               const FloatArray& pos, const FloatArray& rotXyzw,
               const ConvexCookingOptions& cooking,
               const PhysicsMaterialDesc& material, PxU32 collisionGroup,
               float contactOffset, float restOffset, bool registerAsGround) {
                auto p = vec3ArrayView(pos, "pos");
                auto q = vec4ArrayView(rotXyzw, "quat_xyzw");
                if (p.count != 1 || q.count != 1)
                    throw py::value_error(
                        "create_static_convex_compound expects pos[3] and "
                        "quat_xyzw[4]");
                return self.createStaticConvexCompound(
                    parts, glm::vec3(p.data[0], p.data[1], p.data[2]),
                    glm::quat(q.data[3], q.data[0], q.data[1], q.data[2]),
                    cooking, material, collisionGroup, contactOffset,
                    restOffset, registerAsGround);
            },
            py::arg("parts"),
            py::arg("pos") = std::array<float, 3>{0.f, 0.f, 0.f},
            py::arg("quat_xyzw") = std::array<float, 4>{0.f, 0.f, 0.f, 1.f},
            py::arg("cooking") = ConvexCookingOptions{},
            py::arg("material") = PhysicsMaterialDesc{},
            py::arg("collision_group") = 0,
            py::arg("contact_offset") = 0.02f,
            py::arg("rest_offset") = 0.0f,
            py::arg("register_as_ground") = false,
            py::return_value_policy::reference,
            "Cook convex parts and attach them as a compound collider to one "
            "static rigid body.")
        .def(
            "get_contact_forces",
            [](const PhysicsWorld& self, const Articulation& articulation,
               bool groundOnly) {
                return floatArrayFromVector(
                    self.getContactForcesFlat(articulation, groundOnly));
            },
            py::arg("articulation"), py::arg("ground_only") = false,
            "Return per-link contact forces for an articulation.")
        .def(
            "get_ground_contact_forces",
            [](const PhysicsWorld& self, const Articulation& articulation) {
                return floatArrayFromVector(
                    self.getGroundContactForcesFlat(articulation));
            },
            py::arg("articulation"),
            "Return per-link ground contact forces for an articulation.")
        .def(
            "get_rigid_contact_force",
            [](const PhysicsWorld& self, const PxRigidDynamic& rigid,
               bool groundOnly) {
                return floatArrayFromVector(
                    self.getRigidContactForceFlat(rigid, groundOnly));
            },
            py::arg("rigid"), py::arg("ground_only") = false,
            "Return net contact force on a rigid body.")
        .def(
            "get_rigid_ground_contact_force",
            [](const PhysicsWorld& self, const PxRigidDynamic& rigid) {
                return floatArrayFromVector(
                    self.getRigidGroundContactForceFlat(rigid));
            },
            py::arg("rigid"),
            "Return net ground contact force on a rigid body.")
        .def("set_rigid_collision_material",
             [](PhysicsWorld& self, PxRigidDynamic& rigid, const PhysicsMaterialDesc& material) {
                 return self.setRigidCollisionMaterial(rigid, material);
             }, py::arg("rigid"),
             py::arg("material"),
             "Replace all collision shape materials on an existing rigid body. "
             "Returns the number of updated shapes.")
        .def("set_rigid_collision_material_overrides",
             [](PhysicsWorld& self, PxRigidDynamic& rigid, const Asset::RigidDesc& data,
                const std::vector<CollisionMaterialOverride>& overrides) {
                 return self.setRigidCollisionMaterialOverrides(rigid, data, overrides);
             },
             py::arg("rigid"), py::arg("data"), py::arg("material_overrides"),
             "Apply named/indexed material overrides to an existing rigid body "
             "created from a rigid description. Unmatched shapes are unchanged. Returns updated shape count.")
        .def("set_rigid_collision_material",
             [](PhysicsWorld& self, PxRigidStatic& rigid, const PhysicsMaterialDesc& material) {
                 return self.setRigidCollisionMaterial(rigid, material);
             }, py::arg("rigid"), py::arg("material"))
        .def("set_rigid_collision_material_overrides",
             [](PhysicsWorld& self, PxRigidStatic& rigid, const Asset::RigidDesc& data,
                const std::vector<CollisionMaterialOverride>& overrides) {
                 return self.setRigidCollisionMaterialOverrides(rigid, data, overrides);
             }, py::arg("rigid"), py::arg("data"), py::arg("material_overrides"))
        .def("get_scene_physics_system", &PhysicsWorld::getScenePhysicsSystem,
             py::return_value_policy::reference_internal)
        .def(
            "create_rigid_from_prim",
            [](PhysicsWorld& self, const Scene::Prim& prim) {
                auto* actor = self.createRigidFromPrim(prim);
                if (auto* dynamic = actor->is<PxRigidDynamic>())
                    return py::cast(dynamic,
                                    py::return_value_policy::reference);
                return py::cast(actor->is<PxRigidStatic>(),
                                py::return_value_policy::reference);
            },
            py::arg("prim"),
            "Create an independent actor at the active prim's world pose.")
        .def(
            "create_dynamic_rigid",
            [](PhysicsWorld& self, const Asset::RigidDesc& data,
               const FloatArray& pos, const FloatArray& quat_xyzw, float density,
               PxU32 collisionGroup, float contactOffset, float restOffset,
               const std::vector<CollisionMaterialOverride>&
                   materialOverrides, bool kinematic) {
                auto p = vec3ArrayView(pos, "pos");
                auto q = vec4ArrayView(quat_xyzw, "quat_xyzw");
                if (p.count != 1 || q.count != 1) {
                    throw py::value_error(
                        "create_dynamic_rigid expects pos[3], quat_xyzw[4]");
                }
                return self.createDynamicRigid(
                    data, glm::vec3(p.data[0], p.data[1], p.data[2]),
                    glm::quat(q.data[3], q.data[0], q.data[1], q.data[2]),
                    density, collisionGroup, contactOffset, restOffset,
                    materialOverrides, kinematic);
            },
            py::arg("data"), py::arg("pos"), py::arg("quat_xyzw"),
            py::arg("density") = 1.0f, py::arg("collision_group") = 0,
            py::arg("contact_offset") = 0.02f, py::arg("rest_offset") = 0.0f,
            py::arg("material_overrides") =
                std::vector<CollisionMaterialOverride>{},
            py::arg("kinematic") = false,
            py::return_value_policy::reference,
            "Create a dynamic or kinematic rigid body from a rigid description.")
        .def(
            "create_static_rigid",
            [](PhysicsWorld& self, const Asset::RigidDesc& data,
               const std::vector<float>& pos,
               const std::vector<float>& quat_xyzw, PxU32 collisionGroup,
               float contactOffset, float restOffset,
               const std::vector<CollisionMaterialOverride>&
                   materialOverrides) {
                if (pos.size() != 3 || quat_xyzw.size() != 4)
                    throw py::value_error(
                        "create_static_rigid expects pos[3], quat_xyzw[4]");
                return self.createStaticRigid(
                    data, glm::vec3(pos[0], pos[1], pos[2]),
                    glm::quat(quat_xyzw[3], quat_xyzw[0], quat_xyzw[1],
                              quat_xyzw[2]),
                    collisionGroup, contactOffset, restOffset,
                    materialOverrides);
            },
            py::arg("data"), py::arg("pos"),
            py::arg("quat_xyzw") = std::vector<float>{0.f, 0.f, 0.f, 1.f},
            py::arg("collision_group") = 0, py::arg("contact_offset") = 0.02f,
            py::arg("rest_offset") = 0.0f,
            py::arg("material_overrides") =
                std::vector<CollisionMaterialOverride>{},
            py::return_value_policy::reference,
            "Create a static rigid body from a rigid description.")
        .def(
            "create_dynamic_rigid",
            [](PhysicsWorld& self, const Asset::RigidDesc& data,
               const std::vector<float>& pos,
               const std::vector<float>& quat_xyzw, float density,
               PxU32 collisionGroup, float contactOffset, float restOffset,
               const std::vector<CollisionMaterialOverride>&
                   materialOverrides, bool kinematic) {
                if (pos.size() != 3 || quat_xyzw.size() != 4) {
                    throw std::runtime_error(
                        "create_dynamic_rigid expects pos[3], quat_xyzw[4]");
                }
                return self.createDynamicRigid(
                    data, glm::vec3(pos[0], pos[1], pos[2]),
                    glm::quat(quat_xyzw[3], quat_xyzw[0], quat_xyzw[1],
                              quat_xyzw[2]),
                    density, collisionGroup, contactOffset, restOffset,
                    materialOverrides, kinematic);
            },
            py::arg("data"), py::arg("pos"),
            py::arg("quat_xyzw") = std::vector<float>{0.f, 0.f, 0.f, 1.f},
            py::arg("density") = 1.0f, py::arg("collision_group") = 0,
            py::arg("contact_offset") = 0.02f, py::arg("rest_offset") = 0.0f,
            py::arg("material_overrides") =
                std::vector<CollisionMaterialOverride>{},
            py::arg("kinematic") = false,
            py::return_value_policy::reference,
            "Create a dynamic or kinematic rigid body from a rigid description.")
        .def("set_dt", &PhysicsWorld::setDt, py::arg("dt"),
             "Set simulation timestep in seconds.");

    // ArticulationConfig
    py::class_<ArticulationConfig>(physics, "ArticulationConfig",
                                   "PhysX articulation construction settings.")
        .def(
            py::init([](bool fix_base, bool disable_self_collision,
                        bool use_aggregate, int solver_position_iteration_count,
                        int solver_velocity_iteration_count,
                        uint32_t collision_group, float root_linear_damping,
                        float root_angular_damping, float link_linear_damping,
                        float link_angular_damping, float max_angular_velocity,
                        float max_depenetration_velocity, float sleep_threshold,
                        float stabilization_threshold,
                        bool enable_gyroscopic_forces, float contact_offset,
                        float rest_offset,
                        const std::vector<CollisionMaterialOverride>&
                            material_overrides,
                        bool enable_ccd) {
                ArticulationConfig config;
                config.fixBase = fix_base;
                config.disableSelfCollision = disable_self_collision;
                config.useAggregate = use_aggregate;
                config.solverPositionIterations =
                    solver_position_iteration_count;
                config.solverVelocityIterations =
                    solver_velocity_iteration_count;
                config.collisionGroup = collision_group;
                config.rootLinearDamping = root_linear_damping;
                config.rootAngularDamping = root_angular_damping;
                config.linkLinearDamping = link_linear_damping;
                config.linkAngularDamping = link_angular_damping;
                config.maxAngularVelocity = max_angular_velocity;
                config.maxDepenetrationVelocity = max_depenetration_velocity;
                config.sleepThreshold = sleep_threshold;
                config.stabilizationThreshold = stabilization_threshold;
                config.enableGyroscopicForces = enable_gyroscopic_forces;
                config.contactOffset = contact_offset;
                config.restOffset = rest_offset;
                config.materialOverrides = material_overrides;
                config.enableCCD = enable_ccd;
                return config;
            }),
            py::kw_only(), py::arg("fix_base") = ArticulationConfig{}.fixBase,
            py::arg("disable_self_collision") =
                ArticulationConfig{}.disableSelfCollision,
            py::arg("use_aggregate") = ArticulationConfig{}.useAggregate,
            py::arg("solver_position_iteration_count") =
                ArticulationConfig{}.solverPositionIterations,
            py::arg("solver_velocity_iteration_count") =
                ArticulationConfig{}.solverVelocityIterations,
            py::arg("collision_group") = ArticulationConfig{}.collisionGroup,
            py::arg("root_linear_damping") =
                ArticulationConfig{}.rootLinearDamping,
            py::arg("root_angular_damping") =
                ArticulationConfig{}.rootAngularDamping,
            py::arg("link_linear_damping") =
                ArticulationConfig{}.linkLinearDamping,
            py::arg("link_angular_damping") =
                ArticulationConfig{}.linkAngularDamping,
            py::arg("max_angular_velocity") =
                ArticulationConfig{}.maxAngularVelocity,
            py::arg("max_depenetration_velocity") =
                ArticulationConfig{}.maxDepenetrationVelocity,
            py::arg("sleep_threshold") = ArticulationConfig{}.sleepThreshold,
            py::arg("stabilization_threshold") =
                ArticulationConfig{}.stabilizationThreshold,
            py::arg("enable_gyroscopic_forces") =
                ArticulationConfig{}.enableGyroscopicForces,
            py::arg("contact_offset") = ArticulationConfig{}.contactOffset,
            py::arg("rest_offset") = ArticulationConfig{}.restOffset,
            py::arg("material_overrides") =
                ArticulationConfig{}.materialOverrides,
            py::arg("enable_ccd") = ArticulationConfig{}.enableCCD,
            "Create articulation configuration from keyword arguments.")
        .def_static("fixed_base", &ArticulationConfig::fixedBase,
                    "Create configuration for a fixed-base articulation.")
        .def_static("free_base", &ArticulationConfig::freeBase,
                    "Create configuration for a free-base articulation.")
        .def_readwrite("fix_base", &ArticulationConfig::fixBase,
                       "Whether the root body is fixed.")
        .def_readwrite("disable_self_collision",
                       &ArticulationConfig::disableSelfCollision,
                       "Disable self collision between articulation links.")
        .def_readwrite(
            "use_aggregate", &ArticulationConfig::useAggregate,
            "Group articulation links into one PhysX broadphase aggregate.")
        .def_property(
            "solver_iterations",
            [](const ArticulationConfig& c) {
                return c.solverPositionIterations;
            },
            [](ArticulationConfig& c, int value) {
                c.solverPositionIterations = value;
            },
            "Compatibility alias for solver_position_iteration_count.")
        .def_readwrite("solver_position_iteration_count",
                       &ArticulationConfig::solverPositionIterations,
                       "Position solver iteration count.")
        .def_readwrite("solver_velocity_iteration_count",
                       &ArticulationConfig::solverVelocityIterations,
                       "Velocity solver iteration count.")
        .def_readwrite("collision_group", &ArticulationConfig::collisionGroup,
                       "Collision group bit used for created actors.")
        .def_readwrite("root_linear_damping",
                       &ArticulationConfig::rootLinearDamping,
                       "Linear damping for the root link.")
        .def_readwrite("root_angular_damping",
                       &ArticulationConfig::rootAngularDamping,
                       "Angular damping for the root link.")
        .def_readwrite("link_linear_damping",
                       &ArticulationConfig::linkLinearDamping,
                       "Linear damping for child links.")
        .def_readwrite("link_angular_damping",
                       &ArticulationConfig::linkAngularDamping,
                       "Angular damping for child links.")
        .def_readwrite("max_angular_velocity",
                       &ArticulationConfig::maxAngularVelocity,
                       "Maximum angular velocity for links.")
        .def_readwrite("max_depenetration_velocity",
                       &ArticulationConfig::maxDepenetrationVelocity,
                       "Maximum depenetration velocity for links.")
        .def_readwrite("sleep_threshold", &ArticulationConfig::sleepThreshold,
                       "Articulation sleep threshold.")
        .def_readwrite("stabilization_threshold",
                       &ArticulationConfig::stabilizationThreshold,
                       "Articulation stabilization threshold.")
        .def_readwrite("enable_gyroscopic_forces",
                       &ArticulationConfig::enableGyroscopicForces,
                       "Enable gyroscopic forces on articulation links.")
        .def_readwrite("contact_offset", &ArticulationConfig::contactOffset,
                       "PhysX contact offset.")
        .def_readwrite("rest_offset", &ArticulationConfig::restOffset,
                       "PhysX rest offset.")
        .def_readwrite("material_overrides",
                       &ArticulationConfig::materialOverrides,
                       "Build-time collision material overrides.")
        .def(
            "add_material_override",
            [](ArticulationConfig& self,
               const CollisionMaterialOverride& entry) -> ArticulationConfig& {
                self.materialOverrides.push_back(entry);
                return self;
            },
            py::arg("override"), py::return_value_policy::reference_internal,
            "Append a build-time collision material override. Later overrides "
            "win.")
        .def(
            "clear_material_overrides",
            [](ArticulationConfig& self) -> ArticulationConfig& {
                self.materialOverrides.clear();
                return self;
            },
            py::return_value_policy::reference_internal,
            "Remove all collision material overrides.")
        .def_readwrite("enable_ccd", &ArticulationConfig::enableCCD,
                       "Enable continuous collision detection.")
        .def("__repr__", [](const ArticulationConfig& config) {
            return py::str(
                       "ArticulationConfig(fix_base={!r}, "
                       "disable_self_collision={!r}, use_aggregate={!r}, "
                       "solver_position_iteration_count={!r}, "
                       "solver_velocity_iteration_count={!r}, "
                       "collision_group={!r}, root_linear_damping={:g}, "
                       "root_angular_damping={:g}, link_linear_damping={:g}, "
                       "link_angular_damping={:g}, "
                       "max_angular_velocity={:g}, "
                       "max_depenetration_velocity={:g}, "
                       "sleep_threshold={:g}, "
                       "stabilization_threshold={:g}, "
                       "enable_gyroscopic_forces={!r}, contact_offset={:g}, "
                       "rest_offset={:g}, material_overrides={!r}, "
                       "enable_ccd={!r})")
                .attr("format")(
                    config.fixBase, config.disableSelfCollision,
                    config.useAggregate, config.solverPositionIterations,
                    config.solverVelocityIterations, config.collisionGroup,
                    config.rootLinearDamping, config.rootAngularDamping,
                    config.linkLinearDamping, config.linkAngularDamping,
                    config.maxAngularVelocity, config.maxDepenetrationVelocity,
                    config.sleepThreshold, config.stabilizationThreshold,
                    config.enableGyroscopicForces, config.contactOffset,
                    config.restOffset, config.materialOverrides,
                    config.enableCCD);
        });

    py::class_<ArticulationTemplate, std::shared_ptr<ArticulationTemplate>>(
        physics, "ArticulationTemplate",
        "Immutable articulation metadata shared by many PhysX instances.")
        .def_static(
            "create",
            [](const Asset::ArticulationDesc& data, const ArticulationConfig& cfg) {
                return ArticulationTemplate::create(data, cfg);
            },
            py::arg("data"), py::arg("config") = ArticulationConfig{},
            "Precompute shared skeleton, rest transforms, collision metadata, "
            "and DOF metadata.")
        .def("num_links", &ArticulationTemplate::numLinks)
        .def("num_dofs", &ArticulationTemplate::numDofs)
        .def_property_readonly("source_data", &ArticulationTemplate::sourceData,
                               py::return_value_policy::reference_internal,
                               "Original source description shared by template instances.")
        .def_property_readonly("body_names", &ArticulationTemplate::bodyNames)
        .def_property_readonly("source_frames", &ArticulationTemplate::sourceFrames)
        .def_property_readonly("fixed_frames", &ArticulationTemplate::fixedFrames)
        .def_property_readonly("body_source_indices", &ArticulationTemplate::bodySourceIndices);

    // Share name resolution between link handles and simulation body indices.
    const auto bodyIndexByName = [](const Articulation& self, const std::string& name) {
        const auto& names = self.bodyNames();
        auto it = std::find(names.begin(), names.end(), name);
        if (it != names.end()) return static_cast<int>(it - names.begin());
        if (const auto metadata = self.articulationTemplate()) {
            for (const auto& frame : metadata->fixedFrames()) {
                if (frame.name == name)
                    throw py::key_error("'" + name + "' is a fixed frame attached to '" +
                        names.at(frame.bodyIndex) +
                        "'. Use world.state.get_frame_pos() or get_frame_quat_xyzw() to query its pose.");
            }
        }
        throw py::key_error("body '" + name + "' not found");
    };

    // Articulation (non-copyable)
    py::class_<Articulation>(physics, "Articulation",
        "PhysX articulation built from an articulation description.")
        .def(py::init<>(), "Create an empty articulation handle.")
        .def_static(
            "build",
            [](PhysicsWorld& physics, const Asset::ArticulationDesc& data,
               const ArticulationConfig& cfg) {
                return Articulation::build(physics, data, cfg);
            },
            py::arg("physics"), py::arg("data"),
            py::arg("config") = ArticulationConfig{}, py::keep_alive<0, 1>(),
            "Build an articulation in a PhysicsWorld from an articulation description.")
        .def_static(
            "build_from_template",
            [](PhysicsWorld& physics,
               std::shared_ptr<ArticulationTemplate> template_,
               const ArticulationConfig& cfg) {
                return Articulation::build(physics, std::move(template_), cfg);
            },
            py::arg("physics"), py::arg("template"),
            py::arg("config") = ArticulationConfig{}, py::keep_alive<0, 1>(),
            "Build one PhysX articulation from shared immutable metadata.")
        .def_property_readonly(
            "template", &Articulation::articulationTemplate,
            "Shared immutable template used to build this instance.")
        .def_property_readonly("body_names", &Articulation::bodyNames,
            "Physical body names in body-state array order.")
        .def_property_readonly("frame_names", [](const Articulation& self) {
            std::vector<std::string> names;
            if (const auto metadata = self.articulationTemplate())
                for (const auto& frame : metadata->fixedFrames()) names.push_back(frame.name);
            return names;
        }, "Named fixed attachments: omitted fixed links, sites, and authored frames.")
        .def("get_body_id", bodyIndexByName, py::arg("name"),
            "Resolve a physical body name, with guidance for fixed-frame names.")
        .def("link", [bodyIndexByName](Articulation& self, const std::string& name) {
            return self.jointBody(bodyIndexByName(self, name));
        }, py::arg("name"), py::keep_alive<0, 1>())
        .def("link", &Articulation::jointBody, py::arg("index"), py::keep_alive<0, 1>())
        .def("num_links", &Articulation::numLinks,
             "Return the number of links.")
        .def(
            "get_link_shape_counts",
            [](const Articulation& self) {
                std::vector<PxU32> counts;
                counts.reserve(self.links().size());
                for (const PxArticulationLink* link : self.links())
                    counts.push_back(link ? link->getNbShapes() : 0);
                return counts;
            },
            "Return the number of collision shapes attached to each link.")
        .def("set_armatures", &Articulation::setArmatures, py::arg("values"),
             "Set per-DOF armature in get_dof_names order.")
        .def("set_armature", [](Articulation& self, float value) {
            if (!std::isfinite(value) || value < 0.f)
                throw py::value_error("armature must be finite and nonnegative");
            for (auto* link : self.links()) {
                if (auto* joint = link->getInboundJoint()) {
                    for (int i = 0; i < PxArticulationAxis::eCOUNT; ++i) {
                        const auto axis = static_cast<PxArticulationAxis::Enum>(i);
                        if (joint->getMotion(axis) != PxArticulationMotion::eLOCKED)
                            joint->setArmature(axis, value);
                    }
                }
            }
        }, py::arg("value"), "Set uniform armature on movable articulation axes.")
        .def("get_local_debug_frames", [](const Articulation& self) {
            py::list frames;
            for (size_t i = 0; i < self.links().size(); ++i) {
                const auto* link = self.links()[i];
                py::dict frame;
                frame["body_index"] = i;
                const auto pack = [](const PxTransform& pose) {
                    return std::vector<float>{pose.p.x, pose.p.y, pose.p.z,
                        pose.q.x, pose.q.y, pose.q.z, pose.q.w};
                };
                frame["com"] = pack(link->getCMassLocalPose());
                if (const auto* joint = link->getInboundJoint())
                    frame["joint"] = pack(joint->getChildPose());
                frames.append(frame);
            }
            return frames;
        }, "Return body-local COM and inbound joint frames in public body order.")
        .def("num_dofs", &Articulation::numDofs,
             "Return the number of controllable DOFs.")
        .def("release", &Articulation::release,
             "Release the underlying PhysX articulation.")
        .def(
            "get_root_position",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getRootPositionFlat());
            },
            "Return root position as [x, y, z].")
        .def(
            "get_root_quat_xyzw",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getRootRotationFlat());
            },
            "Return root rotation as XYZW quaternion.")
        .def(
            "get_root_linear_velocity",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getRootLinearVelocityFlat());
            },
            "Return root linear velocity.")
        .def(
            "get_root_angular_velocity",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getRootAngularVelocityFlat());
            },
            "Return root angular velocity.")
        .def(
            "get_link_positions",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getLinkPositionsFlat());
            },
            "Return flat per-link positions.")
        .def(
            "get_link_quats_xyzw",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getLinkRotationsFlat());
            },
            "Return flat per-link XYZW rotations.")
        .def(
            "get_link_linear_velocities",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getLinkLinearVelocitiesFlat());
            },
            "Return flat per-link linear velocities.")
        .def(
            "get_link_angular_velocities",
            [](const Articulation& self) {
                return floatArrayFromVector(
                    self.getLinkAngularVelocitiesFlat());
            },
            "Return flat per-link angular velocities.")
        .def("get_link_indices", &Articulation::getLinkIndices,
             "Return PhysX low-level link indices in visual link order.")
        .def(
            "get_dof_positions",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getDofPositions());
            },
            "Return DOF positions.")
        .def(
            "get_dof_velocities",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getDofVelocities());
            },
            "Return DOF velocities.")
        .def(
            "get_dof_forces",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getDofForces());
            },
            "Return commanded DOF forces; these are not measured joint forces.")
        .def("get_link_incoming_joint_forces", [](const Articulation& self) {
            auto result = floatArrayFromVector(self.getLinkIncomingJointForces());
            result.resize({static_cast<py::ssize_t>(self.numLinks()), py::ssize_t(6)});
            return result;
        }, "Return parent-to-child joint-frame wrenches [force xyz, torque xyz] in logical link order, shape (B,6); root is zero. CPU scenes only.")
        .def("_joint_wrench_rotation", [](const Articulation& self, int link) {
            const auto* joint = self.links().at(link)->getInboundJoint();
            if (!joint)
                throw py::value_error("the root has no incoming joint");
            const auto q = joint->getChildPose().q;
            return std::array<float, 4>{q.x, q.y, q.z, q.w};
        })
        .def_static("_read_joint_wrenches", [](py::tuple actors, int link, py::array_t<float, py::array::c_style> out) {
            if (out.size() != 6 * py::ssize_t(actors.size()))
                throw py::value_error("expected six wrench components per articulation");
            float* dest = out.mutable_data();
            for (auto actor : actors) {
                actor.cast<Articulation&>().copyLinkIncomingJointForces(dest, link, 1);
                dest += 6;
            }
        }, py::arg("actors"), py::arg("link"), py::arg("out").noconvert())
        .def("get_dof_projected_joint_forces", [](const Articulation& self) {
            return floatArrayFromVector(self.getDofProjectedJointForces());
        }, "Return solver joint forces (N) / torques (Nm) along logical DOFs after a completed CPU step.")
        .def("get_dof_joint_force_indices", &Articulation::getDofJointForceIndices,
             "Return logical DOF indices into flattened PhysX link wrenches [force xyz, torque xyz].")
        .def("get_dof_names", &Articulation::getDofNames, "Return DOF names.")
        .def("get_dof_gpu_indices", &Articulation::getDofGpuIndices,
             "Return logical DOF -> PhysX low-level GPU DOF indices.")
        .def(
            "get_dof_limits",
            [](const Articulation& self) {
                return floatArrayFromVec2Vector(self.getDofLimits());
            },
            "Return DOF lower/upper limits.")
        .def(
            "get_dof_effort_limits",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getDofEffortLimits());
            },
            "Return imported DOF effort limits.")
        .def(
            "get_link_masses",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getLinkMasses());
            },
            "Return per-link masses.")
        .def("get_link_mass_space_inertias", [](const Articulation& self) {
            auto result = floatArrayFromVector(self.getLinkMassSpaceInertiasFlat());
            result.resize({py::ssize_t(self.numLinks()), py::ssize_t(3)});
            return result;
        }, "Return principal inertia in kg*m^2, shape (B, 3).")
        .def("get_link_local_com_poses", [](const Articulation& self) {
            auto result = floatArrayFromVector(self.getLinkLocalCOMPosesFlat());
            result.resize({py::ssize_t(self.numLinks()), py::ssize_t(7)});
            return result;
        }, "Return link-local [position xyz, rotation xyzw], shape (B, 7).")
        .def("set_link_masses",
             [](Articulation& self, const std::vector<int>& indices, const FloatArray& masses) {
                 self.setLinkMasses(indices, floatVectorArray(masses, "masses"));
             }, py::arg("link_indices"), py::arg("masses"),
             "Set selected masses in kg; inertia is unchanged. Does not wake the articulation.")
        .def("set_link_mass_space_inertias",
             [](Articulation& self, const std::vector<int>& indices, const FloatArray& values) {
                 const auto info = values.request();
                 if (info.ndim != 2 || info.shape[1] != 3 ||
                     info.shape[0] != static_cast<py::ssize_t>(indices.size()))
                     throw py::value_error("inertias must have shape (selected_links, 3)");
                 const auto* data = static_cast<const float*>(info.ptr);
                 self.setLinkMassSpaceInertias(indices, {data, data + info.size});
             }, py::arg("link_indices"), py::arg("inertias"))
        .def("set_link_local_com_poses",
             [](Articulation& self, const std::vector<int>& indices, const FloatArray& values) {
                 const auto info = values.request();
                 if (info.ndim != 2 || info.shape[1] != 7 ||
                     info.shape[0] != static_cast<py::ssize_t>(indices.size()))
                     throw py::value_error("poses must have shape (selected_links, 7)");
                 const auto* data = static_cast<const float*>(info.ptr);
                 self.setLinkLocalCOMPoses(indices, {data, data + info.size});
             }, py::arg("link_indices"), py::arg("poses"))
        .def("calc_mass", &Articulation::calcMass,
             "Return total articulation mass.")
        .def(
            "set_drive_targets",
            [](Articulation& self, const FloatArray& targets, float kp,
               float kd) {
                self.setDriveTargets(floatVectorArray(targets, "targets"), kp,
                                     kd);
            },
            py::arg("targets"), py::arg("kp"), py::arg("kd"),
            "Set position drive targets with uniform PD gains.")
        .def("set_drive_targets",
             static_cast<void (Articulation::*)(const std::vector<float>&,
                                                float, float)>(
                 &Articulation::setDriveTargets),
             py::arg("targets"), py::arg("kp"), py::arg("kd"))
        .def(
            "set_drive_targets",
            [](Articulation& self, const FloatArray& targets) {
                self.setDriveTargets(floatVectorArray(targets, "targets"));
            },
            py::arg("targets"), "Set position drive targets.")
        .def("set_drive_targets",
             static_cast<void (Articulation::*)(const std::vector<float>&)>(
                 &Articulation::setDriveTargets),
             py::arg("targets"))
        .def(
            "set_drive_velocity_targets",
            [](Articulation& self, const FloatArray& targets) {
                self.setDriveVelocityTargets(
                    floatVectorArray(targets, "targets"));
            },
            py::arg("targets"), "Set velocity drive targets.")
        .def("set_drive_velocity_targets",
             &Articulation::setDriveVelocityTargets, py::arg("targets"),
             "Set velocity drive targets.")
        .def(
            "set_kps",
            [](Articulation& self, const FloatArray& kps) {
                self.setKPs(floatVectorArray(kps, "kps"));
            },
            py::arg("kps"), "Set per-DOF proportional gains.")
        .def("set_kps", &Articulation::setKPs, py::arg("kps"),
             "Set per-DOF proportional gains.")
        .def(
            "set_kds",
            [](Articulation& self, const FloatArray& kds) {
                self.setKDs(floatVectorArray(kds, "kds"));
            },
            py::arg("kds"), "Set per-DOF derivative gains.")
        .def("set_kds", &Articulation::setKDs, py::arg("kds"),
             "Set per-DOF derivative gains.")
        .def(
            "set_effort_limits",
            [](Articulation& self, const FloatArray& effortLimits) {
                self.setEffortLimits(
                    floatVectorArray(effortLimits, "effort_limits"));
            },
            py::arg("effort_limits"), "Set per-DOF effort limits.")
        .def("set_effort_limits", &Articulation::setEffortLimits,
             py::arg("effort_limits"), "Set per-DOF effort limits.")
        .def(
            "set_velocity_limits",
            [](Articulation& self, float limit) {
                self.setVelocityLimits(std::vector<float>(self.numDofs(), limit));
            },
            py::arg("velocity_limits"), "Set one speed limit for all joint DOFs.")
        .def(
            "set_velocity_limits",
            [](Articulation& self, const FloatArray& limits) {
                self.setVelocityLimits(floatVectorArray(limits, "velocity_limits"));
            },
            py::arg("velocity_limits"), "Set per-DOF speed limits in rad/s or m/s.")
        .def("set_velocity_limits", &Articulation::setVelocityLimits,
             py::arg("velocity_limits"), "Set per-DOF speed limits in rad/s or m/s.")
        .def(
            "set_joint_forces",
            [](Articulation& self, const FloatArray& forces) {
                self.setJointForces(floatVectorArray(forces, "forces"));
            },
            py::arg("forces"), "Apply per-DOF joint forces.")
        .def("set_joint_forces", &Articulation::setJointForces,
             py::arg("forces"), "Apply per-DOF joint forces.")
        .def("get_collision_materials", &Articulation::getCollisionMaterials,
             "Return independent material descriptions indexed by link, then shape.")
        .def("_collision_shape_layout", [](const Articulation& self) {
            return collisionShapeLayoutToPy(self.getCollisionShapes());
        })
        .def("set_collision_material", &Articulation::setCollisionMaterial,
             py::arg("physics"), py::arg("material"),
             "Replace all collision shape materials on this articulation at "
             "runtime. Returns the number of updated shapes.")
        .def("set_collision_material_overrides",
             &Articulation::setCollisionMaterialOverrides, py::arg("physics"),
             py::arg("material_overrides"),
             "Apply named/indexed collision material overrides at runtime. "
             "Unmatched shapes are unchanged. Returns the number of updated shapes.")
        .def(
            "add_link_force",
            [](Articulation& self, int linkIndex, const FloatArray& force) {
                auto f = vec3ArrayView(force, "force");
                if (f.count != 1)
                    throw py::value_error("add_link_force expects force[3]");
                self.addLinkForce(linkIndex,
                                  PxVec3(f.data[0], f.data[1], f.data[2]));
            },
            py::arg("link_index"), py::arg("force"),
            "Apply a world-space force to a link.")
        .def(
            "add_link_force",
            [](Articulation& self, int linkIndex,
               const std::vector<float>& force) {
                if (force.size() != 3) {
                    throw std::runtime_error("add_link_force expects force[3]");
                }
                self.addLinkForce(linkIndex,
                                  PxVec3(force[0], force[1], force[2]));
            },
            py::arg("link_index"), py::arg("force"),
            "Apply a world-space force to a link.")
        .def(
            "add_link_force_at_position",
            [](Articulation& self, int linkIndex, const FloatArray& force,
               const FloatArray& position) {
                auto f = vec3ArrayView(force, "force");
                auto p = vec3ArrayView(position, "position");
                if (f.count != 1 || p.count != 1) {
                    throw py::value_error(
                        "add_link_force_at_position expects force[3] and "
                        "position[3]");
                }
                self.addLinkForceAtPosition(
                    linkIndex, PxVec3(f.data[0], f.data[1], f.data[2]),
                    PxVec3(p.data[0], p.data[1], p.data[2]));
            },
            py::arg("link_index"), py::arg("force"), py::arg("position"),
            "Apply a force to a link at a world-space position.")
        .def(
            "add_link_force_at_position",
            [](Articulation& self, int linkIndex,
               const std::vector<float>& force,
               const std::vector<float>& position) {
                if (force.size() != 3 || position.size() != 3) {
                    throw std::runtime_error(
                        "add_link_force_at_position expects force[3] and "
                        "position[3]");
                }
                self.addLinkForceAtPosition(
                    linkIndex, PxVec3(force[0], force[1], force[2]),
                    PxVec3(position[0], position[1], position[2]));
            },
            py::arg("link_index"), py::arg("force"), py::arg("position"),
            "Apply a force to a link at a world-space position.")
        .def("get_kps", &Articulation::getKPs,
             "Return per-DOF proportional gains.")
        .def("get_kds", &Articulation::getKDs,
             "Return per-DOF derivative gains.")
        .def(
            "get_effort_limits",
            [](const Articulation& self) {
                return floatArrayFromVector(self.getEffortLimits());
            },
            "Return current per-DOF effort limits.")
        .def(
            "reset_root",
            [](Articulation& self, const glm::vec3& pos, const glm::quat& rot) {
                self.resetRoot(PxTransform(PxVec3(pos.x, pos.y, pos.z),
                                           PxQuat(rot.x, rot.y, rot.z, rot.w)));
            },
            py::arg("pos") = glm::vec3(0.f),
            py::arg("quat_xyzw").noconvert() = glm::quat(1.f, 0.f, 0.f, 0.f),
            "Reset the root world pose using a Quat object.")
        .def(
            "reset_root",
            [](Articulation& self, const glm::vec3& pos,
               const FloatArray& quat_xyzw) {
                auto q = vec4ArrayView(quat_xyzw, "quat_xyzw");
                if (q.count != 1)
                    throw py::value_error("quat_xyzw expected shape [4]");
                self.resetRoot(PxTransform(PxVec3(pos.x, pos.y, pos.z),
                    PxQuat(q.data[0], q.data[1], q.data[2], q.data[3])));
            },
            py::arg("pos") = glm::vec3(0.f),
            py::arg("quat_xyzw") = py::make_tuple(0.f, 0.f, 0.f, 1.f),
            "Reset the root world pose using an XYZW quaternion.")
        .def(
            "set_root_state",
            [](Articulation& self, const FloatArray& pos,
               const FloatArray& quat_xyzw, const FloatArray& linear_velocity,
               const FloatArray& angular_velocity) {
                auto p = vec3ArrayView(pos, "pos");
                auto q = vec4ArrayView(quat_xyzw, "quat_xyzw");
                auto lv = vec3ArrayView(linear_velocity, "linear_velocity");
                auto av = vec3ArrayView(angular_velocity, "angular_velocity");
                if (p.count != 1 || q.count != 1 || lv.count != 1 ||
                    av.count != 1) {
                    throw py::value_error(
                        "set_root_state expects single pos[3], quat_xyzw[4], "
                        "linear_velocity[3], angular_velocity[3]");
                }
                self.setRootState(
                    PxTransform(
                        PxVec3(p.data[0], p.data[1], p.data[2]),
                        PxQuat(q.data[0], q.data[1], q.data[2], q.data[3])),
                    PxVec3(lv.data[0], lv.data[1], lv.data[2]),
                    PxVec3(av.data[0], av.data[1], av.data[2]));
            },
            py::arg("pos"), py::arg("quat_xyzw"), py::arg("linear_velocity"),
            py::arg("angular_velocity"),
            "Set root pose and velocities from numpy arrays.")
        .def(
            "set_root_state",
            [](Articulation& self, const std::vector<float>& pos,
               const std::vector<float>& quat_xyzw,
               const std::vector<float>& linear_velocity,
               const std::vector<float>& angular_velocity) {
                if (pos.size() != 3 || quat_xyzw.size() != 4 ||
                    linear_velocity.size() != 3 ||
                    angular_velocity.size() != 3) {
                    throw std::runtime_error(
                        "set_root_state expects pos[3], quat_xyzw[4], "
                        "linear_velocity[3], angular_velocity[3]");
                }

                self.setRootState(PxTransform(PxVec3(pos[0], pos[1], pos[2]),
                                              PxQuat(quat_xyzw[0], quat_xyzw[1],
                                                     quat_xyzw[2], quat_xyzw[3])),
                                  PxVec3(linear_velocity[0], linear_velocity[1],
                                         linear_velocity[2]),
                                  PxVec3(angular_velocity[0],
                                         angular_velocity[1],
                                         angular_velocity[2]));
            },
            py::arg("pos"), py::arg("quat_xyzw"),
            py::arg("linear_velocity") = std::vector<float>{0.f, 0.f, 0.f},
            py::arg("angular_velocity") = std::vector<float>{0.f, 0.f, 0.f},
            "Set root pose and velocities from Python sequences.")
        .def(
            "set_root_velocity",
            [](Articulation& self, const FloatArray& linear_velocity,
               const FloatArray& angular_velocity) {
                auto lv = vec3ArrayView(linear_velocity, "linear_velocity");
                auto av = vec3ArrayView(angular_velocity, "angular_velocity");
                if (lv.count != 1 || av.count != 1)
                    throw py::value_error("root velocities must have shape [3]");
                self.setRootVelocity(PxVec3(lv.data[0], lv.data[1], lv.data[2]),
                                     PxVec3(av.data[0], av.data[1], av.data[2]));
            },
            py::arg("linear_velocity"), py::arg("angular_velocity"))
        .def(
            "set_dof_state",
            [](Articulation& self, const FloatArray& positions,
               const FloatArray& velocities) {
                self.setDofState(floatVectorArray(positions, "positions"),
                                 floatVectorArray(velocities, "velocities"));
            },
            py::arg("positions"), py::arg("velocities"),
            "Set DOF positions and velocities from numpy arrays.")
        .def("set_dof_state", &Articulation::setDofState, py::arg("positions"),
             py::arg("velocities"), "Set DOF positions and velocities.")
        // joints: dict[int, list[JointDesc]]
        .def(
            "joints",
            [](const Articulation& self) {
                py::dict result;
                for (const auto& [idx, jvec] : self.joints())
                    result[py::int_(idx)] = jvec;
                return result;
            },
            "Return imported joint metadata keyed by body index.");

#endif
}
