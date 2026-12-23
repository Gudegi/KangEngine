#pragma once

// Shared by USD asset loading and editable scene exchange.
#ifdef KANGENGINE_USE_USD
#include "engine/scene/component/articulation_component.hpp"
#include <pxr/usd/usd/prim.h>

namespace KE::Scene::USDReader {

ArticulationJoint readJoint(const pxr::UsdPrim& prim, int rotationAxis = -1);
Asset::CollisionGeomDesc readCollider(const pxr::UsdPrim& prim, bool onBody,
                                      const pxr::UsdPrim& owner = {});

} // namespace KE::Scene::USDReader
#endif
