# ke.material

Python-friendly surface material authoring and renderer material presets.

## API overview

```{eval-rst}
.. currentmodule:: kangengine.material

.. autosummary::
   :nosignatures:

   Material
   ColorMaterial
   PhongMaterial
   PBRMaterial
```

```{eval-rst}
.. currentmodule:: kangengine.material

.. autoclass:: Material

.. autoclass:: ColorMaterial

.. autoclass:: PhongMaterial

.. autoclass:: PBRMaterial

.. autoclass:: PhongMaterialType

.. autoclass:: PBRMaterialType
```

## Vertex color style

```{eval-rst}
.. autoclass:: kangengine.material.ColorStyle
   :no-members:
```

## Native material access

```{eval-rst}
.. autoclass:: kangengine.material.NativeColorMaterial
   :no-members:

.. autoclass:: kangengine.material.NativeMaterial
   :no-members:

.. autoclass:: kangengine.material.NativePBRMaterial
   :no-members:

.. autoclass:: kangengine.material.NativePhongMaterial
   :no-members:

.. autofunction:: kangengine.material.unwrap_native

.. automethod:: kangengine.material.NativeColorMaterial.set_base_color_texture

.. automethod:: kangengine.material.NativeColorMaterial.set_normal_texture

.. automethod:: kangengine.material.NativeColorMaterial.set_style

.. automethod:: kangengine.material.NativeMaterial.clone

.. automethod:: kangengine.material.NativeMaterial.set_unlit

.. automethod:: kangengine.material.NativePBRMaterial.load_from_preset

.. automethod:: kangengine.material.NativePBRMaterial.set_ao_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_base_color

.. automethod:: kangengine.material.NativePBRMaterial.set_base_color_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_emissive_color

.. automethod:: kangengine.material.NativePBRMaterial.set_emissive_strength

.. automethod:: kangengine.material.NativePBRMaterial.set_emissive_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_metallic

.. automethod:: kangengine.material.NativePBRMaterial.set_metallic_roughness_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_metallic_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_normal_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_opacity_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_orm_texture

.. automethod:: kangengine.material.NativePBRMaterial.set_roughness

.. automethod:: kangengine.material.NativePBRMaterial.set_roughness_texture

.. automethod:: kangengine.material.NativePhongMaterial.load_from_preset

.. automethod:: kangengine.material.NativePhongMaterial.set_alpha_map

.. automethod:: kangengine.material.NativePhongMaterial.set_ambient

.. automethod:: kangengine.material.NativePhongMaterial.set_diffuse

.. automethod:: kangengine.material.NativePhongMaterial.set_diffuse_map

.. automethod:: kangengine.material.NativePhongMaterial.set_normal_map

.. automethod:: kangengine.material.NativePhongMaterial.set_shininess

.. automethod:: kangengine.material.NativePhongMaterial.set_specular

.. automethod:: kangengine.material.NativePhongMaterial.set_specular_map
```
