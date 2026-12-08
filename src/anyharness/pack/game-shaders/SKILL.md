---
name: game-shaders
description: Shade a Roblox surface with materials, and recognize when a custom shader is not available.
---

# Shaders

A Roblox experience does not compile a fragment shader. Do not add a `.glsl` file and tell anyone to drop it in `src/`.

Studio actually runs these:

- SurfaceAppearance on a MeshPart: ColorMap, NormalMap, MetalnessMap, RoughnessMap
- MaterialVariant when many parts share one material
- Lighting.Technology set to Future, plus Atmosphere, for the PBR lighting model
- Highlight for a selection outline. A Highlight is not a material

Texture maps should tile cleanly, and the normal map has to match the UVs you exported.

Engines that do compile shaders can start with a tint. This sketch is not Roblox and not a full shader file:

```glsl
void main() {
    vec4 tex = texture(base, uv);
    fragColor = vec4(tex.rgb * tint, tex.a);
}
```

Put that tint on the right mesh before adding lighting.
