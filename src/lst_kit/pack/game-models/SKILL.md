---
name: game-models
description: Budget triangles, collisions, and Blender FBX imports for Roblox props and characters.
---

# 3D models

Aim under 10k triangles for a character and under 2k for a prop you will clone often. Those are practical budgets, not engine limits.

In Blender, apply scale and rotation before export. Export FBX. Check the MeshPart Size in Studio once, before you duplicate it. If the import is huge or tiny, fix the scale in the source file.

Collisions:

- Box or Hull for almost every prop
- Precise collision only for a large mesh the player walks on
- CanCollide off for debris and flat VFX cards
- Anchor parts that never move

Share one material and one texture where you can. DoubleSided is for flat cards such as leaves or cloth, not for closed meshes.

Keep gameplay off the pretty mesh when you can. A coin or a projectile can be an invisible Part around the mesh, so the look and the hit volume stay separate.
