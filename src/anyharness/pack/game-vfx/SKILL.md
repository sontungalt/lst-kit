---
name: game-vfx
description: Add Roblox pickup, hit, and trail effects with ParticleEmitter, Beam, and Trail.
---

# Game VFX

Roblox effects are instances, not shaders. Use few emitters.

Idle sparkle on a pickup:

- One ParticleEmitter and a soft-circle texture
- Rate about 8
- Lifetime 0.4 to 0.8, Speed 2 to 4
- LightEmission around 0.8, LightInfluence 0, Drag around 2
- Size shrinks toward 0. Transparency ends at 1 so the particle fades instead of popping

A hit or a burst: leave Enabled false and call `emitter:Emit(12)` from Luau. A high Rate left on will hurt phones.

A laser or a tether is a Beam between two Attachments. A swing is a Trail on two Attachments along the blade. Both want a soft texture, not a hard white square.

Store the tuned emitter in ReplicatedStorage. Clone it when the moment happens, parent it, and destroy it after a short delay. Do not stack five emitters to fake one spark.
