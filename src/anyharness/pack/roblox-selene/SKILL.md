---
name: roblox-selene
description: Lint Luau with Selene and the Roblox standard library before handing code back.
---

# Selene

Put this `selene.toml` at the repo root:

```toml
std = "roblox"
```

Run `selene src`. The Roblox globals (`game`, `script`, `workspace`, and the engine API) come from that std. A new ModuleScript should start with `--!strict`.

Selene catches unused locals, shadowed names, and wrong standard-library calls. It does not typecheck. If a lint is a real false positive, leave the line and say why, instead of turning the lint off for the whole project.

If the `selene` binary is not installed, say so. Do not pretend the code was linted.
