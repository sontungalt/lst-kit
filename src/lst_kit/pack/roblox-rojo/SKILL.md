---
name: roblox-rojo
description: Create and edit a Rojo 7 project layout and sync it into Roblox Studio.
---

# Rojo project layout

Use Rojo 7. A game repo looks like this:

```
default.project.json
src/
  server/     ServerScriptService
  client/     StarterPlayer.StarterPlayerScripts
  shared/     ReplicatedStorage.Shared
```

`default.project.json`:

```json
{
  "name": "game",
  "tree": {
    "$className": "DataModel",
    "ServerScriptService": {
      "$path": "src/server"
    },
    "ReplicatedStorage": {
      "Shared": {
        "$path": "src/shared"
      }
    },
    "StarterPlayer": {
      "StarterPlayerScripts": {
        "$path": "src/client"
      }
    }
  }
}
```

File names Rojo understands:

- `Something.server.luau` is a Script
- `Something.client.luau` is a LocalScript
- any other `.luau` file is a ModuleScript
- `init.luau` turns the folder into a ModuleScript
- `init.server.luau` and `init.client.luau` do the same for Script and LocalScript
- `name.meta.json` beside an instance can set `"className"`, for example `"Tool"`

Sync while you work: `rojo serve default.project.json`, then connect the Rojo plugin in Studio.

Build a place file without publishing: `rojo build -o game.rbxlx`.

`rojo upload` publishes the place. Do not run it unless a human has approved a publish.
