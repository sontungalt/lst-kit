---
name: roblox-lune
description: Write Lune scripts, Luau outside Studio, to build a Rojo place or generate source files.
---

# Lune scripts

Lune runs Luau on your machine. Put a script in `scripts/` and run `lune run scripts/build.luau`.

Builtins are required. They are not globals.

```luau
local fs = require("@lune/fs")
local process = require("@lune/process")

local result = process.exec("rojo", { "build", "-o", "build.rbxlx" })
if not result.ok then
	print(result.stderr)
	process.exit(result.code)
end

local source = "--!strict\nlocal Shared = {}\nreturn Shared\n"
fs.writeFile("src/shared/Generated.luau", source)
```

`process.exec` waits. It returns `ok`, `code`, `stdout`, and `stderr`. Pass arguments as a list, not one shell string.

`fs.readFile`, `fs.writeFile`, and `fs.readDir` use paths from the working directory. Do not shell out to `rm`. Writing a file replaces its contents. Deleting a file is a separate step and needs a human yes.
