# prompt2music on NixOS

The flake packages the light CLI/MCP layer. Torch-based model backends live in
per-backend venvs under `$XDG_DATA_HOME`, and weights live under
`~/.local/share/ai-media/models/music`. Nothing writes to the Nix store, and
nothing requires disabling NixOS security features.

## What has been verified

On nixpkgs `nixos-unstable` (26.11pre, Python 3.14, MCP SDK 1.29):

* `nix-build` of `nix/package.nix` succeeds and its check phase runs the test
  suite (337 passed; GPU/network tests deselected; torch contract tests skipped
  because nixpkgs torch is not in the closure).
* The built `prompt2music`, `aimusic`, `prompt2music-mcp`, `aimusic-mcp` and
  `ai-media music` run. A background job runs through the detached daemon, and
  a real MCP client session lists all 30 tools.
* `nix/home-manager.nix` and `nix/module.nix` evaluate through the nixpkgs
  module system (stubbed host options). They produce the expected TOML, systemd
  `ExecStart`, MCP JSON and session variables.

Not yet verified: a full `home-manager switch` on the workstation, and building
CUDA backend venvs on NixOS (needs the GPU machine).

## Flake

This repository tracks `flake.lock`, including the interdependent nixpkgs,
flake-utils and systems inputs. From a checkout, use a lock-preserving build:

```bash
nix flake metadata --no-update-lock-file .
nix build --no-update-lock-file --no-link .#ai-media-cli
```

Add `--offline` to both commands when the exact locked inputs and build
dependencies are already available in the local store/cache. An offline
failure on a fresh machine is not an instruction to update the lock. Input
updates are deliberate: review `flake.lock` changes and rerun the package
checks before committing them. This locks the lightweight Nix CLI/MCP
package, not separately installed model weights or backend Python venvs.

```nix
{
  inputs.ai-media-cli.url = "github:r3dg0d/ai-media-cli";

  outputs = { nixpkgs, home-manager, ai-media-cli, ... }: {
    homeConfigurations.vincent = home-manager.lib.homeManagerConfiguration {
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
      modules = [
        ai-media-cli.homeManagerModules.default
        {
          programs.prompt2music = {
            enable = true;
            daemon.enable = true;             # systemd --user job daemon
            settings = {                      # optional; makes the config read-only
              general.default_model = "ace-step-1.5";
              hardware.vram_limit_gb = 20;
              mcp.allowed_input_dirs = [ "~/Music" ];
            };
          };
        }
      ];
    };
  };
}
```

Try it without installing:

```bash
nix run github:r3dg0d/ai-media-cli#prompt2music -- doctor
nix run github:r3dg0d/ai-media-cli#prompt2music-mcp -- --help
nix develop github:r3dg0d/ai-media-cli      # dev shell with ffmpeg + uv
```

### Home Manager options

| Option | Default | Purpose |
| ------ | ------- | ------- |
| `programs.prompt2music.enable` | false | installs the package, ffmpeg, uv, git |
| `.package` | flake package | |
| `.settings` | `{}` | TOML written to `~/.config/ai-media/prompt2music.toml`; when set, the file is read-only and `prompt2music config set` explains where to change it |
| `.backendPython` | `pkgs.python312` | base interpreter for `backends install` (exported as `PROMPT2MUSIC_ENV_PYTHON`) |
| `.extraLibraries` | `[]` | extra libs for wheels in backend venvs |
| `.daemon.enable` | false | `systemd.user.services.prompt2music` running `prompt2music daemon run --idle-exit 0` |
| `.mcp.writeClientConfig` | true | writes `~/.config/ai-media/prompt2music-mcp.json` with the absolute server path |

The NixOS module (`nixosModules.default`) installs the package system-wide and
can enable the same user service for every user.

## CUDA and backend venvs

PyPI CUDA wheels (torch etc.) expect FHS libraries. The modules export
`AI_MEDIA_EXTRA_LD_PATH` (libstdc++ and zlib from nixpkgs). Workers prepend
`/run/opengl-driver/lib` (the NVIDIA driver) plus that path to
`LD_LIBRARY_PATH`, exactly like the existing `install_*_wrapper.sh` scripts in
this repo. Then:

```bash
prompt2music backends install ace-step --yes   # uv sync of upstream's lockfile
prompt2music doctor                            # PyTorch: CUDA enabled?
```

If `uv` downloads its own CPython and that interpreter cannot run on your
system, keep the default `backendPython` (a Nix-built Python passed as
`--python`), or enable `programs.nix-ld` yourself. prompt2music never turns it
on for you.

## Without flakes

`scripts/install_music_wrappers.sh` creates an XDG venv
(`~/.local/share/ai-media/envs/music-cli`) with this repo installed and
writes `~/.local/bin/{prompt2music,aimusic,prompt2music-mcp,aimusic-mcp}` with
the NixOS driver path, mirroring the Qwen/SCAIL wrappers.
