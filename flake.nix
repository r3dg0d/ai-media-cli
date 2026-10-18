{
  description = "ai-media-cli — local-first AI media tooling (Qwen image, TRELLIS, editvideo, prompt2music)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    let
      overlay = final: _prev: {
        ai-media-cli = final.callPackage ./nix/package.nix { };
      };
    in
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; overlays = [ overlay ]; };
        python = pkgs.python311;
        pythonEnv = python.withPackages (ps: with ps; [
          pip
          rich
          pillow
          pytest
          tomli-w
          tomlkit
          huggingface-hub
          mcp
        ]);
        app = name: {
          type = "app";
          program = "${pkgs.ai-media-cli}/bin/${name}";
        };
      in {
        packages = {
          default = pkgs.ai-media-cli;
          ai-media-cli = pkgs.ai-media-cli;
        };

        apps = {
          default = app "prompt2music";
          prompt2music = app "prompt2music";
          aimusic = app "aimusic";
          prompt2music-mcp = app "prompt2music-mcp";
          ai-media = app "ai-media";
        };

        # `nix flake check` builds the package and runs its pytest suite
        # (GPU/network acceptance tests are deselected by marker).
        checks.ai-media-cli = pkgs.ai-media-cli;

        devShells.default = pkgs.mkShell {
          buildInputs = [
            pythonEnv
            pkgs.ruff
            pkgs.git
            pkgs.chafa
            pkgs.imv
            pkgs.ffmpeg
            pkgs.uv
          ];
          shellHook = ''
            export PYTHONPATH="$PWD/src:$PYTHONPATH"
            # pip/uv CUDA wheels in backend venvs need these on NixOS.
            export AI_MEDIA_EXTRA_LD_PATH="${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}"
            echo "ai-media-cli nix shell — run: pip install -e '.[dev]' && pytest"
          '';
        };
      }) // {
        overlays.default = overlay;
        homeManagerModules.default = import ./nix/home-manager.nix self;
        homeManagerModules.prompt2music = import ./nix/home-manager.nix self;
        nixosModules.default = import ./nix/module.nix self;
        nixosModules.prompt2music = import ./nix/module.nix self;
      };
}
