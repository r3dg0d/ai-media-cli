# AI Media Images for iNiR (opt-in)

The widget is a compact launcher card with a rounded glass panel, styled to fit
iNiR's updater. Install or expose the checkout's AI Media CLI separately:
`ai-media image generate --help` should work in the same environment as iNiR.
You also need a trusted local `sd-cli` and a compatible local model checkpoint;
see [local-image.md](local-image.md) for details.

1. Copy the **contents** of `widgets/quickshell/widget/` into
   `${XDG_CONFIG_HOME:-$HOME/.config}/inir/widgets/ai-media-images/`, or map that
   source directory to the same destination in Home Manager. The Nix package
   also ships the identical bundle at
   `${pkgs.ai-media-cli}/share/ai-media-cli/widgets/ai-media`; in Home Manager,
   use that directory as the source for `inir/widgets/ai-media-images`. Building
   or installing the package does not enable the widget or install a model.
2. Add **AI Media Images** from the custom widgets picker. Its manifest covers
   the background, Iris desktop island, ii sidebars, and waffle.
3. Enter a prompt, absolute model path and new absolute PNG destination. Select
   a single device listed by your runner. Defaults are 512×512, 20 steps,
   guidance 7, Euler. For a compatible SDXL Turbo checkpoint, consider four steps,
   guidance 1 and Euler ancestral (`euler_a`).
4. Click **Generate PNG** to start one local job. **Cancel generation** sends
   SIGINT to the owning CLI and waits for its exit. Closing the panel does not
   cancel a job; reopen the card to check it. Success displays the saved path
   and a local preview. Existing outputs are not overwritten by the CLI.

Optional variables in the iNiR process environment:

| Variable | Value |
| --- | --- |
| `AI_MEDIA_IMAGE_MODEL` | Absolute model path to prefill |
| `AI_MEDIA_IMAGE_DEVICE` | Device to prefill |
| `AI_MEDIA_SD_RUNNER` | Trusted runner executable or an explicit local wrapper path; defaults to `sd-cli` |
| `AI_MEDIA_WIDGET_CLI` | Trusted CLI executable path if `ai-media` is not in iNiR's PATH |

The widget launches only when requested, uses a direct argument list, and
shows no invented progress percentage. Prompts are not stored by the widget,
but a local process observer may be able to see them as command-line
arguments while a job runs. The card does not download anything, start a model
server, use a cloud API, or provide controls for other media backends. Remove
the widget directory to uninstall it without changing AI Media itself.

## Offline smoke test

From the checkout, run `bash widgets/quickshell/smoke.sh` with Quickshell,
a project Python environment containing Pillow and the CLI dependencies, and
GNU `timeout`. Set `AI_MEDIA_SMOKE_PYTHON` if that Python is not your default.
The test uses temporary folders and an offscreen Qt platform. It checks literal
prompt arguments, success and invalid JSON, the real CLI's missing-model error,
a validated PNG from a fake runner, and SIGINT cancellation with no published
output or surviving fake runner. It never invokes GPU inference. The smoke
harness doesn't provide iNiR's host-only theme and wrapper imports, so the
scanner warns about them; the actual desktop panel is not exercised.
