pragma Singleton
import QtQuick
import Quickshell
import Quickshell.Io

Singleton {
    id: root

    property bool shown: false
    property var targetScreen: null
    property string phase: "ready"
    property string info: "Ready for a local image."
    property string output: ""
    property int generation: 0
    readonly property bool busy: phase === "starting" || phase === "running" || phase === "cancelling"
    readonly property url preview: output ? "file://" + output.split("/").map(encodeURIComponent).join("/") : ""

    function generate(prompt: string, model: string, device: string, destination: string,
                      steps: int, guidance: real, sampler: string): void {
        if (busy)
            return;
        if (!prompt.trim() || prompt.length > 4096 ||
                !model.startsWith("/") || !destination.startsWith("/") ||
                !destination.toLowerCase().endsWith(".png") || !device.trim()) {
            phase = "error";
            info = "Enter a prompt, a device, and absolute model and PNG paths.";
            return;
        }

        generation += 1;
        output = "";
        phase = "starting";
        info = "Starting local runner…";
        const runner = Quickshell.env("AI_MEDIA_SD_RUNNER") || "sd-cli";
        const cli = Quickshell.env("AI_MEDIA_WIDGET_CLI") || "ai-media";
        // Separate argv entries and -- preserve prompts verbatim, without a shell.
        job.command = [cli, "image", "generate", "--model", model, "--runner", runner,
                       "--device", device.trim(), "--output", destination, "--steps", String(steps),
                       "--guidance", String(guidance), "--sampler", sampler, "--", prompt];
        job.running = true;
        startup.start();
    }

    function cancel(expectedGeneration: int): bool {
        // A confirmation from a previous job must never signal its replacement.
        if (expectedGeneration !== generation || phase !== "running" || !job.running)
            return false;
        phase = "cancelling";
        info = "Waiting for the runner to stop…";
        job.signal(2); // SIGINT: the Python CLI owns process-group cleanup.
        return true;
    }

    Timer {
        id: startup
        interval: 3000
        onTriggered: {
            if (root.phase === "starting") {
                job.running = false;
                root.phase = "error";
                root.info = "Could not start ai-media. Check the CLI path.";
            }
        }
    }

    Process {
        id: job
        stdout: StdioCollector { id: result }
        stderr: StdioCollector { id: diagnostics }
        onStarted: {
            startup.stop();
            root.phase = "running";
            root.info = "Generating locally. No progress percentage is available.";
        }
        onExited: (code, exitStatus) => {
            startup.stop();
            if (root.phase === "cancelling" && code === 130 && exitStatus === 0) {
                root.phase = "cancelled";
                root.info = "Generation stopped.";
                return;
            }
            if (code !== 0 || exitStatus !== 0) {
                root.phase = "error";
                root.info = diagnostics.text.trim().slice(0, 260) || "The local job failed (exit " + code + ").";
                return;
            }
            try {
                const data = JSON.parse(result.text);
                if (typeof data.output !== "string" || !data.output.startsWith("/") ||
                        !data.output.toLowerCase().endsWith(".png"))
                    throw Error("invalid result path");
                root.output = data.output;
                root.phase = "success";
                root.info = "Saved a local PNG.";
            } catch (error) {
                root.phase = "error";
                root.info = "The CLI did not return a valid PNG result.";
            }
        }
    }
}
