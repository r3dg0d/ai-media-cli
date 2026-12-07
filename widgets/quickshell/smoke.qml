// Isolated core card/form/CLI acceptance; not an iNiR shell configuration.
import QtQuick
import Quickshell
import "widget"

ShellRoot {
    id: root
    property int step: 0
    readonly property string dir: Quickshell.env("AI_MEDIA_WIDGET_TEST_DIR")
    readonly property string testCase: Quickshell.env("AI_MEDIA_WIDGET_TEST_CASE")

    ImageCard { id: card }
    ImageForm { id: form; width: 480; height: 590 }

    Timer {
        interval: 30
        running: true
        repeat: true
        onTriggered: {
            if (root.step === 0) {
                if (!form || !card || !root.dir) {
                    Qt.exit(1);
                    return;
                }
                root.step = 1;
                const prompt = root.testCase === "fixture" ? "--literal ; $HOME" : "Offline smoke";
                const model = root.testCase === "offline" ? "missing.gguf" : "test.gguf";
                ImageState.generate(prompt, root.dir + "/" + model, "CPU",
                                    root.dir + "/file #1.png", 4, 1, "euler_a");
            } else if (root.testCase === "cancel" && ImageState.phase === "running" && root.step === 1) {
                root.step = 2;
                cancelDelay.start();
            } else if (!ImageState.busy) {
                const success = root.testCase === "fixture" || root.testCase === "runner";
                const expected = success ? "success" : root.testCase === "cancel" ? "cancelled" : "error";
                if (ImageState.phase !== expected ||
                        (success && ImageState.output !== root.dir + "/file #1.png") ||
                        (root.testCase === "offline" && !ImageState.info.includes("existing local")) ||
                        (root.testCase === "malformed" && !ImageState.info.includes("valid PNG result"))) {
                    console.error("Unexpected status " + ImageState.phase + ": " + ImageState.info);
                    Qt.exit(1);
                    return;
                }
                console.info("AI Media widget: " + root.testCase + " → " + ImageState.phase);
                Qt.exit(0);
            }
        }
    }
    Timer { id: cancelDelay; interval: 300; onTriggered: ImageState.cancel(ImageState.generation) }
    Timer {
        interval: 8000
        running: true
        onTriggered: { console.error("AI Media widget test timed out"); Qt.exit(1); }
    }
}
