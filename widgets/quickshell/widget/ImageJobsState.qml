pragma Singleton
import QtQuick
import Quickshell
import Quickshell.Io

// Manual, redacted history; stop requests are separate and always explicit.
Singleton {
    id: root
    readonly property int limit: 5
    readonly property int maxResponse: 16384
    readonly property bool busy: probe.running || phase === "checking" || phase === "requesting"
    property string phase: "idle"
    property string message: qsTr("Check saved job states without starting a job.")
    property var items: []
    property string selectedKey: ""
    property string coverage: ""
    property string cancelMessage: ""
    property string _requestId: ""

    readonly property var states: ({
        running: qsTr("Running (as last recorded)"),
        completed: qsTr("Completed"),
        planned: qsTr("Planned (not run)"),
        failed: qsTr("Failed"),
        cancelled: qsTr("Cancelled"),
        interrupted: qsTr("Interrupted"),
        unknown: qsTr("Unknown state")
    })
    readonly property var kinds: ({
        image: qsTr("Image"),
        editvideo: qsTr("Video edit"),
        "3dai": qsTr("3D")
    })

    function unavailable(reason: string): void {
        items = [];
        coverage = "";
        phase = "unavailable";
        message = reason;
    }

    function refresh(): void {
        if (busy)
            return;
        items = [];
        coverage = "";
        cancelMessage = "";
        phase = "checking";
        message = qsTr("Checking local job history…");
        deadline.restart();
        probe.exec([Quickshell.env("AI_MEDIA_WIDGET_CLI") || "ai-media",
                    "jobs", "--json", "--limit", String(limit)]);
    }

    function canRequestStop(id: string): bool {
        return !busy && phase === "ready" && /^[a-f0-9]{12}$/.test(id) &&
            items.some(item => item.id === id && item.cancellable);
    }

    function requestStop(id: string): void {
        if (!canRequestStop(id))
            return;
        _requestId = id;
        phase = "requesting";
        // Require an explicit new list read before the same row can be acted on again.
        items = items.map(item => item.id === id
            ? { key: item.key, id: item.id, kind: item.kind, state: item.state, cancellable: false }
            : item);
        cancelMessage = qsTr("Requesting stop from the local image controller…");
        deadline.restart();
        probe.exec([Quickshell.env("AI_MEDIA_WIDGET_CLI") || "ai-media",
                    "jobs", "cancel", id, "--json"]);
    }

    function stopReply(raw: string): void {
        try {
            const data = JSON.parse(raw);
            if (data.schema !== 1 || data.id !== _requestId || data.status !== "requested")
                throw Error("unexpected acknowledgement");
            cancelMessage = qsTr("Stop requested. This does not mean the job stopped. Check job history to confirm the saved status.");
        } catch (_) {
            cancelMessage = qsTr("Could not confirm the stop request. Check job history before trying again.");
        }
        _requestId = "";
        phase = "ready";
    }

    function failReply(reason: string): void {
        if (phase === "requesting")
            stopReply("");
        else
            unavailable(reason);
    }

    function accept(raw: string): void {
        try {
            if (raw.length > maxResponse)
                throw Error("history reply exceeded display limit");
            const data = JSON.parse(raw);
            if (data.schema !== 1 || !Array.isArray(data.jobs) || data.jobs.length > limit)
                throw Error("invalid job history envelope");
            for (const name of ["scan_limited", "has_more"]) {
                if (Object.prototype.hasOwnProperty.call(data, name) && typeof data[name] !== "boolean")
                    throw Error("invalid job history coverage flag");
            }
            const safe = [];
            const seen = new Set();
            for (const item of data.jobs) {
                if (!item || typeof item.id !== "string" || !/^[a-f0-9]{12}$/.test(item.id) ||
                        typeof item.kind !== "string" || typeof item.state !== "string")
                    throw Error("invalid job record");
                const knownKind = Object.prototype.hasOwnProperty.call(kinds, item.kind);
                const kind = knownKind ? kinds[item.kind] : qsTr("Unknown job type");
                const key = (knownKind ? item.kind : "unknown") + ":" + item.id;
                if (seen.has(key))
                    throw Error("duplicate job identity");
                seen.add(key);
                const state = Object.prototype.hasOwnProperty.call(states, item.state)
                    ? states[item.state] : qsTr("Unknown state");
                // Never echo arbitrary CLI data. Only known, eligible controllers can opt in.
                const cancellable = item.kind === "image" && item.state === "running" && item.cancellable === true;
                safe.push({ key: key, id: item.id, kind: kind, state: state, cancellable: cancellable });
            }
            if (!safe.some(item => item.key === selectedKey))
                selectedKey = safe.length ? safe[0].key : "";
            items = safe;
            phase = "ready";
            message = safe.length ? qsTr("Saved states only. Running is not a live check; interrupted does not guarantee a worker stopped.")
                : data.scan_limited === true ? qsTr("No saved jobs found in the records checked.")
                : qsTr("No saved jobs found.");
            const notes = [];
            if (data.scan_limited === true)
                notes.push(qsTr("The scan was limited. Some jobs may be missing; overall recency is not verified."));
            if (data.has_more === true)
                notes.push(qsTr("More saved jobs were found than shown."));
            coverage = notes.join(" ");
        } catch (_) {
            unavailable(qsTr("Job history returned an unsupported reply."));
        }
    }

    Timer {
        id: deadline
        interval: 2500
        onTriggered: {
            root.failReply(qsTr("Could not read job history in time. Check the AI Media CLI, then retry."));
            probe.running = false;
        }
    }

    Process {
        id: probe
        stdout: StdioCollector {
            id: response
            waitForEnd: false
            onDataChanged: {
                if ((root.phase === "checking" || root.phase === "requesting") && text.length > root.maxResponse) {
                    deadline.stop();
                    root.failReply(qsTr("Job history returned an oversized reply."));
                    probe.running = false;
                }
            }
        }
        onExited: (code, exitStatus) => {
            deadline.stop();
            if (root.phase === "requesting") {
                root.stopReply(code === 0 && exitStatus === 0 ? response.text : "");
            } else if (root.phase === "checking") {
                if (code === 0 && exitStatus === 0)
                    root.accept(response.text);
                else
                    root.unavailable(qsTr("Could not read job history. Check that this AI Media CLI supports jobs."));
            }
        }
    }
}
