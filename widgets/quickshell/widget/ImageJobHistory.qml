pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ColumnLayout {
    id: root
    objectName: "aiMediaJobHistory"
    spacing: 5
    signal refreshFocused(Item button)

    function focusRow(index: int): void {
        const target = historyRows.itemAt(Math.max(0, Math.min(index, historyRows.count - 1)));
        if (target)
            target.selector.forceActiveFocus(Qt.TabFocusReason);
    }

    Dialog {
        id: stopDialog
        objectName: "aiMediaStopHistoryDialog"
        property string jobId: ""
        parent: Overlay.overlay ?? root
        anchors.centerIn: parent
        width: Math.min(350, Math.max(220, parent.width - 32))
        modal: true
        title: qsTr("Stop this saved image job?")
        onOpened: keepJob.forceActiveFocus(Qt.OtherFocusReason)
        onAccepted: {
            ImageJobsState.requestStop(jobId);
            jobId = "";
        }
        onRejected: jobId = ""

        contentItem: Label {
            text: qsTr("Request that image job %1 stop? The request is not proof the worker has stopped.").arg(stopDialog.jobId)
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        footer: DialogButtonBox {
            Button {
                id: keepJob
                objectName: "aiMediaKeepHistoryJob"
                text: qsTr("Keep running")
                DialogButtonBox.buttonRole: DialogButtonBox.RejectRole
            }
            Button {
                objectName: "aiMediaConfirmHistoryStop"
                text: qsTr("Request stop")
                DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
            }
            onAccepted: stopDialog.accept()
            onRejected: stopDialog.reject()
        }
    }

    RowLayout {
        Layout.fillWidth: true
        Label {
            Layout.fillWidth: true
            text: qsTr("Local job history")
            font.bold: true
        }
        Button {
            id: refreshButton
            objectName: "aiMediaCheckJobs"
            text: ImageJobsState.phase === "requesting" ? qsTr("Requesting stop…")
                : ImageJobsState.busy ? qsTr("Checking…") : qsTr("Check job history")
            Accessible.description: ImageJobsState.phase === "requesting" ? qsTr("Wait for the current stop request to finish.")
                : ImageJobsState.busy ? qsTr("Checking saved states. The current check must finish before retrying.")
                : qsTr("Read saved job states. Does not start, resume, or stop a job.")
            // A disabled Qt button drops keyboard focus. Keep focus while the
            // state controller refuses duplicate clicks until the check ends.
            focusPolicy: Qt.StrongFocus
            onActiveFocusChanged: {
                if (activeFocus)
                    root.refreshFocused(refreshButton);
            }
            onClicked: ImageJobsState.refresh()
        }
    }
    Label {
        objectName: "aiMediaJobHistoryMessage"
        Layout.fillWidth: true
        text: ImageJobsState.message
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
    Label {
        objectName: "aiMediaJobHistoryCoverage"
        Layout.fillWidth: true
        visible: text.length > 0
        text: ImageJobsState.coverage
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
    Label {
        objectName: "aiMediaStopHistoryMessage"
        Layout.fillWidth: true
        visible: text.length > 0
        text: ImageJobsState.cancelMessage
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
    Repeater {
        id: historyRows
        model: ImageJobsState.items
        delegate: RowLayout {
            id: jobRow
            required property var modelData
            required property int index
            readonly property alias selector: selectButton
            Layout.fillWidth: true
            RadioButton {
                id: selectButton
                objectName: "aiMediaHistoryRow-" + jobRow.modelData.key
                Layout.fillWidth: true
                text: qsTr("%1 · %2 · %3").arg(jobRow.modelData.kind).arg(jobRow.modelData.state).arg(jobRow.modelData.id)
                checked: ImageJobsState.selectedKey === jobRow.modelData.key
                focusPolicy: checked ? Qt.StrongFocus : Qt.ClickFocus
                Accessible.name: text
                Accessible.role: Accessible.RadioButton
                Accessible.checked: checked
                Accessible.description: qsTr("Saved job. Use Up and Down to select a row, or Home and End to jump.")
                contentItem: Text {
                    leftPadding: selectButton.mirrored ? 0 : selectButton.indicator.width + selectButton.spacing
                    rightPadding: selectButton.mirrored ? selectButton.indicator.width + selectButton.spacing : 0
                    text: selectButton.text
                    textFormat: Text.PlainText
                    color: selectButton.palette.buttonText
                    font: selectButton.font
                    verticalAlignment: Text.AlignVCenter
                    wrapMode: Text.WrapAnywhere
                }
                Keys.onPressed: event => {
                    if (event.modifiers !== Qt.NoModifier)
                        return;
                    switch (event.key) {
                    case Qt.Key_Up: root.focusRow(jobRow.index - 1); break;
                    case Qt.Key_Down: root.focusRow(jobRow.index + 1); break;
                    case Qt.Key_Home: root.focusRow(0); break;
                    case Qt.Key_End: root.focusRow(historyRows.count - 1); break;
                    default: return;
                    }
                    event.accepted = true;
                }
                onClicked: ImageJobsState.selectedKey = jobRow.modelData.key
                onActiveFocusChanged: {
                    if (activeFocus) {
                        ImageJobsState.selectedKey = jobRow.modelData.key;
                        root.refreshFocused(selectButton);
                    }
                }
            }
            Button {
                id: stopButton
                objectName: "aiMediaAskHistoryStop-" + jobRow.modelData.id
                text: qsTr("Stop…")
                Accessible.description: qsTr("Ask to stop image job %1. Opens a confirmation.").arg(jobRow.modelData.id)
                visible: jobRow.modelData.cancellable
                enabled: !ImageJobsState.busy
                onActiveFocusChanged: {
                    if (activeFocus)
                        root.refreshFocused(stopButton);
                }
                onClicked: {
                    if (!ImageJobsState.canRequestStop(jobRow.modelData.id))
                        return;
                    stopDialog.jobId = jobRow.modelData.id;
                    stopDialog.open();
                }
            }
        }
    }
}
