pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Quickshell

ScrollView {
    id: root
    contentWidth: availableWidth

    Dialog {
        id: cancelPrompt
        objectName: "aiMediaCancelPrompt"
        property int requestedGeneration: -1
        parent: Overlay.overlay ?? root
        anchors.centerIn: parent
        width: Math.min(350, Math.max(220, parent.width - 32))
        modal: true
        title: qsTr("Stop current image generation?")
        onOpened: keepRunning.forceActiveFocus(Qt.OtherFocusReason)
        onAccepted: {
            ImageState.cancel(requestedGeneration);
            requestedGeneration = -1;
        }
        onRejected: requestedGeneration = -1

        contentItem: Label {
            text: qsTr("This requests that the current local image runner stop. It does not cancel any saved job from history.")
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        footer: DialogButtonBox {
            Button {
                id: keepRunning
                objectName: "aiMediaKeepGeneration"
                text: qsTr("Keep running")
                DialogButtonBox.buttonRole: DialogButtonBox.RejectRole
            }
            Button {
                objectName: "aiMediaConfirmStop"
                text: qsTr("Request stop")
                DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
            }
            onAccepted: cancelPrompt.accept()
            onRejected: cancelPrompt.reject()
        }
    }

    ColumnLayout {
        width: root.availableWidth
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Label {
                Layout.fillWidth: true
                text: "Local Image Studio"
                font.pixelSize: 23
                font.weight: Font.DemiBold
            }
            Button {
                text: "Close"
                Accessible.name: "Close image studio"
                onClicked: ImageState.shown = false
            }
        }

        Label {
            Layout.fillWidth: true
            text: "Text to PNG · stable-diffusion.cpp · 512 × 512"
            wrapMode: Text.Wrap
        }
        Label { text: "Prompt"; font.bold: true }
        ScrollView {
            Layout.fillWidth: true
            Layout.preferredHeight: 82
            TextArea {
                id: prompt
                textFormat: TextEdit.PlainText
                wrapMode: TextEdit.Wrap
                placeholderText: "Describe the image"
                Accessible.name: "Image prompt"
                enabled: !ImageState.busy
            }
        }

        Label { text: "Local model file"; font.bold: true }
        TextField {
            id: model
            Layout.fillWidth: true
            text: Quickshell.env("AI_MEDIA_IMAGE_MODEL") || ""
            placeholderText: "/path/to/model.safetensors"
            Accessible.name: "Absolute local model path"
            enabled: !ImageState.busy
        }

        Label { text: "New output file"; font.bold: true }
        TextField {
            id: destination
            Layout.fillWidth: true
            placeholderText: "/path/to/new-image.png"
            Accessible.name: "Absolute new PNG path"
            enabled: !ImageState.busy
        }

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            Label { text: "Backend device" }
            TextField {
                id: device
                Layout.fillWidth: true
                text: Quickshell.env("AI_MEDIA_IMAGE_DEVICE") || ""
                placeholderText: "Example: Vulkan0"
                Accessible.name: "Local backend device"
                enabled: !ImageState.busy
            }
            Label { text: "Steps" }
            SpinBox {
                id: steps
                from: 1
                to: 100
                value: 20
                editable: true
                Accessible.name: "Generation steps"
                enabled: !ImageState.busy
            }
            Label { text: "Guidance" }
            SpinBox {
                id: guidance
                from: 1
                to: 20
                value: 7
                editable: true
                Accessible.name: "Classifier-free guidance"
                enabled: !ImageState.busy
            }
            Label { text: "Sampler" }
            ComboBox {
                id: sampler
                model: ["euler", "euler_a", "heun", "dpm++2m"]
                Accessible.name: "Image sampler"
                enabled: !ImageState.busy
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Button {
                text: "Generate PNG"
                enabled: !ImageState.busy && !!prompt.text.trim()
                onClicked: ImageState.generate(prompt.text, model.text.trim(), device.text,
                                               destination.text.trim(), steps.value, guidance.value, sampler.currentText)
            }
            Button {
                objectName: "aiMediaAskStop"
                text: qsTr("Cancel generation…")
                Accessible.description: qsTr("Ask to stop the current local generation. Opens a confirmation.")
                enabled: ImageState.phase === "running"
                onClicked: {
                    cancelPrompt.requestedGeneration = ImageState.generation;
                    cancelPrompt.open();
                }
            }
            Item { Layout.fillWidth: true }
        }

        Label {
            Layout.fillWidth: true
            text: ImageState.info
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            Accessible.description: "Generation status"
        }
        Label {
            Layout.fillWidth: true
            visible: ImageState.output.length > 0
            text: ImageState.output
            textFormat: Text.PlainText
            wrapMode: Text.WrapAnywhere
        }
        ImageJobHistory {
            Layout.fillWidth: true
            onRefreshFocused: button => {
                const viewport = root.contentItem;
                if (!viewport?.contentItem)
                    return;
                const top = button.mapToItem(viewport.contentItem, 0, 0).y;
                if (top < viewport.contentY || top + button.height > viewport.contentY + viewport.height) {
                    const bottom = Math.max(0, viewport.contentHeight - viewport.height);
                    viewport.contentY = Math.max(0, Math.min(bottom, top - 12));
                }
            }
        }
        Image {
            Layout.fillWidth: true
            Layout.preferredHeight: visible ? 180 : 0
            visible: ImageState.output.length > 0
            source: ImageState.preview
            sourceSize.width: 512
            sourceSize.height: 512
            cache: false
            asynchronous: true
            fillMode: Image.PreserveAspectFit
            Accessible.name: "Generated image preview"
        }
    }
}
