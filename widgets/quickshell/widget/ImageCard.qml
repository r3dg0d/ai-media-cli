import QtQuick
import QtQuick.Controls

Button {
    id: root
    property string iiSlot: ""
    property string irisSlot: ""
    property var targetScreen

    text: "AI Media · " + (ImageState.busy ? "Generating…" : "Local image")
    Accessible.description: "Open local text-to-image tools."
    implicitWidth: Math.max(190, implicitContentWidth + 28)
    implicitHeight: 38
    onClicked: {
        ImageState.targetScreen = root.targetScreen ?? null;
        ImageState.shown = !ImageState.shown;
    }
    background: Rectangle {
        radius: height / 2
        color: Qt.alpha(root.palette.buttonText, root.hovered ? 0.15 : 0.07)
        border.width: 1
        border.color: Qt.alpha(root.palette.highlight, root.visualFocus ? 0.9 : 0.4)
    }
    contentItem: Text {
        text: root.text
        font: root.font
        color: root.palette.buttonText
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}
