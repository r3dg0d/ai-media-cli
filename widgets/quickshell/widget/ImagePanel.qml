import QtQuick
import Quickshell
import QtQuick.Controls
import qs.modules.common

// A desktop/side-bar click opens a separate compositor-managed window.
ApplicationWindow {
    id: root
    title: qsTr("AI Media · Local Image Studio")
    screen: ImageState.targetScreen ?? Quickshell.screens[0]
    width: Math.min(560, (screen?.width ?? 560) - 34)
    height: Math.min(700, (screen?.height ?? 820) - 82)
    minimumWidth: 340
    minimumHeight: 340
    visible: true
    color: Appearance.colors.colLayer1

    onClosing: Qt.callLater(() => { ImageState.shown = false; })
    Component.onCompleted: Qt.callLater(() => root.requestActivate())
    Shortcut {
        sequence: "Escape"
        context: Qt.WindowShortcut
        onActivated: root.close()
    }
    Rectangle {
        id: plate
        anchors.fill: parent
        radius: 22
        clip: true
        border.width: 1
        border.color: Qt.alpha(Appearance.colors.colPrimary, 0.48)
        gradient: Gradient {
            GradientStop { position: 0; color: Appearance.colors.colLayer1 }
            GradientStop { position: 1; color: Appearance.colors.colLayer2 }
        }
        ImageForm {
            anchors.fill: parent
            anchors.margins: 18
            palette.windowText: Appearance.colors.colOnLayer1
            palette.text: Appearance.colors.colOnLayer1
            palette.base: Appearance.colors.colLayer2
            palette.button: Appearance.colors.colLayer2
            palette.buttonText: Appearance.colors.colOnLayer1
            palette.highlight: Appearance.colors.colPrimary
        }
    }
}
