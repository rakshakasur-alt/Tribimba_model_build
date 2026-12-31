// 3D view of cache/preview.glb (metres, Y up; the mat's FRONT edge faces the Front view), laid out like Blender's
// viewport: floor grid with red X / green Y axis lines, axis gizmo (click an axis to look from that side), view buttons,
// Textured / Solid / Wireframe shading and three ways to light the model.
// Mouse: left or middle drag = orbit · right drag, Shift+middle or Ctrl+drag = pan · wheel = zoom · double-click = reset.
// Keys: 1 / 3 / 7 = front / right / top (Ctrl = back / left / bottom) · Home = frame the model · Z = next shading.
// Qt Quick redraws only when something changes, so the integrated GPU idles unless the user interacts.
import QtQuick
import QtQuick3D
import QtQuick3D.Helpers
import QtQuick3D.AssetUtils

Rectangle {
    id: root
    color: "#393939"
    focus: true
    property url source: ""
    property url solidSource: ""    // a grey copy of the model for the Solid view, made by the app when first asked for
    property vector3d bmin          // the model's corners (from the file, set by the app)
    property vector3d bmax
    property string status: "empty"
    property bool scaled: true      // the model has its real size: the grid label shows the square size
    property real size: 0.25        // the model's largest extent (scene units = metres)
    property real gridStep: 0.01
    property int shading: 0         // 0 textured, 1 solid, 2 wireframe
    property int lighting: 0        // 0 studio, 1 even, 2 side
    property real bright: 1.0       // the - / + buttons
    // strength of the light that follows the view, the front, the back and the lower side light. Not more than 4 lights in
    // all: Qt silently leaves out the rest on some graphics (measured on an RTX 3050 laptop)
    readonly property var lights: [[0.55, 0.45, 0.50, 0.40], [0, 0, 0, 0], [0.20, 0, 0, 1.40]][lighting]
    readonly property real ambient: [0.60, 0.90, 0.35][lighting] * bright  // soft light from everywhere at once: no side is ever black
    signal loaded(bool ok, string message)
    signal solidWanted()
    onShadingChanged: if (shading === 1 && solidSource == "") solidWanted()

    function frame(resetAngle) {    // centre the model and fit it in view; Blender's Home keeps the angle
        var lo = root.bmin, hi = root.bmax, s = Math.max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z)
        if (!(s > 0)) { lo = Qt.vector3d(-0.1, 0, -0.1); hi = Qt.vector3d(0.1, 0.1, 0.1); s = 0.2 }  // (RuntimeLoader.bounds stays empty)
        var c = Qt.vector3d((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2)
        root.size = s
        root.gridStep = Math.pow(10, Math.round(Math.log(s / 4) / Math.LN10))  // 1 mm, 1 cm, 10 cm...: ~4 squares per item
        orbit.position = c
        if (resetAngle) orbit.eulerRotation = Qt.vector3d(-25, 35, 0)  // a three-quarter view from the front right
        cam.z = s * 2.4
    }

    function view(pitch, yaw) {      // swing round to a side view, the short way
        var cur = orbit.eulerRotation
        snap.from = cur
        snap.to = Qt.vector3d(pitch, yaw + 360 * Math.round((cur.y - yaw) / 360), 0)
        snap.restart()
    }

    Vector3dAnimation { id: snap; target: orbit; property: "eulerRotation"; duration: 220; easing.type: Easing.OutCubic }

    View3D {
        id: view3d
        anchors.fill: parent
        environment: SceneEnvironment {
            backgroundMode: SceneEnvironment.Color
            clearColor: "#393939"
            antialiasingMode: SceneEnvironment.MSAA
            antialiasingQuality: SceneEnvironment.Medium
            debugSettings: DebugSettings { wireframeEnabled: root.shading === 2 }
        }
        Node {
            id: orbit
            PerspectiveCamera { id: cam; z: 0.5; fieldOfView: 35 }
            DirectionalLight {  // turns with the view: the side you look at is never dark
                brightness: root.lights[0] * root.bright
                readonly property real a: Math.min(1, root.ambient)
                ambientColor: Qt.rgba(a, a, a, 1)
            }
        }
        DirectionalLight { eulerRotation: Qt.vector3d(-35, -25, 0); brightness: root.lights[1] * root.bright }
        DirectionalLight { eulerRotation: Qt.vector3d(-20, 150, 0); brightness: root.lights[2] * root.bright }
        DirectionalLight { eulerRotation: root.lighting === 2 ? Qt.vector3d(-12, -90, 0) : Qt.vector3d(25, 70, 0); brightness: root.lights[3] * root.bright }
        Node {  // the floor (the mat's level): grid + X (red) and Y (green) axis lines, like Blender
            visible: root.status === "ok"
            Model {
                eulerRotation.x: -90
                geometry: GridGeometry { horizontalLines: 41; verticalLines: 41; horizontalStep: root.gridStep; verticalStep: root.gridStep }
                materials: PrincipledMaterial { baseColor: "#555555"; lighting: PrincipledMaterial.NoLighting }
            }
            Model {
                source: "#Cube"
                y: root.size * 0.001
                scale: Qt.vector3d(root.gridStep * 0.4, root.size * 0.00004, root.size * 0.00004)
                materials: PrincipledMaterial { baseColor: "#c9474b"; lighting: PrincipledMaterial.NoLighting }
            }
            Model {
                source: "#Cube"
                y: root.size * 0.001
                scale: Qt.vector3d(root.size * 0.00004, root.size * 0.00004, root.gridStep * 0.4)
                materials: PrincipledMaterial { baseColor: "#7ba33f"; lighting: PrincipledMaterial.NoLighting }
            }
        }
        RuntimeLoader {  // Solid: the grey copy (Qt's own material overrides fail to compile on some GPUs)
            id: solidLoader
            source: root.solidSource
            visible: root.shading === 1
        }
        RuntimeLoader {
            id: loader
            source: root.source
            visible: root.shading !== 1 || solidLoader.status !== RuntimeLoader.Success
            onStatusChanged: {
                if (status === RuntimeLoader.Success) { root.status = "ok"; root.frame(true); root.loaded(true, "") }
                else if (status === RuntimeLoader.Error) { root.status = "error"; root.loaded(false, errorString) }
            }
        }
    }

    OrbitCameraController {
        id: ctl
        anchors.fill: parent
        origin: orbit
        camera: cam
        acceptedButtons: Qt.LeftButton | Qt.MiddleButton
        automaticClipping: false   // its fixed 1 cm near plane cuts into small items: clipping follows the zoom below
        DragHandler {              // Blender's pan: Shift + middle drag; also right drag
            target: null
            acceptedButtons: Qt.MiddleButton
            acceptedModifiers: Qt.ShiftModifier
            onActiveChanged: active ? ctl.startPan(Qt.vector2d(centroid.position.x, centroid.position.y)) : ctl.endPan()
            onCentroidChanged: ctl.panEvent(Qt.vector2d(centroid.position.x, centroid.position.y))
        }
        DragHandler {
            target: null
            acceptedButtons: Qt.RightButton
            onActiveChanged: active ? ctl.startPan(Qt.vector2d(centroid.position.x, centroid.position.y)) : ctl.endPan()
            onCentroidChanged: ctl.panEvent(Qt.vector2d(centroid.position.x, centroid.position.y))
        }
    }
    Connections {
        target: cam
        function onZChanged() { cam.clipNear = Math.max(1e-6, cam.z / 200); cam.clipFar = cam.z * 200 }
    }
    TapHandler { onDoubleTapped: root.frame(true) }

    Keys.onPressed: (e) => {
        var ctrl = (e.modifiers & Qt.ControlModifier) !== 0
        if (e.key === Qt.Key_1) root.view(0, ctrl ? 180 : 0)
        else if (e.key === Qt.Key_3) root.view(0, ctrl ? -90 : 90)
        else if (e.key === Qt.Key_7) root.view(ctrl ? 90 : -90, 0)
        else if (e.key === Qt.Key_Home || e.key === Qt.Key_Period) root.frame(false)
        else if (e.key === Qt.Key_Z) root.shading = (root.shading + 1) % 3
        else return
        e.accepted = true
    }

    component Btn: Rectangle {
        id: btn
        property string label
        property string tip
        property bool on: false
        signal clicked
        width: txt.implicitWidth + 14; height: 24; radius: 4
        color: on ? "#4772b3" : area.containsMouse ? "#5a5a5a" : "#2b2b2b"
        border.color: "#1d1d1d"
        Accessible.role: Accessible.Button
        Accessible.name: tip || label
        Text { id: txt; anchors.centerIn: parent; text: btn.label; color: "#e6e6e6"; font.pixelSize: 12 }
        MouseArea { id: area; anchors.fill: parent; hoverEnabled: true; onClicked: { btn.clicked(); root.forceActiveFocus() } }
    }

    Column {
        anchors.top: parent.top; anchors.left: parent.left; anchors.margins: 8
        spacing: 4
        visible: root.status === "ok"
        Row {
            spacing: 3
            Btn { label: "Front"; tip: "Front view (1)"; onClicked: root.view(0, 0) }
            Btn { label: "Back"; tip: "Back view (Ctrl+1)"; onClicked: root.view(0, 180) }
            Btn { label: "Left"; tip: "Left view (Ctrl+3)"; onClicked: root.view(0, -90) }
            Btn { label: "Right"; tip: "Right view (3)"; onClicked: root.view(0, 90) }
            Btn { label: "Top"; tip: "Top view (7)"; onClicked: root.view(-90, 0) }
            Btn { label: "Bottom"; tip: "Bottom view (Ctrl+7)"; onClicked: root.view(90, 0) }
            Btn { label: "Frame"; tip: "Fit the model in view (Home)"; onClicked: root.frame(false) }
        }
        Row {
            spacing: 3
            Repeater {
                model: ["Textured", "Solid", "Wireframe"]
                Btn { required property int index; required property string modelData
                      label: modelData; tip: modelData + " shading (Z)"; on: root.shading === index; onClicked: root.shading = index }
            }
        }
        Row {
            spacing: 3
            Repeater {
                model: ["Studio", "Even", "Side"]
                Btn { required property int index; required property string modelData
                      label: modelData; tip: modelData + " light"; on: root.lighting === index; onClicked: root.lighting = index }
            }
            Btn { label: "−"; tip: "Darker"; onClicked: root.bright = Math.max(0.4, root.bright / 1.2) }
            Btn { label: "+"; tip: "Brighter"; onClicked: root.bright = Math.min(2.5, root.bright * 1.2) }
        }
    }

    Canvas {  // axis gizmo, as in Blender: the model's X (width, red), Y (depth, green), Z (height, blue); click = look from there
        id: gizmo
        width: 96; height: 96
        anchors.top: parent.top; anchors.right: parent.right; anchors.margins: 8
        visible: root.status === "ok"
        property var hits: []
        // scene axes are Y up and metres; the model's Z (height) is the scene's Y and its Y (towards the back) is -Z
        readonly property var axes: [
            { name: "X", v: Qt.vector3d(1, 0, 0), col: "#e5484d", view: [0, 90], back: [0, -90] },
            { name: "Y", v: Qt.vector3d(0, 0, -1), col: "#7fc241", view: [0, 180], back: [0, 0] },
            { name: "Z", v: Qt.vector3d(0, 1, 0), col: "#4c8ff0", view: [-90, 0], back: [90, 0] }]
        onPaint: {
            var ctx = getContext("2d")
            ctx.reset()
            var q = orbit.rotation.inverted(), c = width / 2, r = width / 2 - 12, items = []
            for (var i = 0; i < 3; i++) {
                var a = axes[i]
                for (var sg = 1; sg >= -1; sg -= 2) {
                    var p = q.times(a.v.times(sg))
                    items.push({ x: c + p.x * r, y: c - p.y * r, z: p.z, pos: sg > 0, a: a, view: sg > 0 ? a.view : a.back })
                }
            }
            items.sort(function (m, n) { return m.z - n.z })  // far ones first
            ctx.beginPath(); ctx.arc(c, c, c - 1, 0, 2 * Math.PI); ctx.fillStyle = "rgba(0,0,0,0.18)"; ctx.fill()
            for (var k = 0; k < items.length; k++) {
                var it = items[k]
                if (it.pos) { ctx.beginPath(); ctx.moveTo(c, c); ctx.lineTo(it.x, it.y); ctx.strokeStyle = it.a.col; ctx.lineWidth = 2; ctx.stroke() }
                ctx.beginPath(); ctx.arc(it.x, it.y, it.pos ? 9 : 7, 0, 2 * Math.PI)
                ctx.globalAlpha = it.pos ? 1 : 0.45; ctx.fillStyle = it.a.col; ctx.fill(); ctx.globalAlpha = 1
                if (it.pos) {
                    ctx.fillStyle = "#151515"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle"
                    ctx.fillText(it.a.name, it.x, it.y + 0.5)
                }
            }
            hits = items
        }
        MouseArea {
            anchors.fill: parent
            onClicked: (m) => {
                var best = null, d = 13
                for (var k = 0; k < gizmo.hits.length; k++) {
                    var it = gizmo.hits[k], dk = Math.hypot(it.x - m.x, it.y - m.y)
                    if (dk < d) { d = dk; best = it }
                }
                if (best) root.view(best.view[0], best.view[1])
                root.forceActiveFocus()
            }
        }
        Connections { target: orbit; function onEulerRotationChanged() { gizmo.requestPaint() } }
    }

    Text {
        anchors.bottom: parent.bottom; anchors.right: parent.right; anchors.margins: 8
        visible: root.status === "ok"
        color: "#aab2bd"; font.pixelSize: 11
        text: !root.scaled ? "Grid: no real size yet" : root.gridStep >= 0.01 ? "Grid squares: " + Math.round(root.gridStep * 100) + " cm"
                                                                           : "Grid squares: " + Math.round(root.gridStep * 1000) + " mm"
    }
    Text {
        anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.margins: 8
        visible: root.status === "ok"
        color: "#aab2bd"; font.pixelSize: 11
        text: "drag = orbit · right-drag = pan · wheel = zoom · 1/3/7 = front/right/top (Ctrl = opposite) · Z = shading · Home = frame"
    }
    Text {
        anchors.centerIn: parent; color: "#aab2bd"; font.pixelSize: 14
        visible: root.status !== "ok"
        text: root.status === "error" ? "The preview could not load this model." : "No model yet — press Build."
    }
}
