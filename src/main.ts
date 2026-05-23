import React from "react";
import { createRoot } from "react-dom/client";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CameraFeedPanels, type CameraFeed, type CameraPose } from "./CameraFeeds";
import "./styles.css";

const app = document.querySelector<HTMLDivElement>("#app");

if (!app) {
  throw new Error("Missing app root");
}

const FIELD_SIZE = 210;
const HALF_FIELD = FIELD_SIZE / 2;
const SHOW_DEMO_OBJECTS = true;
const PRINT_BLACK = 0x151515;
const DASH_BLACK = 0x252525;
const CREASE_GRAY = 0xd7dbd8;
const INK = "#14202b";
const ORANGE = 0xff7a1a;
const MAT_THICKNESS = 0.12;
const MAT_TOP_Y = 0.02;
const DRIVE_SPEED = 46;
const TURN_SPEED = THREE.MathUtils.degToRad(105);

type PlanPoint = {
  x: number;
  y: number;
};

type RectSpec = {
  center: PlanPoint;
  width: number;
  height: number;
  label: string;
  rotation?: number;
  fill?: number;
  heading?: "up" | "down" | "left" | "right";
};

type VehicleCameraRig = {
  car: THREE.Group;
  chassisAnchor: THREE.Object3D;
  gimbalAnchor: THREE.Object3D;
  gimbalTarget: THREE.Vector3;
};

type DriveKey = "forward" | "backward" | "left" | "right";

const cameraFeeds: CameraFeed[] = [
  {
    id: "chassis",
    label: "底盘相机",
    fov: 72,
    pose: createCameraPose(
      new THREE.Vector3(0, 12, 0),
      new THREE.Vector3(0, -0.25, -1),
    ),
  },
  {
    id: "gimbal",
    label: "云台相机",
    fov: 38,
    pose: createCameraPose(new THREE.Vector3(0, 20, 0), new THREE.Vector3(0, 0, 1)),
  },
];

let vehicleCameraRig: VehicleCameraRig | null = null;
const driveKeys: Record<DriveKey, boolean> = {
  forward: false,
  backward: false,
  left: false,
  right: false,
};

const scratchPosition = new THREE.Vector3();
const scratchForward = new THREE.Vector3();
const scratchUp = new THREE.Vector3();
const scratchQuaternion = new THREE.Quaternion();
const driveDirection = new THREE.Vector3();
let lastFrameTime = performance.now();

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f7f9);

const camera = new THREE.PerspectiveCamera(
  43,
  window.innerWidth / window.innerHeight,
  0.1,
  1600,
);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = false;
renderer.shadowMap.type = THREE.PCFShadowMap;

const sceneHost = document.createElement("section");
sceneHost.className = "main-scene";
app.appendChild(sceneHost);
sceneHost.appendChild(renderer.domElement);

const feedRoot = document.createElement("aside");
app.appendChild(feedRoot);
createRoot(feedRoot).render(React.createElement(CameraFeedPanels, { feeds: cameraFeeds }));

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, 0);
controls.minDistance = 120;
controls.maxDistance = 720;
controls.maxPolarAngle = Math.PI * 0.47;

scene.add(new THREE.AmbientLight(0xffffff, 1.8));

const sun = new THREE.DirectionalLight(0xffffff, 2.6);
sun.position.set(-85, 180, 90);
sun.castShadow = false;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -160;
sun.shadow.camera.right = 160;
sun.shadow.camera.top = 160;
sun.shadow.camera.bottom = -160;
scene.add(sun);

const badge = document.createElement("div");
badge.className = "scene-badge";
badge.innerHTML = "<strong>210cm × 210cm</strong><span>打靶小车场地</span>";
document.body.appendChild(badge);

function planToWorld(point: PlanPoint, y = 0): THREE.Vector3 {
  return new THREE.Vector3(point.x - HALF_FIELD, y, point.y - HALF_FIELD);
}

function createCameraPose(position: THREE.Vector3, forward: THREE.Vector3): CameraPose {
  return {
    position,
    forward: forward.normalize(),
    up: new THREE.Vector3(0, 1, 0),
  };
}

function createGroundPlane() {
  addRoomFloorSurround();

  const floor = new THREE.Mesh(
    new THREE.BoxGeometry(FIELD_SIZE, MAT_THICKNESS, FIELD_SIZE),
    new THREE.MeshStandardMaterial({
      color: 0xf7faf7,
      roughness: 0.96,
      metalness: 0,
    }),
  );
  floor.position.y = MAT_TOP_Y - MAT_THICKNESS / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  addMatCreases();
}

function addRoomFloorSurround() {
  const margin = FIELD_SIZE * 0.25;
  const outerSize = FIELD_SIZE + margin * 2;
  const material = new THREE.MeshStandardMaterial({
    color: 0xd1b99e,
    roughness: 0.9,
    metalness: 0,
  });
  const strips = [
    { width: outerSize, height: margin, x: 0, z: -HALF_FIELD - margin / 2 },
    { width: outerSize, height: margin, x: 0, z: HALF_FIELD + margin / 2 },
    { width: margin, height: FIELD_SIZE, x: -HALF_FIELD - margin / 2, z: 0 },
    { width: margin, height: FIELD_SIZE, x: HALF_FIELD + margin / 2, z: 0 },
  ];

  strips.forEach((strip) => {
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(strip.width, strip.height), material);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(strip.x, -0.2, strip.z);
    scene.add(floor);
  });
}

function addMatCreases() {
  const creaseMaterial = new THREE.LineBasicMaterial({
    color: CREASE_GRAY,
    transparent: true,
    opacity: 0.48,
  });

  for (let x = 18; x < FIELD_SIZE; x += 24) {
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        planToWorld({ x, y: 0 }, 0.08),
        planToWorld({ x: x + 2.2, y: FIELD_SIZE }, 0.08),
      ]),
      creaseMaterial,
    );
    scene.add(line);
  }

  for (let y = 18; y < FIELD_SIZE; y += 24) {
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        planToWorld({ x: 0, y }, 0.09),
        planToWorld({ x: FIELD_SIZE, y: y + 1.6 }, 0.09),
      ]),
      creaseMaterial,
    );
    scene.add(line);
  }
}

function createLineMaterial(color = PRINT_BLACK, dashed = false) {
  if (dashed) {
    return new THREE.LineDashedMaterial({
      color,
      dashSize: 1.2,
      gapSize: 1.2,
      linewidth: 1,
    });
  }

  return new THREE.LineBasicMaterial({ color, linewidth: 1 });
}

function addLine(
  points: PlanPoint[],
  color = PRINT_BLACK,
  dashed = false,
  y = 0.22,
): THREE.Line {
  const geometry = new THREE.BufferGeometry().setFromPoints(
    points.map((point) => planToWorld(point, y)),
  );
  const line = new THREE.Line(geometry, createLineMaterial(color, dashed));
  if (dashed) {
    line.computeLineDistances();
  }
  scene.add(line);
  return line;
}

function addPlanRectangle(
  spec: RectSpec,
  options: { dashed?: boolean; borderColor?: number; strokeY?: number } = {},
): THREE.Group {
  const group = new THREE.Group();
  group.position.copy(planToWorld(spec.center, 0));
  group.rotation.y = spec.rotation ?? 0;

  if (options.dashed) {
    const x = spec.width / 2;
    const z = spec.height / 2;
    const outlinePoints = [
      new THREE.Vector3(-x, options.strokeY ?? 0.32, -z),
      new THREE.Vector3(x, options.strokeY ?? 0.32, -z),
      new THREE.Vector3(x, options.strokeY ?? 0.32, z),
      new THREE.Vector3(-x, options.strokeY ?? 0.32, z),
      new THREE.Vector3(-x, options.strokeY ?? 0.32, -z),
    ];
    const outline = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(outlinePoints),
      createLineMaterial(options.borderColor ?? DASH_BLACK, true),
    );
    outline.computeLineDistances();
    group.add(outline);
  } else {
    group.add(createPrintedBorder(spec.width, spec.height, options.borderColor ?? PRINT_BLACK));
  }

  if (spec.label) {
    const label = createGroundText(spec.label, spec.width * 0.82, spec.height * 0.72);
    label.position.y = 0.42;
    group.add(label);
  }

  if (spec.heading) {
    group.add(createHeadingTriangle(spec.width, spec.height, spec.heading));
  }

  scene.add(group);
  return group;
}

function createPrintedBorder(width: number, height: number, color: number): THREE.Group {
  const border = new THREE.Group();
  const thickness = 1.8;
  const material = new THREE.MeshBasicMaterial({
    color,
    side: THREE.DoubleSide,
  });

  const strips = [
    { width, height: thickness, x: 0, z: -height / 2 + thickness / 2 },
    { width, height: thickness, x: 0, z: height / 2 - thickness / 2 },
    { width: thickness, height, x: -width / 2 + thickness / 2, z: 0 },
    { width: thickness, height, x: width / 2 - thickness / 2, z: 0 },
  ];

  strips.forEach((strip) => {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(strip.width, strip.height), material);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(strip.x, 0.34, strip.z);
    border.add(mesh);
  });

  return border;
}

function createHeadingTriangle(
  width: number,
  height: number,
  heading: NonNullable<RectSpec["heading"]>,
): THREE.Mesh {
  const edge = 4.4;
  const inset = 5.1;
  const halfW = width / 2;
  const halfH = height / 2;
  let vertices: number[];

  if (heading === "left") {
    vertices = [
      -halfW + inset,
      0.5,
      0,
      -halfW + inset + edge * 1.35,
      0.5,
      -edge,
      -halfW + inset + edge * 1.35,
      0.5,
      edge,
    ];
  } else if (heading === "right") {
    vertices = [
      halfW - inset,
      0.5,
      0,
      halfW - inset - edge * 1.35,
      0.5,
      edge,
      halfW - inset - edge * 1.35,
      0.5,
      -edge,
    ];
  } else if (heading === "up") {
    vertices = [
      0,
      0.5,
      -halfH + inset,
      -edge,
      0.5,
      -halfH + inset + edge * 1.35,
      edge,
      0.5,
      -halfH + inset + edge * 1.35,
    ];
  } else {
    vertices = [
      0,
      0.5,
      halfH - inset,
      edge,
      0.5,
      halfH - inset - edge * 1.35,
      -edge,
      0.5,
      halfH - inset - edge * 1.35,
    ];
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(vertices), 3));
  geometry.setIndex([0, 1, 2]);
  geometry.computeVertexNormals();

  return new THREE.Mesh(
    geometry,
    new THREE.MeshBasicMaterial({
      color: PRINT_BLACK,
      side: THREE.DoubleSide,
    }),
  );
}

function createGroundText(text: string, width: number, height: number): THREE.Mesh {
  const texture = createTextTexture(text, {
    color: INK,
    fontSize: 58,
    padding: 18,
  });
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(width, height),
    new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
    }),
  );
  mesh.rotation.x = -Math.PI / 2;
  return mesh;
}

function createTextTexture(
  text: string,
  {
    color,
    fontSize,
    padding,
    align = "center",
    background,
  }: {
    color: string;
    fontSize: number;
    padding: number;
    align?: CanvasTextAlign;
    background?: string;
  },
): THREE.CanvasTexture {
  const lines = text.split("\n");
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");

  if (!context) {
    throw new Error("Canvas 2D context is unavailable");
  }

  const font = `700 ${fontSize}px "PingFang SC", "Microsoft YaHei", sans-serif`;
  context.font = font;
  const measuredWidth = Math.max(...lines.map((line) => context.measureText(line).width));
  const lineHeight = fontSize * 1.24;
  canvas.width = Math.ceil(measuredWidth + padding * 2);
  canvas.height = Math.ceil(lineHeight * lines.length + padding * 2);

  context.clearRect(0, 0, canvas.width, canvas.height);
  if (background) {
    context.fillStyle = background;
    context.fillRect(0, 0, canvas.width, canvas.height);
  }

  context.font = font;
  context.fillStyle = color;
  context.textAlign = align;
  context.textBaseline = "middle";

  const x = align === "left" ? padding : canvas.width / 2;
  lines.forEach((line, index) => {
    context.fillText(line, x, padding + lineHeight * (index + 0.5));
  });

  const texture = new THREE.CanvasTexture(canvas);
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

function addGroundLabel(
  text: string,
  center: PlanPoint,
  width: number,
  height: number,
  rotation = 0,
  color = INK,
): void {
  const texture = createTextTexture(text, {
    color,
    fontSize: 56,
    padding: 18,
  });
  const label = new THREE.Mesh(
    new THREE.PlaneGeometry(width, height),
    new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
    }),
  );
  label.position.copy(planToWorld(center, 0.44));
  label.rotation.x = -Math.PI / 2;
  label.rotation.z = rotation;
  scene.add(label);
}

function addFieldBoundary() {
  addLine(
    [
      { x: 0, y: 0 },
      { x: FIELD_SIZE, y: 0 },
      { x: FIELD_SIZE, y: FIELD_SIZE },
      { x: 0, y: FIELD_SIZE },
      { x: 0, y: 0 },
    ],
    DASH_BLACK,
    true,
    0.36,
  );
}

function addObstacleZone() {
  addPlanRectangle(
    {
      center: { x: FIELD_SIZE / 2, y: 127 },
      width: FIELD_SIZE,
      height: 36,
      label: "",
      fill: 0xffffff,
    },
    { dashed: true },
  );
  addGroundLabel("随机障碍物区域", { x: FIELD_SIZE / 2, y: 127 }, 58, 13);
}

function addTargetArea() {
  addPlanRectangle(
    {
      center: { x: FIELD_SIZE / 2, y: 195 },
      width: 40,
      height: 30,
      label: "目标靶区域",
      fill: 0xffffff,
    },
    { borderColor: PRINT_BLACK },
  );
}

function addShootingPositions() {
  addPlanRectangle({
    center: { x: 20 + 29.7 / 2, y: 10 + 21 / 2 },
    width: 29.7,
    height: 21,
    label: "固定打靶\n1号位",
    heading: "left",
  });

  addPlanRectangle({
    center: { x: FIELD_SIZE / 2, y: 10 + 29.7 / 2 },
    width: 21,
    height: 29.7,
    label: "固定\n打靶\n2号位",
    heading: "down",
  });

  addPlanRectangle({
    center: { x: 163, y: 27 },
    width: 21,
    height: 29.7,
    label: "固定打靶\n3号位",
    rotation: Math.PI / 4,
    heading: "down",
  });

  addPlanRectangle({
    center: { x: 10 + 29.7 / 2, y: 82 },
    width: 29.7,
    height: 21,
    label: "移动打靶\n结束位",
    heading: "left",
  });

  addPlanRectangle({
    center: { x: FIELD_SIZE - 10 - 29.7 / 2, y: 82 },
    width: 29.7,
    height: 21,
    label: "移动打靶\n起始位",
    heading: "left",
  });

  addPlanRectangle({
    center: { x: FIELD_SIZE - 10 - 21 / 2, y: FIELD_SIZE - 29.7 / 2 },
    width: 21,
    height: 29.7,
    label: "小车\n出发\n位",
    heading: "up",
  });
}

function addObstacles() {
  const material = new THREE.MeshStandardMaterial({
    color: 0x7cc48e,
    roughness: 0.7,
    transparent: true,
    opacity: 0.72,
  });
  const capMaterial = new THREE.MeshStandardMaterial({
    color: 0x3f8e68,
    roughness: 0.55,
  });

  [
    { x: 67, y: 124 },
    { x: 108, y: 134 },
    { x: 147, y: 119 },
  ].forEach((point, index) => {
    const bottle = new THREE.Group();
    bottle.position.copy(planToWorld(point, 0));

    const body = new THREE.Mesh(new THREE.CylinderGeometry(3.5, 3.5, 15, 32), material);
    body.position.y = 7.5;
    body.castShadow = true;
    bottle.add(body);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 2.2, 2.6, 24), material);
    neck.position.y = 16.3;
    neck.castShadow = true;
    bottle.add(neck);

    const cap = new THREE.Mesh(new THREE.CylinderGeometry(1.8, 1.8, 1.1, 24), capMaterial);
    cap.position.y = 18.1;
    cap.castShadow = true;
    bottle.add(cap);

    const label = createGroundText(`${index + 1}`, 5, 5);
    label.position.y = 18.85;
    bottle.add(label);

    scene.add(bottle);
  });
}

function addCar(): VehicleCameraRig {
  const car = new THREE.Group();
  car.position.copy(planToWorld({ x: FIELD_SIZE - 10 - 21 / 2, y: FIELD_SIZE - 29.7 / 2 }, 0));

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(15.5, 4.5, 22),
    new THREE.MeshStandardMaterial({
      color: 0x2f86d0,
      roughness: 0.42,
      metalness: 0.05,
    }),
  );
  body.position.y = 2.7;
  body.castShadow = true;
  car.add(body);

  const top = new THREE.Mesh(
    new THREE.BoxGeometry(10, 2.8, 10),
    new THREE.MeshStandardMaterial({
      color: 0xb8dff8,
      roughness: 0.35,
    }),
  );
  top.position.set(0, 6.2, -2);
  top.castShadow = true;
  car.add(top);

  const wheelMaterial = new THREE.MeshStandardMaterial({ color: 0x17212b, roughness: 0.6 });
  [-8.9, 8.9].forEach((x) => {
    [-6.7, 6.7].forEach((z) => {
      const wheel = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.2, 2.1, 24), wheelMaterial);
      wheel.rotation.z = Math.PI / 2;
      wheel.position.set(x, 2.2, z);
      wheel.castShadow = true;
      car.add(wheel);
    });
  });

  const arrow = createHeadingTriangle(17, 22, "up");
  arrow.position.y = 6.5;
  car.add(arrow);

  const chassisAnchor = new THREE.Object3D();
  chassisAnchor.name = "chassis-camera-pose";
  chassisAnchor.position.set(0, 8.8, -9.4);
  chassisAnchor.rotation.x = THREE.MathUtils.degToRad(-18);
  chassisAnchor.add(createCameraPod(0x101820, 0x38bdf8));
  car.add(chassisAnchor);

  const gimbalBase = new THREE.Group();
  gimbalBase.position.set(0, 7.8, -1.8);
  car.add(gimbalBase);

  const base = new THREE.Mesh(
    new THREE.CylinderGeometry(2.6, 2.6, 1.2, 28),
    new THREE.MeshStandardMaterial({ color: 0x263238, roughness: 0.5 }),
  );
  base.castShadow = true;
  gimbalBase.add(base);

  const yawPost = new THREE.Mesh(
    new THREE.CylinderGeometry(0.65, 0.85, 4.5, 18),
    new THREE.MeshStandardMaterial({ color: 0x374151, roughness: 0.46 }),
  );
  yawPost.position.y = 2.8;
  yawPost.castShadow = true;
  gimbalBase.add(yawPost);

  const gimbalAnchor = new THREE.Object3D();
  gimbalAnchor.name = "gimbal-camera-pose";
  gimbalAnchor.position.set(0, 5.4, 0);
  gimbalAnchor.add(createCameraPod(0x18181b, 0xff7a1a));
  gimbalBase.add(gimbalAnchor);

  scene.add(car);

  return {
    car,
    chassisAnchor,
    gimbalAnchor,
    gimbalTarget: planToWorld({ x: FIELD_SIZE / 2, y: FIELD_SIZE + 4 }, 42),
  };
}

function createCameraPod(bodyColor: number, accentColor: number): THREE.Group {
  const pod = new THREE.Group();

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(4.5, 2.8, 3.6),
    new THREE.MeshStandardMaterial({
      color: bodyColor,
      roughness: 0.42,
      metalness: 0.06,
    }),
  );
  body.castShadow = true;
  pod.add(body);

  const lens = new THREE.Mesh(
    new THREE.CylinderGeometry(0.95, 0.95, 1.25, 24),
    new THREE.MeshStandardMaterial({
      color: accentColor,
      roughness: 0.24,
      metalness: 0.16,
    }),
  );
  lens.rotation.x = Math.PI / 2;
  lens.position.z = -2.28;
  lens.castShadow = true;
  pod.add(lens);

  return pod;
}

function addTargetStand() {
  const stand = new THREE.Group();
  stand.position.copy(planToWorld({ x: FIELD_SIZE / 2, y: FIELD_SIZE + 4 }, 0));
  stand.rotation.y = Math.PI;

  const poleMaterial = new THREE.MeshStandardMaterial({ color: 0x3b7fb6, roughness: 0.55 });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.1, 32, 16), poleMaterial);
  pole.position.y = 16;
  pole.castShadow = true;
  stand.add(pole);

  const upperPaper = new THREE.Mesh(
    new THREE.PlaneGeometry(21, 29.7),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.76,
      map: createTargetPaperTexture(),
    }),
  );
  upperPaper.position.set(0, 55, 0);
  stand.add(upperPaper);

  const uvPaper = new THREE.Mesh(
    new THREE.PlaneGeometry(21, 29.7),
    new THREE.MeshStandardMaterial({
      color: 0xe9ddff,
      roughness: 0.8,
    }),
  );
  uvPaper.position.set(0, 25, 0);
  stand.add(uvPaper);

  const frame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(23, 62, 0.7)),
    new THREE.LineBasicMaterial({ color: PRINT_BLACK }),
  );
  frame.position.y = 40;
  stand.add(frame);

  scene.add(stand);
}

function createTargetPaperTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 724;
  const context = canvas.getContext("2d");

  if (!context) {
    throw new Error("Canvas 2D context is unavailable");
  }

  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = `#${ORANGE.toString(16)}`;
  context.lineWidth = 18;
  context.beginPath();
  context.arc(canvas.width / 2, canvas.height / 2, 120, 0, Math.PI * 2);
  context.stroke();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

function resize() {
  const width = window.innerWidth;
  const height = window.innerHeight;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
  frameCamera();
}

function frameCamera() {
  const aspect = window.innerWidth / window.innerHeight;
  const scale = aspect < 0.72 ? 1.95 : 1.25;

  camera.position.set(140 * scale, 225 * scale, 255 * scale);
  camera.lookAt(0, 0, 0);
  controls.target.set(0, 0, 0);
  controls.minDistance = aspect < 0.72 ? 250 : 150;
  controls.update();
}

function setDriveKey(code: string, active: boolean): boolean {
  const map: Partial<Record<string, DriveKey>> = {
    KeyW: "forward",
    KeyS: "backward",
    KeyA: "left",
    KeyD: "right",
  };
  const key = map[code];
  if (!key) {
    return false;
  }

  driveKeys[key] = active;
  return true;
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }

  return (
    target.isContentEditable ||
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  );
}

function handleKeyDown(event: KeyboardEvent) {
  if (isTypingTarget(event.target)) {
    return;
  }

  if (setDriveKey(event.code, true)) {
    event.preventDefault();
  }
}

function handleKeyUp(event: KeyboardEvent) {
  if (setDriveKey(event.code, false)) {
    event.preventDefault();
  }
}

function updateVehicleMotion(delta: number) {
  if (!vehicleCameraRig) {
    return;
  }

  const driveAxis = Number(driveKeys.forward) - Number(driveKeys.backward);
  const turnAxis = Number(driveKeys.left) - Number(driveKeys.right);

  if (turnAxis !== 0) {
    vehicleCameraRig.car.rotation.y += turnAxis * TURN_SPEED * delta;
  }

  if (driveAxis !== 0) {
    driveDirection.set(0, 0, -driveAxis).applyQuaternion(vehicleCameraRig.car.quaternion);
    vehicleCameraRig.car.position.addScaledVector(driveDirection, DRIVE_SPEED * delta);
    vehicleCameraRig.car.position.x = THREE.MathUtils.clamp(
      vehicleCameraRig.car.position.x,
      -HALF_FIELD + 8,
      HALF_FIELD - 8,
    );
    vehicleCameraRig.car.position.z = THREE.MathUtils.clamp(
      vehicleCameraRig.car.position.z,
      -HALF_FIELD + 8,
      HALF_FIELD - 8,
    );
  }
}

function publishCarPose() {
  if (!vehicleCameraRig) {
    return;
  }

  sceneHost.dataset.carPose = JSON.stringify({
    x: Number(vehicleCameraRig.car.position.x.toFixed(2)),
    z: Number(vehicleCameraRig.car.position.z.toFixed(2)),
    yaw: Number(vehicleCameraRig.car.rotation.y.toFixed(3)),
  });
}

function syncFeedFromObject(feed: CameraFeed, source: THREE.Object3D) {
  source.getWorldPosition(scratchPosition);
  source.getWorldQuaternion(scratchQuaternion);

  scratchForward.set(0, 0, -1).applyQuaternion(scratchQuaternion).normalize();
  scratchUp.set(0, 1, 0).applyQuaternion(scratchQuaternion).normalize();

  feed.pose.position.copy(scratchPosition);
  feed.pose.forward.copy(scratchForward);
  feed.pose.up.copy(scratchUp);
}

function syncCameraFeeds() {
  if (!vehicleCameraRig) {
    return;
  }

  syncFeedFromObject(cameraFeeds[0], vehicleCameraRig.chassisAnchor);

  vehicleCameraRig.gimbalAnchor.lookAt(vehicleCameraRig.gimbalTarget);
  vehicleCameraRig.gimbalAnchor.getWorldPosition(cameraFeeds[1].pose.position);
  cameraFeeds[1].pose.forward
    .copy(vehicleCameraRig.gimbalTarget)
    .sub(cameraFeeds[1].pose.position)
    .normalize();
  cameraFeeds[1].pose.up.set(0, 1, 0);
}

function animate() {
  const now = performance.now();
  const delta = Math.min((now - lastFrameTime) / 1000, 0.05);
  lastFrameTime = now;

  updateVehicleMotion(delta);
  publishCarPose();
  syncCameraFeeds();
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

createGroundPlane();
addFieldBoundary();
addObstacleZone();
addTargetArea();
addShootingPositions();

if (SHOW_DEMO_OBJECTS) {
  addObstacles();
  vehicleCameraRig = addCar();
  addTargetStand();
}

window.addEventListener("resize", resize);
window.addEventListener("keydown", handleKeyDown);
window.addEventListener("keyup", handleKeyUp);
frameCamera();
publishCarPose();
syncCameraFeeds();
animate();
