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
const HCSR04 = {
  minRangeCm: 2,
  maxRangeCm: 110,
  beamAngleDeg: 15,
  sampleRays: 7,
  pingIntervalMs: 45,
  speedOfSoundCmPerUs: 0.0343,
  servoMinDeg: -70,
  servoMaxDeg: 70,
  servoSpeedDegPerSecond: 118,
  noiseStdCm: 0.28,
  dropoutProbability: 0.012,
  hardStopCm: 17,
  stopCm: 31,
  cautionCm: 52,
} as const;
const SCAN_BIN_STEP_DEG = 10;
const SCAN_SAMPLE_TTL_MS = 1800;
const SCAN_BAR_ANGLES = Array.from(
  { length: Math.floor((HCSR04.servoMaxDeg - HCSR04.servoMinDeg) / SCAN_BIN_STEP_DEG) + 1 },
  (_, index) => HCSR04.servoMinDeg + index * SCAN_BIN_STEP_DEG,
);

type PlanPoint = {
  x: number;
  y: number;
};

const OBSTACLE_POINTS: PlanPoint[] = [
  { x: 67, y: 124 },
  { x: 108, y: 134 },
  { x: 147, y: 119 },
  { x: FIELD_SIZE - 21, y: 127 },
];
const NEXT_TARGET_BOX = {
  center: { x: FIELD_SIZE - 10 - 29.7 / 2, y: 82 },
  width: 29.7,
  height: 21,
} as const;
const CHASSIS_VISION = {
  aspect: 16 / 9,
  targetFovDeg: 72,
  minConfidence: 0.12,
  staleMs: 180,
  rangeNoiseCm: 1.1,
} as const;
const A4_TARGET_POSE = {
  widthCm: 21,
  heightCm: 29.7,
  aspect: 16 / 9,
  fovDeg: 38,
  imageWidthPx: 1280,
  imageHeightPx: 720,
  cornerNoisePx: 0.55,
  cornerMarginPx: 10,
  minConfidence: 0.42,
  staleMs: 220,
  maxRangeCm: 260,
} as const;
const A4_POSE_FILTER = {
  solveIntervalMs: 95,
  positionTimeConstantMs: 420,
  yawTimeConstantMs: 360,
  scalarTimeConstantMs: 260,
  minAlpha: 0.08,
  maxAlpha: 0.32,
  lostHoldMs: 650,
  stationaryStepCm: 0.12,
  stationaryYawStepDeg: 0.12,
  movingStepPaddingCm: 1.2,
  movingStepScale: 1.55,
  movingYawStepScale: 1.25,
} as const;
const OPEN_LOOP_NAV = {
  stopRangeCm: 13,
  visionStopOdomCm: 165,
  odomStopCm: 175,
  slowRangeCm: 48,
} as const;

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

type UltrasonicReading = {
  angleDeg: number;
  distanceCm: number;
  echoUs: number;
  valid: boolean;
  timeout: boolean;
  timestampMs: number;
};

type ScanSample = UltrasonicReading;

type AvoidanceCommand = {
  mode: string;
  driveAxis: number;
  turnAxis: number;
  frontCm: number;
  leftCm: number;
  rightCm: number;
  manual: boolean;
};

type TargetVisionObservation = {
  visible: boolean;
  offsetX: number;
  rangeCm: number;
  area: number;
  confidence: number;
  timestampMs: number;
};

type A4CornerObservation = {
  imageX: number;
  imageY: number;
  inFrame: boolean;
};

type A4PoseEstimate = {
  locked: boolean;
  cornerCount: number;
  confidence: number;
  distanceCm: number;
  reprojectionErrorPx: number;
  carPlanX: number;
  carPlanY: number;
  carYawRad: number;
  timestampMs: number;
  corners: A4CornerObservation[];
};

type PlanarPoseSolution = {
  r1: THREE.Vector3;
  r2: THREE.Vector3;
  r3: THREE.Vector3;
  translation: THREE.Vector3;
  cameraInTarget: THREE.Vector3;
};

type A4PoseFilterState = {
  initialized: boolean;
  carPlanX: number;
  carPlanY: number;
  carYawRad: number;
  distanceCm: number;
  confidence: number;
  lastUpdateMs: number;
};

type NavigationState = {
  phase: string;
  elapsedMs: number;
  odomDistanceCm: number;
  headingEstimateRad: number;
};

type UltrasonicRig = {
  root: THREE.Group;
  servoPivot: THREE.Group;
  transducer: THREE.Object3D;
  beamLines: THREE.LineSegments;
  hitMarker: THREE.Mesh;
  raycaster: THREE.Raycaster;
  servoAngleDeg: number;
  servoDirection: 1 | -1;
  lastPingMs: number;
  reading: UltrasonicReading;
  scanSamples: ScanSample[];
  autoAvoidance: boolean;
  avoidance: AvoidanceCommand;
  preferredTurnAxis: 1 | -1;
};

type ScanBar = {
  angleDeg: number;
  root: HTMLElement;
  fill: HTMLElement;
};

type SensorPanel = {
  root: HTMLElement;
  distanceValue: HTMLElement;
  servoValue: HTMLElement;
  echoValue: HTMLElement;
  statusValue: HTMLElement;
  modeValue: HTMLElement;
  frontValue: HTMLElement;
  leftValue: HTMLElement;
  rightValue: HTMLElement;
  navValue: HTMLElement;
  visionValue: HTMLElement;
  visionOffsetValue: HTMLElement;
  visionRangeValue: HTMLElement;
  pnpStateValue: HTMLElement;
  pnpPositionValue: HTMLElement;
  pnpYawValue: HTMLElement;
  pnpErrorValue: HTMLElement;
  autoToggle: HTMLInputElement;
  bars: ScanBar[];
};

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
let ultrasonicRig: UltrasonicRig | null = null;
let targetA4Frame: THREE.Object3D | null = null;
let a4PoseMarker: THREE.Group | null = null;
let targetVision = createLostTargetObservation(0);
let a4PoseEstimate = createLostA4PoseEstimate(0);
const a4PoseFilter: A4PoseFilterState = {
  initialized: false,
  carPlanX: Number.NaN,
  carPlanY: Number.NaN,
  carYawRad: 0,
  distanceCm: Number.POSITIVE_INFINITY,
  confidence: 0,
  lastUpdateMs: 0,
};
const ultrasonicTargets: THREE.Object3D[] = [];
const navigationState: NavigationState = {
  phase: "开环前进",
  elapsedMs: 0,
  odomDistanceCm: 0,
  headingEstimateRad: 0,
};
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
const ultrasonicOrigin = new THREE.Vector3();
const ultrasonicDirection = new THREE.Vector3();
const ultrasonicSampleDirection = new THREE.Vector3();
const ultrasonicBeamEnd = new THREE.Vector3();
const ultrasonicWorldUp = new THREE.Vector3(0, 1, 0);
const targetVisionCameraPosition = new THREE.Vector3();
const targetVisionCameraQuaternion = new THREE.Quaternion();
const targetVisionCameraInverse = new THREE.Quaternion();
const targetVisionWorldPoint = new THREE.Vector3();
const targetVisionLocalPoint = new THREE.Vector3();
const a4CameraPosition = new THREE.Vector3();
const a4CameraQuaternion = new THREE.Quaternion();
const a4CameraInverse = new THREE.Quaternion();
const a4TargetPosition = new THREE.Vector3();
const a4TargetQuaternion = new THREE.Quaternion();
const a4WorldPoint = new THREE.Vector3();
const a4LocalPoint = new THREE.Vector3();
const a4EstimatedCameraWorld = new THREE.Vector3();
const a4EstimatedCameraQuaternion = new THREE.Quaternion();
const a4EstimatedCarWorld = new THREE.Vector3();
const a4EstimatedCarQuaternion = new THREE.Quaternion();
const a4CameraOffsetWorld = new THREE.Vector3();
const a4MeasuredCameraLocalPosition = new THREE.Vector3();
const a4MeasuredCameraLocalQuaternion = new THREE.Quaternion();
const a4CarMatrixInverse = new THREE.Matrix4();
const a4CameraLocalMatrix = new THREE.Matrix4();
const a4BasisMatrix = new THREE.Matrix4();
const a4Forward = new THREE.Vector3();
let lastA4PoseSolveMs = Number.NEGATIVE_INFINITY;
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

const sensorPanel = createSensorPanel();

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

function createSensorPanel(): SensorPanel {
  const root = document.createElement("section");
  root.className = "sensor-panel";
  root.innerHTML = `
    <div class="sensor-panel__head">
      <strong>HC-SR04 扫描避障</strong>
      <label class="sensor-toggle">
        <input type="checkbox" data-sensor-auto checked />
        <span>自动避障</span>
      </label>
    </div>
    <div class="sensor-readout">
      <div><span>距离</span><strong data-sensor-distance>-- cm</strong></div>
      <div><span>舵机</span><strong data-sensor-servo>0°</strong></div>
      <div><span>Echo</span><strong data-sensor-echo>-- us</strong></div>
      <div><span>状态</span><strong data-sensor-status>等待</strong></div>
    </div>
    <div class="sensor-params">
      <span>2-110cm</span>
      <span>15°波束</span>
      <span>45ms ping</span>
      <span>σ 0.28cm</span>
    </div>
    <div class="sensor-scan" data-sensor-scan></div>
    <div class="sensor-avoidance">
      <div><span>左</span><strong data-sensor-left>--</strong></div>
      <div><span>前</span><strong data-sensor-front>--</strong></div>
      <div><span>右</span><strong data-sensor-right>--</strong></div>
      <div><span>控制</span><strong data-sensor-mode>初始化</strong></div>
    </div>
    <div class="sensor-navigation">
      <div><span>导航</span><strong data-nav-phase>开环</strong></div>
      <div><span>视觉</span><strong data-vision-state>未锁定</strong></div>
      <div><span>偏移</span><strong data-vision-offset>--</strong></div>
      <div><span>估距</span><strong data-vision-range>--</strong></div>
    </div>
    <div class="sensor-pnp">
      <div><span>A4定位</span><strong data-pnp-state>未锁定</strong></div>
      <div><span>坐标</span><strong data-pnp-position>--</strong></div>
      <div><span>航向</span><strong data-pnp-yaw>--</strong></div>
      <div><span>重投影</span><strong data-pnp-error>--</strong></div>
    </div>
  `;

  const scan = root.querySelector<HTMLElement>("[data-sensor-scan]");
  if (!scan) {
    throw new Error("Missing sensor scan container");
  }

  const bars = SCAN_BAR_ANGLES.map((angleDeg) => {
    const bar = document.createElement("div");
    const fill = document.createElement("i");
    bar.className = "sensor-scan__bar";
    bar.title = `${angleDeg}°`;
    bar.dataset.angle = `${angleDeg}`;
    fill.className = "sensor-scan__fill";
    bar.appendChild(fill);
    scan.appendChild(bar);
    return { angleDeg, root: bar, fill };
  });

  const autoToggle = root.querySelector<HTMLInputElement>("[data-sensor-auto]");
  if (!autoToggle) {
    throw new Error("Missing sensor auto toggle");
  }
  autoToggle.addEventListener("change", () => {
    if (ultrasonicRig) {
      ultrasonicRig.autoAvoidance = autoToggle.checked;
    }
  });

  document.body.appendChild(root);

  return {
    root,
    distanceValue: root.querySelector<HTMLElement>("[data-sensor-distance]")!,
    servoValue: root.querySelector<HTMLElement>("[data-sensor-servo]")!,
    echoValue: root.querySelector<HTMLElement>("[data-sensor-echo]")!,
    statusValue: root.querySelector<HTMLElement>("[data-sensor-status]")!,
    modeValue: root.querySelector<HTMLElement>("[data-sensor-mode]")!,
    frontValue: root.querySelector<HTMLElement>("[data-sensor-front]")!,
    leftValue: root.querySelector<HTMLElement>("[data-sensor-left]")!,
    rightValue: root.querySelector<HTMLElement>("[data-sensor-right]")!,
    navValue: root.querySelector<HTMLElement>("[data-nav-phase]")!,
    visionValue: root.querySelector<HTMLElement>("[data-vision-state]")!,
    visionOffsetValue: root.querySelector<HTMLElement>("[data-vision-offset]")!,
    visionRangeValue: root.querySelector<HTMLElement>("[data-vision-range]")!,
    pnpStateValue: root.querySelector<HTMLElement>("[data-pnp-state]")!,
    pnpPositionValue: root.querySelector<HTMLElement>("[data-pnp-position]")!,
    pnpYawValue: root.querySelector<HTMLElement>("[data-pnp-yaw]")!,
    pnpErrorValue: root.querySelector<HTMLElement>("[data-pnp-error]")!,
    autoToggle,
    bars,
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

  OBSTACLE_POINTS.forEach((point, index) => {
    const bottle = new THREE.Group();
    bottle.position.copy(planToWorld(point, 0));

    const body = new THREE.Mesh(new THREE.CylinderGeometry(3.5, 3.5, 15, 32), material);
    body.name = `ultrasonic-obstacle-${index + 1}-body`;
    body.position.y = 7.5;
    body.castShadow = true;
    bottle.add(body);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 2.2, 2.6, 24), material);
    neck.name = `ultrasonic-obstacle-${index + 1}-neck`;
    neck.position.y = 16.3;
    neck.castShadow = true;
    bottle.add(neck);

    const cap = new THREE.Mesh(new THREE.CylinderGeometry(1.8, 1.8, 1.1, 24), capMaterial);
    cap.name = `ultrasonic-obstacle-${index + 1}-cap`;
    cap.position.y = 18.1;
    cap.castShadow = true;
    bottle.add(cap);

    const label = createGroundText(`${index + 1}`, 5, 5);
    label.position.y = 18.85;
    bottle.add(label);

    scene.add(bottle);
    ultrasonicTargets.push(body, neck, cap);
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

function addUltrasonicSensor(car: THREE.Group): UltrasonicRig {
  const root = new THREE.Group();
  root.name = "hc-sr04-servo-rig";
  root.position.set(0, 8.15, -12.15);
  car.add(root);

  const servoCase = new THREE.Mesh(
    new THREE.BoxGeometry(5.8, 3.8, 4.6),
    new THREE.MeshStandardMaterial({
      color: 0x1f2937,
      roughness: 0.48,
      metalness: 0.05,
    }),
  );
  servoCase.position.y = -0.4;
  servoCase.castShadow = true;
  root.add(servoCase);

  const horn = new THREE.Mesh(
    new THREE.CylinderGeometry(2.6, 2.6, 0.55, 32),
    new THREE.MeshStandardMaterial({
      color: 0xe5e7eb,
      roughness: 0.36,
      metalness: 0.08,
    }),
  );
  horn.position.set(0, 2.0, -1.8);
  horn.castShadow = true;
  root.add(horn);

  const servoPivot = new THREE.Group();
  servoPivot.name = "hcsr04-servo-pivot";
  servoPivot.position.set(0, 2.1, -1.8);
  root.add(servoPivot);

  const board = new THREE.Mesh(
    new THREE.BoxGeometry(8.8, 3.6, 0.8),
    new THREE.MeshStandardMaterial({
      color: 0x1f9d55,
      roughness: 0.5,
      metalness: 0.03,
    }),
  );
  board.position.z = -0.1;
  board.castShadow = true;
  servoPivot.add(board);

  const transducerMaterial = new THREE.MeshStandardMaterial({
    color: 0xcbd5e1,
    roughness: 0.24,
    metalness: 0.34,
  });
  [-2.3, 2.3].forEach((x) => {
    const transducer = new THREE.Mesh(
      new THREE.CylinderGeometry(1.35, 1.35, 1.1, 32),
      transducerMaterial,
    );
    transducer.rotation.x = Math.PI / 2;
    transducer.position.set(x, 0, -0.78);
    transducer.castShadow = true;
    servoPivot.add(transducer);
  });

  const transducer = new THREE.Object3D();
  transducer.name = "hcsr04-transducer-origin";
  transducer.position.set(0, 0, -1.7);
  servoPivot.add(transducer);

  const beamGeometry = new THREE.BufferGeometry();
  beamGeometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(18), 3));
  const beamLines = new THREE.LineSegments(
    beamGeometry,
    new THREE.LineBasicMaterial({
      color: 0x0284c7,
      transparent: true,
      opacity: 0.78,
    }),
  );
  beamLines.frustumCulled = false;
  scene.add(beamLines);

  const hitMarker = new THREE.Mesh(
    new THREE.SphereGeometry(1.25, 16, 12),
    new THREE.MeshBasicMaterial({
      color: 0xf97316,
      transparent: true,
      opacity: 0.9,
    }),
  );
  hitMarker.visible = false;
  scene.add(hitMarker);

  const raycaster = new THREE.Raycaster();
  raycaster.near = HCSR04.minRangeCm;
  raycaster.far = HCSR04.maxRangeCm;

  const reading = createTimeoutReading(0, performance.now());
  return {
    root,
    servoPivot,
    transducer,
    beamLines,
    hitMarker,
    raycaster,
    servoAngleDeg: 0,
    servoDirection: 1,
    lastPingMs: 0,
    reading,
    scanSamples: [reading],
    autoAvoidance: true,
    avoidance: {
      mode: "扫描中",
      driveAxis: 0,
      turnAxis: 0,
      frontCm: HCSR04.maxRangeCm,
      leftCm: HCSR04.maxRangeCm,
      rightCm: HCSR04.maxRangeCm,
      manual: false,
    },
    preferredTurnAxis: 1,
  };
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

  const upperPaperFrame = new THREE.Object3D();
  upperPaperFrame.name = "a4-target-pose-frame";
  upperPaperFrame.position.copy(upperPaper.position);
  stand.add(upperPaperFrame);
  targetA4Frame = upperPaperFrame;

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
  context.strokeStyle = "#151515";
  context.lineWidth = 10;
  context.strokeRect(5, 5, canvas.width - 10, canvas.height - 10);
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

function addA4PoseMarker(): THREE.Group {
  const marker = new THREE.Group();
  marker.name = "a4-pnp-estimated-pose";
  marker.visible = false;

  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(7.6, 0.55, 10, 44),
    new THREE.MeshBasicMaterial({
      color: 0x0f9f72,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
    }),
  );
  ring.rotation.x = Math.PI / 2;
  marker.add(ring);

  const arrowGeometry = new THREE.BufferGeometry();
  arrowGeometry.setAttribute(
    "position",
    new THREE.BufferAttribute(
      new Float32Array([0, 0.74, -9.5, -3.6, 0.74, 4.2, 3.6, 0.74, 4.2]),
      3,
    ),
  );
  arrowGeometry.setIndex([0, 1, 2]);
  arrowGeometry.computeVertexNormals();
  const arrow = new THREE.Mesh(
    arrowGeometry,
    new THREE.MeshBasicMaterial({
      color: 0x0f9f72,
      transparent: true,
      opacity: 0.82,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  marker.add(arrow);

  scene.add(marker);
  return marker;
}

function createTimeoutReading(angleDeg: number, timestampMs: number): UltrasonicReading {
  const echoUs = (HCSR04.maxRangeCm * 2) / HCSR04.speedOfSoundCmPerUs;
  return {
    angleDeg,
    distanceCm: HCSR04.maxRangeCm,
    echoUs,
    valid: false,
    timeout: true,
    timestampMs,
  };
}

function createLostTargetObservation(timestampMs: number): TargetVisionObservation {
  return {
    visible: false,
    offsetX: 0,
    rangeCm: Number.POSITIVE_INFINITY,
    area: 0,
    confidence: 0,
    timestampMs,
  };
}

function createLostA4PoseEstimate(timestampMs: number): A4PoseEstimate {
  return {
    locked: false,
    cornerCount: 0,
    confidence: 0,
    distanceCm: Number.POSITIVE_INFINITY,
    reprojectionErrorPx: Number.POSITIVE_INFINITY,
    carPlanX: Number.NaN,
    carPlanY: Number.NaN,
    carYawRad: Number.NaN,
    timestampMs,
    corners: [],
  };
}

function resetA4PoseFilter() {
  a4PoseFilter.initialized = false;
  a4PoseFilter.carPlanX = Number.NaN;
  a4PoseFilter.carPlanY = Number.NaN;
  a4PoseFilter.carYawRad = 0;
  a4PoseFilter.distanceCm = Number.POSITIVE_INFINITY;
  a4PoseFilter.confidence = 0;
  a4PoseFilter.lastUpdateMs = 0;
}

function setLostA4PoseEstimate(
  timestampMs: number,
  cornerCount = 0,
  corners: A4CornerObservation[] = [],
) {
  if (
    a4PoseFilter.initialized &&
    timestampMs - a4PoseFilter.lastUpdateMs <= A4_POSE_FILTER.lostHoldMs
  ) {
    a4PoseEstimate = {
      ...a4PoseEstimate,
      locked: true,
      cornerCount,
      confidence: a4PoseEstimate.confidence * 0.82,
      timestampMs,
      corners,
    };
    updateA4PoseMarker();
    return;
  }

  resetA4PoseFilter();
  a4PoseEstimate = {
    ...createLostA4PoseEstimate(timestampMs),
    cornerCount,
    corners,
  };
  updateA4PoseMarker();
}

function updateTargetVisionSensor(timestampMs: number) {
  if (!vehicleCameraRig) {
    targetVision = createLostTargetObservation(timestampMs);
    return;
  }

  scene.updateMatrixWorld(true);
  vehicleCameraRig.chassisAnchor.getWorldPosition(targetVisionCameraPosition);
  vehicleCameraRig.chassisAnchor.getWorldQuaternion(targetVisionCameraQuaternion);
  targetVisionCameraInverse.copy(targetVisionCameraQuaternion).invert();

  const halfWidth = NEXT_TARGET_BOX.width / 2;
  const halfHeight = NEXT_TARGET_BOX.height / 2;
  const samplePoints = [
    { x: 0, z: 0 },
    { x: -halfWidth, z: -halfHeight },
    { x: halfWidth, z: -halfHeight },
    { x: halfWidth, z: halfHeight },
    { x: -halfWidth, z: halfHeight },
  ];
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(CHASSIS_VISION.targetFovDeg / 2));
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let usablePoints = 0;
  let centerDepth = Number.POSITIVE_INFINITY;
  let centerGroundRange = Number.POSITIVE_INFINITY;

  samplePoints.forEach((point, index) => {
    targetVisionWorldPoint.set(
      NEXT_TARGET_BOX.center.x + point.x - HALF_FIELD,
      0.58,
      NEXT_TARGET_BOX.center.y + point.z - HALF_FIELD,
    );
    targetVisionLocalPoint
      .copy(targetVisionWorldPoint)
      .sub(targetVisionCameraPosition)
      .applyQuaternion(targetVisionCameraInverse);

    const depth = -targetVisionLocalPoint.z;
    if (depth <= 1) {
      return;
    }

    const normalizedX = targetVisionLocalPoint.x / (depth * tanHalfFov * CHASSIS_VISION.aspect);
    const normalizedY = targetVisionLocalPoint.y / (depth * tanHalfFov);
    minX = Math.min(minX, normalizedX);
    maxX = Math.max(maxX, normalizedX);
    minY = Math.min(minY, normalizedY);
    maxY = Math.max(maxY, normalizedY);
    usablePoints += 1;

    if (index === 0) {
      centerDepth = depth;
      centerGroundRange = Math.hypot(targetVisionLocalPoint.x, targetVisionLocalPoint.z);
    }
  });

  if (usablePoints < 3 || !Number.isFinite(minX) || !Number.isFinite(centerDepth)) {
    targetVision = createLostTargetObservation(timestampMs);
    return;
  }

  const clampedMinX = THREE.MathUtils.clamp(minX, -1, 1);
  const clampedMaxX = THREE.MathUtils.clamp(maxX, -1, 1);
  const clampedMinY = THREE.MathUtils.clamp(minY, -1, 1);
  const clampedMaxY = THREE.MathUtils.clamp(maxY, -1, 1);
  const overlapWidth = Math.max(0, clampedMaxX - clampedMinX);
  const overlapHeight = Math.max(0, clampedMaxY - clampedMinY);
  const area = overlapWidth * overlapHeight;
  const offsetX = THREE.MathUtils.clamp((minX + maxX) / 2, -1.2, 1.2);
  const rangeCm = THREE.MathUtils.clamp(
    centerGroundRange + randomNormal(CHASSIS_VISION.rangeNoiseCm),
    0,
    160,
  );
  const visible =
    area > 0.002 &&
    maxX > -1 &&
    minX < 1 &&
    maxY > -1 &&
    minY < 1 &&
    centerDepth < 150;

  targetVision = {
    visible,
    offsetX,
    rangeCm,
    area,
    confidence: visible ? THREE.MathUtils.clamp(area * 18, 0.08, 1) : 0,
    timestampMs,
  };
}

function updateA4PoseSensor(timestampMs: number) {
  if (!vehicleCameraRig || !targetA4Frame) {
    setLostA4PoseEstimate(timestampMs);
    lastA4PoseSolveMs = Number.NEGATIVE_INFINITY;
    return;
  }

  if (timestampMs - lastA4PoseSolveMs < A4_POSE_FILTER.solveIntervalMs) {
    return;
  }
  lastA4PoseSolveMs = timestampMs;

  scene.updateMatrixWorld(true);
  vehicleCameraRig.gimbalAnchor.getWorldPosition(a4CameraPosition);
  vehicleCameraRig.gimbalAnchor.getWorldQuaternion(a4CameraQuaternion);
  a4CameraInverse.copy(a4CameraQuaternion).invert();
  targetA4Frame.getWorldPosition(a4TargetPosition);
  targetA4Frame.getWorldQuaternion(a4TargetQuaternion);

  const objectPoints = getA4ObjectPoints();
  const observations: A4CornerObservation[] = [];
  const normalizedPoints: PlanPoint[] = [];
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(A4_TARGET_POSE.fovDeg / 2));
  let cornerCount = 0;
  let distanceCm = Number.POSITIVE_INFINITY;

  for (const point of objectPoints) {
    a4WorldPoint
      .set(point.x, point.y, 0)
      .applyQuaternion(a4TargetQuaternion)
      .add(a4TargetPosition);
    a4LocalPoint.copy(a4WorldPoint).sub(a4CameraPosition).applyQuaternion(a4CameraInverse);

    const depth = -a4LocalPoint.z;
    if (depth <= 1 || depth > A4_TARGET_POSE.maxRangeCm) {
      observations.push({ imageX: Number.NaN, imageY: Number.NaN, inFrame: false });
      normalizedPoints.push({ x: 0, y: 0 });
      continue;
    }

    const normalizedX = a4LocalPoint.x / depth;
    const normalizedY = a4LocalPoint.y / depth;
    const ndcX = normalizedX / (tanHalfFov * A4_TARGET_POSE.aspect);
    const ndcY = normalizedY / tanHalfFov;
    const imageX =
      (ndcX * 0.5 + 0.5) * A4_TARGET_POSE.imageWidthPx +
      randomNormal(A4_TARGET_POSE.cornerNoisePx);
    const imageY =
      (0.5 - ndcY * 0.5) * A4_TARGET_POSE.imageHeightPx +
      randomNormal(A4_TARGET_POSE.cornerNoisePx);
    const inFrame =
      imageX >= -A4_TARGET_POSE.cornerMarginPx &&
      imageX <= A4_TARGET_POSE.imageWidthPx + A4_TARGET_POSE.cornerMarginPx &&
      imageY >= -A4_TARGET_POSE.cornerMarginPx &&
      imageY <= A4_TARGET_POSE.imageHeightPx + A4_TARGET_POSE.cornerMarginPx;

    observations.push({ imageX, imageY, inFrame });
    normalizedPoints.push(pixelToNormalizedCameraPoint(imageX, imageY));
    if (inFrame) {
      cornerCount += 1;
    }
  }

  if (cornerCount < 4) {
    setLostA4PoseEstimate(timestampMs, cornerCount, observations);
    return;
  }

  // Past this point the solver only receives noisy corner pixels plus known A4/map geometry.
  const homography = solvePlanarHomography(objectPoints, normalizedPoints);
  const pose = homography ? decomposePlanarHomography(homography) : null;
  if (!pose || pose.translation.z <= 0) {
    setLostA4PoseEstimate(timestampMs, cornerCount, observations);
    return;
  }

  distanceCm = pose.translation.length();
  const reprojectionErrorPx = computeA4ReprojectionErrorPx(pose, objectPoints, observations);
  const cameraWorld = estimateCameraWorldPoseFromA4(pose);
  const carWorld = estimateCarWorldPoseFromCamera(cameraWorld.position, cameraWorld.quaternion);
  const confidence = THREE.MathUtils.clamp(
    1 - reprojectionErrorPx / 12,
    0,
    1,
  );
  const locked = confidence >= A4_TARGET_POSE.minConfidence;
  const yawRad = yawFromQuaternion(carWorld.quaternion);

  a4PoseEstimate = filterA4PoseEstimate({
    locked,
    cornerCount,
    confidence,
    distanceCm,
    reprojectionErrorPx,
    carPlanX: carWorld.position.x + HALF_FIELD,
    carPlanY: carWorld.position.z + HALF_FIELD,
    carYawRad: yawRad,
    timestampMs,
    corners: observations,
  });
  updateA4PoseMarker();
}

function filterA4PoseEstimate(rawEstimate: A4PoseEstimate): A4PoseEstimate {
  if (!rawEstimate.locked) {
    if (
      a4PoseFilter.initialized &&
      rawEstimate.timestampMs - a4PoseFilter.lastUpdateMs <= A4_POSE_FILTER.lostHoldMs
    ) {
      return {
        ...a4PoseEstimate,
        locked: true,
        cornerCount: rawEstimate.cornerCount,
        confidence: a4PoseEstimate.confidence * 0.86,
        reprojectionErrorPx: rawEstimate.reprojectionErrorPx,
        timestampMs: rawEstimate.timestampMs,
        corners: rawEstimate.corners,
      };
    }

    resetA4PoseFilter();
    return rawEstimate;
  }

  if (!a4PoseFilter.initialized) {
    a4PoseFilter.initialized = true;
    a4PoseFilter.carPlanX = rawEstimate.carPlanX;
    a4PoseFilter.carPlanY = rawEstimate.carPlanY;
    a4PoseFilter.carYawRad = rawEstimate.carYawRad;
    a4PoseFilter.distanceCm = rawEstimate.distanceCm;
    a4PoseFilter.confidence = rawEstimate.confidence;
    a4PoseFilter.lastUpdateMs = rawEstimate.timestampMs;
    return rawEstimate;
  }

  const deltaMs = Math.max(1, rawEstimate.timestampMs - a4PoseFilter.lastUpdateMs);
  const positionAlpha = filterAlpha(deltaMs, A4_POSE_FILTER.positionTimeConstantMs);
  const yawAlpha = filterAlpha(deltaMs, A4_POSE_FILTER.yawTimeConstantMs);
  const scalarAlpha = filterAlpha(deltaMs, A4_POSE_FILTER.scalarTimeConstantMs);
  const nextPlanX = THREE.MathUtils.lerp(
    a4PoseFilter.carPlanX,
    rawEstimate.carPlanX,
    positionAlpha,
  );
  const nextPlanY = THREE.MathUtils.lerp(
    a4PoseFilter.carPlanY,
    rawEstimate.carPlanY,
    positionAlpha,
  );
  const positionStep = limitPositionStep(
    a4PoseFilter.carPlanX,
    a4PoseFilter.carPlanY,
    nextPlanX,
    nextPlanY,
    maxA4PositionStepCm(deltaMs),
  );
  const yawStep = THREE.MathUtils.clamp(
    shortestAngleDelta(a4PoseFilter.carYawRad, rawEstimate.carYawRad) * yawAlpha,
    -maxA4YawStepRad(deltaMs),
    maxA4YawStepRad(deltaMs),
  );

  a4PoseFilter.carPlanX = positionStep.x;
  a4PoseFilter.carPlanY = positionStep.y;
  a4PoseFilter.carYawRad = normalizeAngle(a4PoseFilter.carYawRad + yawStep);
  a4PoseFilter.distanceCm = THREE.MathUtils.lerp(
    a4PoseFilter.distanceCm,
    rawEstimate.distanceCm,
    scalarAlpha,
  );
  a4PoseFilter.confidence = THREE.MathUtils.lerp(
    a4PoseFilter.confidence,
    rawEstimate.confidence,
    scalarAlpha,
  );
  a4PoseFilter.lastUpdateMs = rawEstimate.timestampMs;

  return {
    ...rawEstimate,
    confidence: a4PoseFilter.confidence,
    distanceCm: a4PoseFilter.distanceCm,
    carPlanX: a4PoseFilter.carPlanX,
    carPlanY: a4PoseFilter.carPlanY,
    carYawRad: a4PoseFilter.carYawRad,
  };
}

function filterAlpha(deltaMs: number, timeConstantMs: number): number {
  return THREE.MathUtils.clamp(
    1 - Math.exp(-deltaMs / timeConstantMs),
    A4_POSE_FILTER.minAlpha,
    A4_POSE_FILTER.maxAlpha,
  );
}

function limitPositionStep(
  fromX: number,
  fromY: number,
  toX: number,
  toY: number,
  maxStepCm: number,
): PlanPoint {
  const dx = toX - fromX;
  const dy = toY - fromY;
  const distance = Math.hypot(dx, dy);
  if (distance <= maxStepCm || distance <= 1e-6) {
    return { x: toX, y: toY };
  }

  const scale = maxStepCm / distance;
  return {
    x: fromX + dx * scale,
    y: fromY + dy * scale,
  };
}

function maxA4PositionStepCm(deltaMs: number): number {
  if (!isVehicleCommandedMoving()) {
    return A4_POSE_FILTER.stationaryStepCm;
  }

  return (
    (DRIVE_SPEED * deltaMs * A4_POSE_FILTER.movingStepScale) / 1000 +
    A4_POSE_FILTER.movingStepPaddingCm
  );
}

function maxA4YawStepRad(deltaMs: number): number {
  if (!isVehicleCommandedMoving()) {
    return THREE.MathUtils.degToRad(A4_POSE_FILTER.stationaryYawStepDeg);
  }

  return (TURN_SPEED * deltaMs * A4_POSE_FILTER.movingYawStepScale) / 1000;
}

function isVehicleCommandedMoving(): boolean {
  const command = ultrasonicRig?.avoidance;
  if (!command) {
    return false;
  }

  return Math.abs(command.driveAxis) > 0.03 || Math.abs(command.turnAxis) > 0.03;
}

function shortestAngleDelta(fromRad: number, toRad: number): number {
  return normalizeAngle(toRad - fromRad);
}

function normalizeAngle(angleRad: number): number {
  return Math.atan2(Math.sin(angleRad), Math.cos(angleRad));
}

function getA4ObjectPoints(): PlanPoint[] {
  const halfWidth = A4_TARGET_POSE.widthCm / 2;
  const halfHeight = A4_TARGET_POSE.heightCm / 2;
  return [
    { x: -halfWidth, y: halfHeight },
    { x: halfWidth, y: halfHeight },
    { x: halfWidth, y: -halfHeight },
    { x: -halfWidth, y: -halfHeight },
  ];
}

function pixelToNormalizedCameraPoint(imageX: number, imageY: number): PlanPoint {
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(A4_TARGET_POSE.fovDeg / 2));
  const ndcX = (imageX / A4_TARGET_POSE.imageWidthPx) * 2 - 1;
  const ndcY = 1 - (imageY / A4_TARGET_POSE.imageHeightPx) * 2;
  return {
    x: ndcX * tanHalfFov * A4_TARGET_POSE.aspect,
    y: ndcY * tanHalfFov,
  };
}

function normalizedCameraPointToPixel(point: PlanPoint): PlanPoint {
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(A4_TARGET_POSE.fovDeg / 2));
  const ndcX = point.x / (tanHalfFov * A4_TARGET_POSE.aspect);
  const ndcY = point.y / tanHalfFov;
  return {
    x: (ndcX * 0.5 + 0.5) * A4_TARGET_POSE.imageWidthPx,
    y: (0.5 - ndcY * 0.5) * A4_TARGET_POSE.imageHeightPx,
  };
}

function solvePlanarHomography(
  objectPoints: PlanPoint[],
  imagePoints: PlanPoint[],
): number[] | null {
  const matrix: number[][] = [];
  const rhs: number[] = [];

  objectPoints.forEach((objectPoint, index) => {
    const imagePoint = imagePoints[index];
    const x = imagePoint.x;
    const y = imagePoint.y;
    const X = objectPoint.x;
    const Y = objectPoint.y;
    matrix.push([X, Y, 1, 0, 0, 0, -x * X, -x * Y]);
    rhs.push(x);
    matrix.push([0, 0, 0, X, Y, 1, -y * X, -y * Y]);
    rhs.push(y);
  });

  const solved = solveLinearSystem(matrix, rhs);
  return solved ? [...solved, 1] : null;
}

function solveLinearSystem(matrix: number[][], rhs: number[]): number[] | null {
  const size = rhs.length;
  const augmented = matrix.map((row, index) => [...row, rhs[index]]);

  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) {
        pivot = row;
      }
    }

    if (Math.abs(augmented[pivot][column]) < 1e-9) {
      return null;
    }

    if (pivot !== column) {
      [augmented[pivot], augmented[column]] = [augmented[column], augmented[pivot]];
    }

    const pivotValue = augmented[column][column];
    for (let item = column; item <= size; item += 1) {
      augmented[column][item] /= pivotValue;
    }

    for (let row = 0; row < size; row += 1) {
      if (row === column) {
        continue;
      }
      const factor = augmented[row][column];
      for (let item = column; item <= size; item += 1) {
        augmented[row][item] -= factor * augmented[column][item];
      }
    }
  }

  return augmented.map((row) => row[size]);
}

function decomposePlanarHomography(h: number[]): PlanarPoseSolution | null {
  const h1 = new THREE.Vector3(h[0], h[3], h[6]);
  const h2 = new THREE.Vector3(h[1], h[4], h[7]);
  const h3 = new THREE.Vector3(h[2], h[5], h[8]);
  const h1Length = h1.length();
  const h2Length = h2.length();

  if (h1Length < 1e-6 || h2Length < 1e-6) {
    return null;
  }

  const scaleSign = h3.z < 0 ? -1 : 1;
  const scale = (2 / (h1Length + h2Length)) * scaleSign;
  const r1 = h1.multiplyScalar(scale).normalize();
  const r2 = h2.multiplyScalar(scale);
  r2.addScaledVector(r1, -r2.dot(r1)).normalize();
  const r3 = new THREE.Vector3().crossVectors(r1, r2).multiplyScalar(-1).normalize();
  const translation = h3.multiplyScalar(scale);
  const cameraInTarget = new THREE.Vector3(
    -r1.dot(translation),
    -r2.dot(translation),
    -r3.dot(translation),
  );

  return { r1, r2, r3, translation, cameraInTarget };
}

function computeA4ReprojectionErrorPx(
  pose: PlanarPoseSolution,
  objectPoints: PlanPoint[],
  observations: A4CornerObservation[],
): number {
  let sum = 0;
  let count = 0;

  objectPoints.forEach((point, index) => {
    const cameraX = pose.r1.x * point.x + pose.r2.x * point.y + pose.translation.x;
    const cameraY = pose.r1.y * point.x + pose.r2.y * point.y + pose.translation.y;
    const cameraZ = pose.r1.z * point.x + pose.r2.z * point.y + pose.translation.z;
    if (cameraZ <= 0) {
      return;
    }
    const projected = normalizedCameraPointToPixel({
      x: cameraX / cameraZ,
      y: cameraY / cameraZ,
    });
    const observation = observations[index];
    sum += Math.hypot(projected.x - observation.imageX, projected.y - observation.imageY);
    count += 1;
  });

  return count > 0 ? sum / count : Number.POSITIVE_INFINITY;
}

function estimateCameraWorldPoseFromA4(pose: PlanarPoseSolution): {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
} {
  const localXInTarget = new THREE.Vector3(pose.r1.x, pose.r2.x, pose.r3.x);
  const localYInTarget = new THREE.Vector3(pose.r1.y, pose.r2.y, pose.r3.y);
  const localZInTarget = new THREE.Vector3(-pose.r1.z, -pose.r2.z, -pose.r3.z);
  const localXWorld = localXInTarget.applyQuaternion(a4TargetQuaternion).normalize();
  const localYWorld = localYInTarget.applyQuaternion(a4TargetQuaternion).normalize();
  const localZWorld = localZInTarget.applyQuaternion(a4TargetQuaternion).normalize();

  a4EstimatedCameraWorld
    .copy(pose.cameraInTarget)
    .applyQuaternion(a4TargetQuaternion)
    .add(a4TargetPosition);
  a4BasisMatrix.makeBasis(localXWorld, localYWorld, localZWorld);
  a4EstimatedCameraQuaternion.setFromRotationMatrix(a4BasisMatrix).normalize();

  return {
    position: a4EstimatedCameraWorld,
    quaternion: a4EstimatedCameraQuaternion,
  };
}

function estimateCarWorldPoseFromCamera(
  cameraWorldPosition: THREE.Vector3,
  cameraWorldQuaternion: THREE.Quaternion,
): { position: THREE.Vector3; quaternion: THREE.Quaternion } {
  if (!vehicleCameraRig) {
    return {
      position: a4EstimatedCarWorld.set(Number.NaN, Number.NaN, Number.NaN),
      quaternion: a4EstimatedCarQuaternion.identity(),
    };
  }

  a4CarMatrixInverse.copy(vehicleCameraRig.car.matrixWorld).invert();
  a4CameraLocalMatrix.multiplyMatrices(
    a4CarMatrixInverse,
    vehicleCameraRig.gimbalAnchor.matrixWorld,
  );
  a4MeasuredCameraLocalPosition.setFromMatrixPosition(a4CameraLocalMatrix);
  a4MeasuredCameraLocalQuaternion.setFromRotationMatrix(a4CameraLocalMatrix);

  a4EstimatedCarQuaternion
    .copy(cameraWorldQuaternion)
    .multiply(a4MeasuredCameraLocalQuaternion.clone().invert())
    .normalize();
  a4CameraOffsetWorld
    .copy(a4MeasuredCameraLocalPosition)
    .applyQuaternion(a4EstimatedCarQuaternion);
  a4EstimatedCarWorld.copy(cameraWorldPosition).sub(a4CameraOffsetWorld);

  return {
    position: a4EstimatedCarWorld,
    quaternion: a4EstimatedCarQuaternion,
  };
}

function yawFromQuaternion(quaternion: THREE.Quaternion): number {
  a4Forward.set(0, 0, -1).applyQuaternion(quaternion).normalize();
  return Math.atan2(-a4Forward.x, -a4Forward.z);
}

function updateA4PoseMarker() {
  if (!a4PoseMarker) {
    return;
  }

  a4PoseMarker.visible = a4PoseEstimate.locked;
  if (!a4PoseEstimate.locked) {
    return;
  }

  a4PoseMarker.position.set(
    a4PoseEstimate.carPlanX - HALF_FIELD,
    0.62,
    a4PoseEstimate.carPlanY - HALF_FIELD,
  );
  a4PoseMarker.rotation.y = a4PoseEstimate.carYawRad;
}

function updateUltrasonicRig(delta: number) {
  if (!ultrasonicRig) {
    return;
  }

  const nextAngle =
    ultrasonicRig.servoAngleDeg +
    ultrasonicRig.servoDirection * HCSR04.servoSpeedDegPerSecond * delta;
  if (nextAngle >= HCSR04.servoMaxDeg) {
    ultrasonicRig.servoAngleDeg = HCSR04.servoMaxDeg;
    ultrasonicRig.servoDirection = -1;
  } else if (nextAngle <= HCSR04.servoMinDeg) {
    ultrasonicRig.servoAngleDeg = HCSR04.servoMinDeg;
    ultrasonicRig.servoDirection = 1;
  } else {
    ultrasonicRig.servoAngleDeg = nextAngle;
  }
  ultrasonicRig.servoPivot.rotation.y = THREE.MathUtils.degToRad(ultrasonicRig.servoAngleDeg);

  const now = performance.now();
  if (now - ultrasonicRig.lastPingMs >= HCSR04.pingIntervalMs) {
    ultrasonicRig.lastPingMs = now;
    ultrasonicRig.reading = simulateUltrasonicPing(ultrasonicRig, now);
    ultrasonicRig.scanSamples.push(ultrasonicRig.reading);
    ultrasonicRig.scanSamples = ultrasonicRig.scanSamples.filter(
      (sample) => now - sample.timestampMs <= SCAN_SAMPLE_TTL_MS,
    );
  }

  updateUltrasonicBeamVisual(ultrasonicRig);
}

function simulateUltrasonicPing(rig: UltrasonicRig, timestampMs: number): UltrasonicReading {
  scene.updateMatrixWorld(true);
  rig.transducer.getWorldPosition(ultrasonicOrigin);
  rig.transducer.getWorldQuaternion(scratchQuaternion);
  ultrasonicDirection.set(0, 0, -1).applyQuaternion(scratchQuaternion).normalize();

  let nearestDistance = Number.POSITIVE_INFINITY;
  const beamRadians = THREE.MathUtils.degToRad(HCSR04.beamAngleDeg);
  const sampleCount = Math.max(1, HCSR04.sampleRays);

  for (let index = 0; index < sampleCount; index += 1) {
    const sampleOffset = sampleCount === 1 ? 0 : index / (sampleCount - 1) - 0.5;
    ultrasonicSampleDirection
      .copy(ultrasonicDirection)
      .applyAxisAngle(ultrasonicWorldUp, sampleOffset * beamRadians)
      .normalize();

    rig.raycaster.set(ultrasonicOrigin, ultrasonicSampleDirection);
    const hit = rig.raycaster.intersectObjects(ultrasonicTargets, false)[0];
    if (hit && hit.distance < nearestDistance) {
      nearestDistance = hit.distance;
    }
  }

  if (
    !Number.isFinite(nearestDistance) ||
    nearestDistance > HCSR04.maxRangeCm ||
    Math.random() < HCSR04.dropoutProbability
  ) {
    return createTimeoutReading(rig.servoAngleDeg, timestampMs);
  }

  const noisyDistance = THREE.MathUtils.clamp(
    nearestDistance + randomNormal(HCSR04.noiseStdCm),
    HCSR04.minRangeCm,
    HCSR04.maxRangeCm,
  );
  const distanceCm = Math.round(noisyDistance * 10) / 10;
  return {
    angleDeg: rig.servoAngleDeg,
    distanceCm,
    echoUs: (distanceCm * 2) / HCSR04.speedOfSoundCmPerUs,
    valid: true,
    timeout: false,
    timestampMs,
  };
}

function randomNormal(stdDev: number): number {
  const u = Math.max(Number.EPSILON, Math.random());
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * stdDev;
}

function updateUltrasonicBeamVisual(rig: UltrasonicRig) {
  scene.updateMatrixWorld(true);
  rig.transducer.getWorldPosition(ultrasonicOrigin);
  rig.transducer.getWorldQuaternion(scratchQuaternion);
  ultrasonicDirection.set(0, 0, -1).applyQuaternion(scratchQuaternion).normalize();

  const length = rig.reading.valid ? rig.reading.distanceCm : HCSR04.maxRangeCm;
  const halfBeamRadians = THREE.MathUtils.degToRad(HCSR04.beamAngleDeg / 2);
  const positions = rig.beamLines.geometry.getAttribute("position") as THREE.BufferAttribute;
  const array = positions.array as Float32Array;

  [-halfBeamRadians, 0, halfBeamRadians].forEach((angle, index) => {
    ultrasonicSampleDirection
      .copy(ultrasonicDirection)
      .applyAxisAngle(ultrasonicWorldUp, angle)
      .normalize();
    ultrasonicBeamEnd.copy(ultrasonicOrigin).addScaledVector(ultrasonicSampleDirection, length);
    const offset = index * 6;
    array[offset] = ultrasonicOrigin.x;
    array[offset + 1] = ultrasonicOrigin.y;
    array[offset + 2] = ultrasonicOrigin.z;
    array[offset + 3] = ultrasonicBeamEnd.x;
    array[offset + 4] = ultrasonicBeamEnd.y;
    array[offset + 5] = ultrasonicBeamEnd.z;
  });

  positions.needsUpdate = true;
  rig.beamLines.geometry.computeBoundingSphere();
  rig.hitMarker.visible = rig.reading.valid;
  if (rig.reading.valid) {
    rig.hitMarker.position.copy(ultrasonicOrigin).addScaledVector(ultrasonicDirection, length);
  }
}

function getSectorClearance(rig: UltrasonicRig, minAngleDeg: number, maxAngleDeg: number): number {
  const now = performance.now();
  let clearance: number = HCSR04.maxRangeCm;
  let hasSample = false;

  for (const sample of rig.scanSamples) {
    if (
      now - sample.timestampMs <= SCAN_SAMPLE_TTL_MS &&
      sample.angleDeg >= minAngleDeg &&
      sample.angleDeg <= maxAngleDeg
    ) {
      clearance = Math.min(clearance, sample.distanceCm);
      hasSample = true;
    }
  }

  return hasSample ? clearance : HCSR04.maxRangeCm;
}

function getLatestAngleDistance(rig: UltrasonicRig, angleDeg: number): number {
  const now = performance.now();
  const tolerance = SCAN_BIN_STEP_DEG / 2 + 1;
  let newest: ScanSample | null = null;

  for (const sample of rig.scanSamples) {
    if (
      now - sample.timestampMs <= SCAN_SAMPLE_TTL_MS &&
      Math.abs(sample.angleDeg - angleDeg) <= tolerance &&
      (!newest || sample.timestampMs > newest.timestampMs)
    ) {
      newest = sample;
    }
  }

  return newest?.distanceCm ?? HCSR04.maxRangeCm;
}

function computeAvoidanceCommand(
  manual: boolean,
  manualDriveAxis: number,
  manualTurnAxis: number,
): AvoidanceCommand {
  if (!ultrasonicRig) {
    return {
      mode: "无传感器",
      driveAxis: manualDriveAxis,
      turnAxis: manualTurnAxis,
      frontCm: HCSR04.maxRangeCm,
      leftCm: HCSR04.maxRangeCm,
      rightCm: HCSR04.maxRangeCm,
      manual,
    };
  }

  const frontCm = getSectorClearance(ultrasonicRig, -16, 16);
  const leftCm = getSectorClearance(ultrasonicRig, 22, HCSR04.servoMaxDeg);
  const rightCm = getSectorClearance(ultrasonicRig, HCSR04.servoMinDeg, -22);

  if (manual) {
    return {
      mode: "手动接管",
      driveAxis: manualDriveAxis,
      turnAxis: manualTurnAxis,
      frontCm,
      leftCm,
      rightCm,
      manual: true,
    };
  }

  if (!ultrasonicRig.autoAvoidance) {
    return {
      mode: "待命",
      driveAxis: 0,
      turnAxis: 0,
      frontCm,
      leftCm,
      rightCm,
      manual: false,
    };
  }

  const sideDelta = leftCm - rightCm;
  if (Math.abs(sideDelta) > 3.5) {
    ultrasonicRig.preferredTurnAxis = sideDelta > 0 ? 1 : -1;
  }

  const now = performance.now();
  const visionFresh = now - targetVision.timestampMs <= CHASSIS_VISION.staleMs;
  const hasTargetVision =
    targetVision.visible && visionFresh && targetVision.confidence >= CHASSIS_VISION.minConfidence;
  const arrivedByVision =
    hasTargetVision &&
    navigationState.odomDistanceCm >= OPEN_LOOP_NAV.visionStopOdomCm &&
    targetVision.rangeCm <= OPEN_LOOP_NAV.stopRangeCm;
  const arrivedByOpenLoop =
    !hasTargetVision && navigationState.odomDistanceCm >= OPEN_LOOP_NAV.odomStopCm;

  if (arrivedByVision || arrivedByOpenLoop) {
    navigationState.phase = arrivedByVision ? "视觉到达黑框" : "开环到达黑框";
    return {
      mode: navigationState.phase,
      driveAxis: 0,
      turnAxis: 0,
      frontCm,
      leftCm,
      rightCm,
      manual: false,
    };
  }

  const visionSteerWeight = THREE.MathUtils.clamp(
    (navigationState.odomDistanceCm - 28) / 48,
    0.24,
    1,
  );
  const visualTurnAxis = hasTargetVision
    ? THREE.MathUtils.clamp(-targetVision.offsetX * 0.58 * visionSteerWeight, -0.4, 0.4)
    : 0;
  const openLoopTurnAxis = THREE.MathUtils.clamp(-navigationState.headingEstimateRad * 0.45, -0.2, 0.2);
  let mode = hasTargetVision ? "视觉对准黑框" : "开环前进";
  let driveAxis =
    hasTargetVision && targetVision.rangeCm < OPEN_LOOP_NAV.slowRangeCm
      ? 0.38
      : hasTargetVision
        ? 0.54
        : 0.62;
  let turnAxis =
    hasTargetVision
      ? THREE.MathUtils.clamp(visualTurnAxis + sideDelta / 260, -0.46, 0.46)
      : THREE.MathUtils.clamp(openLoopTurnAxis + sideDelta / 260, -0.3, 0.3);

  if (frontCm < HCSR04.hardStopCm) {
    mode = "近距绕障";
    driveAxis = 0.08;
    turnAxis = THREE.MathUtils.clamp(
      visualTurnAxis * 0.18 + openLoopTurnAxis * 0.16 + ultrasonicRig.preferredTurnAxis * 0.58,
      -0.64,
      0.64,
    );
  } else if (frontCm < HCSR04.stopCm) {
    mode = "前进绕障";
    driveAxis = 0.24;
    turnAxis = THREE.MathUtils.clamp(
      visualTurnAxis * 0.28 +
        openLoopTurnAxis * 0.18 +
        ultrasonicRig.preferredTurnAxis * 0.48 +
        sideDelta / 240,
      -0.62,
      0.62,
    );
  } else if (frontCm < HCSR04.cautionCm) {
    mode = "轻微避障";
    driveAxis = 0.46;
    turnAxis = THREE.MathUtils.clamp(
      visualTurnAxis * 0.42 +
        openLoopTurnAxis * 0.22 +
        ultrasonicRig.preferredTurnAxis * 0.26 +
        sideDelta / 280,
      -0.52,
      0.52,
    );
  }

  navigationState.phase = mode;
  return {
    mode,
    driveAxis,
    turnAxis,
    frontCm,
    leftCm,
    rightCm,
    manual: false,
  };
}

function updateSensorPanel() {
  const rig = ultrasonicRig;
  if (!rig) {
    return;
  }

  const reading = rig.reading;
  sensorPanel.autoToggle.checked = rig.autoAvoidance;
  sensorPanel.distanceValue.textContent = reading.valid
    ? `${reading.distanceCm.toFixed(1)} cm`
    : `>${HCSR04.maxRangeCm} cm`;
  sensorPanel.servoValue.textContent = `${Math.round(rig.servoAngleDeg)}°`;
  sensorPanel.echoValue.textContent = `${Math.round(reading.echoUs)} us`;
  sensorPanel.statusValue.textContent = reading.timeout ? "超量程" : "有效回波";
  sensorPanel.modeValue.textContent = rig.avoidance.mode;
  sensorPanel.frontValue.textContent = formatClearance(rig.avoidance.frontCm);
  sensorPanel.leftValue.textContent = formatClearance(rig.avoidance.leftCm);
  sensorPanel.rightValue.textContent = formatClearance(rig.avoidance.rightCm);
  sensorPanel.navValue.textContent = navigationState.phase;
  sensorPanel.visionValue.textContent = targetVision.visible
    ? `${Math.round(targetVision.confidence * 100)}%`
    : "未锁定";
  sensorPanel.visionOffsetValue.textContent = targetVision.visible
    ? `${Math.round(targetVision.offsetX * 100)}%`
    : "--";
  sensorPanel.visionRangeValue.textContent = targetVision.visible
    ? `${targetVision.rangeCm.toFixed(0)} cm`
    : "--";
  sensorPanel.pnpStateValue.textContent = a4PoseEstimate.locked
    ? `${a4PoseEstimate.cornerCount}/4 ${Math.round(a4PoseEstimate.confidence * 100)}%`
    : `${a4PoseEstimate.cornerCount}/4 未锁定`;
  sensorPanel.pnpPositionValue.textContent = a4PoseEstimate.locked
    ? `${a4PoseEstimate.carPlanX.toFixed(0)},${a4PoseEstimate.carPlanY.toFixed(0)}`
    : "--";
  sensorPanel.pnpYawValue.textContent = a4PoseEstimate.locked
    ? `${Math.round(THREE.MathUtils.radToDeg(a4PoseEstimate.carYawRad))}°`
    : "--";
  sensorPanel.pnpErrorValue.textContent = a4PoseEstimate.locked
    ? `${a4PoseEstimate.reprojectionErrorPx.toFixed(1)} px`
    : "--";

  sensorPanel.bars.forEach((bar) => {
    const distance = getLatestAngleDistance(rig, bar.angleDeg);
    const level = THREE.MathUtils.clamp(distance / HCSR04.maxRangeCm, 0.06, 1);
    bar.fill.style.height = `${Math.round(level * 100)}%`;
    bar.root.classList.toggle(
      "is-active",
      Math.abs(bar.angleDeg - rig.servoAngleDeg) <= SCAN_BIN_STEP_DEG / 2,
    );
    bar.root.dataset.risk =
      distance < HCSR04.stopCm ? "near" : distance < HCSR04.cautionCm ? "warn" : "clear";
  });

  sceneHost.dataset.ultrasonic = JSON.stringify({
    angleDeg: Number(rig.servoAngleDeg.toFixed(1)),
    distanceCm: reading.valid ? reading.distanceCm : null,
    echoUs: Number(reading.echoUs.toFixed(0)),
    timeout: reading.timeout,
    mode: rig.avoidance.mode,
    frontCm: Number(rig.avoidance.frontCm.toFixed(1)),
    leftCm: Number(rig.avoidance.leftCm.toFixed(1)),
    rightCm: Number(rig.avoidance.rightCm.toFixed(1)),
  });
  sceneHost.dataset.navigation = JSON.stringify({
    phase: navigationState.phase,
    odomDistanceCm: Number(navigationState.odomDistanceCm.toFixed(1)),
    headingEstimateRad: Number(navigationState.headingEstimateRad.toFixed(3)),
    visionVisible: targetVision.visible,
    visionOffsetX: Number(targetVision.offsetX.toFixed(3)),
    visionRangeCm: Number.isFinite(targetVision.rangeCm)
      ? Number(targetVision.rangeCm.toFixed(1))
      : null,
  });
  sceneHost.dataset.a4Pose = JSON.stringify({
    locked: a4PoseEstimate.locked,
    cornerCount: a4PoseEstimate.cornerCount,
    confidence: Number(a4PoseEstimate.confidence.toFixed(3)),
    distanceCm: Number.isFinite(a4PoseEstimate.distanceCm)
      ? Number(a4PoseEstimate.distanceCm.toFixed(1))
      : null,
    reprojectionErrorPx: Number.isFinite(a4PoseEstimate.reprojectionErrorPx)
      ? Number(a4PoseEstimate.reprojectionErrorPx.toFixed(2))
      : null,
    carPlanX: Number.isFinite(a4PoseEstimate.carPlanX)
      ? Number(a4PoseEstimate.carPlanX.toFixed(1))
      : null,
    carPlanY: Number.isFinite(a4PoseEstimate.carPlanY)
      ? Number(a4PoseEstimate.carPlanY.toFixed(1))
      : null,
    carYawDeg: Number.isFinite(a4PoseEstimate.carYawRad)
      ? Number(THREE.MathUtils.radToDeg(a4PoseEstimate.carYawRad).toFixed(1))
      : null,
  });
}

function formatClearance(value: number): string {
  return value >= HCSR04.maxRangeCm ? `>${HCSR04.maxRangeCm}` : value.toFixed(1);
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

  const manualDriveAxis = Number(driveKeys.forward) - Number(driveKeys.backward);
  const manualTurnAxis = Number(driveKeys.left) - Number(driveKeys.right);
  const manual = manualDriveAxis !== 0 || manualTurnAxis !== 0;
  const command = computeAvoidanceCommand(manual, manualDriveAxis, manualTurnAxis);
  const driveAxis = command.driveAxis;
  const turnAxis = command.turnAxis;

  if (ultrasonicRig) {
    ultrasonicRig.avoidance = command;
  }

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

  updateNavigationEstimate(delta, command);
}

function updateNavigationEstimate(delta: number, command: AvoidanceCommand) {
  if (command.manual || !ultrasonicRig?.autoAvoidance) {
    return;
  }

  navigationState.elapsedMs += delta * 1000;
  navigationState.odomDistanceCm += Math.max(0, command.driveAxis) * DRIVE_SPEED * delta;
  navigationState.headingEstimateRad += command.turnAxis * TURN_SPEED * delta;
  navigationState.headingEstimateRad = Math.atan2(
    Math.sin(navigationState.headingEstimateRad),
    Math.cos(navigationState.headingEstimateRad),
  );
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

function pointCameraObjectAt(source: THREE.Object3D, target: THREE.Vector3) {
  source.lookAt(target);
  source.rotateY(Math.PI);
  source.updateMatrixWorld(true);
}

function syncCameraFeeds() {
  if (!vehicleCameraRig) {
    return;
  }

  syncFeedFromObject(cameraFeeds[0], vehicleCameraRig.chassisAnchor);

  pointCameraObjectAt(vehicleCameraRig.gimbalAnchor, vehicleCameraRig.gimbalTarget);
  syncFeedFromObject(cameraFeeds[1], vehicleCameraRig.gimbalAnchor);
}

function animate() {
  const now = performance.now();
  const delta = Math.min((now - lastFrameTime) / 1000, 0.05);
  lastFrameTime = now;

  updateUltrasonicRig(delta);
  syncCameraFeeds();
  updateTargetVisionSensor(now);
  updateA4PoseSensor(now);
  updateVehicleMotion(delta);
  publishCarPose();
  syncCameraFeeds();
  updateSensorPanel();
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
  ultrasonicRig = addUltrasonicSensor(vehicleCameraRig.car);
  addTargetStand();
  a4PoseMarker = addA4PoseMarker();
}

window.addEventListener("resize", resize);
window.addEventListener("keydown", handleKeyDown);
window.addEventListener("keyup", handleKeyUp);
frameCamera();
publishCarPose();
syncCameraFeeds();
updateTargetVisionSensor(performance.now());
updateA4PoseSensor(performance.now());
updateSensorPanel();
animate();
