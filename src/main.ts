import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import "./styles.css";

const app = document.querySelector<HTMLDivElement>("#app");

if (!app) {
  throw new Error("Missing app root");
}

const FIELD_SIZE = 210;
const HALF_FIELD = FIELD_SIZE / 2;
const BLUE = 0x4f9be5;
const DARK_BLUE = 0x23649f;
const INK = "#14202b";
const ORANGE = 0xff7a1a;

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
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
app.appendChild(renderer.domElement);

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
sun.castShadow = true;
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

function createGroundPlane() {
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(FIELD_SIZE, FIELD_SIZE),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.86,
      metalness: 0,
    }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(FIELD_SIZE, 21, 0xd4e4ef, 0xe8f0f5);
  grid.position.y = 0.03;
  scene.add(grid);
}

function createLineMaterial(color = BLUE, dashed = false) {
  if (dashed) {
    return new THREE.LineDashedMaterial({
      color,
      dashSize: 4,
      gapSize: 2.6,
      linewidth: 1,
    });
  }

  return new THREE.LineBasicMaterial({ color, linewidth: 1 });
}

function addLine(
  points: PlanPoint[],
  color = BLUE,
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

  const fill = new THREE.Mesh(
    new THREE.PlaneGeometry(spec.width, spec.height),
    new THREE.MeshBasicMaterial({
      color: spec.fill ?? 0xeaf5ff,
      transparent: true,
      opacity: spec.fill === undefined ? 0.36 : 0.22,
      side: THREE.DoubleSide,
    }),
  );
  fill.rotation.x = -Math.PI / 2;
  fill.position.y = 0.06;
  group.add(fill);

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
    createLineMaterial(options.borderColor ?? BLUE, options.dashed),
  );
  if (options.dashed) {
    outline.computeLineDistances();
  }
  group.add(outline);

  const label = createGroundText(spec.label, spec.width * 0.82, spec.height * 0.72);
  label.position.y = 0.42;
  group.add(label);

  if (spec.heading) {
    group.add(createHeadingTriangle(spec.width, spec.height, spec.heading));
  }

  scene.add(group);
  return group;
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
      color: DARK_BLUE,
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
    BLUE,
    true,
    0.36,
  );

  const railMaterial = new THREE.MeshStandardMaterial({
    color: 0xdcebf7,
    roughness: 0.72,
    transparent: true,
    opacity: 0.68,
  });
  const railHeight = 3.5;
  const railThickness = 1.2;

  const topBottom = new THREE.BoxGeometry(FIELD_SIZE, railHeight, railThickness);
  const side = new THREE.BoxGeometry(railThickness, railHeight, FIELD_SIZE);

  const rails = [
    { geometry: topBottom, position: new THREE.Vector3(0, railHeight / 2, -HALF_FIELD) },
    { geometry: topBottom, position: new THREE.Vector3(0, railHeight / 2, HALF_FIELD) },
    { geometry: side, position: new THREE.Vector3(-HALF_FIELD, railHeight / 2, 0) },
    { geometry: side, position: new THREE.Vector3(HALF_FIELD, railHeight / 2, 0) },
  ];

  rails.forEach(({ geometry, position }) => {
    const rail = new THREE.Mesh(geometry, railMaterial);
    rail.position.copy(position);
    rail.castShadow = true;
    scene.add(rail);
  });
}

function addObstacleZone() {
  addPlanRectangle(
    {
      center: { x: FIELD_SIZE / 2, y: 127 },
      width: FIELD_SIZE,
      height: 36,
      label: "",
      fill: 0xf5fbff,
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
      fill: 0xf8fbff,
    },
    { borderColor: BLUE },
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

function addDimensionLine(
  start: PlanPoint,
  end: PlanPoint,
  label: string,
  labelOffset: PlanPoint = { x: 0, y: 0 },
) {
  addLine([start, end], BLUE, true, 0.5);
  addArrowHead(start, end);
  addArrowHead(end, start);

  addGroundLabel(
    label,
    {
      x: (start.x + end.x) / 2 + labelOffset.x,
      y: (start.y + end.y) / 2 + labelOffset.y,
    },
    14,
    7,
    0,
    "#111827",
  );
}

function addArrowHead(point: PlanPoint, toward: PlanPoint) {
  const direction = new THREE.Vector2(toward.x - point.x, toward.y - point.y).normalize();
  const normal = new THREE.Vector2(-direction.y, direction.x);
  const size = 3;
  const base = new THREE.Vector2(point.x + direction.x * size, point.y + direction.y * size);
  const vertices = [
    planToWorld(point, 0.58),
    planToWorld(
      { x: base.x + normal.x * size * 0.58, y: base.y + normal.y * size * 0.58 },
      0.58,
    ),
    planToWorld(
      { x: base.x - normal.x * size * 0.58, y: base.y - normal.y * size * 0.58 },
      0.58,
    ),
  ];
  const geometry = new THREE.BufferGeometry().setFromPoints(vertices);
  geometry.setIndex([0, 1, 2]);
  geometry.computeVertexNormals();
  scene.add(
    new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({
        color: BLUE,
        side: THREE.DoubleSide,
      }),
    ),
  );
}

function addDimensions() {
  addDimensionLine({ x: 20, y: 10 }, { x: 20, y: 0 }, "10cm", { x: 11, y: 0 });
  addDimensionLine({ x: 0, y: 10 + 10.5 }, { x: 20, y: 10 + 10.5 }, "20cm", {
    x: 0,
    y: -7,
  });
  addDimensionLine({ x: 105, y: 10 }, { x: 105, y: 0 }, "10cm", { x: -11, y: 0 });
  addDimensionLine({ x: 160, y: 10 }, { x: 160, y: 0 }, "10cm", { x: -10, y: 0 });
  addDimensionLine({ x: 0, y: 82 }, { x: 10, y: 82 }, "10cm", { x: 0, y: -7 });
  addDimensionLine(
    { x: FIELD_SIZE - 10, y: 82 },
    { x: FIELD_SIZE, y: 82 },
    "10cm",
    { x: 0, y: -7 },
  );
  addDimensionLine({ x: 34, y: 92.5 }, { x: 34, y: 110 }, "20cm", { x: 18, y: 0 });
  addDimensionLine(
    { x: FIELD_SIZE - 10, y: FIELD_SIZE - 14.85 },
    { x: FIELD_SIZE, y: FIELD_SIZE - 14.85 },
    "10cm",
    { x: 0,
      y: -7 },
  );
  addGroundLabel("45°", { x: 163, y: 49 }, 13, 7);
}

function addMobilePathHint() {
  addLine(
    [
      { x: 39, y: 82 },
      { x: 171, y: 82 },
    ],
    BLUE,
    true,
    0.35,
  );
  addArrowHead({ x: 39, y: 82 }, { x: 171, y: 82 });
  addArrowHead({ x: 171, y: 82 }, { x: 39, y: 82 });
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

function addCar() {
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

  scene.add(car);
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
    new THREE.LineBasicMaterial({ color: BLUE }),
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

function addWatermark() {
  const texture = createTextTexture("嘉立创杯电子设计赛", {
    color: "rgba(105, 167, 83, 0.22)",
    fontSize: 84,
    padding: 30,
  });
  const mark = new THREE.Mesh(
    new THREE.PlaneGeometry(168, 28),
    new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
    }),
  );
  mark.position.set(0, 0.08, 7);
  mark.rotation.x = -Math.PI / 2;
  mark.rotation.z = -Math.PI / 4;
  scene.add(mark);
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

function animate() {
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

createGroundPlane();
addFieldBoundary();
addObstacleZone();
addTargetArea();
addShootingPositions();
addDimensions();
addMobilePathHint();
addObstacles();
addCar();
addTargetStand();
addWatermark();

window.addEventListener("resize", resize);
frameCamera();
animate();
