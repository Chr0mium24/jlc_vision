import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

const FIELD_SIZE = 210;
const HALF_FIELD = FIELD_SIZE / 2;
const MAT_THICKNESS = 0.12;
const MAT_TOP_Y = 0.02;
const PRINT_BLACK = 0x151515;
const DASH_BLACK = 0x252525;
const ORANGE = 0xff7a1a;

export type CameraPose = {
  position: THREE.Vector3;
  forward: THREE.Vector3;
  up: THREE.Vector3;
};

export type CameraFeed = {
  id: "chassis" | "gimbal";
  label: string;
  fov: number;
  pose: CameraPose;
};

type CameraFeedPanelsProps = {
  feeds: CameraFeed[];
};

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

export function CameraFeedPanels({ feeds }: CameraFeedPanelsProps) {
  return (
    <div className="camera-feed-stack" aria-label="摄像头画面">
      {feeds.map((feed) => (
        <section className="camera-feed" key={feed.id}>
          <div className="camera-feed__head">{feed.label}</div>
          <CameraFeedScene feed={feed} />
        </section>
      ))}
    </div>
  );
}

function CameraFeedScene({ feed }: { feed: CameraFeed }) {
  return (
    <div className="camera-feed__viewport">
      <Canvas dpr={[1, 2]} gl={{ antialias: true }}>
        <color attach="background" args={["#eef2f5"]} />
        <ambientLight intensity={1.9} />
        <directionalLight position={[-80, 160, 80]} intensity={2.2} />
        <SyncedPerspectiveCamera feed={feed} />
        <primitive object={useMemo(() => createFeedWorldModel(), [])} />
      </Canvas>
    </div>
  );
}

function SyncedPerspectiveCamera({ feed }: { feed: CameraFeed }) {
  const cameraRef = useRef<THREE.PerspectiveCamera>(null);
  const lookTarget = useMemo(() => new THREE.Vector3(), []);
  const { set } = useThree();

  useEffect(() => {
    if (cameraRef.current) {
      set({ camera: cameraRef.current });
    }
  }, [set]);

  useFrame(() => {
    const camera = cameraRef.current;
    if (!camera) {
      return;
    }

    camera.position.copy(feed.pose.position);
    camera.up.copy(feed.pose.up);
    lookTarget.copy(feed.pose.position).add(feed.pose.forward);
    camera.lookAt(lookTarget);

    if (camera.fov !== feed.fov) {
      camera.fov = feed.fov;
      camera.updateProjectionMatrix();
    }
  });

  return <perspectiveCamera ref={cameraRef} near={0.1} far={1600} />;
}

function createFeedWorldModel(): THREE.Group {
  const world = new THREE.Group();

  world.add(createRoomFloor());
  world.add(createFieldMat());
  world.add(createFieldBoundary());
  world.add(createObstacleZone());
  world.add(
    createPrintedRect({
      center: { x: FIELD_SIZE / 2, y: 195 },
      width: 40,
      height: 30,
    }),
  );

  [
    { center: { x: 20 + 29.7 / 2, y: 10 + 21 / 2 }, width: 29.7, height: 21 },
    { center: { x: FIELD_SIZE / 2, y: 10 + 29.7 / 2 }, width: 21, height: 29.7 },
    { center: { x: 163, y: 27 }, width: 21, height: 29.7, rotation: Math.PI / 4 },
    { center: { x: 10 + 29.7 / 2, y: 82 }, width: 29.7, height: 21 },
    { center: { x: FIELD_SIZE - 10 - 29.7 / 2, y: 82 }, width: 29.7, height: 21 },
    {
      center: { x: FIELD_SIZE - 10 - 21 / 2, y: FIELD_SIZE - 29.7 / 2 },
      width: 21,
      height: 29.7,
    },
  ].forEach((rect) => world.add(createPrintedRect(rect)));

  world.add(createFeedObstacles());
  world.add(createTargetStand());

  return world;
}

function toWorld(point: PlanPoint, y = 0): THREE.Vector3 {
  return new THREE.Vector3(point.x - HALF_FIELD, y, point.y - HALF_FIELD);
}

function createRoomFloor(): THREE.Group {
  const group = new THREE.Group();
  const margin = FIELD_SIZE * 0.25;
  const outerSize = FIELD_SIZE + margin * 2;
  const material = new THREE.MeshStandardMaterial({
    color: 0xd1b99e,
    roughness: 0.9,
  });

  [
    { width: outerSize, height: margin, x: 0, z: -HALF_FIELD - margin / 2 },
    { width: outerSize, height: margin, x: 0, z: HALF_FIELD + margin / 2 },
    { width: margin, height: FIELD_SIZE, x: -HALF_FIELD - margin / 2, z: 0 },
    { width: margin, height: FIELD_SIZE, x: HALF_FIELD + margin / 2, z: 0 },
  ].forEach((strip) => {
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(strip.width, strip.height), material);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(strip.x, -0.2, strip.z);
    group.add(floor);
  });

  return group;
}

function createFieldMat(): THREE.Group {
  const group = new THREE.Group();

  const mat = new THREE.Mesh(
    new THREE.BoxGeometry(FIELD_SIZE, MAT_THICKNESS, FIELD_SIZE),
    new THREE.MeshStandardMaterial({
      color: 0xf7faf7,
      roughness: 0.96,
    }),
  );
  mat.position.y = MAT_TOP_Y - MAT_THICKNESS / 2;
  group.add(mat);

  const creaseMaterial = new THREE.LineBasicMaterial({
    color: 0xd7dbd8,
    transparent: true,
    opacity: 0.45,
  });

  for (let x = 18; x < FIELD_SIZE; x += 24) {
    group.add(
      createLine(
        [
          { x, y: 0 },
          { x: x + 2.2, y: FIELD_SIZE },
        ],
        creaseMaterial,
        0.08,
      ),
    );
  }

  for (let y = 18; y < FIELD_SIZE; y += 24) {
    group.add(
      createLine(
        [
          { x: 0, y },
          { x: FIELD_SIZE, y: y + 1.6 },
        ],
        creaseMaterial,
        0.09,
      ),
    );
  }

  return group;
}

function createFieldBoundary(): THREE.Line {
  return createDashedLine([
    { x: 0, y: 0 },
    { x: FIELD_SIZE, y: 0 },
    { x: FIELD_SIZE, y: FIELD_SIZE },
    { x: 0, y: FIELD_SIZE },
    { x: 0, y: 0 },
  ]);
}

function createObstacleZone(): THREE.Group {
  const group = new THREE.Group();
  const top = 127 - 18;
  const bottom = 127 + 18;

  group.add(
    createDashedLine([
      { x: 0, y: top },
      { x: FIELD_SIZE, y: top },
    ]),
  );
  group.add(
    createDashedLine([
      { x: 0, y: bottom },
      { x: FIELD_SIZE, y: bottom },
    ]),
  );

  return group;
}

function createLine(points: PlanPoint[], material: THREE.Material, y = 0.22): THREE.Line {
  return new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(points.map((point) => toWorld(point, y))),
    material,
  );
}

function createDashedLine(points: PlanPoint[], y = 0.36): THREE.Line {
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(points.map((point) => toWorld(point, y))),
    new THREE.LineDashedMaterial({
      color: DASH_BLACK,
      dashSize: 1.2,
      gapSize: 1.2,
    }),
  );
  line.computeLineDistances();
  return line;
}

function createPrintedRect({
  center,
  width,
  height,
  rotation = 0,
}: {
  center: PlanPoint;
  width: number;
  height: number;
  rotation?: number;
}): THREE.Group {
  const group = new THREE.Group();
  group.position.copy(toWorld(center, 0));
  group.rotation.y = rotation;

  const thickness = 1.8;
  const material = new THREE.MeshBasicMaterial({
    color: PRINT_BLACK,
    side: THREE.DoubleSide,
  });

  [
    { width, height: thickness, x: 0, z: -height / 2 + thickness / 2 },
    { width, height: thickness, x: 0, z: height / 2 - thickness / 2 },
    { width: thickness, height, x: -width / 2 + thickness / 2, z: 0 },
    { width: thickness, height, x: width / 2 - thickness / 2, z: 0 },
  ].forEach((strip) => {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(strip.width, strip.height), material);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(strip.x, 0.34, strip.z);
    group.add(mesh);
  });

  return group;
}

function createFeedObstacles(): THREE.Group {
  const group = new THREE.Group();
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

  OBSTACLE_POINTS.forEach((point) => {
    const bottle = new THREE.Group();
    bottle.position.copy(toWorld(point, 0));

    const body = new THREE.Mesh(new THREE.CylinderGeometry(3.5, 3.5, 15, 32), material);
    body.position.y = 7.5;
    bottle.add(body);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 2.2, 2.6, 24), material);
    neck.position.y = 16.3;
    bottle.add(neck);

    const cap = new THREE.Mesh(new THREE.CylinderGeometry(1.8, 1.8, 1.1, 24), capMaterial);
    cap.position.y = 18.1;
    bottle.add(cap);

    group.add(bottle);
  });

  return group;
}

function createTargetStand(): THREE.Group {
  const stand = new THREE.Group();
  stand.position.copy(toWorld({ x: FIELD_SIZE / 2, y: FIELD_SIZE + 4 }, 0));
  stand.rotation.y = Math.PI;

  const poleMaterial = new THREE.MeshStandardMaterial({
    color: 0x3b7fb6,
    roughness: 0.55,
  });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.1, 32, 16), poleMaterial);
  pole.position.y = 16;
  stand.add(pole);

  const upperPaper = new THREE.Mesh(
    new THREE.PlaneGeometry(21, 29.7),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.76,
      map: createFeedTargetPaperTexture(),
    }),
  );
  upperPaper.position.set(0, 55, 0);
  stand.add(upperPaper);

  const uvPaper = new THREE.Mesh(
    new THREE.PlaneGeometry(21, 29.7),
    new THREE.MeshStandardMaterial({ color: 0xe9ddff, roughness: 0.8 }),
  );
  uvPaper.position.set(0, 25, 0);
  stand.add(uvPaper);

  const frame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(23, 62, 0.7)),
    new THREE.LineBasicMaterial({ color: PRINT_BLACK }),
  );
  frame.position.y = 40;
  stand.add(frame);

  return stand;
}

function createFeedTargetPaperTexture(): THREE.CanvasTexture {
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
  texture.needsUpdate = true;
  return texture;
}
