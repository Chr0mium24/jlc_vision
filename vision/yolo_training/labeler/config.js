const CLASSES = ["circle", "triangle", "rectangle", "paper"];
const CLASS_NAMES = ["圆形", "三角形", "矩形", "A4纸"];
const COLORS = ["#239448", "#0787c7", "#d66a1f", "#9a56d4"];
const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".bmp", ".webp"]);
const ELLIPSE_MIN_POINTS = 24;
const ELLIPSE_DEFAULT_POINTS = 48;
const ELLIPSE_MAX_POINTS = 72;
const ELLIPSE_FIT_POINTS = 5;
const HANDLE_MIN_RADIUS = 3;
const HANDLE_MAX_RADIUS = 7;
const HANDLE_FULL_AREA_RATIO = 0.05;
const HANDLE_HIT_PADDING = 5;
const DRAFT_POINT_RADIUS = 4;
const DRAFT_CLOSE_RADIUS = 12;
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const canvasWrap = document.querySelector(".canvas-wrap");

const state = {
  images: [],
  index: -1,
  image: null,
  labelsByKey: new Map(),
  labelFileKeys: new Set(),
  sourceMode: "file",
  backendUrl: "",
  datasetDir: null,
  tool: "polygon",
  classId: 0,
  draft: [],
  draftCursor: null,
  draftCloseHover: false,
  ellipseStart: null,
  ellipseEnd: null,
  ellipseFitDraft: [],
  ellipseFitCursor: null,
  selectedShape: -1,
  interaction: null,
};
