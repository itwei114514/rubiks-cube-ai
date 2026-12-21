import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

// ---------- 3D scene ----------
const wrap = document.getElementById('canvas-wrap');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d111c);
const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 100);
camera.position.set(5.6, 4.6, 6.4);
camera.lookAt(0, 0, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
wrap.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false;
scene.add(new THREE.AmbientLight(0xffffff, 0.75));
const keyLight = new THREE.DirectionalLight(0xffffff, 0.9);
keyLight.position.set(5, 8, 6);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xffffff, 0.35);
fillLight.position.set(-5, 2, -4);
scene.add(fillLight);

const CUBIE = 0.95;
const COLORS = { U: 0xf7f7f7, D: 0xffd500, R: 0xc41e3a, L: 0xff8c00, F: 0x009e60, B: 0x0051ba, I: 0x1a1a1a };
const LETTER_HEX = { U: '#f7f7f7', R: '#c41e3a', F: '#009e60', D: '#ffd500', L: '#ff8c00', B: '#0051ba' };
const FACE_ORDER = ['U', 'R', 'F', 'D', 'L', 'B'];
const FACE_NAMES = { U: '白', R: '红', F: '绿', D: '黄', L: '橙', B: '蓝' };
const FACE_GUIDES = {
  U: '从顶面看：蓝 B 在上，绿 F 在下。',
  R: '从右侧看：白 U 在上，绿 F 在左。',
  F: '从正面看：白 U 在上。',
  D: '从底面看：绿 F 在上，蓝 B 在下。',
  L: '从左侧看：白 U 在上，绿 F 在右。',
  B: '从背面看：白 U 在上，红 R 在左。',
};
const DEMO_FACELET = 'UULUUFUUFRRUBRRURRFFDFFUFFFDDRDDDDDDBLLLLLLLLBRRBBBBBB';
const AXIS = { x: 0, y: 1, z: 2 };
const AXIS_NAME = ['x', 'y', 'z'];
const cube = new THREE.Group();
scene.add(cube);
const cubies = [];

function faceColor(pos, axis, sign) {
  if (Math.sign(pos[axis]) === sign) {
    const label = [['R', 'L'], ['U', 'D'], ['F', 'B']][axis][sign < 0 ? 1 : 0];
    return COLORS[label];
  }
  return COLORS.I;
}

function makeMaterials(pos) {
  const spec = [[AXIS.x, 1], [AXIS.x, -1], [AXIS.y, 1], [AXIS.y, -1], [AXIS.z, 1], [AXIS.z, -1]];
  return spec.map(([axis, sign]) => new THREE.MeshStandardMaterial({
    color: faceColor(pos, axis, sign),
    roughness: 0.6,
    metalness: 0.04,
  }));
}

function buildCube() {
  const geometry = new THREE.BoxGeometry(CUBIE, CUBIE, CUBIE);
  for (let x = -1; x <= 1; x += 1) {
    for (let y = -1; y <= 1; y += 1) {
      for (let z = -1; z <= 1; z += 1) {
        if (x === 0 && y === 0 && z === 0) continue;
        const mesh = new THREE.Mesh(geometry, makeMaterials([x, y, z]));
        mesh.position.set(x, y, z);
        cube.add(mesh);
        cubies.push(mesh);
      }
    }
  }
}

function clearCube() {
  while (cube.children.length) cube.remove(cube.children[0]);
  cubies.length = 0;
}

function rebuildSolved() {
  clearCube();
  buildCube();
}

// Kociemba face order, each face viewed from outside in canonical orientation.
const FACE_OFF = { U: 0, R: 9, F: 18, D: 27, L: 36, B: 45 };
function stickerIndex(pos, normal) {
  const [x, y, z] = pos;
  let face;
  let index;
  if (normal[1] === 1) {
    face = 'U';
    index = (z + 1) * 3 + (x + 1);
  } else if (normal[1] === -1) {
    face = 'D';
    index = (1 - z) * 3 + (x + 1);
  } else if (normal[0] === 1) {
    face = 'R';
    index = (1 - y) * 3 + (1 - z);
  } else if (normal[0] === -1) {
    face = 'L';
    index = (1 - y) * 3 + (z + 1);
  } else if (normal[2] === 1) {
    face = 'F';
    index = (1 - y) * 3 + (x + 1);
  } else {
    face = 'B';
    index = (1 - y) * 3 + (1 - x);
  }
  return FACE_OFF[face] + index;
}

function materialsFromFacelet(pos, facelet) {
  const spec = [[AXIS.x, 1], [AXIS.x, -1], [AXIS.y, 1], [AXIS.y, -1], [AXIS.z, 1], [AXIS.z, -1]];
  return spec.map(([axis, sign]) => {
    let color = '#1a1a1a';
    if (Math.sign(pos[axis]) === sign) {
      const normal = [0, 0, 0];
      normal[axis] = sign;
      color = LETTER_HEX[facelet[stickerIndex(pos, normal)]];
    }
    return new THREE.MeshStandardMaterial({ color, roughness: 0.6, metalness: 0.04 });
  });
}

function rebuildFromFacelet(facelet) {
  clearCube();
  const geometry = new THREE.BoxGeometry(CUBIE, CUBIE, CUBIE);
  for (let x = -1; x <= 1; x += 1) {
    for (let y = -1; y <= 1; y += 1) {
      for (let z = -1; z <= 1; z += 1) {
        if (x === 0 && y === 0 && z === 0) continue;
        const mesh = new THREE.Mesh(geometry, materialsFromFacelet([x, y, z], facelet));
        mesh.position.set(x, y, z);
        cube.add(mesh);
        cubies.push(mesh);
      }
    }
  }
}

// ---------- moves ----------
const D90 = Math.PI / 2;
function moveDef(axisKey, layer, angleSign) {
  return { axis: AXIS[axisKey], layer, angle: angleSign * D90 };
}
const MOVES_MAP = {
  U: moveDef('y', 1, -1), "U'": moveDef('y', 1, 1),
  D: moveDef('y', -1, 1), "D'": moveDef('y', -1, -1),
  R: moveDef('x', 1, -1), "R'": moveDef('x', 1, 1),
  L: moveDef('x', -1, 1), "L'": moveDef('x', -1, -1),
  F: moveDef('z', 1, -1), "F'": moveDef('z', 1, 1),
  B: moveDef('z', -1, 1), "B'": moveDef('z', -1, -1),
};

function animateMove(name, duration) {
  const move = MOVES_MAP[name];
  if (!move) return Promise.resolve();
  return new Promise((resolve) => {
    const pivot = new THREE.Group();
    cube.add(pivot);
    const axisName = AXIS_NAME[move.axis];
    const layerCubies = cubies.filter((cubie) => Math.round(cubie.position.getComponent(move.axis)) === move.layer);
    layerCubies.forEach((cubie) => pivot.attach(cubie));
    const start = pivot.rotation[axisName];
    const end = start + move.angle;
    const started = performance.now();
    function frame(now) {
      const progress = Math.min(1, (now - started) / Math.max(20, duration));
      pivot.rotation[axisName] = start + (end - start) * progress;
      if (progress < 1) {
        requestAnimationFrame(frame);
        return;
      }
      pivot.rotation[axisName] = end;
      layerCubies.forEach((cubie) => {
        cube.attach(cubie);
        cubie.position.set(Math.round(cubie.position.x), Math.round(cubie.position.y), Math.round(cubie.position.z));
      });
      cube.remove(pivot);
      resolve();
    }
    requestAnimationFrame(frame);
  });
}

async function applySequence(names, duration) {
  for (const name of names) await animateMove(name, duration);
}

rebuildSolved();

// ---------- UI references ----------
const normalPanel = document.getElementById('normal-panel');
const photoPanel = document.getElementById('photo-panel');
const customPanel = document.getElementById('custom-panel');
const modeButtons = {
  normal: document.getElementById('mode-normal'),
  photo: document.getElementById('mode-photo'),
  custom: document.getElementById('mode-custom'),
};
const canvasModeLabel = document.getElementById('canvas-mode-label');
const statusEl = document.getElementById('status');
const beamEl = document.getElementById('beam');
const scEl = document.getElementById('scramble-speed');
const svEl = document.getElementById('solve-speed');
const scVal = document.getElementById('scramble-speed-val');
const svVal = document.getElementById('solve-speed-val');
const btnScramble = document.getElementById('btn-scramble');
const btnSolve = document.getElementById('btn-solve');
const btnReset = document.getElementById('btn-reset');
const moveButtons = Array.from(document.querySelectorAll('[data-move]'));
const faceletResult = document.getElementById('facelet-result');
const btnValidate = document.getElementById('btn-validate');
const btnSolveFacelet = document.getElementById('btn-solve-facelet');
const btnPreview = document.getElementById('btn-preview');
const photoFacesEl = document.getElementById('photo-faces');
const photoResultEl = document.getElementById('photo-result');
const btnPhotoValidate = document.getElementById('btn-photo-validate');
const btnPhotoPreview = document.getElementById('btn-photo-preview');
const btnPhotoSolve = document.getElementById('btn-photo-solve');
const btnPhotoDemo = document.getElementById('btn-photo-demo');
const btnPhotoClear = document.getElementById('btn-photo-clear');
const btnPhotoCalibrate = document.getElementById('btn-photo-calibrate');
const progressLabel = document.querySelector('#photo-progress > span');
const progressBar = document.getElementById('photo-progress-bar');
const lanHelp = document.getElementById('lan-help');
const cameraModal = document.getElementById('camera-modal');
const cameraTitle = document.getElementById('camera-title');
const cameraGuide = document.getElementById('camera-guide');
const cameraVideo = document.getElementById('camera-video');
const cameraMessage = document.getElementById('camera-message');
const btnCameraClose = document.getElementById('btn-camera-close');
const btnCameraFile = document.getElementById('btn-camera-file');
const btnCameraSwitch = document.getElementById('btn-camera-switch');
const btnCameraShoot = document.getElementById('btn-camera-shoot');
const cameraFileInput = document.getElementById('camera-file-input');
const solutionPanel = document.getElementById('solution-panel');
const solutionSummary = document.getElementById('solution-summary');
const solutionLength = document.getElementById('solution-length');
const solutionMovesEl = document.getElementById('solution-moves');
const demoSpeedEl = document.getElementById('demo-speed');
const demoSpeedVal = document.getElementById('demo-speed-val');
const btnDemoDirect = document.getElementById('btn-demo-direct');
const btnDemoStepStart = document.getElementById('btn-demo-step-start');
const stepControls = document.getElementById('step-controls');
const stepProgress = document.getElementById('step-progress');
const btnDemoNext = document.getElementById('btn-demo-next');
const solutionStatusEl = document.getElementById('solution-status');

let mode = 'photo';
let busy = false;
let selectedColor = 'U';
let scrambleMoves = [];
let netBuilt = false;
let activeCameraFace = null;
let mediaStream = null;
let cameraFacingMode = 'environment';
let activeSolution = null;
const photoFaces = Object.fromEntries(FACE_ORDER.map((face) => [face, null]));

function setStatus(text, type = '') {
  statusEl.textContent = text;
  statusEl.className = `status ${type}`.trim();
}

function setFaceResult(text, type = '') {
  faceletResult.textContent = text;
  faceletResult.className = `status ${type}`.trim();
}

function setPhotoResult(text, type = '') {
  photoResultEl.textContent = text;
  photoResultEl.className = `status ${type}`.trim();
}

function seconds(value) {
  return (value / 1000).toFixed(1);
}

scEl.addEventListener('input', () => { scVal.textContent = seconds(Number(scEl.value)); });
svEl.addEventListener('input', () => { svVal.textContent = seconds(Number(svEl.value)); });
demoSpeedEl.addEventListener('input', () => {
  demoSpeedVal.textContent = seconds(Number(demoSpeedEl.value));
});

function applyLock() {
  Object.values(modeButtons).forEach((button) => { button.disabled = busy; });
  btnScramble.disabled = busy || mode !== 'normal';
  btnSolve.disabled = busy || mode !== 'normal';
  btnReset.disabled = busy || mode !== 'normal';
  moveButtons.forEach((button) => { button.disabled = busy || mode !== 'normal'; });
  [btnValidate, btnSolveFacelet, btnPreview].forEach((button) => { button.disabled = busy; });
  [btnPhotoValidate, btnPhotoPreview, btnPhotoSolve, btnPhotoDemo, btnPhotoClear, btnPhotoCalibrate].forEach((button) => { button.disabled = busy; });
  [btnDemoDirect, btnDemoStepStart, btnDemoNext].forEach((button) => { button.disabled = busy; });
  demoSpeedEl.disabled = busy;
  photoFacesEl.querySelectorAll('button').forEach((button) => { button.disabled = busy; });
}

function setBusy(value) {
  busy = value;
  applyLock();
}

function setMode(nextMode) {
  mode = nextMode;
  normalPanel.classList.toggle('hidden', mode !== 'normal');
  photoPanel.classList.toggle('hidden', mode !== 'photo');
  customPanel.classList.toggle('hidden', mode !== 'custom');
  solutionPanel.classList.toggle('hidden', mode === 'normal' || !activeSolution);
  for (const [name, button] of Object.entries(modeButtons)) {
    button.classList.toggle('active', name === mode);
  }
  canvasModeLabel.textContent = mode === 'photo' ? '拍照状态 · 3D 预览' : mode === 'custom' ? '自定义输入 · 3D 预览' : '模拟打乱 · 3D 预览';
  if (mode === 'custom' && !netBuilt) buildNet();
  applyLock();
}

modeButtons.normal.addEventListener('click', () => { if (!busy) setMode('normal'); });
modeButtons.photo.addEventListener('click', () => { if (!busy) setMode('photo'); });
modeButtons.custom.addEventListener('click', () => { if (!busy) setMode('custom'); });

document.querySelectorAll('.swatch').forEach((swatch) => {
  swatch.addEventListener('click', () => {
    selectedColor = swatch.dataset.color;
    document.querySelectorAll('.swatch').forEach((item) => {
      item.classList.toggle('sel', item.dataset.color === selectedColor);
    });
  });
});

async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error('无法连接后端服务，请确认电脑上的网站仍在运行');
  }
  let data = {};
  try {
    data = await response.json();
  } catch (error) {
    throw new Error(`后端返回了无法解析的响应（HTTP ${response.status}）`);
  }
  if (!response.ok || data.ok === false && !data.validation) {
    throw new Error(data.error || data.detail || `请求失败（HTTP ${response.status}）`);
  }
  return data;
}

// ---------- unified solution presentation ----------
function invalidateSolution() {
  activeSolution = null;
  solutionPanel.classList.add('hidden');
  stepControls.classList.add('hidden');
  btnDemoNext.disabled = false;
  btnDemoNext.textContent = '执行下一步';
}

function setSolutionStatus(text, type = '') {
  solutionStatusEl.textContent = text;
  solutionStatusEl.className = `status ${type}`.trim();
}

function renderSolutionMoves(completed = 0, current = null) {
  if (!activeSolution) return;
  solutionMovesEl.innerHTML = '';
  activeSolution.moves.forEach((move, index) => {
    const chip = document.createElement('span');
    chip.className = `move-chip${index < completed ? ' done' : ''}${index === current ? ' current' : ''}`;
    chip.textContent = move;
    solutionMovesEl.appendChild(chip);
  });
  const currentChip = solutionMovesEl.querySelector('.move-chip.current');
  if (currentChip) {
    solutionMovesEl.scrollTop = Math.max(
      0,
      currentChip.offsetTop - solutionMovesEl.clientHeight / 2,
    );
  }
}

function prepareStepMode() {
  if (!activeSolution || busy) return;
  rebuildFromFacelet(activeSolution.facelet);
  activeSolution.stepIndex = 0;
  activeSolution.mode = 'step';
  stepControls.classList.remove('hidden');
  renderSolutionMoves(0, 0);
  stepProgress.textContent = `待执行 0 / ${activeSolution.moves.length} · 下一步：${activeSolution.moves[0]}`;
  btnDemoNext.textContent = `执行下一步：${activeSolution.moves[0]}`;
  btnDemoNext.disabled = false;
  setSolutionStatus('3D 已回到待复原状态。每点击一次“执行下一步”只转动一步。');
}

function presentSolution(facelet, moves, sourceLabel) {
  activeSolution = {
    facelet,
    moves: [...moves],
    sourceLabel,
    stepIndex: 0,
    mode: 'ready',
  };
  rebuildFromFacelet(facelet);
  solutionSummary.textContent = `${sourceLabel}求解完成。请选择直接演示或逐步示范。`;
  solutionLength.textContent = `${moves.length} 步`;
  stepControls.classList.add('hidden');
  renderSolutionMoves();
  setSolutionStatus(`AI 已求出 ${moves.length} 步解法，但尚未开始演示。`);
  solutionPanel.classList.remove('hidden');
  requestAnimationFrame(() => {
    solutionPanel.scrollIntoView({ behavior: 'auto', block: 'center' });
  });
}

async function solveAndPresent(facelet, sourceLabel, report) {
  setBusy(true);
  const beam = Number(beamEl.value);
  try {
    const validation = await validateCurrentFacelet(facelet, () => {});
    if (!validation.valid) {
      report(`不能求解：${validation.errors.join('；')}`, 'error');
      return;
    }
    report(`状态合法，正在请求 AI 完整求解（beam=${beam}）...`);
    const data = await requestJson('/api/solve_facelet', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ facelet, beam }),
    });
    if (!data.solved) throw new Error(data.error || '没有找到解');
    if (!data.moves.length) {
      activeSolution = null;
      solutionPanel.classList.add('hidden');
      rebuildFromFacelet(facelet);
      report('AI 完整求解完成：当前已经是复原态，共 0 步。', 'success');
      return;
    }
    report(`AI 完整求解完成，共 ${data.length} 步。请在下方选择演示方式。`, 'success');
    presentSolution(facelet, data.moves, sourceLabel);
  } catch (error) {
    report(error.message, 'error');
  } finally {
    setBusy(false);
  }
}

demoSpeedEl.addEventListener('input', () => {
  if (activeSolution) {
    setSolutionStatus(`直接演示速度已设为 ${seconds(Number(demoSpeedEl.value))} 秒/步。`);
  }
});

btnDemoDirect.addEventListener('click', async () => {
  if (!activeSolution || busy) return;
  const solution = activeSolution;
  const duration = Number(demoSpeedEl.value);
  setBusy(true);
  stepControls.classList.add('hidden');
  rebuildFromFacelet(solution.facelet);
  solution.stepIndex = 0;
  solution.mode = 'direct';
  setSolutionStatus(`正在直接演示完整复原，速度 ${seconds(duration)} 秒/步...`);
  try {
    for (let index = 0; index < solution.moves.length; index += 1) {
      renderSolutionMoves(index, index);
      stepProgress.textContent = `正在执行 ${index + 1} / ${solution.moves.length}：${solution.moves[index]}`;
      await animateMove(solution.moves[index], duration);
    }
    renderSolutionMoves(solution.moves.length, null);
    solution.mode = 'complete';
    setSolutionStatus(`直接演示完成，魔方已复原。共 ${solution.moves.length} 步。`, 'success');
  } finally {
    setBusy(false);
  }
});

btnDemoStepStart.addEventListener('click', prepareStepMode);

btnDemoNext.addEventListener('click', async () => {
  if (!activeSolution || busy || activeSolution.mode !== 'step') return;
  const solution = activeSolution;
  if (solution.stepIndex >= solution.moves.length) return;
  const index = solution.stepIndex;
  const move = solution.moves[index];
  setBusy(true);
  renderSolutionMoves(index, index);
  setSolutionStatus(`正在执行第 ${index + 1} / ${solution.moves.length} 步：${move}`);
  try {
    await animateMove(move, 350);
    solution.stepIndex += 1;
    renderSolutionMoves(solution.stepIndex, solution.stepIndex < solution.moves.length ? solution.stepIndex : null);
    if (solution.stepIndex >= solution.moves.length) {
      solution.mode = 'complete';
      solutionPanel.classList.remove('hidden');
      stepProgress.textContent = `已完成 ${solution.moves.length} / ${solution.moves.length} 步`;
      btnDemoNext.textContent = '逐步示范已完成';
      setSolutionStatus(`逐步示范完成，魔方已复原。共 ${solution.moves.length} 步。`, 'success');
    } else {
      const nextMove = solution.moves[solution.stepIndex];
      stepProgress.textContent = `已完成 ${solution.stepIndex} / ${solution.moves.length} · 下一步：${nextMove}`;
      btnDemoNext.textContent = `执行下一步：${nextMove}`;
      setSolutionStatus(`第 ${solution.stepIndex} 步已完成，等待你点击下一步。`);
    }
  } finally {
    setBusy(false);
    if (solution.mode === 'complete') btnDemoNext.disabled = true;
  }
});

// ---------- normal simulation mode ----------
function randomScramble(length = 22) {
  const faces = ['U', 'D', 'L', 'R', 'F', 'B'];
  const result = [];
  let previous = null;
  for (let index = 0; index < length; index += 1) {
    let face;
    do {
      face = faces[Math.floor(Math.random() * faces.length)];
    } while (face === previous);
    result.push(face + (Math.random() < 0.5 ? "'" : ''));
    previous = face;
  }
  return result;
}

function inverseMoves(moves) {
  return moves.slice().reverse().map((move) => move.endsWith("'") ? move.slice(0, -1) : `${move}'`);
}

btnScramble.addEventListener('click', async () => {
  if (busy) return;
  invalidateSolution();
  setBusy(true);
  if (scrambleMoves.length) await applySequence(inverseMoves(scrambleMoves), 60);
  scrambleMoves = randomScramble();
  setStatus(`打乱中（${scrambleMoves.length} 步）...`);
  await applySequence(scrambleMoves, Number(scEl.value));
  setStatus(`已打乱 ${scrambleMoves.length} 步。点击“AI 复原”求解。`, 'success');
  setBusy(false);
});

moveButtons.forEach((button) => {
  button.addEventListener('click', async () => {
    if (busy) return;
    setBusy(true);
    await animateMove(button.dataset.move, Number(scEl.value));
    scrambleMoves.push(button.dataset.move);
    setStatus(`已手动转动 ${button.dataset.move}，当前累计 ${scrambleMoves.length} 步。`);
    setBusy(false);
  });
});

btnReset.addEventListener('click', async () => {
  if (busy) return;
  invalidateSolution();
  setBusy(true);
  if (scrambleMoves.length) await applySequence(inverseMoves(scrambleMoves), 60);
  scrambleMoves = [];
  setStatus('已重置为复原态。');
  setBusy(false);
});

btnSolve.addEventListener('click', async () => {
  if (busy) return;
  if (!scrambleMoves.length) {
    setStatus('当前已经是复原态。', 'warning');
    return;
  }
  setBusy(true);
  const beam = Number(beamEl.value);
  setStatus(`正在请求 AI 求解（beam=${beam}）...`);
  try {
    const data = await requestJson('/api/solve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scramble: scrambleMoves.join(' '), beam }),
    });
    if (!data.solved) throw new Error(data.error || '没有找到解');
    setStatus(`AI 找到 ${data.length} 步解法，正在 3D 演示...`);
    await applySequence(data.moves, Number(svEl.value));
    scrambleMoves = [];
    setStatus(`已复原，共 ${data.length} 步。`, 'success');
  } catch (error) {
    setStatus(error.message, 'error');
  } finally {
    setBusy(false);
  }
});

// ---------- photo import mode ----------
function rotateCellsClockwise(cells, turns = 1) {
  let result = cells;
  for (let turn = 0; turn < turns; turn += 1) {
    result = [result[6], result[3], result[0], result[7], result[4], result[1], result[8], result[5], result[2]];
  }
  return result;
}

function revokeFaceUrl(entry) {
  if (entry?.previewUrl) URL.revokeObjectURL(entry.previewUrl);
}

function photoComplete() {
  return FACE_ORDER.every((face) => photoFaces[face]?.cells?.length === 9);
}

function photoFacelet() {
  if (!photoComplete()) return null;
  return FACE_ORDER.map((face) => photoFaces[face].cells.map((cell) => cell.color).join('')).join('');
}

function photoProgress() {
  const count = FACE_ORDER.filter((face) => photoFaces[face]?.cells?.length === 9).length;
  progressLabel.textContent = `已识别 ${count} / 6 面`;
  progressBar.style.width = `${count / 6 * 100}%`;
}

function lowConfidenceThreshold(entry) {
  return entry?.method === 'grid-majority-hsv' ? 0.72 : 0.78;
}

function qualityWarnings(entry) {
  const warnings = [];
  if (entry.quality?.messages?.length) warnings.push(...entry.quality.messages);
  if (entry.minConfidence < lowConfidenceThreshold(entry)) warnings.push('至少有一格颜色不清晰，请对照实物检查黄色格');
  if (entry.centerOk === false) warnings.push(`中心颜色应为 ${entry.face}，当前识别成 ${entry.predictedCenter}`);
  return warnings;
}

function renderPhotoCards() {
  photoFacesEl.innerHTML = '';
  for (const face of FACE_ORDER) {
    const entry = photoFaces[face];
    const card = document.createElement('article');
    const warnings = entry ? qualityWarnings(entry) : [];
    card.className = `face-card${entry ? ' done' : ''}${warnings.length ? ' has-warning' : ''}`;

    const head = document.createElement('div');
    head.className = 'face-head';
    head.innerHTML = `
      <div class="face-title">
        <span class="face-color-dot" style="background:${LETTER_HEX[face]}"></span>
        <span>${face} · ${FACE_NAMES[face]}中心</span>
      </div>
      <span class="face-status ${entry ? (warnings.length ? 'warn' : 'ok') : ''}">
        ${entry ? (warnings.length ? '需核对' : '识别完成') : '等待拍摄'}
      </span>
    `;
    card.appendChild(head);

    const guide = document.createElement('p');
    guide.className = 'face-guide';
    guide.textContent = FACE_GUIDES[face];
    card.appendChild(guide);

    const content = document.createElement('div');
    content.className = 'face-content';
    const preview = document.createElement('div');
    preview.className = 'photo-preview-wrap';
    if (entry?.previewUrl) {
      const img = document.createElement('img');
      img.src = entry.previewUrl;
      img.alt = `${face} 面照片`;
      preview.appendChild(img);
    } else {
      preview.innerHTML = '<div class="empty-preview">+</div>';
    }
    content.appendChild(preview);

    const side = document.createElement('div');
    side.className = 'face-side';
    if (entry?.cells?.length === 9) {
      const grid = document.createElement('div');
      grid.className = 'recognized-grid';
      entry.cells.forEach((cell, index) => {
        const button = document.createElement('button');
        const lowConfidence = !cell.manual && Number(cell.confidence) < lowConfidenceThreshold(entry);
        button.className = `cell${lowConfidence ? ' low-confidence' : ''}${cell.manual ? ' manual' : ''}`;
        button.style.background = LETTER_HEX[cell.color];
        button.title = cell.manual
          ? `${cell.color} · 已手动纠正`
          : `${cell.color} · 颜色一致性 ${(Number(cell.confidence) * 100).toFixed(1)}%`;
        button.setAttribute('aria-label', `${face} 面第 ${index + 1} 格，${FACE_NAMES[cell.color]}，点击改成当前选中颜色`);
        button.addEventListener('click', () => {
          if (busy) return;
          invalidateSolution();
          entry.cells[index] = {
            ...entry.cells[index],
            color: selectedColor,
            manual: true,
          };
          renderPhotoCards();
          setPhotoResult('已手动纠正色块。修改后请重新检查整颗魔方。');
        });
        grid.appendChild(button);
      });
      side.appendChild(grid);
      const confidence = document.createElement('div');
      confidence.className = 'face-confidence';
      const manualCount = entry.cells.filter((cell) => cell.manual).length;
      confidence.textContent = manualCount
        ? `平均颜色一致性 ${(entry.meanConfidence * 100).toFixed(1)}% · 已手动纠正 ${manualCount} 格`
        : `平均颜色一致性 ${(entry.meanConfidence * 100).toFixed(1)}% · 最低 ${(entry.minConfidence * 100).toFixed(1)}%`;
      side.appendChild(confidence);
      if (warnings.length) {
        const warning = document.createElement('div');
        warning.className = 'quality-message';
        warning.textContent = warnings[0];
        side.appendChild(warning);
      }
    } else {
      const empty = document.createElement('div');
      empty.className = 'face-confidence';
      empty.textContent = '选择或拍摄一张完整盘面照片，识别后可逐格纠正。';
      side.appendChild(empty);
    }
    content.appendChild(side);
    card.appendChild(content);

    const controls = document.createElement('div');
    controls.className = 'face-controls';
    const captureButton = document.createElement('button');
    captureButton.className = `btn ${entry ? '' : 'primary'}`;
    captureButton.textContent = entry ? '重新拍照' : '打开相机拍照';
    captureButton.addEventListener('click', () => openCameraForFace(face));
    const rotateButton = document.createElement('button');
    rotateButton.className = 'btn';
    rotateButton.textContent = '旋转 90°';
    rotateButton.disabled = !entry?.sourceBlob;
    rotateButton.addEventListener('click', () => rotatePhotoFace(face));
    const clearButton = document.createElement('button');
    clearButton.className = 'btn subtle';
    clearButton.textContent = '清除';
    clearButton.disabled = !entry;
    clearButton.addEventListener('click', () => clearPhotoFace(face));
    controls.append(captureButton, rotateButton, clearButton);
    card.appendChild(controls);
    photoFacesEl.appendChild(card);
  }
  photoProgress();
  applyLock();
}

async function decodeImage(blob) {
  if ('createImageBitmap' in window) {
    try {
      return await createImageBitmap(blob, { imageOrientation: 'from-image' });
    } catch (error) {
      try {
        return await createImageBitmap(blob);
      } catch (ignored) {
        // Fall through to the image element implementation.
      }
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return image;
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function prepareSquareImage(blob, rotation = 0) {
  const source = await decodeImage(blob);
  const sourceWidth = source.naturalWidth || source.width;
  const sourceHeight = source.naturalHeight || source.height;
  const side = Math.min(sourceWidth, sourceHeight);
  const sx = (sourceWidth - side) / 2;
  const sy = (sourceHeight - side) / 2;
  const outputSide = Math.min(side, 1024);
  const canvas = document.createElement('canvas');
  canvas.width = outputSide;
  canvas.height = outputSide;
  const context = canvas.getContext('2d');
  context.fillStyle = '#111827';
  context.fillRect(0, 0, outputSide, outputSide);
  context.save();
  context.translate(outputSide / 2, outputSide / 2);
  context.rotate(rotation * Math.PI / 180);
  context.drawImage(source, sx, sy, side, side, -outputSide / 2, -outputSide / 2, outputSide, outputSide);
  context.restore();
  if (typeof source.close === 'function') source.close();
  return new Promise((resolve, reject) => {
    canvas.toBlob((result) => result ? resolve(result) : reject(new Error('图片处理失败')), 'image/jpeg', 0.9);
  });
}

async function recognizePhotoFace(face, preparedBlob) {
  const form = new FormData();
  form.append('image', preparedBlob, `${face.toLowerCase()}-face.jpg`);
  form.append('face', face);
  form.append('rotation', '0');
  const data = await requestJson('/api/vision/recognize_grid', { method: 'POST', body: form });
  const entry = photoFaces[face];
  entry.cells = data.cells;
  entry.quality = data.quality;
  entry.meanConfidence = data.mean_confidence;
  entry.minConfidence = data.min_confidence;
  entry.centerOk = data.center_ok;
  entry.predictedCenter = data.predicted_center;
  entry.method = data.method;
  entry.updatedAt = Date.now();
}

async function submitPreparedFace(face, sourceBlob, preparedBlob) {
  invalidateSolution();
  const entry = {
    sourceBlob,
    rotation: 0,
    previewUrl: URL.createObjectURL(preparedBlob),
    cells: null,
  };
  revokeFaceUrl(photoFaces[face]);
  photoFaces[face] = entry;
  renderPhotoCards();
  await recognizePhotoFace(face, preparedBlob);
  renderPhotoCards();
  return qualityWarnings(entry);
}

async function handleFaceFile(face, file) {
  if (!file.type.startsWith('image/')) {
    setPhotoResult('请选择 JPG、PNG 或手机相机拍摄的图片。', 'error');
    return;
  }
  if (file.size > 25 * 1024 * 1024) {
    setPhotoResult('原图超过 25 MB，请降低相机分辨率后重拍。', 'error');
    return;
  }
  setBusy(true);
  setPhotoResult(`${face} 面图片处理中，正在按 3×3 格子统计颜色...`, 'warning');
  try {
    const prepared = await prepareSquareImage(file, 0);
    const warnings = await submitPreparedFace(face, file, prepared);
    setPhotoResult(
      warnings.length
        ? `${face} 面已统计，但有质量或颜色一致性提醒。请检查黄色边框的格子和照片清晰度。`
        : `${face} 面识别完成。请检查九格颜色，确认无误后继续。`,
      warnings.length ? 'warning' : 'success',
    );
  } catch (error) {
    setPhotoResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
}

function stopCameraStream() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  cameraVideo.srcObject = null;
}

function closeCamera() {
  stopCameraStream();
  cameraModal.classList.add('hidden');
  activeCameraFace = null;
  cameraMessage.textContent = '';
}

function describeCameraError(error) {
  if (error?.name === 'NotAllowedError') {
    return '相机权限被拒绝。请允许浏览器使用相机，或点击“相册 / 系统相机”。';
  }
  if (error?.name === 'NotFoundError') {
    return '没有找到可用相机，请改用“相册 / 系统相机”。';
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return '当前页面不能直接打开实时相机。公网 HTTPS 地址可以完整使用；现在可先用“相册 / 系统相机”。';
  }
  return `无法打开实时相机：${error?.message || '未知错误'}。仍可使用系统相机/相册。`;
}

async function startCameraStream() {
  stopCameraStream();
  cameraMessage.textContent = '正在打开相机...';
  btnCameraShoot.disabled = true;
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('getUserMedia unavailable');
  }
  const constraints = {
    audio: false,
    video: {
      facingMode: { ideal: cameraFacingMode },
      width: { ideal: 1280 },
      height: { ideal: 1280 },
    },
  };
  mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
  cameraVideo.srcObject = mediaStream;
  await cameraVideo.play();
  cameraMessage.textContent = '';
  btnCameraShoot.disabled = false;
}

async function openCameraForFace(face) {
  if (busy) return;
  activeCameraFace = face;
  cameraTitle.textContent = `拍摄 ${face} 面 · ${FACE_NAMES[face]}中心`;
  cameraGuide.textContent = `${FACE_GUIDES[face]} 让盘面外框铺满整个方格，九张贴纸分别落入九格。`;
  cameraModal.classList.remove('hidden');
  try {
    await startCameraStream();
  } catch (error) {
    cameraMessage.textContent = describeCameraError(error);
    btnCameraShoot.disabled = true;
  }
}

btnCameraClose.addEventListener('click', closeCamera);

btnCameraSwitch.addEventListener('click', async () => {
  cameraFacingMode = cameraFacingMode === 'environment' ? 'user' : 'environment';
  try {
    await startCameraStream();
  } catch (error) {
    cameraMessage.textContent = describeCameraError(error);
    btnCameraShoot.disabled = true;
  }
});

function videoFrameToBlob() {
  const width = cameraVideo.videoWidth;
  const height = cameraVideo.videoHeight;
  if (!width || !height) throw new Error('相机画面还没有准备好');
  const side = Math.min(width, height);
  const sx = (width - side) / 2;
  const sy = (height - side) / 2;
  const outputSide = Math.min(side, 1024);
  const canvas = document.createElement('canvas');
  canvas.width = outputSide;
  canvas.height = outputSide;
  const context = canvas.getContext('2d');
  context.drawImage(cameraVideo, sx, sy, side, side, 0, 0, outputSide, outputSide);
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (result) => result ? resolve(result) : reject(new Error('无法保存相机画面')),
      'image/jpeg',
      0.92,
    );
  });
}

btnCameraShoot.addEventListener('click', async () => {
  if (!activeCameraFace) return;
  btnCameraShoot.disabled = true;
  const face = activeCameraFace;
  try {
    const captured = await videoFrameToBlob();
    closeCamera();
    setBusy(true);
    setPhotoResult(`${face} 面拍摄完成，正在按 3×3 格子统计颜色...`, 'warning');
    const warnings = await submitPreparedFace(face, captured, captured);
    setPhotoResult(
      warnings.length
        ? `${face} 面颜色统计完成，但有颜色一致性提醒。请对照照片检查黄色格。`
        : `${face} 面颜色统计完成，请核对九格颜色。`,
      warnings.length ? 'warning' : 'success',
    );
  } catch (error) {
    setPhotoResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
});

btnCameraFile.addEventListener('click', () => cameraFileInput.click());
cameraFileInput.addEventListener('change', async () => {
  const file = cameraFileInput.files?.[0];
  const face = activeCameraFace;
  cameraFileInput.value = '';
  if (!file || !face) return;
  closeCamera();
  await handleFaceFile(face, file);
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden && !cameraModal.classList.contains('hidden')) {
    stopCameraStream();
  }
});

async function rotatePhotoFace(face) {
  const entry = photoFaces[face];
  if (!entry?.sourceBlob || busy) return;
  invalidateSolution();
  setBusy(true);
  try {
    const nextRotation = (entry.rotation + 90) % 360;
    const prepared = await prepareSquareImage(entry.sourceBlob, nextRotation);
    const oldUrl = entry.previewUrl;
    entry.previewUrl = URL.createObjectURL(prepared);
    entry.rotation = nextRotation;
    if (entry.cells) entry.cells = rotateCellsClockwise(entry.cells);
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    renderPhotoCards();
    setPhotoResult(`${face} 面已顺时针旋转 90°。请检查九格是否与实物朝向一致。`);
  } catch (error) {
    setPhotoResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
}

function clearPhotoFace(face) {
  if (busy) return;
  invalidateSolution();
  revokeFaceUrl(photoFaces[face]);
  photoFaces[face] = null;
  renderPhotoCards();
  setPhotoResult(`${face} 面已清除，可重新拍摄。`);
}

btnPhotoClear.addEventListener('click', () => {
  if (busy) return;
  invalidateSolution();
  FACE_ORDER.forEach((face) => {
    revokeFaceUrl(photoFaces[face]);
    photoFaces[face] = null;
  });
  renderPhotoCards();
  setPhotoResult('已清空六面，请重新拍摄。');
});

function loadDemoState() {
  if (busy) return;
  invalidateSolution();
  FACE_ORDER.forEach((face, faceIndex) => {
    revokeFaceUrl(photoFaces[face]);
    photoFaces[face] = {
      cells: DEMO_FACELET.slice(faceIndex * 9, faceIndex * 9 + 9).split('').map((color) => ({
        color,
        confidence: 1,
        manual: true,
      })),
      meanConfidence: 1,
      minConfidence: 1,
      quality: { messages: [] },
      centerOk: true,
      sourceBlob: null,
      previewUrl: null,
    };
  });
  renderPhotoCards();
  setPhotoResult('已载入解为 R U R\u0027 U\u0027 的测试状态。可直接点击“3D 预览”检查面序。', 'success');
}

btnPhotoDemo.addEventListener('click', loadDemoState);

btnPhotoCalibrate.addEventListener('click', () => {
  const facelet = photoFacelet();
  if (!facelet) {
    setPhotoResult('自动校准前需要先拍齐六面。请让复原魔方执行 R U R\u0027 U\u0027 后重新拍摄。', 'warning');
    return;
  }
  const problems = [];
  FACE_ORDER.forEach((face, faceIndex) => {
    const actual = facelet.slice(faceIndex * 9, faceIndex * 9 + 9);
    const expected = DEMO_FACELET.slice(faceIndex * 9, faceIndex * 9 + 9);
    if (actual === expected) return;
    let rotationFix = null;
    for (let turns = 1; turns < 4; turns += 1) {
      const rotatedExpected = rotateCellsClockwise([...expected], turns).join('');
      if (actual === rotatedExpected) rotationFix = 4 - turns;
    }
    if (rotationFix !== null) {
      problems.push(`${face} 面内容正确但方向不对，请把该面顺时针旋转 ${rotationFix * 90}°`);
      return;
    }
    const mismatches = [...actual].filter((color, index) => color !== expected[index]).length;
    problems.push(`${face} 面有 ${mismatches} 格与标准 R U R\u0027 U\u0027 状态不同`);
  });

  if (!problems.length) {
    setPhotoResult('六面色块与标准 R U R\u0027 U\u0027 状态完全一致，面序和朝向校准通过。', 'success');
  } else {
    setPhotoResult(`校准发现问题：${problems.join('；')}。请核对引导方向、纠正色块或重拍。`, 'warning');
  }
});

async function validateCurrentFacelet(facelet, target) {
  const result = await requestJson('/api/validate_facelet', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ facelet }),
  });
  if (result.valid) {
    target('整颗魔方合法：颜色数量、中心、角块、棱块、扭转、翻转和奇偶性均已通过。', 'success');
  } else {
    target(`检查未通过：${result.errors.join('；')}`, 'error');
  }
  return result;
}

btnPhotoValidate.addEventListener('click', async () => {
  const facelet = photoFacelet();
  if (!facelet) {
    setPhotoResult('还有面没有识别完成，请先拍齐六面。', 'warning');
    return;
  }
  setBusy(true);
  try {
    await validateCurrentFacelet(facelet, setPhotoResult);
  } catch (error) {
    setPhotoResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
});

btnPhotoPreview.addEventListener('click', async () => {
  const facelet = photoFacelet();
  if (!facelet) {
    setPhotoResult('还有面没有识别完成，请先拍齐六面。', 'warning');
    return;
  }
  setBusy(true);
  try {
    const validation = await validateCurrentFacelet(facelet, () => {});
    if (!validation.valid) {
      setPhotoResult(`无法预览：${validation.errors.join('；')}`, 'error');
      return;
    }
    rebuildFromFacelet(facelet);
    scrambleMoves = [];
    setPhotoResult('3D 状态已刷新，请旋转视角并与手中魔方逐面核对。', 'success');
  } catch (error) {
    setPhotoResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
});

btnPhotoSolve.addEventListener('click', async () => {
  const facelet = photoFacelet();
  if (!facelet) {
    setPhotoResult('还有面没有识别完成，请先拍齐六面。', 'warning');
    return;
  }
  scrambleMoves = [];
  await solveAndPresent(facelet, '拍照盘面', setPhotoResult);
});

// ---------- manual facelet mode ----------
function buildNet() {
  if (netBuilt) return;
  const net = document.querySelector('.net');
  const layout = { U: '1/2', R: '2/3', F: '2/2', D: '3/2', L: '2/1', B: '2/4' };
  FACE_ORDER.forEach((face) => {
    const faceElement = document.createElement('div');
    faceElement.className = 'face';
    faceElement.dataset.face = face;
    const [row, column] = layout[face].split('/');
    faceElement.style.gridRow = row;
    faceElement.style.gridColumn = column;
    net.appendChild(faceElement);
    for (let position = 0; position < 9; position += 1) {
      const cell = document.createElement('button');
      cell.className = 'cell';
      cell.dataset.face = face;
      cell.dataset.pos = position;
      cell.dataset.color = face;
      cell.style.background = LETTER_HEX[face];
      cell.addEventListener('click', () => {
        invalidateSolution();
        cell.dataset.color = selectedColor;
        cell.style.background = LETTER_HEX[selectedColor];
      });
      faceElement.appendChild(cell);
    }
  });
  netBuilt = true;
}

function buildManualFacelet() {
  const values = {};
  document.querySelectorAll('.net .cell').forEach((cell) => {
    values[cell.dataset.face + cell.dataset.pos] = cell.dataset.color;
  });
  return FACE_ORDER.map((face) => {
    let result = '';
    for (let position = 0; position < 9; position += 1) result += values[face + position] || face;
    return result;
  }).join('');
}

btnValidate.addEventListener('click', async () => {
  setBusy(true);
  try {
    await validateCurrentFacelet(buildManualFacelet(), setFaceResult);
  } catch (error) {
    setFaceResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
});

btnPreview.addEventListener('click', async () => {
  const facelet = buildManualFacelet();
  setBusy(true);
  try {
    const validation = await validateCurrentFacelet(facelet, () => {});
    if (!validation.valid) {
      setFaceResult(`无法预览：${validation.errors.join('；')}`, 'error');
      return;
    }
    rebuildFromFacelet(facelet);
    setFaceResult('3D 状态已刷新。', 'success');
  } catch (error) {
    setFaceResult(error.message, 'error');
  } finally {
    setBusy(false);
  }
});

btnSolveFacelet.addEventListener('click', async () => {
  const facelet = buildManualFacelet();
  scrambleMoves = [];
  await solveAndPresent(facelet, '手动盘面', setFaceResult);
});

// ---------- service controls and startup ----------
document.getElementById('btn-shutdown').addEventListener('click', async () => {
  if (!window.confirm('确定关闭电脑上的魔方网站服务吗？')) return;
  try {
    await requestJson('/api/shutdown', { method: 'POST' });
    setStatus('服务已关闭，可以关闭此页面。');
  } catch (error) {
    setStatus(error.message, 'error');
  }
});

async function showNetworkAddresses() {
  try {
    const port = location.port || '8000';
    const data = await requestJson(`/api/network?port=${encodeURIComponent(port)}`);
    if (!data.addresses.length) {
      lanHelp.textContent = '未发现局域网地址。请确认电脑已连接 Wi-Fi。';
      return;
    }
    if (['127.0.0.1', 'localhost', '::1'].includes(location.hostname)) {
      lanHelp.innerHTML = `手机与电脑连接同一 Wi-Fi 后打开：${data.addresses.map((url) => `<a href="${url}">${url}</a>`).join(' 或 ')}`;
    } else {
      lanHelp.textContent = `当前是局域网访问地址：${location.origin}`;
    }
  } catch (error) {
    lanHelp.textContent = '手机访问请在电脑启动窗口中查看局域网地址。';
  }
}

renderPhotoCards();
setMode('photo');
showNetworkAddresses();
const query = new URLSearchParams(location.search);
if (query.get('demo') === '1') {
  loadDemoState();
  btnPhotoPreview.click();
  if (query.get('calibrate') === '1') {
    setTimeout(() => btnPhotoCalibrate.click(), 300);
  }
  if (query.get('solve') === '1') {
    setTimeout(() => btnPhotoSolve.click(), 900);
    if (query.get('step') === '1') {
      setTimeout(() => btnDemoStepStart.click(), 2200);
      if (query.get('next') === '1') {
        setTimeout(() => btnDemoNext.click(), 2800);
      }
    }
  }
}
if (query.get('camera_demo') === '1') {
  setTimeout(() => openCameraForFace('U'), 400);
}

function resize() {
  const width = wrap.clientWidth;
  const height = wrap.clientHeight;
  renderer.setSize(width, height);
  camera.aspect = width / Math.max(1, height);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(wrap);
resize();
(function renderLoop() {
  requestAnimationFrame(renderLoop);
  controls.update();
  renderer.render(scene, camera);
})();
