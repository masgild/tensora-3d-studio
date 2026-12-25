// Real-time physiological pupil animation dynamics and 3D binocular gaze/convergence solver.
// Mirrors engine/eye_details.py so Studio WebGL preview matches exported animation curves.

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class PupilDynamics {
  constructor(opts = {}) {
    this.minMm = opts.minMm ?? 2.0;
    this.maxMm = opts.maxMm ?? 7.8;
    this.neutralMm = opts.neutralMm ?? 3.6;
    this.tauConstrict = opts.tauConstrict ?? 0.22; // fast parasympathetic constriction (s)
    this.tauDilate = opts.tauDilate ?? 0.85;       // slower sympathetic dilation (s)
    this.reflexDelay = opts.reflexDelay ?? 0.20;   // light-reflex latency (s)
    this.hippusAmp = opts.hippusAmp ?? 0.09;       // physiological hippus oscillation (mm)
    this.hippusHz = opts.hippusHz ?? 0.24;
    this.consensual = opts.consensual ?? 0.92;
    this.time = 0;
    this.leftMm = this.neutralMm;
    this.rightMm = this.neutralMm;
    this._queue = [];
  }

  targetDiameterMm(illumination, focusDistanceM = 2.5, arousal = 0) {
    const lum = clamp(illumination, 0, 1);
    const sig = 1 / (1 + Math.exp((lum - 0.38) * 5.2));
    const dLum = this.minMm + (this.maxMm - this.minMm) * sig;
    const dist = Math.max(0.15, focusDistanceM);
    const nearFactor = clamp((1 / dist - 1 / 1.5) / 4.0, 0, 1);
    const dNear = -1.15 * nearFactor;
    const dArousal = 0.95 * clamp(arousal, 0, 1);
    return clamp(dLum + dNear + dArousal, this.minMm, this.maxMm);
  }

  step(dtSec, state) {
    const dt = clamp(dtSec, 0.001, 0.12);
    this.time += dt;
    const auto = state.autoPupil !== false;
    const lumL = clamp(state.illumination ?? 0.5, 0, 1);
    const lumR = clamp(state.illuminationRight ?? lumL, 0, 1);
    const c = this.consensual;
    const effL = (1 - 0.5 * c) * lumL + 0.5 * c * lumR;
    const effR = (1 - 0.5 * c) * lumR + 0.5 * c * lumL;
    const dist = state.focusDistance ?? 2.5;
    const arousal = state.arousal ?? 0;

    let tgtL = auto
      ? this.targetDiameterMm(effL, dist, arousal)
      : clamp(state.pupilLeftMm ?? this.neutralMm, this.minMm, this.maxMm);
    let tgtR = auto
      ? this.targetDiameterMm(effR, dist, arousal)
      : clamp(state.pupilRightMm ?? this.neutralMm, this.minMm, this.maxMm);

    if (auto && this.reflexDelay > 0) {
      this._queue.push([this.time, tgtL, tgtR]);
      let dL = tgtL, dR = tgtR;
      while (this._queue.length && this.time - this._queue[0][0] >= this.reflexDelay) {
        const item = this._queue.shift();
        dL = item[1];
        dR = item[2];
      }
      if (this._queue.length && this.time <= this.reflexDelay) {
        dL = this.leftMm;
        dR = this.rightMm;
      }
      tgtL = dL;
      tgtR = dR;
    } else {
      this._queue.length = 0;
    }

    if (auto && state.hippus !== false) {
      const hip = this.hippusAmp * (
        0.65 * Math.sin(2 * Math.PI * this.hippusHz * this.time) +
        0.35 * Math.sin(2 * Math.PI * (this.hippusHz * 1.47) * this.time + 1.1)
      );
      tgtL = clamp(tgtL + hip, this.minMm, this.maxMm);
      tgtR = clamp(tgtR + hip, this.minMm, this.maxMm);
    }

    const advance = (cur, tgt) => {
      const tau = tgt < cur ? this.tauConstrict : this.tauDilate;
      const alpha = 1 - Math.exp(-dt / Math.max(tau, 0.005));
      return clamp(cur + (tgt - cur) * alpha, this.minMm, this.maxMm);
    };
    this.leftMm = advance(this.leftMm, tgtL);
    this.rightMm = advance(this.rightMm, tgtR);
    return [this.leftMm, this.rightMm];
  }
}

export function solveBinocularGaze(targetM, leftCenterM, rightCenterM) {
  const solveOne = (center) => {
    const vx = targetM[0] - center[0];
    const vy = targetM[1] - center[1];
    const vz = Math.max(0.02, targetM[2] - center[2]);
    const yaw = clamp((Math.atan2(vx, vz) * 180) / Math.PI, -34, 34);
    const horiz = Math.hypot(vx, vz);
    const pitch = clamp((-Math.atan2(vy, Math.max(horiz, 1e-4)) * 180) / Math.PI, -24, 24);
    return { pitch, yaw, dist: Math.hypot(vx, vy, vz) };
  };
  const left = solveOne(leftCenterM);
  const right = solveOne(rightCenterM);
  const convergenceDeg = right.yaw - left.yaw;
  const avgPitch = 0.5 * (left.pitch + right.pitch);
  const avgYaw = 0.5 * (left.yaw + right.yaw);
  return {
    left,
    right,
    convergenceDeg,
    focusDistance: 0.5 * (left.dist + right.dist),
    upperLidDrop: clamp(avgPitch / 26, 0, 0.65),
    upperLidLift: clamp(-avgPitch / 24, 0, 0.45),
    headPitch: Math.sign(avgPitch) * Math.max(0, Math.abs(avgPitch) - 6) * 0.32,
    headYaw: Math.sign(avgYaw) * Math.max(0, Math.abs(avgYaw) - 8) * 0.38,
  };
}

export class GazeBehavior {
  constructor() {
    this.time = 0;
    this.nextSaccade = 1.2;
    this.targetYaw = 0;
    this.targetPitch = 0;
    this.curYaw = 0;
    this.curPitch = 0;
  }

  step(dtSec, baseYaw, basePitch, liveSaccades) {
    const dt = clamp(dtSec, 0.001, 0.12);
    this.time += dt;
    if (!liveSaccades) {
      this.curYaw += (baseYaw - this.curYaw) * (1 - Math.exp(-dt / 0.08));
      this.curPitch += (basePitch - this.curPitch) * (1 - Math.exp(-dt / 0.08));
      return [this.curYaw, this.curPitch];
    }
    if (this.time >= this.nextSaccade) {
      // Natural conversational saccade offsets around the user's chosen gaze center
      this.targetYaw = baseYaw + (Math.random() - 0.5) * 14;
      this.targetPitch = basePitch + (Math.random() - 0.5) * 7;
      this.nextSaccade = this.time + 1.1 + Math.random() * 2.2;
    }
    // Fast ballistic saccade speed (~0.045s) + tiny physiological fixational drift
    const driftYaw = 0.32 * Math.sin(this.time * 1.9) + 0.18 * Math.cos(this.time * 3.1);
    const driftPitch = 0.22 * Math.cos(this.time * 1.4);
    const k = 1 - Math.exp(-dt / 0.045);
    this.curYaw += (this.targetYaw + driftYaw - this.curYaw) * k;
    this.curPitch += (this.targetPitch + driftPitch - this.curPitch) * k;
    return [clamp(this.curYaw, -32, 32), clamp(this.curPitch, -22, 22)];
  }
}

