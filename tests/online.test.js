import test from 'node:test';
import assert from 'node:assert/strict';
import {
  OnlineShadowReadout, pseudoInverse, Random, randomPureState, randomIsometry,
  createFrame, stateCoordinates, effectCoordinates, dot,
} from '../src/index.js';

const near = (a, b, tol = 1e-10) => assert.ok(Math.abs(a - b) < tol, `${a} != ${b}`);
function closeRows(a, b, tol = 1e-10) {
  assert.equal(a.length, b.length);
  a.forEach((row, i) => row.forEach((value, j) => near(value, b[i][j], tol)));
}

test('empirical online calibration recovers an exact unknown POVM in several dimensions', () => {
  for (const d of [2, 3, 4]) {
    const rng = new Random(100 + d), outcomes = d * d + 3;
    const frame = createFrame(randomIsometry(outcomes, d, rng));
    const estimator = new OnlineShadowReadout({ outcomes, dimension: d });
    const target = stateCoordinates(randomPureState(d, rng));
    for (let i = 0; i < 8 * d * d; i++) {
      const state = randomPureState(d, rng);
      estimator.update(stateCoordinates(state), frame.probabilities(state));
    }
    const result = estimator.readout(target);
    closeRows(result.estimatedEffects, effectCoordinates(frame.columns).effects, 3e-10);
    assert.equal(result.diagnostics.stateFrame.rank, d * d);
    assert.equal(result.diagnostics.measurement.rank, d * d);
    assert.ok(result.diagnostics.measurement.fullRank);
    for (let i = 0; i < 10; i++) {
      const state = randomPureState(d, rng);
      near(dot(result.weights, frame.probabilities(state)), dot(target, stateCoordinates(state)), 1e-9);
    }
  }
});

/**
 * Exact weighted complex projective 2-design from phase vectors and basis states.
 * Phase ensemble weight d/(d+1); computational basis weight 1/(d+1).
 * Four phases make all non-balanced fourth-order phase moments vanish.
 */
function exactHaarDesign(d) {
  const phaseCount = 4 ** (d - 1), result = [];
  for (let k = 0; k < phaseCount; k++) {
    const re = new Float64Array(d), im = new Float64Array(d);
    re[0] = 1 / Math.sqrt(d);
    let index = k;
    for (let j = 1; j < d; j++) {
      const phase = index % 4;
      re[j] = [1, 0, -1, 0][phase] / Math.sqrt(d);
      im[j] = [0, 1, 0, -1][phase] / Math.sqrt(d);
      index = Math.floor(index / 4);
    }
    for (let repeat = 0; repeat < d * d; repeat++) result.push({ re, im });
  }
  for (let j = 0; j < d; j++) {
    const re = new Float64Array(d), im = new Float64Array(d);
    re[j] = 1;
    for (let repeat = 0; repeat < phaseCount; repeat++) result.push({ re, im });
  }
  return result;
}

test('Haar prior uses d identity coordinates and correct d(d+1) factors in d=2,3,4', () => {
  for (const d of [2, 3, 4]) {
    const rng = new Random(200 + d), outcomes = d * d + 2;
    const frame = createFrame(randomIsometry(outcomes, d, rng));
    const estimator = new OnlineShadowReadout({ outcomes, dimension: d });
    for (const state of exactHaarDesign(d)) estimator.update(stateCoordinates(state), frame.probabilities(state));
    const actual = effectCoordinates(frame.columns).effects;
    const prior = estimator.estimatedEffects({ statePrior: 'haar' });
    closeRows(prior.effects, actual, 3e-11);
    closeRows(prior.effects, estimator.estimatedEffects().effects, 3e-11);
    const identity = Array.from({ length: d * d }, (_, i) => +(i < d));
    const result = estimator.readout(identity, { statePrior: 'haar' });
    for (let i = 0; i < 10; i++) {
      const state = randomPureState(d, rng);
      near(dot(result.weights, frame.probabilities(state)), 1, 1e-9);
    }
  }
});

test('frequency updates and equal-count categorical updates give the same estimator', () => {
  const byState = new OnlineShadowReadout({ outcomes: 4, dimension: 2 });
  const byShot = new OnlineShadowReadout({ outcomes: 4, dimension: 2 });
  const rng = new Random(91);
  for (let i = 0; i < 60; i++) {
    const state = stateCoordinates(randomPureState(2, rng));
    const counts = [i % 3, (i + 1) % 3, 1, 0];
    counts[3] = 6 - counts[0] - counts[1] - counts[2];
    byState.update(state, counts.map(n => n / 6));
    counts.forEach((count, outcome) => {
      for (let j = 0; j < count; j++) byShot.updateOutcome(state, outcome);
    });
  }
  assert.equal(byShot.samples, byState.samples * 6);
  for (const statePrior of ['empirical', 'haar']) {
    closeRows(byState.estimatedEffects({ statePrior }).effects,
      byShot.estimatedEffects({ statePrior }).effects, 1e-12);
  }
});

test('undercomplete state and measurement frames report rank loss independently', () => {
  const diagonal = new OnlineShadowReadout({ outcomes: 2, dimension: 2 });
  for (const state of exactHaarDesign(2)) {
    const x = stateCoordinates(state);
    diagonal.update(x, x.slice(0, 2));
  }
  const impossibleX = diagonal.readout([0, 0, Math.SQRT2, 0]);
  assert.equal(impossibleX.diagnostics.stateFrame.rank, 4);
  assert.equal(impossibleX.diagnostics.measurement.rank, 2);
  assert.equal(impossibleX.diagnostics.measurement.fullRank, false);
  impossibleX.weights.forEach(w => near(w, 0));
  const repeated = new OnlineShadowReadout({ outcomes: 4, dimension: 2 });
  repeated.update([1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]);
  const fit = repeated.readout([1, -1, 0, 0]);
  assert.equal(fit.diagnostics.stateFrame.rank, 1);
  assert.equal(fit.diagnostics.stateFrame.fullRank, false);
  assert.equal(fit.diagnostics.measurement.fullRank, false);
});

test('pseudoinverse handles rectangular rank and relative singular-value cutoff', () => {
  const low = pseudoInverse([[1, 0, 0], [0, 1e-8, 0]], { rcond: 1e-10 });
  assert.equal(low.rank, 2);
  assert.equal(low.fullRank, true);
  near(low.inverse[1][1] / 1e8, 1);
  const high = pseudoInverse([[1, 0, 0], [0, 1e-8, 0]], { rcond: 1e-6 });
  assert.equal(high.rank, 1);
  assert.equal(high.fullRank, false);
  assert.equal(high.inverse[1][1], 0);
  assert.throws(() => pseudoInverse([[1]], { rcond: 1 }));
});

test('reset and malformed-input validation preserve coherent accumulator state', () => {
  const est = new OnlineShadowReadout({ outcomes: 4, dimension: 2 });
  assert.throws(() => est.readout([1, -1, 0, 0]), /No training/);
  const state = [1, 0, 0, 0];
  assert.throws(() => est.update(state, [0.1, 0.1, 0.1, 0.1]), /sum/);
  assert.throws(() => est.update(state, [1.1, -0.1, 0, 0]), /frequencies/);
  assert.throws(() => est.update([1, 0], [1, 0, 0, 0]), /coordinates/);
  assert.throws(() => est.updateOutcome(state, 4), /range/);
  assert.equal(est.samples, 0);
  est.updateOutcome(state, 1);
  assert.equal(est.samples, 1);
  assert.throws(() => est.readout([1, -1, 0, 0], { statePrior: 'unknown' }));
  est.reset();
  assert.equal(est.samples, 0);
  assert.ok(est.raw.every(row => row.every(x => x === 0)));
  assert.throws(() => est.estimatedEffects(), /No training/);
});
