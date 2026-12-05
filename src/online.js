/**
 * Streaming quantum readout calibration in QELM Lab's orthonormal Hermitian basis.
 *
 * References: arXiv:2611.35093; online-qml/ShadowReadoutEstimator at
 * 502bfd9d64559a8538fece179a72081594138d6b. This is an independent JS implementation.
 * Known training states are essential. Actual measurement effects are never inputs.
 */
import { svd, fitReadout, dot } from './linalg.js';

const matrix = (m, n) => Array.from({ length: m }, () => new Float64Array(n));
const finiteVector = (x, n) => x?.length === n && Array.from(x).every(Number.isFinite);

/** Pseudoinverse and diagnostics for a real matrix, using QELM Lab's direct SVD. */
export function pseudoInverse(rows, { rcond = 1e-10 } = {}) {
  if (!(rcond >= 0 && rcond < 1)) throw new RangeError('rcond must lie in [0, 1)');
  const result = svd(rows);
  if (!result.converged) throw new Error('SVD did not converge');
  const { values, u, v } = result;
  const inverse = matrix(rows[0].length, rows.length);
  const cutoff = (values[0] || 0) * rcond;
  let rank = 0, smallest = Infinity;
  for (let k = 0; k < values.length; k++) {
    if (!(values[k] > cutoff)) continue;
    rank++;
    smallest = values[k];
    for (let i = 0; i < inverse.length; i++) {
      for (let j = 0; j < inverse[0].length; j++) inverse[i][j] += v[k][i] * u[k][j] / values[k];
    }
  }
  return {
    inverse, rank, singularValues: Array.from(values), converged: result.converged,
    condition: rank ? values[0] / smallest : Infinity,
    fullRank: rank === Math.min(rows.length, rows[0].length),
    cutoff,
  };
}

/**
 * Sufficient statistics with memory independent of number of training states.
 * Coordinates must follow qelm-lab stateCoordinates/effectCoordinates.
 * update() gives each state equal weight, even when it represents many shots.
 * Calling updateOutcome repeatedly gives shot weighting: these coincide for
 * equal shots per state, which is the design used by the demonstration.
 */
export class OnlineShadowReadout {
  constructor({ outcomes, dimension, rcond = 1e-10 }) {
    if (!Number.isInteger(outcomes) || outcomes < 1 || !Number.isInteger(dimension) || dimension < 1) {
      throw new RangeError('outcomes and dimension must be positive integers');
    }
    if (!(rcond >= 0 && rcond < 1)) throw new RangeError('rcond must lie in [0, 1)');
    this.outcomes = outcomes;
    this.dimension = dimension;
    this.coordinates = dimension * dimension;
    this.rcond = rcond;
    this.reset();
  }

  reset() {
    this.samples = 0;
    this.raw = matrix(this.outcomes, this.coordinates);
    this.stateFrame = matrix(this.coordinates, this.coordinates);
    this.frequencySum = new Float64Array(this.outcomes);
    return this;
  }

  update(state, frequencies) {
    if (!finiteVector(state, this.coordinates)) throw new RangeError('invalid state coordinates');
    if (!finiteVector(frequencies, this.outcomes) || frequencies.some(x => x < 0)) {
      throw new RangeError('invalid outcome frequencies');
    }
    if (Math.abs(frequencies.reduce((a, b) => a + b, 0) - 1) > 1e-8) {
      throw new RangeError('outcome frequencies must sum to one');
    }
    for (let a = 0; a < this.outcomes; a++) {
      const f = frequencies[a];
      this.frequencySum[a] += f;
      for (let j = 0; j < this.coordinates; j++) this.raw[a][j] += f * state[j];
    }
    for (let i = 0; i < this.coordinates; i++) {
      for (let j = 0; j < this.coordinates; j++) this.stateFrame[i][j] += state[i] * state[j];
    }
    this.samples++;
    return this;
  }

  updateOutcome(state, outcome) {
    if (!Number.isInteger(outcome) || outcome < 0 || outcome >= this.outcomes) {
      throw new RangeError('outcome is out of range');
    }
    const frequencies = new Float64Array(this.outcomes);
    frequencies[outcome] = 1;
    return this.update(state, frequencies);
  }

  estimatedEffects({ statePrior = 'empirical', stateFrameRcond = this.rcond } = {}) {
    if (!this.samples) throw new Error('No training samples have been accumulated');
    if (!['empirical', 'haar'].includes(statePrior)) throw new RangeError('unknown state prior');
    const f = this.stateFrame.map(row => Float64Array.from(row, x => x / this.samples));
    const frame = pseudoInverse(f, { rcond: stateFrameRcond });
    const effects = matrix(this.outcomes, this.coordinates);
    if (statePrior === 'haar') {
      const d = this.dimension;
      for (let a = 0; a < this.outcomes; a++) {
        for (let j = 0; j < this.coordinates; j++) {
          effects[a][j] = d * (d + 1) * this.raw[a][j] / this.samples;
          if (j < d) effects[a][j] -= d * this.frequencySum[a] / this.samples;
        }
      }
    } else {
      for (let a = 0; a < this.outcomes; a++) {
        for (let j = 0; j < this.coordinates; j++) {
          effects[a][j] = dot(this.raw[a], frame.inverse[j]) / this.samples;
        }
      }
    }
    return { effects, stateFrame: f, stateFrameDiagnostics: {
      rank: frame.rank, condition: frame.condition, fullRank: frame.fullRank,
      singularValues: frame.singularValues,
    }, statePrior };
  }

  /**
   * Recover weights from estimated measurement effects. measurementRcond is a
   * relative singular-value cutoff on the effect matrix, not its squared Gram
   * matrix. No ridge penalty, positivity projection or prediction clipping.
   */
  readout(target, { statePrior = 'empirical', stateFrameRcond = this.rcond,
    measurementRcond = this.rcond } = {}) {
    if (!finiteVector(target, this.coordinates)) throw new RangeError('invalid target coordinates');
    const estimate = this.estimatedEffects({ statePrior, stateFrameRcond });
    const transposed = Array.from({ length: this.coordinates }, (_, j) =>
      Float64Array.from(estimate.effects, row => row[j]));
    const fit = fitReadout(transposed, target, { rcond: measurementRcond });
    if (!fit.converged) throw new Error('Measurement SVD did not converge');
    return {
      weights: Array.from(fit.weights),
      estimatedEffects: estimate.effects.map(row => Array.from(row)),
      stateFrame: estimate.stateFrame.map(row => Array.from(row)),
      samples: this.samples,
      diagnostics: {
        stateFrame: estimate.stateFrameDiagnostics,
        measurement: { rank: fit.rank, condition: fit.condition,
          fullRank: fit.rank === this.coordinates,
          singularValues: Array.from(fit.singularValues), converged: fit.converged },
        statePrior, stateFrameRcond, measurementRcond,
      },
    };
  }
}
