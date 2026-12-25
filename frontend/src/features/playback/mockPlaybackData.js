import { TEMP_VALIDITY_LIMITS_K } from '../viewer/temperatureMapping.js'
import { TIME_MAX_S, TIME_MIN_S } from './playbackState.js'

export const MOCK_PLAYBACK_SOURCE_LABEL = 'Mock data — not a PINN prediction'

/**
 * Deterministic mock time-series dataset (0–10 s, 1 s exact integer steps).
 * FOR FRONTEND PLAYBACK DEMONSTRATION ONLY — NOT PINN OR CFD OUTPUT.
 */
export const MOCK_PLAYBACK_SAMPLES = Object.freeze([
  Object.freeze({ t: 0, minK: 810.0, maxK: 1030.0, probeTempK: 1020.0, source: 'mock' }),
  Object.freeze({ t: 1, minK: 804.0, maxK: 1018.0, probeTempK: 1007.5, source: 'mock' }),
  Object.freeze({ t: 2, minK: 798.0, maxK: 1005.0, probeTempK: 994.0, source: 'mock' }),
  Object.freeze({ t: 3, minK: 791.0, maxK: 992.0, probeTempK: 980.0, source: 'mock' }),
  Object.freeze({ t: 4, minK: 784.0, maxK: 979.0, probeTempK: 965.5, source: 'mock' }),
  Object.freeze({ t: 5, minK: 778.0, maxK: 966.0, probeTempK: 951.0, source: 'mock' }),
  Object.freeze({ t: 6, minK: 772.0, maxK: 953.0, probeTempK: 936.0, source: 'mock' }),
  Object.freeze({ t: 7, minK: 766.0, maxK: 940.0, probeTempK: 921.0, source: 'mock' }),
  Object.freeze({ t: 8, minK: 760.0, maxK: 928.0, probeTempK: 906.0, source: 'mock' }),
  Object.freeze({ t: 9, minK: 755.0, maxK: 916.0, probeTempK: 891.5, source: 'mock' }),
  Object.freeze({ t: 10, minK: 750.0, maxK: 904.0, probeTempK: 877.0, source: 'mock' }),
])

function isValidTempK(value) {
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    value >= TEMP_VALIDITY_LIMITS_K.min &&
    value <= TEMP_VALIDITY_LIMITS_K.max
  )
}

/**
 * Select a mock sample by EXACT timestamp match only.
 * Never interpolates and never falls back to a nearest sample.
 */
export function getExactMockSample(samples, targetTimeS) {
  if (
    typeof targetTimeS !== 'number' ||
    !Number.isFinite(targetTimeS) ||
    targetTimeS < TIME_MIN_S ||
    targetTimeS > TIME_MAX_S
  ) {
    return {
      status: 'invalid',
      sample: null,
      reason: `Selected time must be a finite number between ${TIME_MIN_S} and ${TIME_MAX_S} s.`,
    }
  }

  if (!Array.isArray(samples) || samples.length === 0) {
    return {
      status: 'missing',
      sample: null,
      reason: `No mock sample available for ${targetTimeS} s.`,
    }
  }

  const matched = samples.find((item) => item != null && item.t === targetTimeS)
  if (!matched) {
    return {
      status: 'missing',
      sample: null,
      reason: `No exact mock sample exists for ${targetTimeS} s (interpolation disabled).`,
    }
  }

  if (
    !isValidTempK(matched.minK) ||
    !isValidTempK(matched.maxK) ||
    !isValidTempK(matched.probeTempK) ||
    matched.minK > matched.maxK
  ) {
    return {
      status: 'invalid',
      sample: null,
      reason: `Mock sample for ${targetTimeS} s is invalid (must be finite within ${TEMP_VALIDITY_LIMITS_K.min}–${TEMP_VALIDITY_LIMITS_K.max} K and minK <= maxK).`,
    }
  }

  return {
    status: 'ok',
    sample: matched,
    reason: null,
  }
}

/**
 * Build chart points from exact mock samples up to and including selectedTimeS.
 * Returns empty points if selectedTimeS has no exact valid sample (no interpolation).
 */
export function buildMockPlaybackChartPoints(samples, selectedTimeS) {
  const lookup = getExactMockSample(samples, selectedTimeS)
  if (lookup.status !== 'ok') {
    return {
      points: [],
      status: lookup.status,
      displayedTimeS: null,
      reason: lookup.reason,
    }
  }

  const points = samples
    .filter(
      (item) =>
        item != null &&
        typeof item.t === 'number' &&
        Number.isFinite(item.t) &&
        item.t <= lookup.sample.t &&
        isValidTempK(item.probeTempK),
    )
    .sort((a, b) => a.t - b.t)
    .map((item) => ({ x: item.t, y: item.probeTempK }))

  return {
    points,
    status: 'ok',
    displayedTimeS: lookup.sample.t,
    reason: null,
  }
}

/**
 * Check whether a mock sample lookup provides validated per-vertex temperatures.
 * Never fabricates vertex values from aggregate/probe mock data.
 */
export function getMockHeatmapAvailability(lookup) {
  const sample = lookup?.status === 'ok' ? lookup.sample : null
  const hasVertices =
    Array.isArray(sample?.vertexTemperatures) && sample.vertexTemperatures.length > 0

  if (!hasVertices) {
    return {
      available: false,
      reason:
        'Mock per-vertex heatmap unavailable — mock samples contain aggregate/probe values only. Showing neutral blade mesh.',
    }
  }

  return {
    available: true,
    reason: null,
  }
}
