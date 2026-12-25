import { TEMP_VALIDITY_LIMITS_K } from '../viewer/temperatureMapping.js'
import { TIME_MAX_S, TIME_MIN_S } from './playbackState.js'

/**
 * Construct a POST /api/v1/predict request payload for a single timestamped probe.
 * Does not invent any dedicated timestamp endpoint.
 */
export function buildLivePlaybackRequest({ x, y, z, t }) {
  const coords = { x, y, z, t }
  for (const [key, value] of Object.entries(coords)) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`Invalid coordinate '${key}': must be a finite number.`)
    }
  }
  if (t < TIME_MIN_S || t > TIME_MAX_S) {
    throw new Error(
      `Time must be between ${TIME_MIN_S} and ${TIME_MAX_S} s (received ${t} s).`,
    )
  }

  return {
    coordinates: [{ x, y, z, t }],
    allowMock: false,
  }
}

/**
 * Monotonic request sequencer to prevent stale/out-of-order responses from
 * overwriting a newer slider selection.
 */
export function createRequestSequencer() {
  let latestId = 0
  return {
    next() {
      latestId += 1
      return latestId
    },
    isCurrent(requestId) {
      return requestId === latestId
    },
  }
}

/**
 * Validate a live POST /api/v1/predict response for the requested playback time.
 * Rejects mock responses and temperatures outside 200–2000 K validity limits.
 */
export function extractLivePlaybackPoint(response, requestedTimeS) {
  if (!response || typeof response !== 'object') {
    return { ok: false, reason: 'Invalid response from backend.' }
  }
  if (response.is_mock === true || response.model?.mode === 'mock') {
    return {
      ok: false,
      reason: 'Backend returned mock data while live PINN prediction was required.',
    }
  }
  const first = Array.isArray(response.predictions) ? response.predictions[0] : null
  const tempK = first?.temperature_k
  if (typeof tempK !== 'number' || !Number.isFinite(tempK)) {
    return { ok: false, reason: 'Backend response is missing a finite temperature_k value.' }
  }
  if (tempK < TEMP_VALIDITY_LIMITS_K.min || tempK > TEMP_VALIDITY_LIMITS_K.max) {
    return {
      ok: false,
      reason: `Temperature ${tempK.toFixed(1)} K is outside valid limits (${TEMP_VALIDITY_LIMITS_K.min}–${TEMP_VALIDITY_LIMITS_K.max} K).`,
    }
  }

  return {
    ok: true,
    point: { x: requestedTimeS, y: tempK },
    displayedTimeS: requestedTimeS,
    modelVersion: response.model?.version ?? null,
    reason: null,
  }
}

/**
 * Classify a live playback request error without claiming the new time loaded.
 */
export function classifyPlaybackError(err) {
  if (err?.name === 'AbortError') {
    return { kind: 'aborted', message: '' }
  }
  const msg = typeof err?.message === 'string' && err.message.trim()
    ? err.message.trim()
    : 'Prediction request failed.'
  if (err?.name === 'TimeoutError' || /timed?\s*out/i.test(msg)) {
    return { kind: 'timeout', message: msg }
  }
  if (/MODEL_UNAVAILABLE|not loaded|503/i.test(msg)) {
    return { kind: 'unavailable', message: msg }
  }
  if (/VALIDATION_ERROR|must be between|Invalid coordinate|422/i.test(msg)) {
    return { kind: 'validation', message: msg }
  }
  return { kind: 'error', message: msg }
}
