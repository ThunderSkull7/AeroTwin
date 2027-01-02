/**
 * Frontend API adapter for AeroTwin health, prediction, and run-history endpoints.
 * Keeps fetch, timeouts, cancellation, parsing, and readiness checks outside UI components.
 */

import { buildTimeSweepCoordinates } from '../features/analytics/chartData.js'
import { parseStrictNumber } from '../features/viewer/viewerHelpers.js'

export const DEFAULT_REQUEST_TIMEOUT_MS = 15000

export function getApiBaseUrl() {
  if (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_BASE_URL) {
    return import.meta.env.VITE_API_BASE_URL
  }
  return 'http://localhost:8000'
}

/**
 * Create a named TimeoutError so callers can distinguish timeouts from cancellations.
 */
function createTimeoutError(timeoutMs) {
  const err = new Error(`Request timed out after ${timeoutMs} ms.`)
  err.name = 'TimeoutError'
  return err
}

function createAbortError() {
  const err = new Error('Request was cancelled.')
  err.name = 'AbortError'
  return err
}

/**
 * Execute fetch with a bounded timeout and clean merging of an optional caller signal.
 */
async function fetchWithTimeout(
  url,
  options = {},
  {
    fetchImpl = globalThis.fetch,
    timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
    signal,
  } = {},
) {
  if (signal?.aborted) {
    throw createAbortError()
  }

  const controller = new AbortController()
  let timedOut = false

  const onCallerAbort = () => controller.abort()
  if (signal) {
    signal.addEventListener('abort', onCallerAbort, { once: true })
  }

  const timer =
    typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true
          controller.abort()
        }, timeoutMs)
      : null

  try {
    return await fetchImpl(url, {
      ...options,
      signal: controller.signal,
    })
  } catch (err) {
    if (timedOut) {
      throw createTimeoutError(timeoutMs)
    }
    if (signal?.aborted || err?.name === 'AbortError') {
      throw createAbortError()
    }
    const networkErr = new Error(
      err?.message && !/failed to fetch/i.test(err.message)
        ? err.message
        : 'Unable to reach the AeroTwin backend.',
    )
    networkErr.name = 'NetworkError'
    throw networkErr
  } finally {
    if (timer !== null) clearTimeout(timer)
    if (signal) signal.removeEventListener('abort', onCallerAbort)
  }
}

async function parseJsonOrThrow(response) {
  try {
    return await response.json()
  } catch {
    const err = new Error('Backend returned invalid JSON.')
    err.name = 'InvalidResponseError'
    err.status = response.status
    throw err
  }
}

function buildHttpError(response, data, fallbackMessage) {
  const err = new Error(data?.error?.message || fallbackMessage)
  err.status = response.status
  err.code = data?.error?.code || null
  if (response.status === 503) {
    err.name = 'ModelUnavailableError'
  } else if (response.status === 422 || response.status === 400) {
    err.name = 'ValidationError'
  } else if (response.status === 404) {
    err.name = 'NotFoundError'
  } else {
    err.name = 'HttpError'
  }
  return err
}

/**
 * Derive authoritative backend connectivity and real-model readiness from GET /health.
 * Never treats HTTP 200 alone as proof that a real PINN checkpoint is ready.
 */
export function getBackendReadiness(health, { checking = false } = {}) {
  if (checking && !health) {
    return {
      status: 'checking',
      connected: false,
      canPredict: false,
      label: 'Checking backend…',
      tone: 'neutral',
      detail: 'Checking backend connectivity and model status.',
    }
  }

  if (!health || typeof health !== 'object') {
    return {
      status: 'disconnected',
      connected: false,
      canPredict: false,
      label: 'Backend disconnected',
      tone: 'error',
      detail: 'Unable to connect to the AeroTwin backend.',
    }
  }

  if (health.status !== 'ok') {
    return {
      status: 'unavailable',
      connected: false,
      canPredict: false,
      label: 'Backend unavailable',
      tone: 'error',
      detail: 'Backend reported an unhealthy status.',
    }
  }

  const model = health.model
  const state = typeof model?.state === 'string' ? model.state.toLowerCase() : 'unknown'
  const mode = typeof model?.mode === 'string' ? model.mode.toLowerCase() : 'unknown'

  if (state === 'ready' && mode === 'real') {
    return {
      status: 'ready',
      connected: true,
      canPredict: true,
      label: 'Model ready',
      tone: 'success',
      detail: 'Real PINN checkpoint is loaded and ready for inference.',
    }
  }

  if (state === 'loading') {
    return {
      status: 'loading',
      connected: true,
      canPredict: false,
      label: 'Model loading…',
      tone: 'neutral',
      detail: 'Backend is online while the PINN checkpoint finishes loading.',
    }
  }

  if (state === 'failed') {
    return {
      status: 'failed',
      connected: true,
      canPredict: false,
      label: 'Model failed',
      tone: 'error',
      detail:
        model?.error_message ||
        'Backend is online, but loading the PINN checkpoint failed.',
    }
  }

  if (mode === 'mock') {
    return {
      status: 'mock',
      connected: true,
      canPredict: false,
      label: 'Mock model active',
      tone: 'warning',
      detail:
        'Backend is online in mock mode. Real PINN predictions are disabled.',
    }
  }

  if (state === 'not_loaded') {
    return {
      status: 'not_loaded',
      connected: true,
      canPredict: false,
      label: 'Model not loaded',
      tone: 'warning',
      detail: 'Backend is online, but no PINN checkpoint is loaded.',
    }
  }

  return {
    status: 'unavailable',
    connected: true,
    canPredict: false,
    label: 'Model unavailable',
    tone: 'warning',
    detail: 'Backend is online, but the real PINN model is unavailable.',
  }
}

/**
 * Normalize a POST /api/v1/predict JSON response into validated temperatures.
 */
export function normalizePredictionResponse(
  data,
  expectedCount,
  { requireRealModel = true } = {},
) {
  if (!data || typeof data !== 'object') {
    throw new Error('Malformed prediction response from backend.')
  }

  if (requireRealModel && (data.is_mock === true || data.model?.mode === 'mock')) {
    throw new Error('Real model inference is required for this visualization.')
  }

  if (!Array.isArray(data.predictions)) {
    throw new Error('Prediction response is missing predictions array.')
  }

  if (
    typeof expectedCount === 'number' &&
    data.predictions.length !== expectedCount
  ) {
    throw new Error(
      `Prediction count (${data.predictions.length}) does not match expected vertices (${expectedCount}).`,
    )
  }

  const temperatures = new Array(data.predictions.length)
  for (let i = 0; i < data.predictions.length; i++) {
    const item = data.predictions[i]
    const raw = parseStrictNumber(item?.temperature_k)
    if (raw === null) {
      throw new Error(`Invalid non-finite temperature at prediction index ${i}.`)
    }
    temperatures[i] = raw
  }

  return {
    temperatures,
    predictions: data.predictions,
    model: data.model ?? null,
    isMock: Boolean(data.is_mock),
    count: temperatures.length,
  }
}

export async function fetchHealth({
  baseUrl = getApiBaseUrl(),
  fetchImpl = globalThis.fetch,
  signal,
  timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
} = {}) {
  const response = await fetchWithTimeout(
    `${baseUrl}/health`,
    { method: 'GET' },
    { fetchImpl, timeoutMs, signal },
  )
  const data = await parseJsonOrThrow(response)
  if (!response.ok) {
    throw buildHttpError(response, data, 'Backend health check failed.')
  }
  if (!data || typeof data !== 'object') {
    throw new Error('Backend returned malformed health response.')
  }
  return data
}

export async function requestPrediction({
  coordinates,
  allowMock = false,
  signal,
  baseUrl = getApiBaseUrl(),
  fetchImpl = globalThis.fetch,
  timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
}) {
  const response = await fetchWithTimeout(
    `${baseUrl}/api/v1/predict`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        coordinates,
        options: { allow_mock: allowMock },
      }),
    },
    { fetchImpl, timeoutMs, signal },
  )

  const data = await parseJsonOrThrow(response)

  if (!response.ok) {
    throw buildHttpError(response, data, 'Temperature prediction failed.')
  }

  return normalizePredictionResponse(data, coordinates.length, {
    requireRealModel: !allowMock,
  })
}

export async function fetchTimeSweep({
  x,
  y,
  z,
  allowMock = false,
  signal,
  baseUrl = getApiBaseUrl(),
  fetchImpl = globalThis.fetch,
  timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
}) {
  const coordinates = buildTimeSweepCoordinates({ x, y, z })
  return requestPrediction({
    coordinates,
    allowMock,
    signal,
    baseUrl,
    fetchImpl,
    timeoutMs,
  })
}

export async function predictMeshTemperaturesInBatches({
  coordinates,
  batchSize = 1000,
  allowMock = false,
  signal,
  onProgress,
  baseUrl = getApiBaseUrl(),
  fetchImpl = globalThis.fetch,
  timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
}) {
  const total = coordinates.length
  const temperatures = new Float32Array(total)
  let completed = 0
  let lastModel = null
  let isMock = false

  for (let start = 0; start < total; start += batchSize) {
    const batch = coordinates.slice(start, start + batchSize)
    const result = await requestPrediction({
      coordinates: batch,
      allowMock,
      signal,
      baseUrl,
      fetchImpl,
      timeoutMs,
    })

    for (let j = 0; j < result.temperatures.length; j++) {
      temperatures[start + j] = result.temperatures[j]
    }

    lastModel = result.model
    isMock = result.isMock
    completed += result.temperatures.length
    onProgress?.(Math.round((completed / total) * 100), start, total)
  }

  return { temperatures, model: lastModel, isMock }
}

export async function fetchRuns({
  limit = 50,
  baseUrl = getApiBaseUrl(),
  fetchImpl = globalThis.fetch,
  signal,
  timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
} = {}) {
  const response = await fetchWithTimeout(
    `${baseUrl}/api/v1/runs?limit=${encodeURIComponent(limit)}`,
    { method: 'GET' },
    { fetchImpl, timeoutMs, signal },
  )
  const data = await parseJsonOrThrow(response)
  if (!response.ok) {
    throw buildHttpError(response, data, 'Could not load run history.')
  }
  if (!data || !Array.isArray(data.runs)) {
    throw new Error('Malformed run history response from backend.')
  }
  return data.runs
}

export async function fetchRunById(
  runId,
  {
    baseUrl = getApiBaseUrl(),
    fetchImpl = globalThis.fetch,
    signal,
    timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
  } = {},
) {
  const response = await fetchWithTimeout(
    `${baseUrl}/api/v1/runs/${encodeURIComponent(runId)}`,
    { method: 'GET' },
    { fetchImpl, timeoutMs, signal },
  )
  const data = await parseJsonOrThrow(response)
  if (!response.ok) {
    throw buildHttpError(response, data, 'Could not retrieve saved run.')
  }
  if (!data?.run || typeof data.run !== 'object') {
    throw new Error('Malformed saved run response from backend.')
  }
  return data.run
}

/**
 * Save a completed simulation run. Never retries automatically to avoid duplicate records.
 */
export async function saveSimulationRun(
  payload,
  {
    baseUrl = getApiBaseUrl(),
    fetchImpl = globalThis.fetch,
    signal,
    timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
  } = {},
) {
  const response = await fetchWithTimeout(
    `${baseUrl}/api/v1/runs`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    { fetchImpl, timeoutMs, signal },
  )
  const data = await parseJsonOrThrow(response)
  if (!response.ok) {
    throw buildHttpError(response, data, 'Could not save run.')
  }
  if (!data?.run || typeof data.run !== 'object') {
    throw new Error('Malformed save-run response from backend.')
  }
  return data.run
}

export function buildRunSavePayload({ label, coordinates, prediction, health, durationMs }) {
  const firstPrediction = prediction?.predictions?.[0]
  if (!firstPrediction) {
    throw new Error('Cannot build save payload without a single-point prediction.')
  }

  return {
    label: (label || '').trim() || 'AeroTwin Simulation',
    status: 'completed',
    coordinates: [coordinates],
    predictions: [firstPrediction],
    model: prediction?.model || health?.model || {
      name: 'AeroTwinModel',
      inference_mode: 'real',
    },
    duration_ms: durationMs,
  }
}

export function getModelInfoVersions(health, prediction = null) {
  if (!health) {
    return {
      backendVersion: 'Unknown',
      modelVersion: 'Not available',
    }
  }

  const backendVersion =
    typeof health.version === 'string' && health.version.trim()
      ? health.version.trim()
      : 'Not reported by backend'

  const rawModelVersion = health.model?.version ?? prediction?.model?.version
  const modelVersion =
    typeof rawModelVersion === 'string' && rawModelVersion.trim()
      ? rawModelVersion.trim()
      : 'Not reported by backend'

  return {
    backendVersion,
    modelVersion,
  }
}
