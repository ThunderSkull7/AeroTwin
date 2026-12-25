/**
 * Frontend API adapter for AeroTwin health and prediction endpoints.
 * Keeps fetch, parsing, and API error handling outside ThreeViewport.jsx.
 */

export function getApiBaseUrl() {
  if (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_BASE_URL) {
    return import.meta.env.VITE_API_BASE_URL
  }
  return 'http://localhost:8000'
}

/**
 * Normalize a POST /api/v1/predict JSON response into validated temperatures.
 *
 * @param {unknown} data
 * @param {number} expectedCount
 * @param {{ requireRealModel?: boolean }} [options]
 */
export function normalizePredictionResponse(
  data,
  expectedCount,
  { requireRealModel = true } = {},
) {
  if (!data || typeof data !== 'object') {
    throw new Error('Malformed prediction response from backend.')
  }

  if (requireRealModel && data.is_mock) {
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
    const raw = item?.temperature_k
    if (typeof raw !== 'number' || !Number.isFinite(raw)) {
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
} = {}) {
  const response = await fetchImpl(`${baseUrl}/health`, { signal })
  if (!response.ok) {
    throw new Error('Backend health check failed.')
  }
  return response.json()
}

export async function requestPrediction({
  coordinates,
  allowMock = false,
  signal,
  baseUrl = getApiBaseUrl(),
  fetchImpl = globalThis.fetch,
}) {
  const response = await fetchImpl(`${baseUrl}/api/v1/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      coordinates,
      options: { allow_mock: allowMock },
    }),
  })

  let data = null
  try {
    data = await response.json()
  } catch {
    throw new Error('Backend returned invalid JSON.')
  }

  if (!response.ok) {
    throw new Error(data?.error?.message || 'Temperature prediction failed.')
  }

  return normalizePredictionResponse(data, coordinates.length, {
    requireRealModel: !allowMock,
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
