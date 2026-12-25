import { TEMP_VALIDITY_LIMITS_K } from '../viewer/temperatureMapping.js'

/**
 * Compute min/max temperature (K) strictly from valid finite values
 * within the confirmed 200–2000 K validity limits.
 * Never returns default 300–1300 K bounds when no valid values exist.
 */
export function computeTemperatureRange(values, validityLimits = TEMP_VALIDITY_LIMITS_K) {
  if (!Array.isArray(values) || values.length === 0) {
    return {
      min: null,
      max: null,
      validCount: 0,
      invalidCount: 0,
      available: false,
    }
  }

  let min = Infinity
  let max = -Infinity
  let validCount = 0
  let invalidCount = 0

  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    if (
      typeof v === 'number' &&
      Number.isFinite(v) &&
      v >= validityLimits.min &&
      v <= validityLimits.max
    ) {
      validCount += 1
      if (v < min) min = v
      if (v > max) max = v
    } else {
      invalidCount += 1
    }
  }

  if (validCount === 0) {
    return {
      min: null,
      max: null,
      validCount: 0,
      invalidCount,
      available: false,
    }
  }

  return {
    min,
    max,
    validCount,
    invalidCount,
    available: true,
  }
}

/**
 * Gate 3D sensor markers behind explicit physical validation and geometry mapping.
 * Synthetic/mock sensor manifests remain in a clear pending state.
 */
export function getSensorMarkersState(manifest = null) {
  if (
    !manifest ||
    manifest.validated !== true ||
    manifest.mappingVerified !== true ||
    !Array.isArray(manifest.sensors) ||
    manifest.sensors.length === 0
  ) {
    const mockCount = Array.isArray(manifest?.sensors) ? manifest.sensors.length : 0
    return {
      status: 'pending',
      markers: [],
      count: 0,
      label: 'Pending validation',
      detail: mockCount
        ? `${mockCount} synthetic/mock probes exist in data/sensors/sensors_manifest.json; physical blade-to-sensor mapping is pending validation.`
        : 'No validated physical blade-to-sensor mapping confirmed yet (24 synthetic/mock probes exist in data/sensors/sensors_manifest.json).',
    }
  }

  const markers = manifest.sensors.filter(
    (s) =>
      s &&
      typeof s.sensor_id === 'string' &&
      typeof s.x_m === 'number' &&
      Number.isFinite(s.x_m) &&
      typeof s.y_m === 'number' &&
      Number.isFinite(s.y_m) &&
      typeof s.z_m === 'number' &&
      Number.isFinite(s.z_m),
  )

  if (markers.length === 0) {
    return {
      status: 'pending',
      markers: [],
      count: 0,
      label: 'Pending validation',
      detail: 'Sensor manifest contains no valid finite 3D coordinates.',
    }
  }

  return {
    status: 'ready',
    markers,
    count: markers.length,
    label: `${markers.length} validated`,
    detail: `Displaying ${markers.length} validated sensor markers.`,
  }
}
