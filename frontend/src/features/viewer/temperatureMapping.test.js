import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildVertexColorBuffer,
  getLegendDisplayState,
  getViewerUnavailableMessage,
  validateTemperatureSamples,
} from './temperatureMapping.js'

test('validateTemperatureSamples handles empty, null, and undefined inputs', () => {
  for (const input of [[], null, undefined]) {
    const res = validateTemperatureSamples(input, 3)
    assert.equal(res.status, 'empty')
    assert.equal(res.valid, false)
    assert.equal(res.validCount, 0)
    assert.equal(res.min, null)
    assert.equal(res.max, null)
  }
})

test('validateTemperatureSamples rejects partial arrays with NaN, Infinity, null, or strings', () => {
  const input = [300, Number.NaN, 800, Number.POSITIVE_INFINITY, null, '500']
  const res = validateTemperatureSamples(input, 6)

  assert.equal(res.status, 'partial')
  assert.equal(res.valid, false)
  assert.equal(res.validCount, 2)
  assert.equal(res.invalidCount, 4)
  assert.equal(res.min, 300)
  assert.equal(res.max, 800)
  assert.throws(() => buildVertexColorBuffer(input, 6))
})

test('validateTemperatureSamples rejects all-invalid and malformed values (objects, booleans, numeric strings)', () => {
  const input = [{}, true, false, '400', Number.NEGATIVE_INFINITY]
  const res = validateTemperatureSamples(input, 5)

  assert.equal(res.status, 'invalid')
  assert.equal(res.valid, false)
  assert.equal(res.validCount, 0)
  assert.equal(res.invalidCount, 5)
  assert.equal(res.min, null)
  assert.equal(res.max, null)
})

test('validateTemperatureSamples detects shorter and longer length mismatches', () => {
  const shorter = validateTemperatureSamples([300, 400], 4)
  assert.equal(shorter.status, 'mismatch')
  assert.match(shorter.reason, /2.*4/)

  const longer = validateTemperatureSamples([300, 400, 500, 600, 700], 3)
  assert.equal(longer.status, 'mismatch')
  assert.match(longer.reason, /5.*3/)
})

test('validateTemperatureSamples computes legend min/max from valid values only', () => {
  const res = validateTemperatureSamples([450, 900, 620], 3)
  assert.equal(res.status, 'valid')
  assert.equal(res.valid, true)
  assert.equal(res.min, 450)
  assert.equal(res.max, 900)
})

test('authoritative range overrides computed range and flags out-of-range values', () => {
  const auth = { min: 300, max: 1300 }

  const inRange = validateTemperatureSamples([400, 900], 2, auth)
  assert.equal(inRange.status, 'valid')
  assert.equal(inRange.min, 300)
  assert.equal(inRange.max, 1300)
  assert.equal(inRange.outOfRangeCount, 0)

  const outOfRange = validateTemperatureSamples([250, 900], 2, auth)
  assert.equal(outOfRange.status, 'partial')
  assert.equal(outOfRange.outOfRangeCount, 1)
  assert.equal(outOfRange.min, 300)
  assert.equal(outOfRange.max, 1300)

  // Without authoritative range, 250 is valid (only non-finite/non-numeric are invalid)
  const noAuth = validateTemperatureSamples([250, 900], 2)
  assert.equal(noAuth.status, 'valid')
  assert.equal(noAuth.outOfRangeCount, 0)
})

test('validateTemperatureSamples and buildVertexColorBuffer are deterministic and do not mutate input', () => {
  const input = [350, 700, 1150]
  const snapshot = [...input]

  const a = buildVertexColorBuffer(input, 3, 300, 1300)
  const b = buildVertexColorBuffer(input, 3, 300, 1300)

  assert.deepEqual(input, snapshot)
  assert.deepEqual(a.colors, b.colors)
  assert.equal(a.min, b.min)
  assert.equal(a.max, b.max)
})

test('getViewerUnavailableMessage formats neutral-mesh fallback cleanly', () => {
  assert.equal(
    getViewerUnavailableMessage('No temperature prediction available yet.', true),
    'No temperature prediction available yet. Showing neutral blade mesh.',
  )
  assert.equal(
    getViewerUnavailableMessage('', false),
    'No temperature prediction available yet.',
  )
})

test('getLegendDisplayState returns explicit unavailable state when range is null', () => {
  const unavailable = getLegendDisplayState(null)
  assert.equal(unavailable.available, false)
  assert.equal(unavailable.label, 'Temperature range unavailable')
  assert.equal(unavailable.minText, null)
  assert.equal(unavailable.maxText, null)

  const valid = getLegendDisplayState({ min: 320.5, max: 980.25 })
  assert.equal(valid.available, true)
  assert.equal(valid.minText, 'Min: 320.5 K')
  assert.equal(valid.maxText, 'Max: 980.3 K')
})
