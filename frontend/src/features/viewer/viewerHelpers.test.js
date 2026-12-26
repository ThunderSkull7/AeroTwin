import test from 'node:test'
import assert from 'node:assert/strict'
import {
  computeCameraFraming,
  computeColorScaleBounds,
  toSceneProbePosition,
} from './viewerHelpers.js'

test('computeColorScaleBounds handles auto, uniform-range epsilon guard, fallback, and fixed modes', () => {
  assert.deepEqual(
    computeColorScaleBounds('auto', { min: 777.7, max: 967.2 }),
    { min: 777.7, max: 967.2, mode: 'auto', isAuto: true },
  )

  const uniform = computeColorScaleBounds('auto', { min: 800, max: 800 })
  assert.equal(uniform.isAuto, true)
  assert.ok(uniform.max > uniform.min)
  assert.equal(uniform.min, 799.5)
  assert.equal(uniform.max, 800.5)

  assert.deepEqual(computeColorScaleBounds('auto', null), {
    min: 300,
    max: 1300,
    mode: 'auto',
    isAuto: true,
  })

  assert.deepEqual(
    computeColorScaleBounds('fixed', { min: 777.7, max: 967.2 }),
    { min: 300, max: 1300, mode: 'fixed', isAuto: false },
  )
})

test('computeCameraFraming computes tighter distance and proportional zoom limits', () => {
  const framing = computeCameraFraming({
    sizeX: 0.068,
    sizeY: 0.039,
    sizeZ: 0.02,
    fovDeg: 45,
    aspect: 1.6,
    fillFraction: 0.55,
  })

  const tighter = computeCameraFraming({
    sizeX: 0.068,
    sizeY: 0.039,
    sizeZ: 0.02,
    fovDeg: 45,
    aspect: 1.6,
    fillFraction: 0.62,
  })
  assert.ok(framing.distance > tighter.distance)

  assert.equal(framing.position.length, 3)
  assert.deepEqual(framing.target, [0, 0, 0])
  assert.ok(framing.radius > 0.03 && framing.radius < 0.05)
  assert.ok(framing.distance > framing.radius * 2)
  assert.ok(framing.minDistance < framing.distance)
  assert.ok(framing.maxDistance > framing.distance)
  assert.ok(framing.near > 0 && framing.far > framing.maxDistance)

  // Narrower aspect ratio should pull camera further back to keep blade framed
  const narrow = computeCameraFraming({
    sizeX: 0.068,
    sizeY: 0.039,
    sizeZ: 0.02,
    fovDeg: 45,
    aspect: 0.6,
    fillFraction: 0.62,
  })
  assert.ok(narrow.distance > framing.distance)
})

test('toSceneProbePosition applies exact mesh centering translation and guards invalid input', () => {
  const center = { x: -0.0330229, y: 0.0185014, z: 0.01 }
  const probe = { x: -0.0330225, y: 0.0185015, z: 0.01 }
  const pos = toSceneProbePosition(probe, center)
  assert.equal(pos.length, 3)
  assert.ok(Math.abs(pos[0] - 0.0000004) < 1e-10)
  assert.ok(Math.abs(pos[1] - 0.0000001) < 1e-10)
  assert.equal(pos[2], 0)

  assert.equal(toSceneProbePosition(null, center), null)
  assert.equal(toSceneProbePosition(probe, null), null)
  assert.equal(toSceneProbePosition({ x: NaN, y: 0, z: 0 }, center), null)
})
