import assert from 'node:assert/strict'
import test from 'node:test'
import {
  __resetPlotlyLoaderForTests,
  isWithinViewportMargin,
  loadPlotly,
} from './plotlyLoader.js'

test('loadPlotly shares singleton import promise and clears failed promise to allow recovery', async () => {
  __resetPlotlyLoaderForTests()
  let calls = 0

  // Simultaneous callers share one import
  const fake = { react() {} }
  const p1 = loadPlotly(async () => {
    calls += 1
    return { default: fake }
  })
  const p2 = loadPlotly(async () => {
    calls += 1
    return { default: fake }
  })
  const [r1, r2] = await Promise.all([p1, p2])
  assert.equal(r1, fake)
  assert.equal(r2, fake)
  assert.equal(calls, 1)

  // Cached return does not invoke importer again
  const r3 = await loadPlotly(async () => {
    calls += 1
    return { default: {} }
  })
  assert.equal(r3, fake)
  assert.equal(calls, 1)

  // Failure clears inflight cache so later recovery succeeds
  __resetPlotlyLoaderForTests()
  await assert.rejects(
    loadPlotly(async () => {
      throw new Error('network error')
    }),
    /network error/,
  )
  const recovered = await loadPlotly(async () => ({ default: fake }))
  assert.equal(recovered, fake)
})

test('isWithinViewportMargin detects visible and approaching elements accurately', () => {
  assert.equal(isWithinViewportMargin({ top: 400, bottom: 700 }, 768, 120), true)
  assert.equal(isWithinViewportMargin({ top: 880, bottom: 1100 }, 768, 120), true)
  assert.equal(isWithinViewportMargin({ top: 920, bottom: 1200 }, 768, 120), false)
  assert.equal(isWithinViewportMargin({ top: -400, bottom: -150 }, 768, 120), false)
  assert.equal(isWithinViewportMargin(null, 768, 120), false)
})
