import assert from 'node:assert/strict'
import test from 'node:test'
import {
  MAX_TIMESTEP_CACHE_ENTRIES,
  createOnDemandScheduler,
  createVisibilityPlaybackGuard,
  setBoundedCacheEntry,
  shouldInvalidateHeatmapCache,
} from './renderScheduler.js'

test('createOnDemandScheduler coalesces invalidations, continues while moving, and stops cleanly when idle', () => {
  let nextId = 1
  const queue = new Map()
  let keepMoving = false
  let reenterOnce = false

  const scheduler = createOnDemandScheduler({
    requestFrame: (cb) => {
      const id = nextId++
      queue.set(id, cb)
      return id
    },
    cancelFrame: (id) => queue.delete(id),
    renderFrame: () => {
      if (reenterOnce) {
        reenterOnce = false
        scheduler.requestRender()
      }
      return keepMoving
    },
  })

  // Multiple invalidations coalesce into one pending frame
  assert.equal(scheduler.requestRender(), true)
  assert.equal(scheduler.requestRender(), false)
  assert.equal(scheduler.requestRender(), false)
  assert.equal(queue.size, 1)

  // Flush one frame -> idle stops scheduling (0 pending)
  const flushOne = () => {
    const [id, cb] = queue.entries().next().value
    queue.delete(id)
    cb()
  }
  flushOne()
  assert.equal(scheduler.getFrameCount(), 1)
  assert.equal(queue.size, 0)

  // Damping active -> schedules next frame until settled
  keepMoving = true
  scheduler.requestRender()
  flushOne()
  assert.equal(queue.size, 1)
  keepMoving = false
  flushOne()
  assert.equal(queue.size, 0)
  assert.equal(scheduler.getFrameCount(), 3)

  // Invalidation inside renderFrame marks dirtyOnce without duplicate queues
  reenterOnce = true
  scheduler.requestRender()
  flushOne()
  assert.equal(queue.size, 1)
  flushOne()
  assert.equal(queue.size, 0)

  // Dispose cancels pending frames and blocks further requests
  scheduler.requestRender()
  assert.equal(queue.size, 1)
  scheduler.dispose()
  assert.equal(queue.size, 0)
  assert.equal(scheduler.requestRender(), false)
})

test('createOnDemandScheduler pauses while hidden or context-lost and resumes cleanly', () => {
  let hidden = false
  let paused = false
  let nextId = 1
  const queue = new Map()

  const scheduler = createOnDemandScheduler({
    requestFrame: (cb) => {
      const id = nextId++
      queue.set(id, cb)
      return id
    },
    cancelFrame: (id) => queue.delete(id),
    renderFrame: () => false,
    isHidden: () => hidden,
    isPaused: () => paused,
  })

  scheduler.requestRender()
  assert.equal(queue.size, 1)

  hidden = true
  scheduler.onVisibilityOrPauseChange({ renderIfActive: true })
  assert.equal(queue.size, 0)
  assert.equal(scheduler.requestRender(), false)

  hidden = false
  scheduler.onVisibilityOrPauseChange({ renderIfActive: true })
  assert.equal(queue.size, 1)

  paused = true
  scheduler.onVisibilityOrPauseChange({ renderIfActive: false })
  assert.equal(queue.size, 0)

  paused = false
  scheduler.onVisibilityOrPauseChange({ renderIfActive: true })
  assert.equal(queue.size, 1)
})

test('createVisibilityPlaybackGuard never resumes playback paused by the user', () => {
  const guard = createVisibilityPlaybackGuard()

  // User had paused -> hide/show must NOT auto-resume
  assert.deepEqual(guard.onHidden(false), { action: 'noop' })
  assert.deepEqual(guard.onVisible(true), { action: 'noop' })

  // User was playing -> hide pauses, show resumes once
  assert.deepEqual(guard.onHidden(true), { action: 'pause' })
  assert.deepEqual(guard.onVisible(true), { action: 'resume' })
  assert.deepEqual(guard.onVisible(true), { action: 'noop' })

  // Model unavailable on return -> does not resume
  assert.deepEqual(guard.onHidden(true), { action: 'pause' })
  assert.deepEqual(guard.onVisible(false), { action: 'noop' })
})

test('setBoundedCacheEntry caps cache size and shouldInvalidateHeatmapCache detects context shifts', () => {
  const cache = new Map()
  for (let i = 0; i < MAX_TIMESTEP_CACHE_ENTRIES + 4; i++) {
    setBoundedCacheEntry(cache, i, { val: i }, MAX_TIMESTEP_CACHE_ENTRIES)
  }
  assert.equal(cache.size, MAX_TIMESTEP_CACHE_ENTRIES)
  assert.equal(cache.has(0), false)
  assert.equal(cache.has(MAX_TIMESTEP_CACHE_ENTRIES + 3), true)

  assert.equal(shouldInvalidateHeatmapCache('a|0|v1|live|ready', 'a|0|v1|live|ready'), false)
  assert.equal(shouldInvalidateHeatmapCache('a|0|v1|live|ready', 'a|0|v2|live|ready'), true)
  assert.equal(shouldInvalidateHeatmapCache('a|0|v1|live|ready', 'b|0|v1|live|ready'), true)
})
