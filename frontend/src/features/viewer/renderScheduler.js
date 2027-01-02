/**
 * Pure, dependency-free on-demand rendering scheduler, visibility playback guard,
 * and bounded timestep cache helpers. Executed directly by Node unit tests.
 */

export const MAX_TIMESTEP_CACHE_ENTRIES = 16

/**
 * Create an on-demand animation frame scheduler that coalesces multiple
 * invalidations into one pending frame and halts cleanly when idle.
 */
export function createOnDemandScheduler({
  requestFrame,
  cancelFrame,
  renderFrame,
  isHidden = () => false,
  isPaused = () => false,
}) {
  let pendingId = null
  let inFrame = false
  let dirtyDuringFrame = false
  let disposed = false
  let frameCount = 0

  const scheduleNext = () => {
    if (disposed || pendingId !== null || isHidden() || isPaused()) return
    pendingId = requestFrame(() => {
      pendingId = null
      if (disposed || isHidden() || isPaused()) return

      inFrame = true
      dirtyDuringFrame = false
      let keepRendering = false
      try {
        frameCount += 1
        keepRendering = Boolean(renderFrame())
      } finally {
        inFrame = false
      }

      if ((keepRendering || dirtyDuringFrame) && !disposed && !isHidden() && !isPaused()) {
        dirtyDuringFrame = false
        scheduleNext()
      }
    })
  }

  return {
    requestRender() {
      if (disposed || isHidden() || isPaused()) return false
      if (inFrame) {
        dirtyDuringFrame = true
        return true
      }
      if (pendingId !== null) return false
      scheduleNext()
      return true
    },
    cancelPending() {
      if (pendingId !== null) {
        cancelFrame(pendingId)
        pendingId = null
      }
      dirtyDuringFrame = false
    },
    onVisibilityOrPauseChange({ renderIfActive = true } = {}) {
      if (disposed) return
      if (isHidden() || isPaused()) {
        if (pendingId !== null) {
          cancelFrame(pendingId)
          pendingId = null
        }
        dirtyDuringFrame = false
      } else if (renderIfActive) {
        scheduleNext()
      }
    },
    dispose() {
      disposed = true
      if (pendingId !== null) {
        cancelFrame(pendingId)
        pendingId = null
      }
      dirtyDuringFrame = false
    },
    isPending() {
      return pendingId !== null
    },
    getFrameCount() {
      return frameCount
    },
  }
}

/**
 * Track whether playback was paused by tab visibility so returning to the tab
 * resumes ONLY playback the user had not manually paused.
 */
export function createVisibilityPlaybackGuard() {
  let pausedByVisibility = false

  return {
    onHidden(isCurrentlyPlaying) {
      if (isCurrentlyPlaying) {
        pausedByVisibility = true
        return { action: 'pause' }
      }
      pausedByVisibility = false
      return { action: 'noop' }
    },
    onVisible(canResume) {
      const shouldResume = pausedByVisibility && Boolean(canResume)
      pausedByVisibility = false
      return { action: shouldResume ? 'resume' : 'noop' }
    },
    reset() {
      pausedByVisibility = false
    },
    wasPausedByVisibility() {
      return pausedByVisibility
    },
  }
}

/**
 * Store a value in a bounded Map cache (FIFO eviction when exceeding maxEntries).
 */
export function setBoundedCacheEntry(
  cache,
  key,
  value,
  maxEntries = MAX_TIMESTEP_CACHE_ENTRIES,
) {
  if (!(cache instanceof Map)) return
  if (cache.has(key)) {
    cache.delete(key)
  }
  cache.set(key, value)
  const cap = Number.isInteger(maxEntries) && maxEntries > 0 ? maxEntries : MAX_TIMESTEP_CACHE_ENTRIES
  while (cache.size > cap) {
    const oldestKey = cache.keys().next().value
    if (oldestKey === undefined) break
    cache.delete(oldestKey)
  }
}

/**
 * Determine whether a cached mesh temperature context must be invalidated.
 */
export function shouldInvalidateHeatmapCache(prevContext, nextContext) {
  return String(prevContext ?? '') !== String(nextContext ?? '')
}
