export const TIME_MIN_S = 0
export const TIME_MAX_S = 10
export const DEFAULT_TIME_S = 5
export const PLAYBACK_STEP_S = 1

export function clampPlaybackTime(value) {
  if (typeof value === 'boolean' || value === null || value === undefined || value === '') {
    return DEFAULT_TIME_S
  }
  const num = Number(value)
  if (!Number.isFinite(num)) {
    return DEFAULT_TIME_S
  }
  return Math.max(TIME_MIN_S, Math.min(TIME_MAX_S, num))
}

export function formatTimeSeconds(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return 'None'
  }
  return `${value} s`
}

export function getPlaybackStatusView({
  selectedTimeS,
  displayedTimeS = null,
  viewerStatus = 'loading',
  viewerError = '',
  dataSource = 'live',
}) {
  const safeSelected = clampPlaybackTime(selectedTimeS)
  const hasDisplayed =
    typeof displayedTimeS === 'number' && Number.isFinite(displayedTimeS)
  const selectedLabel = formatTimeSeconds(safeSelected)
  const displayedLabel = hasDisplayed ? formatTimeSeconds(displayedTimeS) : 'None'
  const sourceLabel =
    dataSource === 'mock' ? 'Mock data — not a PINN prediction' : null

  if (viewerStatus === 'loading') {
    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Loading',
      badgeTone: 'neutral',
      sourceLabel,
      isSynced: false,
      isPending: true,
      isFailed: false,
      detail: hasDisplayed
        ? `Requesting ${selectedLabel} (currently showing ${displayedLabel}).`
        : `Requesting temperature field for ${selectedLabel}.`,
    }
  }

  if (viewerStatus === 'missing') {
    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Missing sample',
      badgeTone: 'muted',
      sourceLabel,
      isSynced: false,
      isPending: false,
      isFailed: true,
      detail: viewerError || `No exact sample available for ${selectedLabel}.`,
    }
  }

  if (viewerStatus === 'invalid') {
    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Invalid sample',
      badgeTone: 'error',
      sourceLabel,
      isSynced: false,
      isPending: false,
      isFailed: true,
      detail: viewerError || `Sample data for ${selectedLabel} is invalid.`,
    }
  }

  if (viewerStatus === 'error') {
    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Unavailable',
      badgeTone: 'error',
      sourceLabel,
      isSynced: false,
      isPending: false,
      isFailed: true,
      detail: viewerError
        ? `Failed to load ${selectedLabel}: ${viewerError}`
        : `Prediction unavailable for ${selectedLabel}.`,
    }
  }

  if (viewerStatus === 'ready' && hasDisplayed) {
    if (displayedTimeS === safeSelected) {
      return {
        selectedLabel,
        displayedLabel,
        badgeLabel: 'Synced',
        badgeTone: 'success',
        sourceLabel,
        isSynced: true,
        isPending: false,
        isFailed: false,
        detail:
          dataSource === 'mock'
            ? `Displaying mock sample for ${displayedLabel} (not live PINN output).`
            : `Displaying prediction for ${displayedLabel}.`,
      }
    }

    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Out of sync',
      badgeTone: 'muted',
      sourceLabel,
      isSynced: false,
      isPending: false,
      isFailed: false,
      detail: `Selected ${selectedLabel}, but displaying ${displayedLabel}.`,
    }
  }

  return {
    selectedLabel,
    displayedLabel,
    badgeLabel: 'Unavailable',
    badgeTone: 'muted',
    sourceLabel,
    isSynced: false,
    isPending: false,
    isFailed: false,
    detail: 'No prediction loaded yet.',
  }
}

/**
 * Snap a numeric timestamp (s) to the nearest discrete 1 s playback step in [0, 10].
 */
export function snapTimeToPlaybackStep(value) {
  const num = Number(value)
  if (!Number.isFinite(num)) return DEFAULT_TIME_S
  const clamped = Math.max(TIME_MIN_S, Math.min(TIME_MAX_S, num))
  return Math.round(clamped / PLAYBACK_STEP_S) * PLAYBACK_STEP_S
}
