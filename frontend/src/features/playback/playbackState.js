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
}) {
  const safeSelected = clampPlaybackTime(selectedTimeS)
  const hasDisplayed =
    typeof displayedTimeS === 'number' && Number.isFinite(displayedTimeS)
  const selectedLabel = formatTimeSeconds(safeSelected)
  const displayedLabel = hasDisplayed ? formatTimeSeconds(displayedTimeS) : 'None'

  if (viewerStatus === 'loading') {
    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Loading',
      badgeTone: 'neutral',
      isSynced: false,
      isPending: true,
      isFailed: false,
      detail: hasDisplayed
        ? `Requesting ${selectedLabel} (currently showing ${displayedLabel}).`
        : `Requesting temperature field for ${selectedLabel}.`,
    }
  }

  if (viewerStatus === 'error') {
    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Unavailable',
      badgeTone: 'error',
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
        isSynced: true,
        isPending: false,
        isFailed: false,
        detail: `Displaying prediction for ${displayedLabel}.`,
      }
    }

    return {
      selectedLabel,
      displayedLabel,
      badgeLabel: 'Out of sync',
      badgeTone: 'muted',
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
    isSynced: false,
    isPending: false,
    isFailed: false,
    detail: 'No prediction loaded yet.',
  }
}
