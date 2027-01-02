import { memo } from 'react'
import {
  PLAYBACK_STEP_S,
  TIME_MAX_S,
  TIME_MIN_S,
  clampPlaybackTime,
  formatTimeSeconds,
  getPlaybackStatusView,
} from './playbackState.js'
import './TimePlaybackBar.css'

function TimePlaybackBarComponent({
  selectedTimeS,
  loadedTimeS = null,
  isPlaying = false,
  viewerStatus = 'loading',
  viewerError = '',
  canPredict = true,
  onTogglePlay,
  onChangeTime,
}) {
  const safeSelected = clampPlaybackTime(selectedTimeS)
  const sliderPct = ((safeSelected - TIME_MIN_S) / (TIME_MAX_S - TIME_MIN_S)) * 100
  const isLoading = viewerStatus === 'loading'
  const isError = viewerStatus === 'error'
  const statusView = getPlaybackStatusView({
    selectedTimeS: safeSelected,
    displayedTimeS: loadedTimeS,
    viewerStatus,
    viewerError,
  })
  const hasSeparateDisplayed =
    typeof loadedTimeS === 'number' &&
    Number.isFinite(loadedTimeS) &&
    loadedTimeS !== safeSelected
  const loadingText = hasSeparateDisplayed
    ? `Loading ${statusView.selectedLabel} · Displaying ${statusView.displayedLabel}`
    : `Loading ${statusView.selectedLabel}…`

  return (
    <div className="playback-bar" role="group" aria-label="Time-series playback control">
      <div className="playback-bar__row">
        <button
          type="button"
          className={`playback-bar__play${isPlaying ? ' playback-bar__play--active' : ''}`}
          aria-label={isPlaying ? 'Pause time series' : 'Play time series'}
          aria-pressed={isPlaying}
          onClick={onTogglePlay}
          disabled={(isError || !canPredict) && !isPlaying}
        >
          {isPlaying ? 'Pause' : 'Play'}
        </button>

        <span className="playback-bar__time" aria-hidden="true">
          t = {formatTimeSeconds(safeSelected)}
        </span>

        <div className="playback-bar__slider-row">
          <span className="playback-bar__bound" aria-hidden="true">
            {TIME_MIN_S} s
          </span>
          <input
            id="aerotwin-time-slider"
            type="range"
            className="playback-bar__slider"
            style={{ '--slider-pct': `${sliderPct}%` }}
            aria-label="Simulation time in seconds"
            aria-valuetext={`${safeSelected} seconds`}
            min={TIME_MIN_S}
            max={TIME_MAX_S}
            step={PLAYBACK_STEP_S}
            value={safeSelected}
            onChange={(event) => onChangeTime?.(clampPlaybackTime(event.target.value))}
          />
          <span className="playback-bar__bound" aria-hidden="true">
            {TIME_MAX_S} s
          </span>
        </div>
      </div>

      {isLoading && (
        <p
          className="playback-bar__status"
          role="status"
          aria-live={isPlaying ? 'off' : 'polite'}
        >
          {loadingText}
        </p>
      )}

      {isError && viewerError && (
        <p className="playback-bar__error" role="alert">
          {viewerError}
        </p>
      )}
    </div>
  )
}

export default memo(TimePlaybackBarComponent)
