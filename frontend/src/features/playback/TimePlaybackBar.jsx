import {
  PLAYBACK_STEP_S,
  TIME_MAX_S,
  TIME_MIN_S,
  clampPlaybackTime,
  formatTimeSeconds,
} from './playbackState.js'
import './TimePlaybackBar.css'

export default function TimePlaybackBar({
  selectedTimeS,
  viewerStatus = 'loading',
  viewerError = '',
  onChangeTime,
}) {
  const safeSelected = clampPlaybackTime(selectedTimeS)
  const isLoading = viewerStatus === 'loading'
  const isError = viewerStatus === 'error'

  return (
    <div className="playback-bar" aria-label="Time-series playback control">
      <div className="playback-bar__row">
        <label className="playback-bar__time" htmlFor="aerotwin-time-slider">
          t = {formatTimeSeconds(safeSelected)}
        </label>

        <div className="playback-bar__slider-row">
          <span className="playback-bar__bound">{TIME_MIN_S} s</span>
          <input
            id="aerotwin-time-slider"
            type="range"
            className="playback-bar__slider"
            min={TIME_MIN_S}
            max={TIME_MAX_S}
            step={PLAYBACK_STEP_S}
            value={safeSelected}
            aria-label="Simulation time in seconds"
            onChange={(event) => onChangeTime?.(clampPlaybackTime(event.target.value))}
          />
          <span className="playback-bar__bound">{TIME_MAX_S} s</span>
        </div>

        {isLoading && (
          <span className="playback-bar__status" role="status" aria-live="polite">
            Loading…
          </span>
        )}
      </div>

      {isError && viewerError && (
        <p className="playback-bar__error" role="alert">
          {viewerError}
        </p>
      )}
    </div>
  )
}
