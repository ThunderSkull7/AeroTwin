import StatusBadge from '../../components/StatusBadge'
import {
  PLAYBACK_STEP_S,
  TIME_MAX_S,
  TIME_MIN_S,
  clampPlaybackTime,
  getPlaybackStatusView,
} from './playbackState.js'
import './TimePlaybackBar.css'

export default function TimePlaybackBar({
  selectedTimeS,
  displayedTimeS = null,
  viewerStatus = 'loading',
  viewerError = '',
  onChangeTime,
}) {
  const safeSelected = clampPlaybackTime(selectedTimeS)
  const view = getPlaybackStatusView({
    selectedTimeS: safeSelected,
    displayedTimeS,
    viewerStatus,
    viewerError,
  })

  return (
    <div className="playback-bar" aria-label="Time-series playback control">
      <div className="playback-bar__header">
        <div className="playback-bar__metrics">
          <label className="playback-bar__metric" htmlFor="aerotwin-time-slider">
            <span>Selected time:</span>
            <strong>{view.selectedLabel}</strong>
          </label>
          <span className="playback-bar__metric">
            <span>Displayed prediction:</span>
            <strong>{view.displayedLabel}</strong>
          </span>
        </div>
        <StatusBadge label={view.badgeLabel} tone={view.badgeTone} />
      </div>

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

      <div className="playback-bar__footer">
        <span
          className={`playback-bar__detail${view.isFailed ? ' playback-bar__detail--error' : ''}`}
          role="status"
          aria-live="polite"
        >
          {view.detail}
        </span>
        <span>
          Discrete 1 s steps ({TIME_MIN_S}–{TIME_MAX_S} s); continuous/nearest-sample mode pending owner confirmation.
        </span>
      </div>
    </div>
  )
}
