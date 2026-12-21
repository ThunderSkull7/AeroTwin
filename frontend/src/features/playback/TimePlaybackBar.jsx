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
  dataSource = 'live',
  mockLookup = null,
  onDataSourceChange,
  onChangeTime,
}) {
  const safeSelected = clampPlaybackTime(selectedTimeS)
  const isMock = dataSource === 'mock'

  const effectiveStatus = isMock
    ? mockLookup?.status === 'ok'
      ? 'ready'
      : mockLookup?.status === 'invalid'
        ? 'invalid'
        : 'missing'
    : viewerStatus

  const effectiveDisplayedTimeS = isMock
    ? mockLookup?.status === 'ok'
      ? mockLookup.sample.t
      : null
    : displayedTimeS

  const effectiveError = isMock ? mockLookup?.reason || '' : viewerError

  const view = getPlaybackStatusView({
    selectedTimeS: safeSelected,
    displayedTimeS: effectiveDisplayedTimeS,
    viewerStatus: effectiveStatus,
    viewerError: effectiveError,
    dataSource,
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

        <div className="playback-bar__controls">
          {onDataSourceChange && (
            <div
              className="playback-bar__source-toggle"
              role="group"
              aria-label="Playback data source"
            >
              <button
                type="button"
                className={`playback-bar__source-btn${!isMock ? ' playback-bar__source-btn--active' : ''}`}
                aria-pressed={!isMock}
                onClick={() => onDataSourceChange('live')}
              >
                Live API
              </button>
              <button
                type="button"
                className={`playback-bar__source-btn${isMock ? ' playback-bar__source-btn--active' : ''}`}
                aria-pressed={isMock}
                onClick={() => onDataSourceChange('mock')}
              >
                Mock data
              </button>
            </div>
          )}
          <StatusBadge label={view.badgeLabel} tone={view.badgeTone} />
        </div>
      </div>

      {isMock && (
        <div className="playback-bar__mock-summary" role="note">
          <StatusBadge label={view.sourceLabel} tone="muted" />
          {mockLookup?.status === 'ok' ? (
            <>
              <span>
                Sample t = <strong>{mockLookup.sample.t} s</strong>
              </span>
              <span>
                Mock range:{' '}
                <strong>
                  {mockLookup.sample.minK.toFixed(1)}–{mockLookup.sample.maxK.toFixed(1)} K
                </strong>
              </span>
              <span>
                Mock probe:{' '}
                <strong>{mockLookup.sample.probeTempK.toFixed(1)} K</strong>
              </span>
            </>
          ) : (
            <span>{mockLookup?.reason || 'No exact mock sample available.'}</span>
          )}
        </div>
      )}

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
          Exact discrete 1 s steps ({TIME_MIN_S}–{TIME_MAX_S} s); no interpolation. Continuous/nearest-sample mode pending owner confirmation.
        </span>
      </div>
    </div>
  )
}
