import { useState } from 'react'
import EmptyState from '../../components/EmptyState'
import MetricItem from '../../components/MetricItem'
import SectionPanel from '../../components/SectionPanel'
import './HeatmapPanel.css'

const HEATMAP_STATUS_BADGES = {
  unavailable: { label: 'Unavailable', tone: 'muted' },
  pending: { label: 'Pending', tone: 'neutral' },
  ready: { label: 'Ready', tone: 'success' },
  error: { label: 'Error', tone: 'error' },
}

const LEGEND_STEPS = [
  { id: 'step-1', label: 'Low', toneClass: 'legend-step--1' },
  { id: 'step-2', label: 'Mid-Low', toneClass: 'legend-step--2' },
  { id: 'step-3', label: 'Mid', toneClass: 'legend-step--3' },
  { id: 'step-4', label: 'Mid-High', toneClass: 'legend-step--4' },
  { id: 'step-5', label: 'High', toneClass: 'legend-step--5' },
]

/**
 * Reusable temperature legend and display controls.
 * Keeps range, unit, and colour mapping pending until confirmed by owners.
 *
 * @param {Object} props
 * @param {'unavailable'|'pending'|'ready'|'error'} [props.status='unavailable']
 * @param {string|null} [props.unit=null]
 * @param {number|null} [props.minValue=null]
 * @param {number|null} [props.maxValue=null]
 * @param {string|null} [props.scaleName=null]
 * @param {string} [props.statusMessage]
 */
export default function HeatmapPanel({
  status = 'unavailable',
  unit = null,
  minValue = null,
  maxValue = null,
  scaleName = null,
  statusMessage,
}) {
  const [legendView, setLegendView] = useState('stepped')
  const [showMetadata, setShowMetadata] = useState(true)

  const hasValidatedRange =
    status === 'ready' &&
    typeof unit === 'string' &&
    unit.length > 0 &&
    typeof minValue === 'number' &&
    Number.isFinite(minValue) &&
    typeof maxValue === 'number' &&
    Number.isFinite(maxValue)

  const badge = HEATMAP_STATUS_BADGES[status] || HEATMAP_STATUS_BADGES.unavailable
  const rangeDisplay = hasValidatedRange
    ? `${minValue} – ${maxValue} ${unit}`
    : 'Pending confirmation'
  const unitDisplay = unit || 'Pending confirmation'
  const scaleDisplay = scaleName || 'Pending selection'

  return (
    <SectionPanel
      id="legend"
      title="Temperature Legend & Controls"
      subtitle="Stepped legend and display controls"
      status={badge.label}
      statusTone={badge.tone}
    >
      <div className="heatmap-controls" role="group" aria-label="Legend display controls">
        <div className="heatmap-control-group">
          <button
            type="button"
            className={`heatmap-control-btn ${legendView === 'stepped' ? 'is-active' : ''}`}
            aria-pressed={legendView === 'stepped'}
            onClick={() => setLegendView('stepped')}
          >
            Stepped Legend
          </button>
          <button
            type="button"
            className={`heatmap-control-btn ${legendView === 'compact' ? 'is-active' : ''}`}
            aria-pressed={legendView === 'compact'}
            onClick={() => setLegendView('compact')}
          >
            Compact
          </button>
        </div>

        <button
          type="button"
          className={`heatmap-control-btn ${showMetadata ? 'is-active' : ''}`}
          aria-pressed={showMetadata}
          onClick={() => setShowMetadata((prev) => !prev)}
        >
          {showMetadata ? 'Hide Scale Info' : 'Show Scale Info'}
        </button>
      </div>

      {showMetadata && (
        <dl className="metric-list">
          <MetricItem label="Temperature Range" value={rangeDisplay} />
          <MetricItem label="Unit" value={unitDisplay} />
          <MetricItem label="Colour Scale" value={scaleDisplay} />
        </dl>
      )}

      {legendView === 'stepped' ? (
        <div className="heatmap-scale-region" aria-label="Temperature legend scale">
          <div className="heatmap-stepped-bar">
            {LEGEND_STEPS.map((step) => (
              <div
                key={step.id}
                className={`heatmap-step ${step.toneClass}`}
                title={`${step.label} (pending confirmation)`}
              />
            ))}
          </div>
          <div className="heatmap-scale-bounds">
            <span>{hasValidatedRange ? `${minValue} ${unit}` : 'Min: Pending'}</span>
            <span>{hasValidatedRange ? `${maxValue} ${unit}` : 'Max: Pending'}</span>
          </div>
        </div>
      ) : (
        <div className="heatmap-compact-box">
          <span>
            {hasValidatedRange
              ? `${minValue} – ${maxValue} ${unit}`
              : 'Legend scale: Pending confirmation'}
          </span>
        </div>
      )}

      {!hasValidatedRange && (
        <EmptyState
          title="Colour Scale Pending"
          description={
            statusMessage ||
            'Temperature units, physical bounds, and colour mapping are pending owner confirmation.'
          }
        />
      )}
    </SectionPanel>
  )
}
