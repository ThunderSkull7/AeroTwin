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

/**
 * Structured heatmap presentation area and colour-scale contract.
 * Keeps UI in a pending/unavailable state until validated units and bounds are confirmed.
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
      title="Temperature Heatmap & Scale"
      subtitle="Colour-scale foundation for validated thermal fields"
      status={badge.label}
      statusTone={badge.tone}
    >
      <dl className="metric-list">
        <MetricItem label="Temperature Range" value={rangeDisplay} />
        <MetricItem label="Unit" value={unitDisplay} />
        <MetricItem label="Colour Scale" value={scaleDisplay} />
      </dl>

      {hasValidatedRange ? (
        <div className="heatmap-scale-region" aria-label="Temperature colour scale">
          <div className="heatmap-scale-track heatmap-scale-track--ready" />
          <div className="heatmap-scale-bounds">
            <span>{minValue} {unit}</span>
            <span>{maxValue} {unit}</span>
          </div>
        </div>
      ) : (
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
