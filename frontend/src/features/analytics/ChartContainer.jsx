import EmptyState from '../../components/EmptyState'
import SectionPanel from '../../components/SectionPanel'
import StatusBadge from '../../components/StatusBadge'
import './Analytics.css'

export default function ChartContainer({
  id = 'analytics-chart',
  title,
  subtitle,
  xLabel,
  yLabel,
  unitText,
  isEmpty = false,
  waiting = false,
  loading = false,
  error = null,
  dataSourceLabel = null,
  pendingNote = null,
  omittedCount = 0,
  children,
}) {
  const statusBadge = error
    ? { label: 'Error', tone: 'error' }
    : loading
      ? { label: 'Loading', tone: 'neutral' }
      : waiting
        ? { label: 'Waiting', tone: 'muted' }
        : isEmpty
          ? { label: 'No data', tone: 'muted' }
          : { label: 'Ready', tone: 'success' }

  return (
    <SectionPanel
      id={id}
      title={title}
      subtitle={subtitle}
      status={statusBadge.label}
      statusTone={statusBadge.tone}
      className="chart-container-panel"
    >
      <div className="chart-meta-bar">
        {dataSourceLabel && (
          <StatusBadge label={dataSourceLabel} tone="muted" />
        )}
        {pendingNote && (
          <span className="chart-pending-note">{pendingNote}</span>
        )}
        {!pendingNote && unitText && (
          <span className="chart-unit-note">
            Axes: {xLabel} / {yLabel} ({unitText})
          </span>
        )}
      </div>

      {omittedCount > 0 && (
        <p className="chart-omitted-note">
          {omittedCount} invalid {omittedCount === 1 ? 'value' : 'values'} omitted
        </p>
      )}

      {error ? (
        <EmptyState
          title="Chart unavailable"
          description={error}
        />
      ) : loading ? (
        <EmptyState
          title="Loading temperature chart…"
          description="Preparing chart data and renderer."
        />
      ) : waiting ? (
        <EmptyState
          title="Waiting for prediction"
          description="Prediction data will appear once model output is available."
        />
      ) : isEmpty ? (
        <EmptyState
          title="No temperature data available"
          description="Provide valid finite coordinate and temperature samples to render the plot."
        />
      ) : (
        <div className="chart-plot-area">{children}</div>
      )}
    </SectionPanel>
  )
}
