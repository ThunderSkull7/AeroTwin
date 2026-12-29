import EmptyState from '../../components/EmptyState'
import SectionPanel from '../../components/SectionPanel'
import StatusBadge from '../../components/StatusBadge'
import './Analytics.css'

export default function ChartContainer({
  id = 'analytics-chart',
  eyebrow = 'TIME SERIES',
  title,
  subtitle,
  isEmpty = false,
  waiting = false,
  loading = false,
  error = null,
  dataSourceLabel = null,
  pendingNote = null,
  omittedCount = 0,
  waitingTitle = 'No point query selected',
  waitingDescription = 'Run a point prediction or select a saved run below to plot its 0–10 s temperature curve.',
  headerReadout = null,
  children,
}) {
  const statusBadge = error
    ? { label: 'Error', tone: 'error' }
    : loading
      ? { label: 'Loading', tone: 'neutral' }
      : null

  const showMetaBar = Boolean(dataSourceLabel || pendingNote)

  return (
    <SectionPanel
      id={id}
      eyebrow={eyebrow}
      title={title}
      subtitle={subtitle}
      status={statusBadge ? statusBadge.label : null}
      statusTone={statusBadge ? statusBadge.tone : undefined}
      headerRight={
        !statusBadge && !waiting && !isEmpty && headerReadout ? (
          <span className="chart-header-readout">{headerReadout}</span>
        ) : null
      }
      className="chart-container-panel"
    >
      {showMetaBar && (
        <div className="chart-meta-bar">
          {dataSourceLabel && (
            <StatusBadge label={dataSourceLabel} tone="muted" />
          )}
          {pendingNote && (
            <span className="chart-pending-note">{pendingNote}</span>
          )}
        </div>
      )}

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
          title={waitingTitle}
          description={waitingDescription}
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
