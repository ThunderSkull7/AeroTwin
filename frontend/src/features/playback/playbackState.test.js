import test from 'node:test'
import assert from 'node:assert/strict'
import {
  DEFAULT_TIME_S,
  TIME_MAX_S,
  TIME_MIN_S,
  clampPlaybackTime,
  formatTimeSeconds,
  getPlaybackStatusView,
} from './playbackState.js'

test('clampPlaybackTime enforces 0–10 s bounds and falls back safely', () => {
  assert.equal(clampPlaybackTime(-2), TIME_MIN_S)
  assert.equal(clampPlaybackTime(15), TIME_MAX_S)
  assert.equal(clampPlaybackTime(3), 3)
  assert.equal(clampPlaybackTime('7'), 7)
  assert.equal(clampPlaybackTime(NaN), DEFAULT_TIME_S)
  assert.equal(clampPlaybackTime(null), DEFAULT_TIME_S)
  assert.equal(clampPlaybackTime(true), DEFAULT_TIME_S)
  assert.equal(clampPlaybackTime(''), DEFAULT_TIME_S)
})

test('formatTimeSeconds appends s unit or returns None', () => {
  assert.equal(formatTimeSeconds(0), '0 s')
  assert.equal(formatTimeSeconds(5), '5 s')
  assert.equal(formatTimeSeconds(10), '10 s')
  assert.equal(formatTimeSeconds(null), 'None')
  assert.equal(formatTimeSeconds(undefined), 'None')
})

test('getPlaybackStatusView distinguishes selected vs displayed time while loading', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 8,
    displayedTimeS: 5,
    viewerStatus: 'loading',
  })
  assert.equal(view.selectedLabel, '8 s')
  assert.equal(view.displayedLabel, '5 s')
  assert.equal(view.badgeLabel, 'Loading')
  assert.equal(view.badgeTone, 'neutral')
  assert.equal(view.isPending, true)
  assert.equal(view.isSynced, false)
})

test('getPlaybackStatusView reports Synced when ready and timestamps match', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 5,
    displayedTimeS: 5,
    viewerStatus: 'ready',
  })
  assert.equal(view.badgeLabel, 'Synced')
  assert.equal(view.badgeTone, 'success')
  assert.equal(view.isSynced, true)
})

test('getPlaybackStatusView reports Out of sync when ready timestamp differs from selected', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 9,
    displayedTimeS: 5,
    viewerStatus: 'ready',
  })
  assert.equal(view.badgeLabel, 'Out of sync')
  assert.equal(view.badgeTone, 'muted')
  assert.equal(view.isSynced, false)
})

test('getPlaybackStatusView surfaces error state without claiming selected time is displayed', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 7,
    displayedTimeS: null,
    viewerStatus: 'error',
    viewerError: 'Network error',
  })
  assert.equal(view.selectedLabel, '7 s')
  assert.equal(view.displayedLabel, 'None')
  assert.equal(view.badgeLabel, 'Unavailable')
  assert.equal(view.badgeTone, 'error')
  assert.equal(view.isFailed, true)
  assert.match(view.detail, /Network error/)
})
