---
version: alpha
name: AeroTwin Charcoal & Warm Sand
description: Dark matte charcoal page background with Warm Sand (#D8CBB3) cards, crisp black card typography, and a dark 3D viewport for the AeroTwin 3D Turbine Blade Thermal Digital Twin dashboard.
---

## Overview

AeroTwin uses a Charcoal & Warm Sand aesthetic: a dark matte charcoal (`#141413`) page shell paired with Warm Sand (`#D8CBB3`) cards and crisp black (`#111110` / `#1E1E1C`) typography. The 3D Three.js viewport remains dark (`#141413`) inside its Warm Sand card so thermal heatmaps render accurately without glare.

## Colors

Matte charcoal frames the header, footer, and 3D viewport, while Warm Sand cards and lighter sand inputs (`#E3D9C6`) maximize legibility. Green is reserved strictly for the live connected status indicator when the backend is actively online.

```yaml
colors:
  primary: "#1E1E1C"
  on-primary: "#D8CBB3"
  primary-hover: "#2E2D29"
  secondary: "#3D3A34"
  neutral:
    page: "#141413"
    chassis: "#D8CBB3"
    elevated: "#E3D9C6"
    viewport: "#141413"
    border-subtle: "#2E2D29"
    border-strong: "#1E1E1C"
    divider: "#BDB09A"
    text-primary: "#111110"
    text-secondary: "#3D3A34"
    text-muted: "#A89F8D"
  semantic:
    live-bg: "rgba(21, 128, 61, 0.14)"
    live-text: "#166534"
    error-bg: "#FDE8E8"
    error-text: "#991B1B"
    warning-bg: "#EFE2C2"
    warning-text: "#78350F"
  plot:
    bg: "transparent"
    grid: "rgba(30, 30, 28, 0.15)"
    axis: "#1E1E1C"
```

## Typography

UI text uses `Inter, system-ui, -apple-system, sans-serif`, while all numerical readouts, coordinates, temperatures, and `0–10 s` timestamps use `JetBrains Mono, ui-monospace, SFMono-Regular, monospace` with tabular numerals.

```yaml
typography:
  headline-display:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 32px
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: -0.02em
  headline-md:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 1.3
  kpi-value:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 24px
    fontWeight: 700
    lineHeight: 1.2
  body-md:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 1.5
  body-sm:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.45
  label-kicker:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 11px
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: 0.08em
  label-md:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 1.3
  mono-data:
    fontFamily: "JetBrains Mono, ui-monospace, SFMono-Regular, monospace"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 1.4
    fontFeature: '"tnum" 1'
```

## Layout & Spacing

A centered fluid desktop container (`max-width: 1440px`) follows an `8px` base rhythm and collapses cleanly to a single column at `<= 900px` without horizontal overflow.

```yaml
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  card-padding: 20px
  grid-gap: 16px
  section-gap: 20px
  kpi-padding-y: 16px
  kpi-padding-x: 20px
```

## Elevation & Depth

Depth is communicated via clean tonal contrast (`#141413` matte charcoal page → `#D8CBB3` Warm Sand card → `#E3D9C6` lighter sand input) and crisp `1px` charcoal borders (`#1E1E1C`), without decorative shadows or green outlines.

## Shapes

Straightforward rectangles and modest corner radii separate nested controls, viewport frames, cards, and status pills.

```yaml
rounded:
  sm: 6px
  md: 10px
  lg: 12px
  full: 9999px
```

## Motion & Micro-interaction

Transitions are restrained and immediate, respecting `prefers-reduced-motion` with zero decorative looping.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

Copy uses a precise, calm, scientific tone. Use sentence case for headings and buttons, and reserve uppercase tracked kickers for section micro-labels. Always label data honestly—distinguishing `Live PINN`, `Default Range / Placeholder`, and `Numerical Reference`—and separate numbers from units with a space (`300 K`, `0.00 s`).

## Components

```yaml
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.sm}"
    padding: 10px
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
  button-secondary:
    backgroundColor: "{colors.neutral.elevated}"
    textColor: "{colors.primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.sm}"
    padding: 8px
  card-default:
    backgroundColor: "{colors.neutral.chassis}"
    rounded: "{rounded.lg}"
    padding: "{spacing.card-padding}"
  badge-error:
    backgroundColor: "{colors.semantic.error-bg}"
    textColor: "{colors.semantic.error-text}"
    rounded: "{rounded.full}"
  badge-warning:
    backgroundColor: "{colors.semantic.warning-bg}"
    textColor: "{colors.semantic.warning-text}"
    rounded: "{rounded.full}"
  badge-live:
    backgroundColor: "{colors.semantic.live-bg}"
    textColor: "{colors.semantic.live-text}"
    rounded: "{rounded.full}"
```

## Do's and Don'ts

- **Do** keep the 3D Three.js viewport dark (`#141413`) inside its Warm Sand card so thermal heatmaps remain sharp and glare-free.
- **Don't** use green borders, green kickers, or green button accents—reserve green strictly for the live connected status indicator when the backend is online.
- **Don't** use monospace fonts for plain English labels or titles—reserve monospace for numerical readouts, coordinates, and timestamps.
