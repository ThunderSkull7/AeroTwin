# AeroTwin --- Frontend & 3D UI Implementation Plan

**Owner:** Shahab\
**Branch:** `shahab`\
**Project:** AeroTwin --- Physics-Informed Neural Networks (PINNs) for a
3D Turbine Blade Thermal Digital Twin\
**Planning period:** 4 weeks / 28 execution days\
**Primary ownership:** React dashboard architecture, Three.js / Plotly
visualisation, 3D turbine-blade viewer, temperature heatmaps, colour
legends, analytic charts, 0--10 second playback UI, frontend--backend
integration support, presentation slides and demo videos.

------------------------------------------------------------------------

## 1. Scope and working rules

This plan expands only Shahab's assigned work from the *AeroTwin ---
Overall Work Distribution* document. The source identifies **React**,
**Three.js**, and **Plotly** for the dashboard and visualisation. It
does not specify framework versions, a build tool, a CSS framework, a
state-management library, or a UI component library. Therefore:

-   Use the repository's already-selected frontend stack and
    conventions; do not introduce a new framework or major dependency
    without team agreement.
-   Use **React** for the dashboard and reusable UI components.
-   Use **Three.js** for the turbine-blade scene, camera, lighting,
    orbit controls, mesh rendering, vertex-colour heatmap, and 3D
    interaction.
-   Use **Plotly** for analytic and time-series charts.
-   Coordinate with **Samarth** for the validated blade mesh, coordinate
    system, geometry constraints, units, and synthetic/reference data.
-   Coordinate with **Sai Ram** for the API contract, prediction payload
    shape, loading/error behaviour, and time-series integration.
-   Coordinate with **Shafi** for PINN output meaning, temperature
    values, model status, and interpretation of prediction results. Shahab
    supports Shafi through planning and debugging; Shafi owns, authors,
    and commits PINN implementation changes.
-   The team project scope includes both the **3D transient heat
    conduction equation** and **Navier--Stokes with heat-transfer
    equations**, over the agreed simulation window. This scope update is
    based on Shahab's clarification for this revised plan. Frontend work
    visualizes only fields and metrics supplied and validated by the model
    and API owners; do not invent additional output fields or controls.
-   Thermal-stress modelling remains out of scope unless separately
    approved by the mentor.

### Daily GitHub routine

1.  Start from the latest agreed `main` and update the local `shahab`
    branch without overwriting local work.
2.  Work only on the `shahab` branch for Shahab-owned frontend changes.
3.  Run the relevant frontend checks and inspect the UI before
    committing.
4.  Each of the four team members makes **one meaningful commit per day
    on their own branch**. This gives the team four meaningful commits per
    day and **112 commits across 28 execution days**. Shahab makes one
    frontend-owned commit per day; Shafi authors and commits Shafi's PINN
    changes. Do not create empty, duplicate, or artificially fragmented
    commits to reach the target.
5.  Push the branch regularly and open/update a pull request when the
    team workflow calls for review. Do not merge to `main` without the
    agreed review/approval.
6.  Record blockers, API assumptions, visual limitations, and test
    evidence in the project notes.

> **Commit-message convention:** use concise imperative messages with a
> clear area prefix, for example `feat(3d): add turbine blade scene`.
> The four-commit daily target is team-wide: one meaningful commit from
> each member on that member's own branch. Shahab is responsible for
> Shahab's frontend commit, not for producing four commits personally.

------------------------------------------------------------------------

# Week 1 --- Mathematical Foundation & 3D Scaffolding

**Days 1--7 · 05--11 December 2026**

**Week 1 frontend exit milestone:** A working React dashboard shell with
navigation and reusable UI structure, a Three.js scene with
camera/lighting/orbit controls, a sample turbine-blade mesh loaded into
the canvas, and a model-information panel with a placeholder temperature
display. The application must start cleanly from a fresh run.

## Week 1, Day 1 --- Requirements inspection and React project scaffold

### Task

Inspect the dashboard requirements and scaffold the React application
and initial layout.

### Detailed work

-   Read the project repository structure, existing setup instructions,
    and team branch conventions before changing files.
-   Identify the frontend entry point, current routing/layout approach
    (if already present), styling approach, and available scripts.
-   Translate the assigned dashboard requirements into a short frontend
    checklist:
    -   dashboard shell and navigation;
    -   3D turbine-blade viewing area;
    -   model-information panel;
    -   temperature display and legend area;
    -   analytic chart area;
    -   later 0--10 second playback controls.
-   Scaffold or complete the React application using the repository's
    agreed setup. Avoid replacing an existing working setup.
-   Create a clean initial page layout with a header, navigation/sidebar
    if appropriate, main visualisation region, and supporting
    information region.
-   Ensure the layout has sensible desktop dimensions and does not
    overflow at narrower viewport widths.
-   Confirm the application starts locally and document the exact
    command used.

### Deliverable / verification

-   React application starts successfully.
-   Initial dashboard layout renders without console errors.
-   Main UI regions are identifiable, even if they contain placeholders.

### Primary commit message

`feat(frontend): scaffold AeroTwin React dashboard`

------------------------------------------------------------------------

## Week 1, Day 2 --- Dashboard layout, navigation and reusable components

### Task

Build the dashboard layout, navigation, and reusable UI components.

### Detailed work

-   Implement the main dashboard shell based on the Day 1 layout.
-   Add clear navigation or section links for the 3D viewer, model
    information, and analytics areas. Keep navigation proportionate to
    the actual project scope.
-   Create reusable React components for repeated UI elements, such as:
    -   page/header section;
    -   panel or card container;
    -   section heading;
    -   status indicator;
    -   metric/value display;
    -   placeholder/empty state.
-   Establish consistent spacing, typography, borders, and visual
    hierarchy using the project's existing styling method.
-   Make the layout usable at desktop and laptop widths; add a basic
    narrow-screen arrangement.
-   Keep the visual language appropriate for a technical thermal
    digital-twin dashboard: readable, restrained, and data-focused.

### Deliverable / verification

-   Navigation and layout work.
-   Reusable components are used instead of duplicating the same markup.
-   No major horizontal overflow at common laptop widths.

### Primary commit message

`feat(ui): build dashboard layout and reusable components`

------------------------------------------------------------------------

## Week 1, Day 3 --- Three.js scene, camera, lighting and orbit controls

### Task

Set up the Three.js scene, camera, lighting, and orbit controls.

### Detailed work

-   Create a dedicated React component or module responsible for the
    Three.js viewport. Keep scene setup separate from unrelated
    dashboard UI.
-   Initialise the Three.js scene, renderer, perspective camera, and
    rendering loop.
-   Add suitable ambient and directional lighting so the blade geometry
    can be inspected clearly.
-   Add orbit controls so the user can rotate, zoom, and inspect the
    model.
-   Set sensible initial camera position, target, zoom limits, and
    viewport sizing.
-   Handle component mount/unmount correctly:
    -   attach the renderer to the intended container;
    -   resize the renderer when the container changes size;
    -   cancel the animation loop and dispose of resources when the
        component is removed.
-   Add a clear loading or placeholder state before geometry is
    available.
-   Confirm that the scene remains stable after resizing and navigating
    away from/reopening the view.

### Deliverable / verification

-   A stable Three.js viewport is visible inside the React dashboard.
-   Camera movement, zoom, and resizing work.
-   No accumulating render loops or obvious WebGL/resource leaks after
    remounting.

### Primary commit message

`feat(3d): initialize Three.js scene and orbit controls`

------------------------------------------------------------------------

## Week 1, Day 4 --- Load and display the sample turbine-blade mesh

### Task

Load the sample turbine-blade mesh into the Three.js canvas.

### Detailed work

-   Coordinate with Samarth to obtain the current sample mesh and
    confirm its file format, units, dimensions, and coordinate
    orientation.
-   Inspect the supplied asset before rendering it. Do not silently
    change its geometry or coordinate system.
-   Implement loading using the loader appropriate to the actual mesh
    format already selected by the team.
-   Display a loading state while the mesh is being fetched and a useful
    error state if loading fails.
-   Add the mesh to the scene with a neutral material and suitable
    lighting.
-   Compute or inspect the model bounds and place the camera target so
    the entire blade is visible.
-   Preserve the mesh's geometry and document any display-only
    transformations (such as centring or scale adjustment) if required.
-   Check the result from multiple orbit angles.

### Deliverable / verification

-   The supplied turbine-blade mesh is visible in the 3D viewer.
-   The blade is framed correctly and can be inspected from different
    angles.
-   Mesh source, format, and any display transformations are recorded.

### Primary commit message

`feat(3d): load sample turbine blade mesh`

------------------------------------------------------------------------

## Week 1, Day 5 --- Improve mesh presentation and responsive viewer

### Task

Improve the 3D mesh display, camera controls, and responsive layout.

### Detailed work

-   Refine the blade material, lighting, background, and visual contrast
    so the geometry is easy to understand.
-   Tune orbit-control limits and camera framing to prevent the model
    from becoming difficult to recover or inspect.
-   Add a reset-camera action if it fits the current UI.
-   Ensure the Three.js canvas follows its container dimensions instead
    of relying on a fixed screen size.
-   Check the viewer on laptop and narrower viewport sizes.
-   Keep the 3D viewport visually dominant without hiding model
    information or other required dashboard regions.
-   Test the viewer with the actual sample mesh and a missing/invalid
    mesh path.

### Deliverable / verification

-   The turbine blade is clearly visible and easy to inspect.
-   Viewer resizing works without stretching or clipping the scene.
-   Camera reset and error/empty states behave predictably if
    implemented.

### Primary commit message

`improve(3d): refine blade rendering and responsive viewer`

------------------------------------------------------------------------

## Week 1, Day 6 --- Model-information panel and placeholder temperature display

### Task

Build the model-information panel and placeholder temperature display.

### Detailed work

-   Create a dedicated model-information panel alongside or below the 3D
    viewer.
-   Show only verified information supplied by the team, such as model
    name, simulation time, prediction status, and available run
    metadata.
-   Add a clearly labelled placeholder temperature value or state. Make
    it obvious that this is placeholder/mock data and not a real PINN
    prediction.
-   Prepare a dedicated UI region for the temperature range and colour
    legend that will be implemented in Week 2.
-   Define predictable component props for later integration with
    backend/model data.
-   Add empty, loading, and unavailable states so the panel does not
    look broken when no prediction exists.
-   Check that long labels and values do not break the panel layout.

### Deliverable / verification

-   Model-information panel renders consistently.
-   Placeholder values are clearly identified as placeholders.
-   UI structure can accept real prediction values later without a
    layout rewrite.

### Primary commit message

`feat(ui): add model information and placeholder temperature panel`

------------------------------------------------------------------------

## Week 1, Day 7 --- Frontend review, fresh-start test and screenshots

### Task

Test the application from a fresh start, fix Week 1 issues, and capture
progress screenshots.

### Detailed work

-   Pull or merge the latest approved team changes into the working
    branch using the team's agreed Git workflow.
-   Start the frontend from a clean terminal/session using the
    documented setup steps.
-   Verify dashboard rendering, navigation, Three.js initialisation,
    mesh loading, orbit controls, and responsive sizing.
-   Check browser console and terminal output for errors and warnings.
-   Fix issues that block the Week 1 milestone; record non-blocking
    limitations separately.
-   Capture clear screenshots of the dashboard shell and 3D blade viewer
    for the team's progress record.
-   Review the Week 1 frontend result with Sai Ram and Samarth. Confirm
    the API integration assumptions and mesh details that will affect
    Week 2.
-   Update frontend setup notes and list the next week's dependencies.

### Deliverable / verification

-   Fresh-start test passes.
-   Week 1 screenshots are saved in the agreed project location.
-   React/Three.js blade viewer milestone is demonstrable.
-   Known limitations and integration dependencies are documented.

### Primary commit message

`test(frontend): verify Week 1 dashboard and document progress`

------------------------------------------------------------------------

# Week 2 --- PINN Physics, Loss Functions & Collocation

**Days 8--14 · 12--18 December 2026**

**Week 2 frontend exit milestone:** The 3D blade can display temperature
values as a heatmap, the temperature colour legend and display controls
are implemented, basic charts and model status are visible, and the UI
can consume the agreed prediction format. Missing or invalid values must
be handled cleanly.

## Week 2, Day 8 --- Temperature heatmap layout and colour-scale design

### Task

Design the temperature heatmap layout and colour scale.

### Detailed work

-   Review the prediction output and temperature units with Shafi and
    Samarth before choosing display ranges.
-   Define the heatmap presentation area around the existing 3D blade
    viewer.
-   Design a sequential colour scale that communicates low-to-high
    temperature clearly and remains distinguishable across the full
    range.
-   Define the legend structure, including minimum, maximum, unit, and
    intermediate labels where the data supports them.
-   Decide how the UI should behave when the temperature range is not
    yet known or the prediction contains no valid values.
-   Keep the colour scale and legend as reusable components so they can
    be shared by the 3D viewer and any related chart.
-   Do not imply that a colour range is physically calibrated until the
    team confirms the units and range.

### Deliverable / verification

-   Heatmap layout and legend design are implemented or ready for direct
    implementation.
-   Temperature units and range assumptions are confirmed or visibly
    marked as pending.
-   The UI does not present placeholder values as model output.

### Primary commit message

`feat(heatmap): design temperature heatmap and colour scale`

------------------------------------------------------------------------

## Week 2, Day 9 --- Colour legend and temperature display controls

### Task

Implement the colour legend and temperature display controls.

### Detailed work

-   Build a reusable temperature legend component with a gradient or
    stepped scale.
-   Display the verified temperature unit and range.
-   Add the display controls agreed by the team, such as showing/hiding
    the legend or switching between available display states.
-   Ensure the legend remains readable at different panel widths.
-   Add clear labels and avoid relying on colour alone to communicate
    numerical values.
-   Prepare the controls to receive the current prediction range through
    component props.
-   Test the component with representative low, high, and missing-range
    cases.

### Deliverable / verification

-   Legend renders correctly and updates from its input values.
-   Temperature controls work and do not interfere with orbit controls.
-   Missing or incomplete range data is handled safely.

### Primary commit message

`feat(heatmap): implement temperature legend and display controls`

------------------------------------------------------------------------

## Week 2, Day 10 --- Map temperature scalars to 3D mesh vertex colours

### Task

Map sample temperature scalars to the 3D mesh vertex colours.

### Detailed work

-   Confirm with Shafi/Sai Ram the exact relationship between prediction
    coordinates and temperature values.
-   Confirm with Samarth how the mesh vertices or surface points
    correspond to the coordinate system and collocation/prediction
    points.
-   Implement a data-mapping layer that converts valid temperature
    values into normalised values for the agreed colour scale.
-   Apply colours to the mesh using the appropriate Three.js geometry
    colour attributes or a team-approved mapping approach.
-   Keep the mapping logic separate from the React panel and Three.js
    scene initialisation.
-   Ensure the mesh geometry supports the chosen colour strategy; do not
    assume vertex ordering matches prediction ordering without
    verification.
-   Add a safe fallback for absent, non-finite, or mismatched
    temperature arrays.
-   Test using sample data with known low/high values and inspect the
    colour distribution visually.

### Deliverable / verification

-   Sample temperature data produces a visible 3D heatmap on the blade.
-   Colour mapping is deterministic for the same input.
-   Invalid or mismatched values do not crash the viewer.

### Primary commit message

`feat(3d): map temperature predictions to blade vertex colours`

------------------------------------------------------------------------

## Week 2, Day 11 --- Basic temperature chart and model-status display

### Task

Implement a basic temperature chart and model-status display.

### Detailed work

-   Use Plotly for the first analytic chart, following the repository's
    existing integration pattern.
-   Confirm the chart's x/y meaning and units with the model/backend
    owners before labelling axes.
-   Build a reusable chart container with title, axis labels, unit
    display, and a no-data state.
-   Add a model-status display that distinguishes states such as
    waiting, loading, prediction available, and error.
-   Keep status wording understandable to a non-specialist reviewer.
-   Ensure the chart and status panel adapt to the dashboard layout and
    do not compete with the 3D viewer.
-   Test with sample data and an empty dataset.

### Deliverable / verification

-   Basic Plotly chart renders with correctly labelled axes and units.
-   Model status changes based on supplied state.
-   Empty data does not produce a misleading chart.

### Primary commit message

`feat(charts): add temperature chart and model status panel`

------------------------------------------------------------------------

## Week 2, Day 12 --- Robust handling of missing and invalid temperature values

### Task

Handle missing or invalid temperature values cleanly in the 3D view.

### Detailed work

-   Define how the frontend should handle null, undefined, NaN,
    infinite, out-of-range, and incomplete temperature values.
-   Coordinate with Sai Ram on the API's error and validation response
    shape.
-   Ensure invalid values are not converted into misleading heatmap
    colours.
-   Display an understandable warning or unavailable state when the
    prediction cannot be visualised.
-   Preserve the last valid view only if that behaviour is explicitly
    clear to the user; otherwise show the current result as unavailable.
-   Check that the legend range is calculated from valid values only,
    unless the backend supplies an authoritative range.
-   Add tests for empty arrays, partial arrays, malformed values, and
    mismatched mesh/prediction lengths.

### Deliverable / verification

-   Invalid values do not crash the dashboard or silently appear as
    valid temperatures.
-   Error and unavailable states are understandable.
-   Heatmap and legend remain consistent with valid input data.

### Primary commit message

`fix(heatmap): handle missing and invalid temperature values`

------------------------------------------------------------------------

## Week 2, Day 13 --- Integrate backend sample-prediction format with React

### Task

Integrate the agreed backend sample-prediction format with the React UI.

### Detailed work

-   Obtain the current API contract and sample response from Sai Ram.
-   Confirm request parameters, response fields, coordinate
    representation, temperature units, timestamp format, and error
    shape.
-   Implement or update the frontend data adapter so API response fields
    are converted into the internal format expected by the heatmap and
    chart components.
-   Keep API-specific parsing out of the 3D rendering component.
-   Connect the sample prediction response to the blade heatmap and
    chart.
-   Add loading, success, empty, and error states for the prediction
    request.
-   Test with a real backend response where available; if only mock data
    is available, label the test as a mock integration.

### Deliverable / verification

-   React UI consumes the agreed sample prediction format.
-   Heatmap and chart update from the response.
-   API failures are surfaced cleanly without breaking the rest of the
    dashboard.

### Primary commit message

`feat(integration): connect prediction response to React dashboard`

------------------------------------------------------------------------

## Week 2, Day 14 --- Mid-review heatmap demo and review evidence

### Task

Demonstrate the 3D heatmap on the blade mesh and record the Mid-Review
clip.

### Detailed work

-   Run the current application using the latest approved frontend and
    backend changes.
-   Verify the 3D mesh, heatmap, colour legend, temperature display,
    chart, and model status.
-   Check that the displayed values and units match the agreed sample
    prediction data.
-   Prepare a short demo sequence:
    1.  open the dashboard;
    2.  show the turbine-blade model;
    3.  rotate/zoom the model;
    4.  explain the heatmap and legend;
    5.  show the chart and model status;
    6.  explain any remaining mock-data or integration limitations
        honestly.
-   Capture a short Mid-Review social media/demo clip as required by the
    team.
-   Save screenshots/video in the agreed project location.
-   Record feedback and convert it into Week 3 tasks.

### Deliverable / verification

-   Heatmap demo runs without blocking errors.
-   Mid-Review clip and screenshots are saved.
-   Mock data, live data, and known limitations are clearly
    distinguished.

### Primary commit message

`docs(demo): capture Week 2 3D heatmap review`

------------------------------------------------------------------------

# Week 3 --- Inverse Discovery & Time-Series Integration

**Days 15--21 · 19--25 December 2026**

**Week 3 frontend exit milestone:** A working 0--10 second time slider
with timestamp label, dynamic temperature updates across time,
backend-connected time-series predictions, analytic prediction charts,
temperature range display, and sensor markers where verified sensor data
is available.

## Week 3, Day 15 --- Time-series playback layout and interaction design

### Task

Design the time-series playback layout and 0--10 second slider
interaction.

### Detailed work

-   Confirm with Sai Ram how the backend represents time-series
    predictions and whether timestamps are continuous or provided at
    discrete sample points.
-   Confirm with Shafi the valid simulation time window and expected
    prediction output at a selected time.
-   Design a playback control area with:
    -   a slider spanning the project's 0--10 second window;
    -   a visible current-time label;
    -   a clear indication of the selected time;
    -   a loading state while a time-specific prediction is being
        fetched.
-   Decide how the slider behaves when the backend only provides
    discrete time samples.
-   Keep the initial implementation usable with mock predictions while
    the live endpoint is being completed.
-   Make the selected time visible near the 3D viewer so users can
    connect the displayed heatmap to the chosen timestamp.

### Deliverable / verification

-   Playback layout is defined and fits the dashboard.
-   Slider range and timestamp semantics are confirmed with the team.
-   UI distinguishes selected time from data that has actually loaded.

### Primary commit message

`feat(playback): design 0–10 second time-series controls`

------------------------------------------------------------------------

## Week 3, Day 16 --- Implement time slider and timestamp label with mock predictions

### Task

Implement the time slider and timestamp label using mock predictions.

### Detailed work

-   Implement a controlled React slider covering 0--10 seconds.
-   Display the selected timestamp with consistent precision and the
    correct unit (`s`).
-   Update the selected time in React state and pass it to the
    visualisation components.
-   Use a small, clearly labelled mock time-series dataset to verify the
    interaction before the API is connected.
-   Define how the selected slider value maps to available mock time
    samples (exact sample, nearest sample, or interpolation only if the
    team agrees).
-   Prevent rapid slider movement from causing stale asynchronous
    results to overwrite newer selections once API calls are introduced.
-   Add accessible labels and a usable keyboard interaction where
    supported by the chosen slider implementation.

### Deliverable / verification

-   Slider moves through the full 0--10 second range.
-   Timestamp label updates correctly.
-   Mock prediction selection updates the displayed time state
    consistently.

### Primary commit message

`feat(playback): implement time slider and timestamp display`

------------------------------------------------------------------------

## Week 3, Day 17 --- Dynamic temperature updates across multiple time steps

### Task

Render dynamic temperature updates across multiple time steps.

### Detailed work

-   Connect the selected time state to the heatmap data adapter.
-   Use the mock time-series predictions to update the 3D blade colours
    when the selected time changes.
-   Ensure the colour legend reflects the intended range consistently
    across time. Confirm with the team whether a fixed global scale or
    per-timestep scale is scientifically appropriate; do not choose
    silently.
-   Add a subtle loading/update indication if changing time requires
    asynchronous data.
-   Avoid rebuilding the entire Three.js scene for every slider
    movement; update the relevant geometry/material data.
-   Check that the camera position and orbit state remain unchanged when
    the heatmap updates.
-   Test several time points, including the start, middle, and end of
    the interval.

### Deliverable / verification

-   Selecting different times changes the blade's displayed temperature
    field.
-   Camera and scene remain stable during updates.
-   Legend behaviour is consistent with the agreed scale policy.

### Primary commit message

`feat(3d): update blade heatmap across simulation time steps`

------------------------------------------------------------------------

## Week 3, Day 18 --- Connect the time slider to live backend predictions

### Task

Connect the time slider to live backend time-series predictions.

### Detailed work

-   Coordinate with Sai Ram to confirm the endpoint, request parameter
    for selected time, response schema, and expected latency.
-   Replace the mock data path with the live API adapter while retaining
    a controlled development fallback if the backend is not available.
-   Send the selected timestamp using the exact format agreed in the API
    contract.
-   Handle loading, request failure, timeout, and invalid response
    states.
-   Prevent out-of-order responses from displaying stale predictions
    after the user has moved the slider again.
-   Keep the selected time label visible and make it clear when the data
    currently shown belongs to that time.
-   Test the complete request/response flow with several selected
    timestamps.

### Deliverable / verification

-   Slider selection requests the correct backend timestamp.
-   Returned predictions update the heatmap.
-   Stale or failed requests do not produce misleading displays.

### Primary commit message

`feat(integration): connect playback slider to time-based predictions`

------------------------------------------------------------------------

## Week 3, Day 19 --- Prediction charts, temperature range and sensor markers

### Task

Add prediction charts, temperature range display, and sensor markers.

### Detailed work

-   Extend the Plotly chart to show the time-series information
    supported by the API response.
-   Label axes and units according to the verified data meaning.
-   Display the current minimum/maximum temperature range only when it
    can be computed or supplied reliably.
-   Add sensor markers only if the sensor coordinates and their
    relationship to the blade geometry are validated by Samarth/the
    backend team.
-   Make sensor markers visually distinct from the temperature heatmap
    and provide a small legend or label.
-   Ensure chart and 3D view refer to the same selected timestamp or
    clearly indicate when they represent different ranges.
-   Add empty states for missing chart or sensor data.

### Deliverable / verification

-   Time-series chart updates from prediction data.
-   Temperature range is correct and labelled.
-   Sensor markers are shown only for validated sensor locations.

### Primary commit message

`feat(charts): add time-series predictions and sensor markers`

------------------------------------------------------------------------

## Week 3, Day 20 --- Loading states, error alerts and playback usability

### Task

Polish loading states, error alerts, and playback usability.

### Detailed work

-   Review the complete slider-to-API-to-heatmap interaction.
-   Improve loading feedback so the user can distinguish an in-progress
    update from a frozen UI.
-   Add concise error messages for backend unavailable, request timeout,
    invalid response, and missing prediction data.
-   Ensure the slider remains usable during requests while preventing
    stale responses from taking over.
-   Check the dashboard at different viewport sizes and with longer
    status/error messages.
-   Check that charts and heatmap recover correctly after a failed
    request followed by a successful one.
-   Coordinate with Sai Ram to resolve frontend/backend contract
    mismatches rather than hiding them with UI workarounds.

### Deliverable / verification

-   Loading and error states are consistent across the dashboard.
-   Playback remains understandable and usable during API delays or
    failures.
-   A successful request after an error restores the visualisation.

### Primary commit message

`improve(ui): polish playback loading and error states`

------------------------------------------------------------------------

## Week 3, Day 21 --- End-to-end time-series dashboard demonstration

### Task

Demonstrate the integrated 3D time-series dashboard cleanly.

### Detailed work

-   Run the complete frontend with the current backend and PINN
    integration.
-   Verify the end-to-end flow: selected time → API request → prediction
    response → heatmap update → chart update.
-   Test the beginning, middle, and end of the 0--10 second interval.
-   Confirm the timestamp, temperature range, chart, and heatmap are
    mutually consistent.
-   Verify camera controls remain responsive while predictions update.
-   Capture a clean demonstration showing the user selecting different
    times and observing the blade's temperature field change.
-   Record remaining defects, performance concerns, and data limitations
    for Week 4.
-   Review the result with Sai Ram and Shafi.

### Deliverable / verification

-   End-to-end time-series dashboard is demonstrable.
-   The 0--10 second interaction is verified at multiple time points.
-   Remaining issues are prioritised for final-week work.

### Primary commit message

`test(integration): verify 0–10 second dashboard playback`

------------------------------------------------------------------------

# Week 4 --- GPU Optimization, Benchmarking & Final Delivery

**Days 22--28 · Source roadmap labels this phase 26 December 2026--04
January 2027**

**Week 4 frontend exit milestone:** A responsive and performance-checked
3D dashboard, analytic charts comparing PINN output with the available
numerical reference, final visual polish, verified startup behaviour,
final presentation slides, architecture diagram, demo flow, and recorded
final demonstration.

> **Calendar note:** The source roadmap labels Week 4 as 26 December--04
> January but assigns only Days 22--28 (seven execution days). This plan
> follows the seven numbered daily tasks in the source; confirm the
> team's actual date mapping for Day 28 with the team lead.

## Week 4, Day 22 --- Dashboard usability audit and visual fixes

### Task

Audit dashboard usability and fix remaining visual issues.

### Detailed work

-   Review the complete dashboard as a first-time user and identify
    confusing labels, crowded panels, inconsistent spacing, and unclear
    states.
-   Check the 3D viewer, legend, chart, time slider, model information,
    and status indicators together.
-   Verify that the temperature unit, time unit, selected timestamp, and
    chart labels are visible and consistent.
-   Fix layout issues at the target laptop resolution and narrower
    screen widths.
-   Improve visual hierarchy without adding features that are outside
    the agreed project scope.
-   Confirm the dashboard clearly distinguishes model output, reference
    data, and mock/demo data.
-   Record remaining polish items and prioritise issues that affect
    correctness or demo reliability.

### Deliverable / verification

-   Usability issues are documented and the highest-priority visual
    defects are fixed.
-   Units, labels, and data states are consistent across the dashboard.

### Primary commit message

`fix(ui): resolve dashboard usability and visual issues`

------------------------------------------------------------------------

## Week 4, Day 23 --- Optimise 3D mesh rendering for larger point sets

### Task

Optimise 3D mesh rendering performance for larger point sets.

### Detailed work

-   Profile the viewer using representative mesh and prediction sizes
    supplied by the team.
-   Identify avoidable work in React renders, Three.js scene updates,
    geometry attribute updates, and chart refreshes.
-   Avoid recreating the renderer, scene, camera, or controls when only
    prediction values change.
-   Update only the geometry attributes/material data required for a new
    heatmap.
-   Reuse buffers and objects where appropriate; dispose of replaced GPU
    resources correctly.
-   Avoid unnecessary chart redraws when the chart data has not changed.
-   Test interaction responsiveness while moving the time slider and
    rotating the model.
-   Record before/after observations and the test dataset size; do not
    claim a speedup without measurements.

### Deliverable / verification

-   Rendering path avoids unnecessary scene reconstruction.
-   Larger representative data can be displayed without obvious UI
    freezing.
-   Performance changes are documented with the conditions under which
    they were tested.

### Primary commit message

`perf(3d): optimise blade rendering and heatmap updates`

------------------------------------------------------------------------

## Week 4, Day 24 --- Add analytic charts comparing PINN and reference results

### Task

Add analytic charts comparing PINN output with numerical-reference
benchmarks.

### Detailed work

-   Coordinate with Shafi and Samarth to obtain the approved PINN and
    numerical-reference data, including units and comparison conditions.
-   Confirm which variables and time points are directly comparable.
-   Use Plotly to add a clear comparison chart for the available
    reference and PINN values.
-   Label the reference honestly as a **numerical reference** if no CFD
    solver has been run; do not label it as CFD ground truth.
-   Show the comparison metric or error only when its definition and
    calculation are supplied or verified by the model/data owners.
-   Keep chart legends, units, and axis ranges clear.
-   Handle missing reference data without inventing a comparison.
-   Verify that the chart is consistent with the benchmark results
    documented by Samarth and Shafi.

### Deliverable / verification

-   PINN-versus-reference chart displays the approved comparison data.
-   Chart labels accurately describe the source of each series.
-   No unsupported accuracy or CFD claims are shown.

### Primary commit message

`feat(charts): compare PINN predictions with numerical reference`

------------------------------------------------------------------------

## Week 4, Day 25 --- Final UI polish, responsive layout and visual consistency

### Task

Complete UI polish, responsive layout, and visual consistency.

### Detailed work

-   Review every dashboard section for spacing, alignment, typography,
    panel sizing, and consistent labels.
-   Verify the 3D viewer remains usable at the agreed demo resolution.
-   Check the layout at narrower widths and fix clipping, overlap, or
    unusable controls.
-   Ensure the colour legend, heatmap, chart, time slider, and model
    status use consistent terminology and units.
-   Remove temporary debug text, unused placeholder components, and
    obsolete mock UI that is no longer needed.
-   Keep a clearly labelled demo mode only if it is required for a
    reliable presentation and cannot be confused with live inference.
-   Run the frontend checks and inspect the browser console for errors.

### Deliverable / verification

-   Dashboard has a consistent, presentation-ready visual design.
-   Responsive layout has been checked.
-   No obsolete or misleading placeholder content remains.

### Primary commit message

`style(frontend): finalise dashboard layout and visual consistency`

------------------------------------------------------------------------

## Week 4, Day 26 --- Final presentation slides, architecture diagram and demo flow

### Task

Prepare final presentation slides, architecture diagram, and demo flow.

### Detailed work

-   Prepare the frontend and visualisation sections of the final
    presentation.
-   Create an architecture diagram showing the user-facing flow at a
    high level:
    -   React dashboard;
    -   Three.js turbine-blade viewer;
    -   Plotly analytic charts;
    -   backend API;
    -   PINN prediction service;
    -   prediction response flowing back to the visualisation.
-   Confirm the diagram matches the actual implementation with Sai Ram
    and Shafi before presenting it.
-   Prepare screenshots of the final 3D viewer, temperature heatmap,
    legend, chart, and time slider.
-   Write a concise demo sequence with the order of actions and the
    expected visible result.
-   Include honest notes about mock data, numerical-reference
    comparisons, known limitations, and any feature that is not fully
    integrated.
-   Coordinate with all members so the presentation uses consistent
    terminology and verified metrics.

### Deliverable / verification

-   Final slides include the frontend/3D UI contribution.
-   Architecture diagram matches the implemented system.
-   Demo flow is written and reviewed by the team.

### Primary commit message

`docs(presentation): add dashboard architecture and final demo flow`

------------------------------------------------------------------------

## Week 4, Day 27 --- Full demo rehearsal and final-review video

### Task

Rehearse the full live demo and record the Final-Review social media
video.

### Detailed work

-   Start the application using the documented fresh-start procedure.
-   Rehearse the complete user journey:
    1.  open the dashboard;
    2.  introduce the turbine-blade viewer;
    3.  rotate and inspect the 3D geometry;
    4.  explain the temperature heatmap and legend;
    5.  move the slider through selected points in the 0--10 second
        interval;
    6.  show the analytic chart and PINN/reference comparison;
    7.  explain the model status and limitations.
-   Check that backend startup and prediction requests work in the demo
    environment.
-   Prepare a fallback only for genuine environment/network failures;
    label any fallback data as mock/demo data.
-   Record the final-review video with readable UI, clear narration, and
    no unnecessary terminal/debug windows.
-   Review the recording and re-record if important UI details are
    hidden or the explanation is unclear.
-   Fix any demo-blocking frontend issues and communicate backend/model
    blockers to their owners.

### Deliverable / verification

-   Full demo can be completed reliably.
-   Final-review video is recorded and reviewed.
-   Any fallback behaviour is clearly labelled and does not misrepresent
    live results.

### Primary commit message

`docs(demo): record and verify final AeroTwin dashboard walkthrough`

------------------------------------------------------------------------

## Week 4, Day 28 --- Final frontend delivery and contribution handoff

### Task

Deliver the final React dashboard, slides, and demonstration package.

### Detailed work

-   Pull the latest approved team changes and run the final frontend
    from a clean start.
-   Verify the 3D blade viewer, heatmap, legend, charts, time slider,
    loading/error states, and responsive layout.
-   Confirm that the frontend uses the final agreed API contract and
    does not depend on temporary local-only assumptions.
-   Remove or clearly label any remaining mock data and development-only
    controls.
-   Ensure setup instructions, environment-variable names (without
    committing secrets), and run commands are accurate.
-   Check that screenshots, slides, architecture diagram, and demo video
    are stored in the agreed project location.
-   Review the `shahab` branch and ensure all intended work is committed
    and pushed.
-   Provide Samarth/team lead with a concise contribution summary, known
    limitations, and links to the final branch/PR and demo assets.
-   Do not merge or tag a release yourself unless that responsibility is
    explicitly assigned and approved.

### Deliverable / verification

-   Final React dashboard and 3D visualisation package are handed off.
-   Fresh-start verification passes.
-   Slides, architecture diagram, demo video, and contribution summary
    are available to the team.

### Primary commit message

`release(frontend): deliver final AeroTwin dashboard and demo assets`

------------------------------------------------------------------------

# 2. Final deliverables checklist

## React dashboard

-   [ ] React dashboard shell and navigation
-   [ ] Reusable UI components and responsive layout
-   [ ] Model-information and model-status panels
-   [ ] Loading, empty, unavailable, and error states

## Three.js 3D viewer

-   [ ] Three.js scene, renderer, camera, lighting, and orbit controls
-   [ ] Sample turbine-blade mesh loaded and correctly framed
-   [ ] Responsive canvas sizing and resource cleanup
-   [ ] Temperature-to-colour mapping on the blade mesh
-   [ ] Heatmap updates across selected simulation times
-   [ ] Stable camera/scene during prediction updates

## Temperature display and charts

-   [ ] Temperature colour legend with verified units/range
-   [ ] Temperature display controls
-   [ ] Basic Plotly temperature chart
-   [ ] Time-series prediction chart
-   [ ] PINN-versus-numerical-reference chart with honest labels
-   [ ] Sensor markers only where sensor coordinates are validated

## Time-series playback

-   [ ] 0--10 second slider
-   [ ] Current timestamp label
-   [ ] Mock-data interaction tested and clearly labelled
-   [ ] Live backend time-series integration
-   [ ] Stale-response and request-error handling

## Presentation and handoff

-   [ ] Week 1 and Week 2 progress screenshots
-   [ ] Mid-Review demo clip
-   [ ] Final architecture diagram
-   [ ] Final presentation slides
-   [ ] Final demo flow and recorded video
-   [ ] Fresh-start verification and contribution summary

------------------------------------------------------------------------

# 3. Key dependencies and coordination

  -----------------------------------------------------------------------
  Collaborator            What Shahab needs       Why it matters
  ----------------------- ----------------------- -----------------------
  Sai Ram --- Backend &   API contract, sample    Allows the React UI to
  Integration             prediction responses,   consume real
                          time-query endpoint,    predictions and display
                          error format, startup   failures correctly
                          instructions            

  Shafi --- PINN          Meaning and shape of    Ensures the heatmap and
  Architecture & Training model outputs,          charts represent the
                          temperature values,     model output correctly
                          model status, trained   
                          model predictions       

  Samarth ---             Validated blade mesh,   Ensures predictions map
  Mathematics, Data &     mesh format, coordinate correctly onto the
  Governance              system, units, sensor   geometry and charts use
                          locations, reference    valid comparisons
                          data                    
  -----------------------------------------------------------------------

## Integration rules

-   Do not assume prediction-array order matches mesh-vertex order.
    Confirm the mapping.
-   Do not invent temperature units, physical ranges, sensor
    coordinates, or chart meanings.
-   Do not label mock data as live PINN output.
-   Do not label numerical-reference comparisons as CFD results unless a
    CFD solver was actually used.
-   Support the agreed 0--10 second transient heat-conduction and
    Navier--Stokes/heat-transfer project scope through the validated
    frontend outputs and API contract.
-   Report integration blockers to the responsible owner early rather
    than hiding them with frontend workarounds.

------------------------------------------------------------------------

# 4. Important source-document notes

This plan follows Shahab's frontend ownership and the day-by-day
assignments in *AeroTwin --- Overall Work Distribution* (especially
pages 1--5). The source specifies React, Three.js, and Plotly but does
not provide exact package versions or a complete frontend dependency
list; use the versions and setup already agreed in the repository.

## Clarifications applied in this revision

-   **Physics scope:** Shahab clarified that this project must cover both
    the transient heat-conduction equation and Navier--Stokes with
    heat-transfer equations. This instruction updates the earlier
    heat-only interpretation in the source work-distribution document.
    The frontend consumes validated outputs defined by Shafi and Sai
    Ram; it does not define or implement their PDEs.
-   **Daily commits:** Four members each make one meaningful commit per
    day on their own branch: four team commits per day, 112 across 28
    execution days. Shahab makes Shahab's frontend commit; Shafi authors
    and commits Shafi's PINN changes.
-   **Shafi support:** Shahab provides planning and debugging support.
    Shafi remains the owner and committer for PINN implementation.
-   **Project sequence:** AeroTwin is the project for this month. The
    second project will be assigned next month; it is not included in
    this AeroTwin plan.
-   **Reviews:** Mid-Project Review is scheduled for 20--27 December
    2026. Final Project Review is scheduled for 05--10 January 2027.
-   **Calendar mapping remains unresolved:** the source labels Week 4 as
    26 December--04 January while assigning only Days 22--28. Confirm
    the exact date for each execution day with the team lead.
-   Thermal-stress modelling is not included unless separately approved.

**End goal:** Deliver a reliable, clear, interactive React dashboard in
which a reviewer can inspect the 3D turbine blade, understand its
temperature heatmap, move through the 0--10 second simulation timeline,
and interpret the accompanying charts without confusing mock data, model
predictions, and numerical-reference results.
