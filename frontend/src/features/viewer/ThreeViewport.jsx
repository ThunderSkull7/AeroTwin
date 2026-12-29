import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import bladeMeshUrl from '../../../../data/meshes/turbine_blade.stl?url'
import { predictMeshTemperaturesInBatches } from '../../services/predictionApi.js'
import {
  buildVertexColorBuffer,
  getViewerUnavailableMessage,
  validateTemperatureSamples,
} from './temperatureMapping'
import {
  computeCameraFraming,
  computeColorScaleBounds,
  deduplicateMeshVertices,
  expandUniqueTemperatures,
  toSceneProbePosition,
} from './viewerHelpers.js'
import './ThreeViewport.css'

const BATCH_SIZE = 2500

const BOUNDS = {
  x: [-0.067045, 0.001],
  y: [-0.000997, 0.038],
  z: [0, 0.02],
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

function disposeProbeGroup(scene, groupRef) {
  const group = groupRef.current
  if (!group) return
  if (scene) scene.remove(group)
  group.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose()
    if (obj.material) obj.material.dispose()
  })
  groupRef.current = null
}

const NEUTRAL_BLADE_COLOR = 0x94a3b8

function clearMeshHeatmap(geometry, material) {
  if (geometry?.getAttribute('color')) {
    geometry.deleteAttribute('color')
  }
  if (material) {
    if (material.color.getHex() !== NEUTRAL_BLADE_COLOR) {
      material.color.setHex(NEUTRAL_BLADE_COLOR)
    }
    if (material.vertexColors) {
      material.vertexColors = false
      material.needsUpdate = true
    }
  }
}

function applyVertexColors(geometry, material, prediction, mode) {
  if (!geometry || !material || !prediction) return
  const scale = computeColorScaleBounds(mode, {
    min: prediction.min,
    max: prediction.max,
  })
  const existingAttr = geometry.getAttribute('color')
  const reusableBuffer =
    existingAttr &&
    existingAttr.itemSize === 3 &&
    existingAttr.count === prediction.count &&
    existingAttr.array instanceof Float32Array
      ? existingAttr.array
      : null

  const { colors } = buildVertexColorBuffer(
    prediction.temperatures,
    prediction.count,
    scale.min,
    scale.max,
    undefined,
    reusableBuffer,
  )

  if (existingAttr && reusableBuffer === colors) {
    existingAttr.needsUpdate = true
  } else {
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
  }

  if (material.color.getHex() !== 0xffffff) {
    material.color.setHex(0xffffff)
  }
  if (!material.vertexColors) {
    material.vertexColors = true
    material.needsUpdate = true
  }
}

export default function ThreeViewport({
  meshUrl = bladeMeshUrl,
  timeSeconds = 5,
  refreshKey = 0,
  modelKey = '',
  dataSource = 'live',
  mockHeatmapMessage = '',
  colorScaleMode = 'auto',
  probePoint = null,
  onMeshLoaded,
  onSelectBladePoint,
  onInferenceLatency,
  onTemperatureRangeChange,
  onPlaybackStateChange,
}) {
  const containerRef = useRef(null)
  const sceneRef = useRef(null)
  const cameraRef = useRef(null)
  const controlsRef = useRef(null)
  const defaultViewRef = useRef(null)
  const meshRef = useRef(null)
  const geometryRef = useRef(null)
  const materialRef = useRef(null)
  const meshDataRef = useRef(null)
  const lastPredictionRef = useRef(null)
  const displayedTimeRef = useRef(null)
  const timestepCacheRef = useRef(new Map())
  const cacheContextRef = useRef('')
  const meshCenterRef = useRef(null)
  const bladeDiagonalRef = useRef(null)
  const probeGroupRef = useRef(null)
  const colorScaleModeRef = useRef(colorScaleMode)
  const onMeshLoadedRef = useRef(onMeshLoaded)
  const onSelectBladePointRef = useRef(onSelectBladePoint)
  const onInferenceLatencyRef = useRef(onInferenceLatency)
  const onTemperatureRangeChangeRef = useRef(onTemperatureRangeChange)
  const onPlaybackStateChangeRef = useRef(onPlaybackStateChange)

  const [meshVersion, setMeshVersion] = useState(0)
  const [status, setStatus] = useState('loading')
  const [hasMesh, setHasMesh] = useState(false)
  const [message, setMessage] = useState('Loading turbine blade...')
  const [progress, setProgress] = useState(0)

  useEffect(() => {
    colorScaleModeRef.current = colorScaleMode
  }, [colorScaleMode])

  useEffect(() => {
    onMeshLoadedRef.current = onMeshLoaded
  }, [onMeshLoaded])

  useEffect(() => {
    onSelectBladePointRef.current = onSelectBladePoint
  }, [onSelectBladePoint])

  useEffect(() => {
    onInferenceLatencyRef.current = onInferenceLatency
  }, [onInferenceLatency])

  useEffect(() => {
    onTemperatureRangeChangeRef.current = onTemperatureRangeChange
  }, [onTemperatureRangeChange])

  useEffect(() => {
    onPlaybackStateChangeRef.current = onPlaybackStateChange
  }, [onPlaybackStateChange])

  const handleResetCamera = useCallback(() => {
    const camera = cameraRef.current
    const controls = controlsRef.current
    const view = defaultViewRef.current

    if (!camera || !controls || !view) return

    camera.position.copy(view.position)
    controls.target.copy(view.target)
    camera.updateProjectionMatrix()
    controls.update()
  }, [])

  // Instant in-place recolor on Auto-scale <-> Fixed toggle without refetching
  useEffect(() => {
    const geometry = geometryRef.current
    const material = materialRef.current
    const lastPred = lastPredictionRef.current
    if (!geometry || !material || !lastPred) return
    applyVertexColors(geometry, material, lastPred, colorScaleMode)
  }, [colorScaleMode])

  // Sync depth-accurate two-layer 3D probe marker with active coordinate
  useEffect(() => {
    const scene = sceneRef.current
    disposeProbeGroup(scene, probeGroupRef)

    if (!scene || !meshVersion || !probePoint || !meshCenterRef.current) return undefined

    const pos = toSceneProbePosition(probePoint, meshCenterRef.current)
    if (!pos) return undefined

    const diagonal = bladeDiagonalRef.current || 0.08
    const coreRadius = diagonal * 0.014

    const group = new THREE.Group()
    group.name = 'point-inference-probe'
    group.position.set(pos[0], pos[1], pos[2])

    // Primary surface-locked marker (depthTest: true so orbiting never floats in front)
    const outlineGeo = new THREE.SphereGeometry(coreRadius * 1.32, 20, 20)
    const outlineMat = new THREE.MeshBasicMaterial({
      color: 0xb87550,
      side: THREE.BackSide,
      depthTest: true,
      depthWrite: true,
    })
    const outlineMesh = new THREE.Mesh(outlineGeo, outlineMat)
    outlineMesh.renderOrder = 2

    const coreGeo = new THREE.SphereGeometry(coreRadius, 20, 20)
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0xfffdf9,
      depthTest: true,
      depthWrite: true,
    })
    const coreMesh = new THREE.Mesh(coreGeo, coreMat)
    coreMesh.renderOrder = 2

    // Occluded ghost indicator: draws ONLY when behind the blade mesh (GreaterDepth)
    const ghostOutlineGeo = new THREE.SphereGeometry(coreRadius * 1.25, 16, 16)
    const ghostOutlineMat = new THREE.MeshBasicMaterial({
      color: 0xb87550,
      side: THREE.BackSide,
      depthTest: true,
      depthFunc: THREE.GreaterDepth,
      depthWrite: false,
      transparent: true,
      opacity: 0.22,
    })
    const ghostOutlineMesh = new THREE.Mesh(ghostOutlineGeo, ghostOutlineMat)
    ghostOutlineMesh.renderOrder = 3

    const ghostCoreGeo = new THREE.SphereGeometry(coreRadius * 0.92, 16, 16)
    const ghostCoreMat = new THREE.MeshBasicMaterial({
      color: 0xfffdf9,
      depthTest: true,
      depthFunc: THREE.GreaterDepth,
      depthWrite: false,
      transparent: true,
      opacity: 0.28,
    })
    const ghostCoreMesh = new THREE.Mesh(ghostCoreGeo, ghostCoreMat)
    ghostCoreMesh.renderOrder = 3

    group.add(outlineMesh)
    group.add(coreMesh)
    group.add(ghostOutlineMesh)
    group.add(ghostCoreMesh)
    scene.add(group)
    probeGroupRef.current = group

    return () => {
      disposeProbeGroup(scene, probeGroupRef)
    }
  }, [probePoint, meshVersion])

  // 1) Mount-only Three.js scene, renderer, camera, lights, controls, resize observer, and RAF loop
  useEffect(() => {
    const container = containerRef.current
    if (!container) return undefined

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x302d2a)
    sceneRef.current = scene

    const width = container.clientWidth || 1
    const height = container.clientHeight || 1

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.0001, 100)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(width, height)
    container.appendChild(renderer.domElement)

    scene.add(new THREE.HemisphereLight(0xffffff, 0x64748b, 1.1))

    const light = new THREE.DirectionalLight(0xffffff, 1.3)
    light.position.set(5, 8, 6)
    scene.add(light)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controlsRef.current = controls

    const raycaster = new THREE.Raycaster()
    const pointerNdc = new THREE.Vector2()
    let pointerDown = null

    const handlePointerDown = (event) => {
      if (event.button !== 0) return
      pointerDown = {
        x: event.clientX,
        y: event.clientY,
        pointerId: event.pointerId,
      }
    }

    const handlePointerUp = (event) => {
      if (!pointerDown || event.pointerId !== pointerDown.pointerId) return
      const movePx = Math.hypot(
        event.clientX - pointerDown.x,
        event.clientY - pointerDown.y,
      )
      pointerDown = null
      if (movePx >= 5) return

      const mesh = meshRef.current
      const center = meshCenterRef.current
      if (!mesh || !center || !onSelectBladePointRef.current) return

      const rect = renderer.domElement.getBoundingClientRect()
      if (!rect.width || !rect.height) return

      pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
      pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1

      raycaster.setFromCamera(pointerNdc, camera)
      const hits = raycaster.intersectObject(mesh, false)
      if (!hits.length) return

      const hit = hits[0].point
      const round6 = (val) => Math.round(val * 1e6) / 1e6 || 0
      onSelectBladePointRef.current({
        x: round6(hit.x + center.x),
        y: round6(hit.y + center.y),
        z: round6(hit.z + center.z),
      })
    }

    const handlePointerCancel = () => {
      pointerDown = null
    }

    renderer.domElement.addEventListener('pointerdown', handlePointerDown)
    renderer.domElement.addEventListener('pointerup', handlePointerUp)
    renderer.domElement.addEventListener('pointercancel', handlePointerCancel)

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth
      const h = container.clientHeight
      if (!w || !h) return

      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    })
    resizeObserver.observe(container)

    let animationFrame = 0
    const animate = () => {
      animationFrame = requestAnimationFrame(animate)
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      cancelAnimationFrame(animationFrame)
      resizeObserver.disconnect()
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown)
      renderer.domElement.removeEventListener('pointerup', handlePointerUp)
      renderer.domElement.removeEventListener('pointercancel', handlePointerCancel)
      controls.dispose()
      disposeProbeGroup(scene, probeGroupRef)

      sceneRef.current = null
      cameraRef.current = null
      controlsRef.current = null
      defaultViewRef.current = null

      renderer.dispose()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [])

  // 2) Load STL mesh geometry, frame camera, and deduplicate vertices once per meshUrl
  useEffect(() => {
    const scene = sceneRef.current
    const camera = cameraRef.current
    const controls = controlsRef.current
    const container = containerRef.current
    if (!scene || !camera || !controls || !container) return undefined

    let disposed = false
    let mesh = null
    let geometry = null
    let material = null

    async function loadMesh() {
      try {
        setStatus('loading')
        setHasMesh(false)
        setMeshVersion(0)
        setProgress(0)
        setMessage('Loading turbine blade geometry...')
        lastPredictionRef.current = null
        displayedTimeRef.current = null
        timestepCacheRef.current.clear()
        cacheContextRef.current = ''
        meshDataRef.current = null
        meshCenterRef.current = null
        bladeDiagonalRef.current = null
        onTemperatureRangeChangeRef.current?.(null)
        onPlaybackStateChangeRef.current?.({
          status: 'loading',
          loadedTimeS: null,
          vertexCount: null,
          errorMessage: '',
        })

        const loader = new STLLoader()
        let loadedGeometry
        try {
          loadedGeometry = await new Promise((resolve, reject) => {
            loader.load(meshUrl, resolve, undefined, reject)
          })
        } catch {
          throw new Error('Failed to load turbine blade STL geometry.')
        }

        if (disposed) {
          loadedGeometry.dispose()
          return
        }

        geometry = loadedGeometry
        geometry.computeVertexNormals()
        geometry.computeBoundingBox()

        const position = geometry.getAttribute('position')
        const count = position?.count ?? 0
        if (!count) {
          throw new Error('The STL file contains no vertices.')
        }

        const center = new THREE.Vector3()
        const size = new THREE.Vector3()
        geometry.boundingBox.getCenter(center)
        geometry.boundingBox.getSize(size)
        meshCenterRef.current = { x: center.x, y: center.y, z: center.z }

        const { uniquePositions, vertexToUniqueIndex, uniqueCount } =
          deduplicateMeshVertices(position.array)

        const uniqueCoordinates = new Array(uniqueCount)
        for (let i = 0; i < uniqueCount; i++) {
          uniqueCoordinates[i] = {
            x: clamp(uniquePositions[i * 3], ...BOUNDS.x),
            y: clamp(uniquePositions[i * 3 + 1], ...BOUNDS.y),
            z: clamp(uniquePositions[i * 3 + 2], ...BOUNDS.z),
          }
        }

        material = new THREE.MeshStandardMaterial({
          color: NEUTRAL_BLADE_COLOR,
          roughness: 0.42,
          metalness: 0.15,
        })

        mesh = new THREE.Mesh(geometry, material)
        // Center only the displayed mesh. Predictions & probe marker use original coordinates.
        mesh.position.sub(center)
        scene.add(mesh)

        meshRef.current = mesh
        geometryRef.current = geometry
        materialRef.current = material
        meshDataRef.current = {
          count,
          uniqueCount,
          uniqueCoordinates,
          vertexToUniqueIndex,
        }

        const framing = computeCameraFraming({
          sizeX: size.x,
          sizeY: size.y,
          sizeZ: size.z,
          fovDeg: camera.fov,
          aspect: (container.clientWidth || 1) / (container.clientHeight || 1),
          fillFraction: 0.55,
        })
        bladeDiagonalRef.current = framing.diagonal

        camera.near = framing.near
        camera.far = framing.far
        camera.position.set(
          framing.position[0],
          framing.position[1],
          framing.position[2],
        )
        camera.updateProjectionMatrix()

        controls.target.set(
          framing.target[0],
          framing.target[1],
          framing.target[2],
        )
        controls.minDistance = framing.minDistance
        controls.maxDistance = framing.maxDistance
        controls.update()

        defaultViewRef.current = {
          position: camera.position.clone(),
          target: controls.target.clone(),
        }

        setHasMesh(true)
        onMeshLoadedRef.current?.(position.array)
        setMeshVersion((prev) => prev + 1)
      } catch (error) {
        if (disposed) return
        console.error('AeroTwin mesh loading error:', error)
        if (mesh) scene.remove(mesh)
        if (geometry) geometry.dispose()
        if (material) material.dispose()
        mesh = null
        geometry = null
        material = null
        meshRef.current = null
        geometryRef.current = null
        materialRef.current = null
        meshDataRef.current = null
        onMeshLoadedRef.current?.(null)
        setHasMesh(false)
        setStatus('error')
        const detail = error.message || 'Failed to load turbine blade STL geometry.'
        onPlaybackStateChangeRef.current?.({
          status: 'error',
          loadedTimeS: null,
          vertexCount: null,
          errorMessage: detail,
        })
        setMessage(getViewerUnavailableMessage(detail, false))
      }
    }

    loadMesh()

    return () => {
      disposed = true
      if (mesh) scene.remove(mesh)
      if (geometry) geometry.dispose()
      if (material) material.dispose()
      meshRef.current = null
      geometryRef.current = null
      materialRef.current = null
      meshDataRef.current = null
      lastPredictionRef.current = null
      displayedTimeRef.current = null
      meshCenterRef.current = null
      bladeDiagonalRef.current = null
      defaultViewRef.current = null
      onMeshLoadedRef.current?.(null)
    }
  }, [meshUrl])

  // 3) Fetch/cache temperatures and update vertex colors in-place without recreating scene or geometry
  useEffect(() => {
    const geometry = geometryRef.current
    const material = materialRef.current
    const meshData = meshDataRef.current
    if (!meshVersion || !geometry || !material || !meshData) return undefined

    const abortController = new AbortController()
    let disposed = false
    const { count, uniqueCount, uniqueCoordinates, vertexToUniqueIndex } = meshData

    async function updateHeatmap() {
      try {
        if (dataSource === 'mock') {
          clearMeshHeatmap(geometry, material)
          lastPredictionRef.current = null
          displayedTimeRef.current = null
          onTemperatureRangeChangeRef.current?.(null)
          setProgress(0)
          setStatus('ready')
          onPlaybackStateChangeRef.current?.({
            status: 'ready',
            loadedTimeS: null,
            vertexCount: count,
            errorMessage: '',
          })
          setMessage(
            mockHeatmapMessage ||
              'Mock per-vertex heatmap unavailable — mock samples contain aggregate/probe values only. Showing neutral blade mesh.',
          )
          return
        }

        const requestedTime = clamp(
          Number.isFinite(Number(timeSeconds)) ? Number(timeSeconds) : 5,
          0,
          10,
        )

        const cacheContext = `${meshUrl}|${refreshKey}|${modelKey}`
        if (cacheContextRef.current !== cacheContext) {
          timestepCacheRef.current.clear()
          cacheContextRef.current = cacheContext
          displayedTimeRef.current = null
          lastPredictionRef.current = null
          clearMeshHeatmap(geometry, material)
          onTemperatureRangeChangeRef.current?.(null)
        }

        const cachedPrediction = timestepCacheRef.current.get(requestedTime)
        if (cachedPrediction && cachedPrediction.count === count) {
          lastPredictionRef.current = cachedPrediction
          displayedTimeRef.current = requestedTime
          applyVertexColors(
            geometry,
            material,
            cachedPrediction,
            colorScaleModeRef.current,
          )
          onTemperatureRangeChangeRef.current?.({
            min: cachedPrediction.min,
            max: cachedPrediction.max,
          })
          setProgress(100)
          setStatus('ready')
          onPlaybackStateChangeRef.current?.({
            status: 'ready',
            loadedTimeS: requestedTime,
            vertexCount: cachedPrediction.count,
            errorMessage: '',
          })
          setMessage(
            `PINN mesh loaded (cached) · ${cachedPrediction.uniqueCount.toLocaleString()} unique / ${cachedPrediction.count.toLocaleString()} vertices · ${requestedTime} s`,
          )
          return
        }

        setStatus('loading')
        setProgress(0)
        onPlaybackStateChangeRef.current?.({
          status: 'loading',
          loadedTimeS: displayedTimeRef.current,
          vertexCount: count,
          errorMessage: '',
        })

        const totalBatches = Math.ceil(uniqueCount / BATCH_SIZE)
        setMessage(`Calculating temperatures (0/${totalBatches} batches)...`)

        const coordinates = new Array(uniqueCount)
        for (let i = 0; i < uniqueCount; i++) {
          const base = uniqueCoordinates[i]
          coordinates[i] = { x: base.x, y: base.y, z: base.z, t: requestedTime }
        }

        const inferStartedAt = performance.now()
        const { temperatures: uniqueTemperatures } =
          await predictMeshTemperaturesInBatches({
            coordinates,
            batchSize: BATCH_SIZE,
            allowMock: false,
            signal: abortController.signal,
            onProgress: (pct) => {
              if (!disposed) setProgress(pct)
            },
          })

        if (disposed) return
        onInferenceLatencyRef.current?.(performance.now() - inferStartedAt)

        const temperatures = expandUniqueTemperatures(
          uniqueTemperatures,
          vertexToUniqueIndex,
        )
        const validation = validateTemperatureSamples(temperatures, count)
        if (validation.status !== 'valid') {
          throw new Error(validation.reason || 'Temperature prediction unavailable.')
        }

        const storedPrediction = {
          temperatures,
          count,
          uniqueCount,
          min: validation.min,
          max: validation.max,
        }
        timestepCacheRef.current.set(requestedTime, storedPrediction)
        lastPredictionRef.current = storedPrediction
        displayedTimeRef.current = requestedTime

        applyVertexColors(
          geometry,
          material,
          storedPrediction,
          colorScaleModeRef.current,
        )

        onTemperatureRangeChangeRef.current?.({
          min: validation.min,
          max: validation.max,
        })
        setProgress(100)
        setStatus('ready')
        onPlaybackStateChangeRef.current?.({
          status: 'ready',
          loadedTimeS: requestedTime,
          vertexCount: count,
          errorMessage: '',
        })
        setMessage(
          `PINN mesh loaded · ${uniqueCount.toLocaleString()} unique / ${count.toLocaleString()} vertices · ${requestedTime} s`,
        )
      } catch (error) {
        if (disposed || error.name === 'AbortError') return

        console.error('AeroTwin visualization error:', error)

        clearMeshHeatmap(geometry, material)
        lastPredictionRef.current = null
        displayedTimeRef.current = null
        onTemperatureRangeChangeRef.current?.(null)
        setStatus('error')
        const detail = error.message || 'Failed to generate temperature map.'
        onPlaybackStateChangeRef.current?.({
          status: 'error',
          loadedTimeS: null,
          vertexCount: count,
          errorMessage: detail,
        })
        setMessage(getViewerUnavailableMessage(detail, true))
      }
    }

    updateHeatmap()

    return () => {
      disposed = true
      abortController.abort()
    }
  }, [meshVersion, meshUrl, timeSeconds, refreshKey, modelKey, dataSource, mockHeatmapMessage])

  return (
    <div className="three-viewport-wrapper">
      <div
        ref={containerRef}
        className="three-viewport-canvas"
        aria-label="Three-dimensional PINN temperature visualization"
      />

      <button
        type="button"
        className="three-viewport-reset"
        onClick={handleResetCamera}
        disabled={!hasMesh}
      >
        Reset view
      </button>

      {status === 'error' && !hasMesh && (
        <div className="three-viewport-empty" aria-hidden="true">
          <span className="three-viewport-empty-kicker">VIEWPORT STANDBY</span>
          <p className="three-viewport-empty-title">3D Thermal Field Unavailable</p>
          <p className="three-viewport-empty-desc">
            Backend is offline or unreachable. Connect the prediction service to view blade temperatures.
          </p>
        </div>
      )}

      {status !== 'ready' && (
        <div
          className={`three-viewport-overlay three-viewport-overlay--${status}`}
          role="status"
          aria-live="polite"
        >
          {status === 'loading' ? 'Loading temperatures…' : message}
          {status === 'loading' && (
            <div className="temperature-progress">
              <div
                className="temperature-progress-fill"
                style={{ width: `${progress}%` }}
              />
            </div>
          )}
        </div>
      )}

      {hasMesh && (
        <span className="three-viewport-hint" aria-hidden="true">
          Click blade to pick point
        </span>
      )}
    </div>
  )
}
