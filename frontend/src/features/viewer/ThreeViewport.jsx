import { memo, useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import bladeMeshUrl from '../../../../data/meshes/turbine_blade.stl?url'
import { predictMeshTemperaturesInBatches } from '../../services/predictionApi.js'
import {
  MAX_TIMESTEP_CACHE_ENTRIES,
  createOnDemandScheduler,
  setBoundedCacheEntry,
  shouldInvalidateHeatmapCache,
} from './renderScheduler.js'
import {
  buildVertexColorBuffer,
  getViewerUnavailableMessage,
  validateTemperatureSamples,
} from './temperatureMapping.js'
import {
  ADAPTER_BOUNDS,
  DOMAIN_BOUNDS,
  clampStlQueryCoordinate,
  computeCameraFraming,
  computeColorScaleBounds,
  deduplicateMeshVertices,
  expandUniqueTemperatures,
  toSceneProbePosition,
  validateCoordinates,
} from './viewerHelpers.js'
import './ThreeViewport.css'

const BATCH_SIZE = 2500
const NEUTRAL_BLADE_COLOR = 0x94a3b8
const MOTION_EPSILON = 3e-5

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

function clearMeshHeatmap(mesh, geometry, neutralMaterial) {
  if (geometry?.getAttribute('color')) {
    geometry.deleteAttribute('color')
  }
  if (mesh && neutralMaterial && mesh.material !== neutralMaterial) {
    mesh.material = neutralMaterial
  }
  if (neutralMaterial && neutralMaterial.color.getHex() !== NEUTRAL_BLADE_COLOR) {
    neutralMaterial.color.setHex(NEUTRAL_BLADE_COLOR)
  }
}

function applyVertexColors(mesh, geometry, thermalMaterial, prediction, mode) {
  if (!mesh || !geometry || !thermalMaterial || !prediction) return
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

  if (mesh.material !== thermalMaterial) {
    mesh.material = thermalMaterial
  }
}

function ThreeViewportComponent({
  meshUrl = bladeMeshUrl,
  timeSeconds = 5,
  refreshKey = 0,
  modelKey = '',
  dataSource = 'live',
  mockHeatmapMessage = '',
  colorScaleMode = 'auto',
  probePoint = null,
  canPredict = true,
  readinessStatus = 'ready',
  readinessDetail = '',
  onMeshLoaded,
  onSelectBladePoint,
  onTemperatureRangeChange,
  onPlaybackStateChange,
}) {
  const containerRef = useRef(null)
  const sceneRef = useRef(null)
  const cameraRef = useRef(null)
  const controlsRef = useRef(null)
  const rendererRef = useRef(null)
  const schedulerRef = useRef(null)
  const requestRenderRef = useRef(() => {})
  const defaultViewRef = useRef(null)
  const meshRef = useRef(null)
  const geometryRef = useRef(null)
  const neutralMaterialRef = useRef(null)
  const thermalMaterialRef = useRef(null)
  const meshDataRef = useRef(null)
  const lastPredictionRef = useRef(null)
  const displayedTimeRef = useRef(null)
  const timestepCacheRef = useRef(new Map())
  const cacheContextRef = useRef('')
  const inflightMeshRef = useRef(null)
  const meshCenterRef = useRef(null)
  const bladeDiagonalRef = useRef(null)
  const probeGroupRef = useRef(null)
  const userAdjustedCameraRef = useRef(false)
  const contextLostRef = useRef(false)
  const contextEpochRef = useRef(0)
  const lastSizeRef = useRef({ w: 0, h: 0 })
  const colorScaleModeRef = useRef(colorScaleMode)
  const onMeshLoadedRef = useRef(onMeshLoaded)
  const onSelectBladePointRef = useRef(onSelectBladePoint)
  const onTemperatureRangeChangeRef = useRef(onTemperatureRangeChange)
  const onPlaybackStateChangeRef = useRef(onPlaybackStateChange)

  const [webglReady, setWebglReady] = useState(false)
  const [webglError, setWebglError] = useState('')
  const [meshVersion, setMeshVersion] = useState(0)
  const [contextEpoch, setContextEpoch] = useState(0)
  const [status, setStatus] = useState('loading')
  const [hasMesh, setHasMesh] = useState(false)
  const [meshError, setMeshError] = useState('')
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
    onTemperatureRangeChangeRef.current = onTemperatureRangeChange
  }, [onTemperatureRangeChange])

  useEffect(() => {
    onPlaybackStateChangeRef.current = onPlaybackStateChange
  }, [onPlaybackStateChange])

  const applyResponsiveFraming = useCallback(() => {
    const camera = cameraRef.current
    const controls = controlsRef.current
    const container = containerRef.current
    const meshData = meshDataRef.current
    const view = defaultViewRef.current

    if (!camera || !controls) return

    if (meshData?.centeredUniquePositions && meshData?.size && container) {
      const framing = computeCameraFraming({
        sizeX: meshData.size.x,
        sizeY: meshData.size.y,
        sizeZ: meshData.size.z,
        fovDeg: camera.fov,
        aspect: (container.clientWidth || 1) / (container.clientHeight || 1),
        fillFraction: 0.66,
        targetFillW: 0.78,
        vertices: meshData.centeredUniquePositions,
      })
      camera.near = framing.near
      camera.far = framing.far
      camera.position.set(framing.position[0], framing.position[1], framing.position[2])
      controls.target.set(framing.target[0], framing.target[1], framing.target[2])
      controls.minDistance = framing.minDistance
      controls.maxDistance = framing.maxDistance
      camera.updateProjectionMatrix()
      controls.update()
      defaultViewRef.current = {
        position: camera.position.clone(),
        target: controls.target.clone(),
      }
      requestRenderRef.current()
      return
    }

    if (!view) return
    camera.position.copy(view.position)
    controls.target.copy(view.target)
    camera.updateProjectionMatrix()
    controls.update()
    requestRenderRef.current()
  }, [])

  const handleResetCamera = useCallback(() => {
    userAdjustedCameraRef.current = false
    applyResponsiveFraming()
  }, [applyResponsiveFraming])

  // Instant in-place recolor on Auto-scale <-> Fixed toggle without refetching
  useEffect(() => {
    const mesh = meshRef.current
    const geometry = geometryRef.current
    const thermalMaterial = thermalMaterialRef.current
    const lastPred = lastPredictionRef.current
    if (!mesh || !geometry || !thermalMaterial || !lastPred) return
    applyVertexColors(mesh, geometry, thermalMaterial, lastPred, colorScaleMode)
    requestRenderRef.current()
  }, [colorScaleMode, contextEpoch])

  // Sync depth-accurate two-layer 3D probe marker with active coordinate
  useEffect(() => {
    const scene = sceneRef.current
    disposeProbeGroup(scene, probeGroupRef)

    if (!scene || !meshVersion || !probePoint || !meshCenterRef.current) {
      requestRenderRef.current()
      return undefined
    }

    const pos = toSceneProbePosition(probePoint, meshCenterRef.current)
    if (!pos) {
      requestRenderRef.current()
      return undefined
    }

    const diagonal = bladeDiagonalRef.current || 0.08
    const coreRadius = diagonal * 0.014

    const group = new THREE.Group()
    group.name = 'point-inference-probe'
    group.position.set(pos[0], pos[1], pos[2])

    // Primary surface-locked marker: dark charcoal ring + ivory core stays high-contrast across all Turbo hues
    const outlineGeo = new THREE.SphereGeometry(coreRadius * 1.42, 20, 20)
    const outlineMat = new THREE.MeshBasicMaterial({
      color: 0x1e1b18,
      side: THREE.BackSide,
      depthTest: true,
      depthWrite: true,
      toneMapped: false,
    })
    const outlineMesh = new THREE.Mesh(outlineGeo, outlineMat)
    outlineMesh.renderOrder = 2

    const coreGeo = new THREE.SphereGeometry(coreRadius, 20, 20)
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0xfffdf9,
      depthTest: true,
      depthWrite: true,
      toneMapped: false,
    })
    const coreMesh = new THREE.Mesh(coreGeo, coreMat)
    coreMesh.renderOrder = 2

    // Occluded ghost indicator: draws ONLY when behind the blade mesh (GreaterDepth)
    const ghostOutlineGeo = new THREE.SphereGeometry(coreRadius * 1.32, 16, 16)
    const ghostOutlineMat = new THREE.MeshBasicMaterial({
      color: 0x1e1b18,
      side: THREE.BackSide,
      depthTest: true,
      depthFunc: THREE.GreaterDepth,
      depthWrite: false,
      transparent: true,
      opacity: 0.28,
      toneMapped: false,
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
      opacity: 0.36,
      toneMapped: false,
    })
    const ghostCoreMesh = new THREE.Mesh(ghostCoreGeo, ghostCoreMat)
    ghostCoreMesh.renderOrder = 3

    group.add(outlineMesh)
    group.add(coreMesh)
    group.add(ghostOutlineMesh)
    group.add(ghostCoreMesh)
    scene.add(group)
    probeGroupRef.current = group
    requestRenderRef.current()

    return () => {
      disposeProbeGroup(scene, probeGroupRef)
      requestRenderRef.current()
    }
  }, [probePoint, meshVersion, contextEpoch])

  // 1) Mount-only Three.js scene, guarded WebGLRenderer, controls, on-demand scheduler, visibility & context recovery
  useEffect(() => {
    const container = containerRef.current
    if (!container) return undefined

    let renderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true })
    } catch (initError) {
      const detail =
        initError?.message ||
        'WebGL is unavailable in this browser or graphics environment.'
      console.error('AeroTwin WebGL initialization error:', initError)
      setWebglError(detail)
      setWebglReady(false)
      setStatus('error')
      setMessage(detail)
      onPlaybackStateChangeRef.current?.({
        status: 'error',
        graphicsStatus: 'unavailable',
        errorCategory: 'webgl',
        loadedTimeS: null,
        vertexCount: null,
        uniqueVertexCount: null,
        errorMessage: '',
      })
      return undefined
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.NoToneMapping
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    const width = container.clientWidth || 1
    const height = container.clientHeight || 1
    lastSizeRef.current = { w: width, h: height }
    renderer.setSize(width, height)
    container.appendChild(renderer.domElement)
    rendererRef.current = renderer

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x302d2a)
    sceneRef.current = scene

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.0001, 100)
    cameraRef.current = camera

    // Balanced lighting: calibrated so front-face Lambert thermal irradiance averages ~1.0x
    // while keeping gentle 3D curvature depth on rounded leading edges and neutral mesh.
    scene.add(new THREE.HemisphereLight(0xffffff, 0xc8ccd2, Math.PI * 0.72))
    const keyLight = new THREE.DirectionalLight(0xffffff, Math.PI * 0.28)
    keyLight.position.set(5, 8, 6)
    scene.add(keyLight)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controlsRef.current = controls

    const prevPos = new THREE.Vector3()
    const prevTarget = new THREE.Vector3()
    const prevQuat = new THREE.Quaternion()

    const scheduler = createOnDemandScheduler({
      requestFrame: (cb) => window.requestAnimationFrame(cb),
      cancelFrame: (id) => window.cancelAnimationFrame(id),
      isHidden: () => document.hidden,
      isPaused: () => contextLostRef.current,
      renderFrame: () => {
        prevPos.copy(camera.position)
        prevTarget.copy(controls.target)
        prevQuat.copy(camera.quaternion)

        controls.update()
        renderer.render(scene, camera)

        const posDelta =
          Math.abs(camera.position.x - prevPos.x) +
          Math.abs(camera.position.y - prevPos.y) +
          Math.abs(camera.position.z - prevPos.z)
        const targetDelta =
          Math.abs(controls.target.x - prevTarget.x) +
          Math.abs(controls.target.y - prevTarget.y) +
          Math.abs(controls.target.z - prevTarget.z)
        const quatDelta =
          Math.abs(camera.quaternion.x - prevQuat.x) +
          Math.abs(camera.quaternion.y - prevQuat.y) +
          Math.abs(camera.quaternion.z - prevQuat.z) +
          Math.abs(camera.quaternion.w - prevQuat.w)

        // Continue scheduling only while damping/controls motion has not settled
        return (
          posDelta > MOTION_EPSILON ||
          targetDelta > MOTION_EPSILON ||
          quatDelta > MOTION_EPSILON
        )
      },
    })
    schedulerRef.current = scheduler
    requestRenderRef.current = () => scheduler.requestRender()

    const handleControlsStart = () => {
      userAdjustedCameraRef.current = true
      scheduler.requestRender()
    }
    const handleControlsChange = () => {
      scheduler.requestRender()
    }
    controls.addEventListener('start', handleControlsStart)
    controls.addEventListener('change', handleControlsChange)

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
      if (movePx >= 5 || contextLostRef.current) return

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
      onSelectBladePointRef.current({
        x: hit.x + center.x,
        y: hit.y + center.y,
        z: hit.z + center.z,
      })
    }

    const handlePointerCancel = () => {
      pointerDown = null
    }

    const handleVisibilityChange = () => {
      scheduler.onVisibilityOrPauseChange({ renderIfActive: true })
    }

    const handleContextLost = (event) => {
      event.preventDefault()
      contextLostRef.current = true
      contextEpochRef.current += 1
      scheduler.onVisibilityOrPauseChange({ renderIfActive: false })
      const detail = 'WebGL graphics context lost. Waiting for restoration…'
      setWebglError(detail)
      setStatus('error')
      setMessage(detail)
      onPlaybackStateChangeRef.current?.({
        status: 'error',
        graphicsStatus: 'lost',
        errorCategory: 'webgl',
        loadedTimeS: displayedTimeRef.current,
        vertexCount: meshDataRef.current?.count ?? null,
        uniqueVertexCount: meshDataRef.current?.uniqueCount ?? null,
        errorMessage: '',
      })
    }

    const handleContextRestored = () => {
      contextLostRef.current = false
      contextEpochRef.current += 1
      setWebglError('')

      const mesh = meshRef.current
      const geometry = geometryRef.current
      const neutralMat = neutralMaterialRef.current
      const thermalMat = thermalMaterialRef.current
      const lastPred = lastPredictionRef.current

      if (geometry) {
        for (const attrName of Object.keys(geometry.attributes)) {
          geometry.attributes[attrName].needsUpdate = true
        }
      }
      if (neutralMat) neutralMat.needsUpdate = true
      if (thermalMat) thermalMat.needsUpdate = true

      if (mesh && geometry && thermalMat && lastPred) {
        applyVertexColors(mesh, geometry, thermalMat, lastPred, colorScaleModeRef.current)
        onTemperatureRangeChangeRef.current?.({ min: lastPred.min, max: lastPred.max })
        setStatus('ready')
        setMessage(
          `PINN mesh restored · ${lastPred.uniqueCount.toLocaleString()} unique / ${lastPred.count.toLocaleString()} vertices · ${displayedTimeRef.current} s`,
        )
        onPlaybackStateChangeRef.current?.({
          status: 'ready',
          graphicsStatus: 'ok',
          errorCategory: null,
          loadedTimeS: displayedTimeRef.current,
          vertexCount: lastPred.count,
          uniqueVertexCount: lastPred.uniqueCount,
          errorMessage: '',
        })
      } else if (mesh && geometry && neutralMat) {
        clearMeshHeatmap(mesh, geometry, neutralMat)
        setStatus('ready')
        onPlaybackStateChangeRef.current?.({
          status: 'ready',
          graphicsStatus: 'ok',
          errorCategory: null,
          loadedTimeS: null,
          vertexCount: meshDataRef.current?.count ?? null,
          uniqueVertexCount: meshDataRef.current?.uniqueCount ?? null,
          errorMessage: '',
        })
      }

      const w = container.clientWidth || 1
      const h = container.clientHeight || 1
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
      setContextEpoch((prev) => prev + 1)
      scheduler.onVisibilityOrPauseChange({ renderIfActive: true })
    }

    renderer.domElement.addEventListener('pointerdown', handlePointerDown)
    renderer.domElement.addEventListener('pointerup', handlePointerUp)
    renderer.domElement.addEventListener('pointercancel', handlePointerCancel)
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost)
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored)
    document.addEventListener('visibilitychange', handleVisibilityChange)

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth
      const h = container.clientHeight
      if (!w || !h) return
      if (w === lastSizeRef.current.w && h === lastSizeRef.current.h) return
      lastSizeRef.current = { w, h }

      const nextAspect = w / h
      const aspectChanged = Math.abs(nextAspect - camera.aspect) > 0.02
      camera.aspect = nextAspect
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)

      // Reframe ONLY when user has not manually orbited/zoomed
      if (!userAdjustedCameraRef.current && aspectChanged && meshDataRef.current?.centeredUniquePositions) {
        const meshData = meshDataRef.current
        const framing = computeCameraFraming({
          sizeX: meshData.size.x,
          sizeY: meshData.size.y,
          sizeZ: meshData.size.z,
          fovDeg: camera.fov,
          aspect: nextAspect,
          fillFraction: 0.66,
          targetFillW: 0.78,
          vertices: meshData.centeredUniquePositions,
        })
        camera.near = framing.near
        camera.far = framing.far
        camera.position.set(framing.position[0], framing.position[1], framing.position[2])
        controls.target.set(framing.target[0], framing.target[1], framing.target[2])
        controls.minDistance = framing.minDistance
        controls.maxDistance = framing.maxDistance
        camera.updateProjectionMatrix()
        controls.update()
        defaultViewRef.current = {
          position: camera.position.clone(),
          target: controls.target.clone(),
        }
      }
      scheduler.requestRender()
    })
    resizeObserver.observe(container)

    contextLostRef.current = false
    setWebglError('')
    setWebglReady(true)
    scheduler.requestRender()

    return () => {
      scheduler.dispose()
      requestRenderRef.current = () => {}
      schedulerRef.current = null
      resizeObserver.disconnect()
      document.removeEventListener('visibilitychange', handleVisibilityChange)
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown)
      renderer.domElement.removeEventListener('pointerup', handlePointerUp)
      renderer.domElement.removeEventListener('pointercancel', handlePointerCancel)
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost)
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored)
      controls.removeEventListener('start', handleControlsStart)
      controls.removeEventListener('change', handleControlsChange)
      controls.dispose()
      disposeProbeGroup(scene, probeGroupRef)

      sceneRef.current = null
      cameraRef.current = null
      controlsRef.current = null
      rendererRef.current = null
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
    if (!webglReady || !scene || !camera || !controls || !container) return undefined

    let disposed = false
    let mesh = null
    let geometry = null
    let neutralMaterial = null
    let thermalMaterial = null

    async function loadMesh() {
      try {
        setStatus('loading')
        setHasMesh(false)
        setMeshError('')
        setMeshVersion(0)
        setProgress(0)
        setMessage('Loading turbine blade geometry...')
        lastPredictionRef.current = null
        displayedTimeRef.current = null
        timestepCacheRef.current.clear()
        cacheContextRef.current = ''
        inflightMeshRef.current = null
        meshDataRef.current = null
        meshCenterRef.current = null
        bladeDiagonalRef.current = null
        onTemperatureRangeChangeRef.current?.(null)
        onPlaybackStateChangeRef.current?.({
          status: 'loading',
          graphicsStatus: 'ok',
          errorCategory: null,
          loadedTimeS: null,
          vertexCount: null,
          uniqueVertexCount: null,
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
          const rawCoord = {
            x: uniquePositions[i * 3],
            y: uniquePositions[i * 3 + 1],
            z: uniquePositions[i * 3 + 2],
            t: DOMAIN_BOUNDS.t.min,
          }
          const check = validateCoordinates(rawCoord, DOMAIN_BOUNDS)
          if (!check.valid) {
            throw new Error(`STL vertex ${i} is outside domain bounds: ${check.error}`)
          }
          // Snap sub-micron float32 STL rounding (<= 0.45 um) onto PhysicalBenchmarkAdapter bounds
          uniqueCoordinates[i] = clampStlQueryCoordinate(check.coordinates, ADAPTER_BOUNDS)
        }

        neutralMaterial = new THREE.MeshStandardMaterial({
          color: NEUTRAL_BLADE_COLOR,
          roughness: 0.42,
          metalness: 0.15,
        })
        // Thermal material uses linearized sRGB vertex colors + gentle calibrated Lambert lighting
        // so hues match the CSS Turbo legend accurately while preserving 3D curvature shading.
        thermalMaterial = new THREE.MeshLambertMaterial({
          color: 0xffffff,
          vertexColors: true,
          toneMapped: false,
        })

        mesh = new THREE.Mesh(geometry, neutralMaterial)
        // Center only the displayed mesh. Predictions & probe marker use original coordinates.
        mesh.position.sub(center)
        scene.add(mesh)

        const centeredUniquePositions = new Float32Array(uniqueCount * 3)
        for (let i = 0; i < uniqueCount; i++) {
          const base = i * 3
          centeredUniquePositions[base] = uniquePositions[base] - center.x
          centeredUniquePositions[base + 1] = uniquePositions[base + 1] - center.y
          centeredUniquePositions[base + 2] = uniquePositions[base + 2] - center.z
        }

        meshRef.current = mesh
        geometryRef.current = geometry
        neutralMaterialRef.current = neutralMaterial
        thermalMaterialRef.current = thermalMaterial
        meshDataRef.current = {
          count,
          uniqueCount,
          uniqueCoordinates,
          vertexToUniqueIndex,
          centeredUniquePositions,
          size: { x: size.x, y: size.y, z: size.z },
        }

        const framing = computeCameraFraming({
          sizeX: size.x,
          sizeY: size.y,
          sizeZ: size.z,
          fovDeg: camera.fov,
          aspect: (container.clientWidth || 1) / (container.clientHeight || 1),
          fillFraction: 0.66,
          targetFillW: 0.78,
          vertices: centeredUniquePositions,
        })
        userAdjustedCameraRef.current = false
        bladeDiagonalRef.current = framing.diagonal

        camera.near = framing.near
        camera.far = framing.far
        camera.position.set(framing.position[0], framing.position[1], framing.position[2])
        camera.updateProjectionMatrix()

        controls.target.set(framing.target[0], framing.target[1], framing.target[2])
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
        requestRenderRef.current()
      } catch (error) {
        if (disposed) return
        console.error('AeroTwin mesh loading error:', error)
        if (mesh) scene.remove(mesh)
        if (geometry) geometry.dispose()
        if (neutralMaterial) neutralMaterial.dispose()
        if (thermalMaterial) thermalMaterial.dispose()
        mesh = null
        geometry = null
        neutralMaterial = null
        thermalMaterial = null
        meshRef.current = null
        geometryRef.current = null
        neutralMaterialRef.current = null
        thermalMaterialRef.current = null
        meshDataRef.current = null
        onMeshLoadedRef.current?.(null)
        setHasMesh(false)
        setStatus('error')
        const detail = error.message || 'Failed to load turbine blade STL geometry.'
        setMeshError(detail)
        onPlaybackStateChangeRef.current?.({
          status: 'error',
          graphicsStatus: 'ok',
          errorCategory: 'mesh',
          loadedTimeS: null,
          vertexCount: null,
          uniqueVertexCount: null,
          errorMessage: '',
        })
        setMessage(getViewerUnavailableMessage(detail, false))
        requestRenderRef.current()
      }
    }

    loadMesh()

    return () => {
      disposed = true
      if (inflightMeshRef.current) {
        inflightMeshRef.current.controller.abort()
        inflightMeshRef.current = null
      }
      if (mesh) scene.remove(mesh)
      if (geometry) geometry.dispose()
      if (neutralMaterial) neutralMaterial.dispose()
      if (thermalMaterial) thermalMaterial.dispose()
      meshRef.current = null
      geometryRef.current = null
      neutralMaterialRef.current = null
      thermalMaterialRef.current = null
      meshDataRef.current = null
      lastPredictionRef.current = null
      displayedTimeRef.current = null
      meshCenterRef.current = null
      bladeDiagonalRef.current = null
      defaultViewRef.current = null
      onMeshLoadedRef.current?.(null)
    }
  }, [meshUrl, webglReady])

  // 3) Fetch/cache temperatures and update vertex colors in-place without recreating scene or geometry
  useEffect(() => {
    const mesh = meshRef.current
    const geometry = geometryRef.current
    const neutralMaterial = neutralMaterialRef.current
    const thermalMaterial = thermalMaterialRef.current
    const meshData = meshDataRef.current
    if (!meshVersion || !mesh || !geometry || !neutralMaterial || !thermalMaterial || !meshData) {
      return undefined
    }
    if (contextLostRef.current) return undefined

    let disposed = false
    const startEpoch = contextEpochRef.current
    const { count, uniqueCount, uniqueCoordinates, vertexToUniqueIndex } = meshData

    const isStale = () => disposed || contextLostRef.current || contextEpochRef.current !== startEpoch

    async function updateHeatmap() {
      try {
        if (dataSource === 'mock') {
          clearMeshHeatmap(mesh, geometry, neutralMaterial)
          lastPredictionRef.current = null
          displayedTimeRef.current = null
          onTemperatureRangeChangeRef.current?.(null)
          setProgress(0)
          setStatus('ready')
          onPlaybackStateChangeRef.current?.({
            status: 'ready',
            graphicsStatus: 'ok',
            errorCategory: null,
            loadedTimeS: null,
            vertexCount: count,
            uniqueVertexCount: uniqueCount,
            errorMessage: '',
          })
          setMessage(
            mockHeatmapMessage ||
              'Mock per-vertex heatmap unavailable — mock samples contain aggregate/probe values only. Showing neutral blade mesh.',
          )
          requestRenderRef.current()
          return
        }

        if (!canPredict) {
          clearMeshHeatmap(mesh, geometry, neutralMaterial)
          lastPredictionRef.current = null
          displayedTimeRef.current = null
          timestepCacheRef.current.clear()
          cacheContextRef.current = ''
          onTemperatureRangeChangeRef.current?.(null)
          setProgress(0)
          const isPendingState =
            readinessStatus === 'checking' || readinessStatus === 'loading'
          const detail =
            readinessDetail ||
            (isPendingState
              ? 'Waiting for backend and model readiness…'
              : 'Real PINN model is not ready. Showing neutral blade mesh.')
          setStatus(isPendingState ? 'loading' : 'error')
          onPlaybackStateChangeRef.current?.({
            status: isPendingState ? 'loading' : 'error',
            graphicsStatus: 'ok',
            errorCategory: isPendingState ? null : 'backend',
            loadedTimeS: null,
            vertexCount: count,
            uniqueVertexCount: uniqueCount,
            errorMessage: '',
          })
          setMessage(
            isPendingState
              ? detail
              : readinessStatus === 'mock'
                ? 'Mock model rejected — showing neutral blade mesh.'
                : 'Showing neutral blade mesh.',
          )
          requestRenderRef.current()
          return
        }

        const requestedTime = clamp(
          Number.isFinite(Number(timeSeconds)) ? Number(timeSeconds) : 5,
          DOMAIN_BOUNDS.t.min,
          DOMAIN_BOUNDS.t.max,
        )

        const cacheContext = `${meshUrl}|${refreshKey}|${modelKey}|${dataSource}|ready`
        if (shouldInvalidateHeatmapCache(cacheContextRef.current, cacheContext)) {
          timestepCacheRef.current.clear()
          cacheContextRef.current = cacheContext
          displayedTimeRef.current = null
          lastPredictionRef.current = null
          clearMeshHeatmap(mesh, geometry, neutralMaterial)
          onTemperatureRangeChangeRef.current?.(null)
          requestRenderRef.current()
        }

        const cachedPrediction = timestepCacheRef.current.get(requestedTime)
        if (cachedPrediction && cachedPrediction.count === count) {
          lastPredictionRef.current = cachedPrediction
          displayedTimeRef.current = requestedTime
          applyVertexColors(
            mesh,
            geometry,
            thermalMaterial,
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
            graphicsStatus: 'ok',
            errorCategory: null,
            loadedTimeS: requestedTime,
            vertexCount: cachedPrediction.count,
            uniqueVertexCount: cachedPrediction.uniqueCount,
            errorMessage: '',
          })
          setMessage(
            `PINN mesh loaded (cached) · ${cachedPrediction.uniqueCount.toLocaleString()} unique / ${cachedPrediction.count.toLocaleString()} vertices · ${requestedTime} s`,
          )
          requestRenderRef.current()
          return
        }

        setStatus('loading')
        setProgress(0)
        onPlaybackStateChangeRef.current?.({
          status: 'loading',
          graphicsStatus: 'ok',
          errorCategory: null,
          loadedTimeS: displayedTimeRef.current,
          vertexCount: count,
          uniqueVertexCount: uniqueCount,
          errorMessage: '',
        })

        const totalBatches = Math.ceil(uniqueCount / BATCH_SIZE)
        setMessage(`Calculating temperatures (0/${totalBatches} batches)...`)

        const requestKey = `${cacheContext}|${requestedTime}`
        let entry = inflightMeshRef.current
        if (!entry || entry.key !== requestKey || entry.controller.signal.aborted) {
          if (entry && entry.key !== requestKey) {
            entry.controller.abort()
          }
          const controller = new AbortController()
          const coordinates = new Array(uniqueCount)
          for (let i = 0; i < uniqueCount; i++) {
            const base = uniqueCoordinates[i]
            coordinates[i] = { x: base.x, y: base.y, z: base.z, t: requestedTime }
          }
          const promise = predictMeshTemperaturesInBatches({
            coordinates,
            batchSize: BATCH_SIZE,
            allowMock: false,
            signal: controller.signal,
            onProgress: (pct) => {
              if (!isStale()) setProgress(pct)
            },
          })
          entry = { key: requestKey, controller, promise }
          inflightMeshRef.current = entry
        }

        const { temperatures: uniqueTemperatures } = await entry.promise
        if (inflightMeshRef.current === entry) {
          inflightMeshRef.current = null
        }

        if (isStale()) return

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
        setBoundedCacheEntry(
          timestepCacheRef.current,
          requestedTime,
          storedPrediction,
          MAX_TIMESTEP_CACHE_ENTRIES,
        )
        lastPredictionRef.current = storedPrediction
        displayedTimeRef.current = requestedTime

        applyVertexColors(
          mesh,
          geometry,
          thermalMaterial,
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
          graphicsStatus: 'ok',
          errorCategory: null,
          loadedTimeS: requestedTime,
          vertexCount: count,
          uniqueVertexCount: uniqueCount,
          errorMessage: '',
        })
        setMessage(
          `PINN mesh loaded · ${uniqueCount.toLocaleString()} unique / ${count.toLocaleString()} vertices · ${requestedTime} s`,
        )
        requestRenderRef.current()
      } catch (error) {
        if (isStale() || error.name === 'AbortError') return

        console.error('AeroTwin visualization error:', error)

        clearMeshHeatmap(mesh, geometry, neutralMaterial)
        lastPredictionRef.current = null
        displayedTimeRef.current = null
        onTemperatureRangeChangeRef.current?.(null)
        setStatus('error')
        const detail = error.message || 'Failed to generate temperature map.'
        onPlaybackStateChangeRef.current?.({
          status: 'error',
          graphicsStatus: 'ok',
          errorCategory: 'prediction',
          loadedTimeS: null,
          vertexCount: count,
          uniqueVertexCount: uniqueCount,
          errorMessage: '',
        })
        setMessage(getViewerUnavailableMessage(detail, true))
        requestRenderRef.current()
      }
    }

    updateHeatmap()

    return () => {
      disposed = true
      if (inflightMeshRef.current?.controller) {
        const activeKey = `${meshUrl}|${refreshKey}|${modelKey}|${dataSource}|ready|${clamp(Number.isFinite(Number(timeSeconds)) ? Number(timeSeconds) : 5, DOMAIN_BOUNDS.t.min, DOMAIN_BOUNDS.t.max)}`
        if (inflightMeshRef.current.key === activeKey) {
          inflightMeshRef.current.controller.abort()
          inflightMeshRef.current = null
        }
      }
    }
  }, [meshVersion, meshUrl, timeSeconds, refreshKey, modelKey, dataSource, mockHeatmapMessage, canPredict, readinessStatus, readinessDetail, contextEpoch])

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
        disabled={!hasMesh || Boolean(webglError)}
      >
        Reset view
      </button>

      {status === 'error' && (!hasMesh || Boolean(webglError)) && (
        <div className="three-viewport-empty" role="alert">
          <span className="three-viewport-empty-kicker">Viewport standby</span>
          <p className="three-viewport-empty-title">
            {webglError ? '3D Graphics Unavailable' : '3D Blade Mesh Unavailable'}
          </p>
          <p className="three-viewport-empty-desc">
            {webglError || meshError || 'Failed to load turbine blade STL geometry.'}
          </p>
        </div>
      )}

      {status !== 'ready' && !webglError && !(status === 'error' && !hasMesh) && (
        <div
          className={`three-viewport-overlay three-viewport-overlay--${status}`}
          role={status === 'error' && canPredict ? 'alert' : 'status'}
          aria-live={status === 'error' && !canPredict ? 'off' : 'polite'}
        >
          {message}
          {status === 'loading' && (
            <div
              className="temperature-progress"
              role="progressbar"
              aria-label="Mesh temperature calculation progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(progress)}
            >
              <div
                className="temperature-progress-fill"
                style={{ width: `${progress}%` }}
              />
            </div>
          )}
        </div>
      )}

      {hasMesh && !webglError && (
        <span className="three-viewport-hint" aria-hidden="true">
          Drag to orbit · Click or tap blade to pick
        </span>
      )}
    </div>
  )
}

export default memo(ThreeViewportComponent)
