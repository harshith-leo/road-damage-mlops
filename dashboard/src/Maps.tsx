// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect, useRef } from 'react'
import L from 'leaflet'
import type { Detection } from './api'
import { classLabel, severityColors, type Coordinates } from './utils'

const center: L.LatLngTuple = [19.08, 72.88]
const tileUrl = import.meta.env.VITE_TILE_URL || 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
function addTiles(map: L.Map) {
  L.tileLayer(tileUrl, {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 18, updateWhenIdle: true, keepBuffer: 1,
  }).addTo(map)
}

function popup(row: Detection) {
  const element = document.createElement('div')
  const heading = document.createElement('strong')
  heading.textContent = `${row.is_demo ? 'DEMO DATA · ' : ''}${classLabel(row.reviewed_class ?? row.class_code)}`
  const detail = document.createElement('p')
  detail.textContent = `${Math.round(row.confidence * 100)}% confidence · ${row.severity} heuristic · ${row.review_status}`
  element.append(heading, detail)
  if (row.is_demo) {
    const warning = document.createElement('small')
    warning.textContent = 'Fictional detection and location'
    element.append(warning)
  }
  return element
}

export function DamageMap({ rows, selected, onSelect }: { rows: Detection[]; selected: string | null; onSelect: (id: string) => void }) {
  const element = useRef<HTMLDivElement>(null)
  const mapRef = useRef<L.Map | null>(null)
  const layerRef = useRef<L.LayerGroup | null>(null)
  const markerRef = useRef(new Map<string, L.CircleMarker>())
  const fitted = useRef(false)
  const selectRef = useRef(onSelect)
  selectRef.current = onSelect
  useEffect(() => {
    if (!element.current) return
    const map = L.map(element.current, { scrollWheelZoom: false, zoomAnimation: false, fadeAnimation: false, markerZoomAnimation: false }).setView(center, 12)
    addTiles(map)
    mapRef.current = map
    layerRef.current = L.layerGroup().addTo(map)
    fitted.current = false
    return () => { map.stop(); map.remove(); mapRef.current = null; layerRef.current = null; markerRef.current.clear() }
  }, [])
  useEffect(() => {
    const map = mapRef.current, layer = layerRef.current
    if (!map || !layer) return
    layer.clearLayers(); markerRef.current.clear()
    const points: L.LatLngTuple[] = []
    for (const row of rows) {
      if (row.lat == null || row.lon == null) continue
      const latLng: L.LatLngTuple = [row.lat, row.lon]
      points.push(latLng)
      const marker = L.circleMarker(latLng, { radius: 9, color: '#ffffff', weight: 2,
        fillColor: severityColors[row.severity], fillOpacity: .95 }).addTo(layer)
      marker.bindPopup(popup(row), { autoPan: false })
      if (row.is_demo) marker.bindTooltip('DEMO DATA', { permanent: true, direction: 'top', className: 'demo-tooltip', offset: [0, -9] })
      marker.on('click', () => selectRef.current(row.id))
      markerRef.current.set(row.id, marker)
    }
    if (points.length && !fitted.current) {
      map.fitBounds(L.latLngBounds(points), { padding: [35,35], maxZoom: 13, animate: false })
      fitted.current = true
    }
  }, [rows])
  useEffect(() => {
    if (!selected) return
    const marker = markerRef.current.get(selected)
    if (marker) { mapRef.current?.panTo(marker.getLatLng(), { animate: false }); marker.openPopup() }
  }, [selected, rows])
  return <div className="map-canvas" ref={element} aria-label="Road damage detection map" />
}

export function LocationMap({ location, onChange }: { location: Coordinates | null; onChange: (location: Coordinates) => void }) {
  const element = useRef<HTMLDivElement>(null)
  const mapRef = useRef<L.Map | null>(null)
  const marker = useRef<L.CircleMarker | null>(null)
  const changeRef = useRef(onChange)
  changeRef.current = onChange
  useEffect(() => {
    if (!element.current) return
    const map = L.map(element.current, { scrollWheelZoom: false, zoomAnimation: false, fadeAnimation: false, markerZoomAnimation: false }).setView(location ? [location.latitude, location.longitude] : center, 12)
    addTiles(map)
    mapRef.current = map
    map.on('click', (event: L.LeafletMouseEvent) => changeRef.current({ latitude: event.latlng.lat, longitude: event.latlng.lng }))
    return () => { map.stop(); map.remove(); mapRef.current = null; marker.current = null }
  }, [])
  useEffect(() => {
    if (!mapRef.current) return
    marker.current?.remove()
    marker.current = location ? L.circleMarker([location.latitude, location.longitude], { radius: 9, color: '#fff', weight: 2, fillColor: '#16856a', fillOpacity: 1 }).addTo(mapRef.current) : null
  }, [location])
  return <div className="location-map" ref={element} aria-label="Select a road location on map" />
}
